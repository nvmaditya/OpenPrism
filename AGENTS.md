# AGENTS.md

Guide for coding agents and human contributors working in this repository. [CONTRIBUTING.md](CONTRIBUTING.md) is the full contributor guide; this file is the short version.

## What this is

PrismTeX is a self-hosted LaTeX workspace: a FastAPI backend that stores projects and compiles them with latexmk, and a Next.js UI. The AI writing agent is being rebuilt for Phase 1 (v0.1.0). It lives in `agent/`, and the backend serves it under `/api` (Turns with streamed events, Threads, Proposals, settings, health and models), and the project page has an Agent panel that streams a Turn and reviews its Proposal hunk by hunk.

## Repository map

- `backend/src/prismtex/`: the Python package.
  - `main.py`: `create_app(settings=None, *, compiler=None, models=None, tree_compiler=None)`, the composition root. There is no module-level app. The keyword arguments are test seams: a fake `Compiler`, a `ModelResolver` in place of the `ProviderRegistry` built from settings, and a tree compiler in place of the `ScratchTreeCompiler` (the agent and the user's compiles share it). The lifespan enters the `Agent` (recovery at startup, cancelling running Turns at shutdown), probes the models once (only Ollama is contacted) and closes the registry; a `TestClient` runs it only inside `with`.
  - `cli.py`, `__main__.py`: `prismtex serve`. At shutdown uvicorn waits at most 5 s for open responses (an event stream stays open until its Turn ends), then the lifespan cancels running Turns.
  - `settings.py`: `Settings`, the only reader of `PRISMTEX_*` configuration.
  - `layout.py`: `DataLayout`, every path under the data directory.
  - `errors.py`: the `AppError` hierarchy, the error envelope, and `AGENT_STATUS`, the HTTP status of each agent error code (an `AgentError` carries a code, not a status).
  - `security.py`: Host, access-token and Origin middleware.
  - `migrate.py`: one-time migration of legacy `.prism/` folders.
  - `cancel.py`: `CancelToken`, the cancellation flag a Turn polls and awaits.
  - `workspace/`: path policy, text versions and line endings, `ProjectStore`, ZIP import, project templates.
  - `outline/`: the Outline (headings with their spans, the `\input` graph, labels, citations and packages) and the per-file parser behind `GET /outline`.
  - `history/`: History, the Checkpoints of each project in a bare git repository at `history/<id>.git` whose work tree is the project folder. `GitShadowHistory` runs the `git` CLI with no user config or hooks and stores bytes exactly as on disk; `NullHistory` stands in when git is missing. `create_app` puts the one in use on `app.state.history`; a ZIP import takes an `import` Checkpoint. `SaveScheduler` (`app.state.saves`, entered and closed by the lifespan) takes one `save` Checkpoint once a project has had no file save (`PUT .../files/...`) for 30 s, and takes the pending ones at shutdown; `touch` works from any thread and a failed Checkpoint is only logged.
  - `compile/`: latexmk argv and environment, the hardened runner, log parsing, `Compiler`, compile logs, source trees with scratch compiles and the shared compile cache (`tree.py`), and a TeX-free tree compiler for tests (`fake.py`).
  - `agent/`: the writing agent (agent design). So far, these modules:
    - `types.py`, `errors.py`, `events.py` and `trace.py`: value types, errors, the versioned event union and the per-Turn Trace.
    - `providers/`: the model port, the catalog, tool-argument parsing, the Anthropic adapter (`anthropic.py`, which needs a cost ledger path to be built) and the fakes tests use.
    - `budget.py`: the Turn limits, the cost guard and the fsynced cost ledger shared by every process that makes paid calls.
    - `staging.py`: the Turn's base (every Source file once, a dirty buffer in place of its file) and the overlay its edits land in; nothing reaches the disk.
    - `proposals.py`: Hunks, rebase and line maps, change notes (`change_notes`: headings, `\input` lines, labels, preamble, packages and bibliography entries a proposal changes), the auto-accept rule (`auto_accept_blockers`), and `ProposalDesk`, which keeps each project's open proposal under `state/<id>/proposals/` and is the only writer of agent text (accept hunk by hunk, with a `save` and an `accept` Checkpoint).
    - `verify.py`: the differential verifier. `Verifier` compiles the Turn's Baseline and Proposal trees through the tree compiler, matches their problems by fingerprint and line map (`diff_diagnostics`), makes the host repairs (a missing package, document wrappers in an included file, bibliography wiring) as host edits in staging, and returns the `Verification` a proposal carries.
    - `threads.py`: `ThreadStore`, one append-only, fsynced JSONL file per thread under `state/<id>/threads/` (turn records, transcript segments with provider messages kept verbatim, resolutions), and the memory renderings `<memory>`, `<earlier_turns>` and `<since_last_turn>`.
    - `context.py`: token budgets and estimation, `PromptSet` (the system prompts in `profiles/prompts/*.md`, shipped as package data, and their prompt version), and `ContextAssembler`, which packs a step's message within the budget, refuses a call that cannot fit before it is sent, and decides when a transcript segment rolls over.
    - `tools.py`: the 11 agentic tool specs and `ToolBox`, which runs a model's tool call against the Turn's staging only: schema checks, the JSON escape guard on LaTeX arguments, refusal of writes on question Turns, the repeat guard, and results cut at 4,000 tokens.
    - `steps.py`: `StepRunner`, one model call of a Turn (fit the context, reserve the cost, stream, settle, emit the message and usage events, record the call), shared by both Profiles.
    - `__init__.py`: the facade. `build_agent(config, deps)` returns an `Agent` with `submit`, `attach` and `resolve`, plus the `reader` and `threads` side doors and `user_write(project_id)`, which serializes a bulk user write such as a History restore with `resolve` and with Turn starts (it never refuses; the user's writes win while a Turn runs).
    - `engine.py`: the Turn registry (one active Turn per project), submit and attach, crash recovery at startup, and shutdown.
    - `turn.py`: `TurnRunner`, one Turn from capture to `done`: the Profile, verification and up to two Repair rounds, then the guarded finalization steps (proposal with its change notes, auto-accept when the project enables it); also the records a Profile works with (`TurnScope`, `RepairFeedback`, `ProfileResult`) and the outcome line (`summarize`).
    - `reader.py`: read-only views for the API (agent state, Proposals, Threads, Turns, models).
    - `testing.py`: helpers and fixture projects that tests and the eval harness use to build an agent with fake models and compilers.
    - `profiles/`: Profile choice and intent routing (`choose_profile`, `classify_intent`, `make_profile`), the agentic Profile's tool loop (`agentic.py`), the guided Profile for small local models (`guided.py`), and the prompts. In a guided Turn the host picks up to four Regions (`locate.py`, locate rules 1 to 7: the selection, the earlier Turn's text, the paragraph or environment at the cursor, the Baseline errors, a quoted phrase, a named section, the whole document), the model rewrites each as plain text between a line `<<<REPLACEMENT` and a line `REPLACEMENT>>>`, and `protocol.py` reads the reply as it streams and checks the text before it is staged; a question gets a plain answer and never compiles. A request no rule places gets a router Step (rule 8): the model sees the numbered headings and paragraph openings of the active file and replies with JSON indexes only (`ROUTE_SCHEMA`); anything else asks where to change. Remove, rename, insert and cite run as recipes (`recipes.py`): the host removes the `\input` line or the section's lines, rewrites only a heading's title, places new text at `insertion_point` with the packages it needs, and adds and wires a bibliography entry; the model writes only new text, a title, or a BibTeX entry between `<<<BIBTEX` and `BIBTEX>>>`, which keeps only what the request gives (`ground_entry`). A section name that matches several headings gets a question back.
  - `api/`: FastAPI routers, all under `/api`, and `deps.py`, the dependencies that read `app.state`. The agent's routes (agent design §10.2) are async: `agent.py` (health, models, a project's agent state and settings, Turns and their events), `threads.py`, `proposals.py`, `history.py` (list, diff and restore Checkpoints; a restore answers 409 `project_busy` while a Turn is active), `sse.py` (SSE frames with `: keepalive` every 15 s; a client that disconnects ends only its stream, never the Turn) and `agent_shapes.py` (the request and response models of §10.3).
- `backend/evals/`: the eval harness (agent design §3.2, §13.6), a package beside `src/`. Eval tasks are TOML files in `tasks/` over the fixture Projects in `fixtures/`; `graders.py` holds the checks (changes inside the allowed regions, required and forbidden strings, no control characters, protected spans unchanged, no unasked destructive note, questions change nothing, no regressed compile); `run.py` is `run_trial` and `python -m evals.run` with the lanes `replay` (cassettes), `scripted` (the replies in `scripts/`, which re-record `cassettes/scripted/`), `ollama` and `anthropic` (only with the cost ledger and a cost stop). Recorded cassettes from live runs go in `cassettes/recorded/`.
- `backend/tests/`: pytest. Tests marked `tex` need a real TeX installation. `tests/evals/` replays every cassette; `PRISMTEX_EVAL_SUBSET=pr` keeps the tasks tagged `pr`.
- `frontend/`: the Next.js UI. `lib/api.ts` is the only API client.
- `docs/`: configuration, compile hardening, design documents, ADRs and phase specs.

## Commands

Setup, from the repository root: `python3 -m venv .venv && .venv/bin/python -m pip install -e 'backend[dev]'`, then `cd frontend && npm ci`. Run both servers with `./start.sh`, which picks up `.venv`. The venv is not optional on systems with an externally-managed Python (PEP 668: Ubuntu 24.04, Debian, Homebrew), where a bare `pip install` fails; on Windows Git Bash the interpreter is `.venv/Scripts/python`, and Debian and Ubuntu may need `apt install python3-venv`.

From `backend/`:

```bash
pytest -m "not tex"     # fast lane
pytest -m tex           # needs latexmk; fails, never skips, without it
ruff check src tests evals && ruff format --check src tests evals
pyright
```

After an intended change to a prompt or to what the agent sends, record the scripted cassettes again from `backend/` (no model, no network) and commit them: `python -m evals.run --lane scripted --model ollama:qwen3:4b-instruct-2507-q4_K_M --model anthropic:claude-haiku-5-5 --record --out evals/cassettes/scripted`.

From `frontend/`: `npm run lint`, `npm run typecheck`, `npm test` (Vitest), `npm run build`, and `npm run test:e2e` (Playwright; needs `npx playwright install chromium` once and starts both servers itself).

A change is done when all of these pass.

## Conventions

- **Commits:** Conventional Commits (`feat(compile): ...`, `fix: ...`, `docs: ...`).
- **Line endings:** LF in every text file, UTF-8.
- **Review-first:** agent changes reach a project only as a proposal the user accepts hunk by hunk ([ADR 0003](docs/adr/0003-review-first-proposals.md)).
- **Project folders hold only user files:** app state, logs and build output go under the `DataLayout` paths `state/`, `build/` and `history/` ([ADR 0004](docs/adr/0004-project-folders-hold-only-user-files.md)).
- **Paths:** every path that comes from a request or a project goes through `workspace.paths` (`check_relative_path`, `resolve_in`).
- **Compile commands:** the latexmk argv and environment are built only in `prismtex.compile.argv`, from a validated root file and engine.
- **Errors:** raise an `AppError` subclass; every error response has the body `{"detail": {"code", "message", ...}}`.
- **The UI calls `/api/...` on its own origin only** ([ADR 0005](docs/adr/0005-same-origin-api-no-login-on-localhost.md)).
- **Tests** build `Settings(_env_file=None, data_dir=tmp_path, ...)` so a developer's `.env` never leaks in, and use `TestClient(app, base_url="http://127.0.0.1:8000")`, because the Host check rejects `testserver`. Agent API tests use the `agent_client` fixture of `backend/tests/api/conftest.py` (fake models and tree compiler) inside `with`, so the lifespan runs; a `TestClient` buffers a whole response, so they read a Turn's events only after it finished (`tests/api/agent_http.py`).
- **Dependencies:** a new runtime dependency needs an issue and agreement first.
- **Docs describe what exists.** Update them in the same change as the code.
- **Words:** use the terms in [CONTEXT.md](CONTEXT.md).

## Design documents

Before changing how an area behaves, read its section in these:

- [docs/plans/2026-11-25-phase-0-clean-slate.md](docs/plans/2026-11-25-phase-0-clean-slate.md): the binding spec for the current code.
- [docs/design/2026-11-24-revamp-design.md](docs/design/2026-11-24-revamp-design.md): goals, decisions D1 to D17, architecture, security model, roadmap.
- [docs/design/2026-11-24-agent-design.md](docs/design/2026-11-24-agent-design.md): the Phase 1 agent.
- [docs/adr/](docs/adr): decisions worth remembering.
- [docs/configuration.md](docs/configuration.md) and [docs/compile.md](docs/compile.md): settings, and what the compile hardening does.
