"""The eval harness: Eval tasks run against the real agent facade (agent design §3.2, §13.6).

- `tasks`: the Eval tasks, one TOML file each in `tasks/`, over the fixture
  Projects in `fixtures/`.
- `graders`: the programmatic checks that decide a Trial, and `TrialResult`.
- `run`: `run_trial` and the command line, `python -m evals.run`, with four
  lanes: `replay` (recorded cassettes; CI), `scripted` (the scripted replies
  in `scripts/`, which re-record the scripted cassettes), `ollama` (a local
  model) and `anthropic` (Claude, under the cost ledger).

Cassettes live in `cassettes/scripted/<model-slug>/` (built offline from the
scripts) and `cassettes/recorded/<model-slug>/` (from live runs); a recorded
cassette is preferred when both exist.
"""
