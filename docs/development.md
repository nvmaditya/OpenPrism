# Development guide

Reference for running, configuring and changing the current OpenPrism prototype. For what the project is and how to get started quickly, see the [README](../README.md).

Commands below assume you are in the repository root and created the virtual environment as in the README (`.venv`, with `pip install -e "./backend[dev]"`).

## Run the two servers yourself

`bash start.sh` starts both servers and writes their logs to `logs/`. To run them separately, use two terminals.

**Backend** (FastAPI, port 8000):

```bash
# macOS / Linux
.venv/bin/python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

```powershell
# Windows (PowerShell)
.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

Check it with <http://127.0.0.1:8000/health>. Interactive API docs are at <http://127.0.0.1:8000/docs>.

**Frontend** (Next.js, port 3000):

```bash
cd frontend
npm install
npm run dev -- --hostname 127.0.0.1     # http://127.0.0.1:3000
```

`start.sh` passes `--hostname 127.0.0.1` for you. Without it, Next.js listens on your whole network.

If the API is not on `http://127.0.0.1:8000`, set `NEXT_PUBLIC_API_URL` before `npm run dev`. The value is baked in when the frontend is built, so after changing it for a production build (`npm run build && npm run start`), build again.

`npm run dev` uses Turbopack, which fails with "Next.js package not found" if `frontend/node_modules` is a symlink. Use a real folder.

## Settings

The backend reads `.env` in the repository root (copy it from `.env.example`). Environment variables with the same names override it.

| Variable | Default | Meaning |
|---|---|---|
| `PRISM_LLM_PROVIDER` | `groq` | `groq`, `openai`, `custom`, `ollama`, `azure` or `anthropic` |
| `PRISM_LLM_MODEL` | `llama-3.3-70b-versatile` | Model name, or the deployment name for Azure. Always set it: the default was retired by Groq on 2026-08-16, and it is also what gets sent to Ollama if you leave it unset |
| `PRISM_LLM_API_KEY` | empty | Key for `openai`, `custom`, `azure` and `anthropic` |
| `PRISM_LLM_BASE_URL` | empty | Endpoint for `custom` and `azure`; optional for `ollama` (default `http://127.0.0.1:11434/v1`) and `groq` |
| `GROQ_API_KEY` | empty | Key for `groq`. Also used by `openai` and `custom` when `PRISM_LLM_API_KEY` is empty, and then sent to `PRISM_LLM_BASE_URL` if set, otherwise to Groq |
| `PRISM_PROJECTS_ROOT` | `data/projects` | Where projects are stored. Relative paths are resolved from the repository root |
| `PRISM_PREVIEW_ROOT` | `data/previews` | Where page previews are written |
| `PRISM_SKILL_HOME` | `data/skill-home` | Where installed skills go (skills API only) |
| `HOST`, `PORT` | `127.0.0.1`, `8000` | Used by the `prism-api` command (`app.main:run`), not by `start.sh` |
| `NEXT_PUBLIC_API_URL` | `http://127.0.0.1:8000` | Where the browser UI sends API requests. The frontend reads it from the environment (or `frontend/.env.local`) when it starts or builds, not from the root `.env`, even though `.env.example` lists it |

`start.sh` has its own variables: `PRISM_HOST`, `PRISM_PORT`, `PRISM_FRONTEND_PORT` and `NEXT_PUBLIC_API_URL`. It installs the frontend packages if `frontend/node_modules` is missing, but it doesn't install Python packages. It uses `.venv/Scripts/python.exe`, then `.venv/bin/python`, then `python3` or `python` from your PATH. It passes `NEXT_PUBLIC_API_URL` to the frontend, defaulting to `http://$PRISM_HOST:$PRISM_PORT`.

Every provider is created with `temperature: 0`. The provider code is in [`backend/app/agent/providers.py`](../backend/app/agent/providers.py).

## Where data lives

| What | Where |
|---|---|
| A project's files | `data/projects/<id>/` (the id is 32 hex characters) |
| Project metadata | `data/projects/<id>/.prism/meta.json` |
| Compile logs and agent traces | `data/projects/<id>/.prism/logs/<log id>.log` and `.json` |
| Compile output (`main.aux`, `main.log`, `main.pdf`) | In the project folder itself |
| Page previews | `data/previews/<id>/<run id>/`, outside the project |

A new project gets an empty `prism-uploads/` folder for uploads. The `.prism/` folder and the compile output sit next to your sources in the project folder.

## Tests

```bash
cd backend
../.venv/bin/python -m pytest -q
```

There are 71 tests in 11 files. They run offline: agent tests use `ScriptedChatModel` from [`backend/app/agent/scripted.py`](../backend/app/agent/scripted.py) instead of a real model. Without TeX installed, expect `65 passed, 6 skipped`; the skipped tests need `pdflatex` or `kpsewhich`. The run also prints deprecation warnings for LangGraph's `create_react_agent`.

## Run the app without an API key

The chat route uses `app.state.chat_model_override` when it is set, which is how the tests run the real agent without a model. You can do the same to work on the UI offline. Save this outside `backend/app`, for example as `offline_demo.py` in the repository root:

```python
# offline_demo.py: the real app with a scripted model, for one turn, no API key.
from langchain_core.messages import AIMessage

from app.agent.scripted import ScriptedChatModel
from app.main import create_app


def call(name, args, i):
    return AIMessage(content="", tool_calls=[
        {"name": name, "args": args, "id": f"call_{i}", "type": "tool_call"}])


app = create_app()
app.state.chat_model_override = ScriptedChatModel(script=[
    call("add_tex_input", {"path": "sections/related.tex",
                           "content": "\\section{Related Work}\nPrior work.\n"}, 1),
    AIMessage(content="Added sections/related.tex."),
])
```

```bash
PYTHONPATH=backend .venv/bin/python -m uvicorn offline_demo:app --app-dir . --port 8000
```

In a second terminal, start the frontend as in [Run the two servers yourself](#run-the-two-servers-yourself), not with `start.sh`, which starts the normal backend on port 8000. Then use the UI as usual. `ScriptedChatModel` plays its script once, so restart the server for each turn you want to replay.

## Inside one turn

```mermaid
%%{init: {"sequence": {"actorMargin": 30, "width": 120, "diagramMarginX": 20}}}%%
sequenceDiagram
  autonumber
  actor You
  participant UI as Browser
  participant Host as Local server
  participant Agent
  participant Model as Your model
  You->>UI: ask for a change
  UI->>Host: POST .../chat
  Host->>Host: snapshot files
  Host->>Agent: start a turn
  loop until no more tool calls
    Agent->>Model: messages and tools
    Model-->>Agent: tool call
    Agent->>Agent: run the tool
    Agent-->>UI: tool and file events
  end
  Model-->>Agent: short reply
  Agent-->>UI: token
  Host->>Host: verify the project
  alt checks pass
    Host-->>UI: done (verified)
  else a check fails
    Host->>Host: restore the snapshot
    Host-->>UI: notice + done (rolled back)
  end
```

The turn runs in `iter_agent_events` in [`backend/app/agent/stream.py`](../backend/app/agent/stream.py). The checks are `verify_project` in [`backend/app/agent/verify.py`](../backend/app/agent/verify.py). Each turn starts a new conversation that holds only the new message, so the model never sees earlier turns.

The system prompt lists up to 80 project files and up to 4,000 characters of the open file. When the project is the example or has files under `sections/`, it adds rules for modular documents (edit section files, keep the preamble and existing `\input` lines, keep headings).

### Stream events

The chat route answers with Server-Sent Events. Each frame is `event: <name>` plus `data: <json>`.

| Event | Data | When |
|---|---|---|
| `tool_start` | `{name, args, id}` | The model asked for a tool call |
| `tool_end` | `{name, result}` (result cut to 2,000 characters) | The tool finished |
| `file_changed` | `{path, op}` (`write` or `edit`) | A write tool named a path. Sent once per path per turn; `add_tex_input` reports only the new section file, not its edit to `main.tex` |
| `token` | `{text}` | Text from the model, or the server's restore or error notice |
| `error` | `{message}` | The agent or model raised an error |
| `done` | `{ok, project_id, trace_id, verified, rollback, error}` | The last event, unless the client disconnects first or the model can't be created |

`ok` only means that no exception happened. To know whether the edit was kept, read `verified` and `rollback`.

If the model can't be created (for example, the default `groq` provider with no key), the server sends `200` headers and then drops the connection without any event: curl exits with error 18 and the browser shows "network error". No trace is written, and the `ProviderError` is in the backend log. The other providers don't check for a key; they send the placeholder `not-set` and the provider's authentication error arrives as an `error` event.

The checks and the restore run after the agent loop, inside the same streaming response. If the client disconnects mid-turn (a closed or reloaded tab, or a stopped curl), the server stops at its next event, so the checks, the restore and the trace never happen and any edit already made stays on disk.

To watch a turn from the command line:

```bash
curl -sN http://127.0.0.1:8000/api/projects/<id>/chat \
  --json '{"message": "Add a related-work section after the method."}'
```

The route needs a JSON content type. `--json` sets it (curl 7.82 or newer); with older curl, add `-H 'Content-Type: application/json'`.

## API endpoints

All routes are under `http://127.0.0.1:8000`. FastAPI's generated docs at `/docs` show the request and response shapes.

| Method and path | Does |
|---|---|
| `GET /health` | Health check |
| `GET /api/projects` | List projects |
| `POST /api/projects` | Create a project: `{"kind": "blank" or "example", "name": ...}` |
| `POST /api/projects/import` | Create a project from an uploaded `.zip` (form fields `file`, `name`). Paths that escape the folder are rejected |
| `GET /api/projects/{id}` | One project |
| `DELETE /api/projects/{id}` | Delete a project |
| `GET /api/projects/{id}/outline` | Headings with file and line |
| `GET /api/projects/{id}/files` | Flat list of file paths |
| `GET /api/projects/{id}/tree` | Folder tree with sizes (optional `?path=`) |
| `GET /api/projects/{id}/files/{path}` | Read a file (text, or base64 for binary) |
| `PUT /api/projects/{id}/files/{path}` | Write a text file: `{"content": ...}` |
| `DELETE /api/projects/{id}/files/{path}` | Delete a file |
| `POST /api/projects/{id}/files/rename` | `{"from": ..., "to": ...}` |
| `POST /api/projects/{id}/files/delete` | `{"paths": [...]}` |
| `POST /api/projects/{id}/upload` | Multipart upload (`file`, optional `path`); default folder `prism-uploads/` |
| `POST /api/projects/{id}/compile` | `{"engine", "main_file", "timeout_s"}`. The engine defaults to `latexmk` here; the UI sends `pdflatex` |
| `GET /api/projects/tools` | The ten allowlisted TeX program names (it doesn't check which are installed) |
| `POST /api/projects/{id}/tools/run` | Run one allowlisted TeX program with arguments. See the safety note in the README |
| `GET /api/projects/{id}/logs` | Compile logs and agent traces |
| `GET /api/projects/{id}/logs/{log_id}` | One log with its metadata |
| `GET /api/projects/{id}/pdf` | The compiled PDF |
| `POST /api/projects/{id}/previews/render` | `{"pdf_path", "dpi", "max_pages"}` to PNG pages (the UI asks for 72 dpi, 10 pages) |
| `GET /api/projects/{id}/previews/{run_id}` | List the pages of one render |
| `GET /api/projects/{id}/previews/{run_id}/{filename}` | One page image |
| `POST /api/projects/{id}/chat` | One agent turn, streamed (see above) |
| `GET`, `POST /api/skills...` | Skills catalog: list, show, install, create, scaffold a plugin. Not used by the agent |

## Compiling

TeX programs run without a shell, from the project folder, and only if their name is on an allowlist of ten: `latexmk`, `pdflatex`, `xelatex`, `lualatex`, `latex`, `bibtex`, `biber`, `makeindex`, `dvipdfmx`, `kpsewhich` ([`backend/app/sandbox/process.py`](../backend/app/sandbox/process.py)).

The Compile button runs `pdflatex` once on `main.tex`. Citations and cross-references need more passes (or `latexmk`), so they can show `??` in the preview. After a successful compile, the UI asks for previews: `pdftoppm` turns up to 10 pages into 72 dpi PNG images. Without `pdftoppm`, the previews are grey placeholder images.

The agent's after-turn check compiles with `pdflatex`, or `latexmk` if `pdflatex` is missing, and skips the compile when neither is installed.

## Code map

| Path | What is there |
|---|---|
| `backend/app/main.py` | `create_app()`: routers, CORS, shared services |
| `backend/app/settings.py` | Settings read from `.env` |
| `backend/app/api/` | HTTP routes |
| `backend/app/agent/graph.py` | System prompt and agent construction |
| `backend/app/agent/stream.py` | One turn: snapshot, agent, events, checks, restore, trace |
| `backend/app/agent/verify.py` | Text, structure, compile and PDF checks; snapshot and restore |
| `backend/app/agent/tools_fs.py`, `tools_tex.py` | The 8 agent tools |
| `backend/app/agent/providers.py` | Model provider setup |
| `backend/app/domain/project.py` | Projects on disk, the blank and example templates, zip import |
| `backend/app/sandbox/paths.py` | Path rules (no `..`, no absolute paths) |
| `backend/app/compile/engine.py` | Compile runs and logs |
| `backend/app/previews/pdf_render.py` | PDF pages to PNG |
| `backend/app/outline/parse_tex.py` | Outline headings |
| `frontend/app/page.tsx` | Dashboard: projects list, new, import, delete |
| `frontend/app/project/[id]/page.tsx` | Editor: files, outline, text editor, Ask anything, Compiled and Logs tabs |
| `frontend/components/FilePanel.tsx` | File tree, upload, rename, delete |
| `frontend/lib/api.ts` | API client, including the chat stream reader |

## Known rough edges

These are in the current code and are worth knowing before you change it:

- The outline lists `main.tex` first and then the other files in alphabetical order, which isn't always the order they appear in the document.
- Removing or renaming a section through the agent is rolled back, because the structure check treats it as something going missing.
- Some names still say Prism: the dashboard's sidebar brand, the blank project's "Hello, Prism.", the API title and the agent's system prompt.
- `start.sh` is stored without the executable bit, so run it with `bash start.sh`.
- The backend allows any origin (CORS `*`) and has no login, so even on `127.0.0.1` a web page in your browser can send it requests. Keep it on `127.0.0.1` and stop it when you're not using it.
- A client that disconnects mid-turn skips the checks and the restore (see [Stream events](#stream-events)).
- A rollback writes back the whole snapshot from the start of the turn, so a save or upload made during the turn is lost too.
- With TeX installed, a project that already fails to compile has every agent turn rolled back, because the compile check doesn't compare with the state before the turn.
