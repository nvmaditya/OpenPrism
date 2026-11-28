# OpenPrism

**Keeping Prism's workflow alive after it shuts down.** A LaTeX workspace with a writing agent that runs on your own computer, with the model you choose.

OpenAI is closing Prism, its browser LaTeX editor with a built-in agent, on January 1, 2027. OpenPrism rebuilds the part that researchers and grad students liked: your paper as a project with an outline and compiled previews, and an agent that edits the `.tex` files when you ask in plain words. After each request the app runs its own checks, and if they fail it puts every file back, even when the model says it succeeded. It's an early prototype with one maintainer.

<sub>Independent project, not affiliated with or endorsed by OpenAI.</sub>

<p align="center"><a href="#quickstart">Quickstart</a> · <a href="#choose-your-model">Choose your model</a> · <a href="#status">Status</a> · <a href="#for-contributors">Contributing</a></p>

<p align="center">
  <img src="docs/media/agent-turn-real-ui.gif" width="880" alt="The OpenPrism editor with a paper project open on main.tex. The user types 'Add a related-work section after the method.' into the Ask anything box. Progress lines read 'Working... (read project file)', '(add tex input)' and '(check latex)' while a new file, sections/related.tex, appears in the file tree and opens in the editor. The reply says it added the file and an input line. The editor then shows main.tex with a new line, \input{sections/related}, and the outline gains a Related Work heading.">
</p>
<p align="center"><sub><b>Real app, scripted model.</b> A stand-in model chose the three tool calls, so no API key was needed; everything after each call is OpenPrism's own code. New sections always go just before <code>\end{document}</code>, which here happens to be right after the method. Captions and orange boxes are overlays, not part of the app.</sub></p>

## Why this exists

The shutdown date was [reported by Mado no Mori (Impress Watch)](https://forest.watch.impress.co.jp/docs/news/2153388.html), and OpenAI's [migration guide](https://help.openai.com/en/articles/20001615-prism-to-codex-migration-guide) says Prism project data is deleted after shutdown.

> [!IMPORTANT]
> If you use Prism, export your projects before January 1. OpenAI's migration guide explains how. OpenPrism can't import a Prism export cleanly yet, but keep the zip: a proper Prism import is planned.

I want to keep Prism's ask-and-edit way of working, so I'm rebuilding it as an app you run yourself:

- Your paper is an ordinary folder of `.tex` files on your own disk.
- The agent talks to the model provider you set up. That can be a hosted API, or a model running on your computer through [Ollama](https://ollama.com), in which case your writing never leaves your machine.
- After the agent finishes each request, the app checks the project. If the agent broke it, every file goes back to how it was. [The safety net](#the-safety-net) has the details and the limits.

It's aimed at grad students and researchers who write in LaTeX and liked working this way, and at developers who want to help build it.

## What works today, and what doesn't yet

| You can | Good to know |
|---|---|
| Create a blank project, start from an example, or import a `.zip` | The example is a résumé split into section files |
| Manage files: drag-and-drop upload, rename, delete | Uploads go to `prism-uploads/` unless you drop them on a folder |
| Jump around with the outline | Built from `\chapter` down to `\paragraph`; click a heading to go to its line |
| Edit and save `.tex` files | A plain text area for now, with no syntax highlighting |
| Compile with `pdflatex` and look at page previews | Needs TeX. Real page images also need poppler (without it you get grey placeholders). One pass only, so `\cite` and `\ref` can show `??` |
| Ask the agent for changes in the **Ask anything** box | It reads and edits files, and adds new sections as their own file plus one `\input` line |
| Rely on an automatic check after each request | A failed check restores every file ([the safety net](#the-safety-net)) |
| Read a trace of every request in the **Logs** tab | Also saved in the project under `.prism/logs/` |

**Not yet:**

- You can't import a Prism export yet. The zip import keeps the archive's folders as they are, and compiling expects `main.tex` at the top of the project, so a multi-project Prism archive won't open cleanly.
- You can't review a change before it lands. Agent edits are written to disk straight away and checked afterwards. A diff you accept or reject is planned.
- New sections go at the end. The agent's section tool always puts the `\input` line just before `\end{document}`, so a new section lands after your bibliography if `\bibliography{...}` comes last. Move the line by hand if that happens.
- The agent doesn't remember earlier requests. Each one starts fresh: it sees your new message, the file list and the open file, but nothing you asked before.
- Unsaved text is lost when the agent finishes, because the editor reloads the open file from disk. Save before you ask.
- Version history, comments and sharing are placeholders. The Versions and Comments tabs and the Invite button don't do anything yet.
- There's no model picker in the UI. You set the model in `.env`.
- Some screens still say "Prism", such as the dashboard sidebar and the blank project's "Hello, Prism." They are leftovers from the prototype.

## How it works

Everything runs on your computer except the model, which runs wherever your provider is. With a local Ollama model, that's your computer too.

```mermaid
flowchart TB
  subgraph pc["Your computer"]
    ui["Browser UI<br/>editor, outline, Ask anything"]
    api["Local server<br/>FastAPI, 127.0.0.1:8000"]
    agent["Agent<br/>LangGraph, 8 tools"]
    gate["Server checks<br/>keep or restore"]
    tex["TeX runner<br/>PDF, previews"]
    files[("Project folder<br/>your .tex files")]
  end
  model["Your model provider<br/>hosted API, or Ollama<br/>on your computer"]

  ui -- "requests, live events" --> api
  api -- "snapshot, then<br/>runs a turn" --> agent
  agent <-- "tool calls" --> model
  agent -- "when it stops" --> gate
  agent -- "read, write" --> files
  gate -- "restore on failure" --> files
  api -- "Compile button" --> tex
  tex --> files
```

When you send a request, the app runs one **turn**:

1. The browser sends your message to the local server, along with the file you have open (its first 6,000 characters, of which the model sees the first 4,000).
2. Before the agent starts, the server copies every project file into memory and notes the paper's structure: the `\documentclass`, the headings, the `\input` and `\include` lines, and the packages.
3. A [LangGraph](https://langchain-ai.github.io/langgraph/) agent sends your request and its 8 tools to your model. The model answers with tool calls, the agent runs them, and this repeats until the model replies in plain text.
4. Every tool call streams to the browser as it happens, so the file tree and editor update during the turn. The outline refreshes when the turn ends.
5. When the agent stops, the server runs its checks. They run outside the agent, so the model can't skip them, but they only run if the browser is still connected when the turn ends.
6. If the checks pass, the edit stays. If they fail, every file is restored and files created during the turn are deleted. Either way a trace of the turn is saved and listed in the Logs tab.

<p align="center">
  <img src="docs/media/one-turn-illustrative.gif" width="880" alt="Animated diagram titled 'What happens in one turn'. Boxes for You, Local server, Agent, Your model, Project folder and Checks light up in order: the request reaches the server, which takes a snapshot; the agent sends the request and its 8 tools to the model; the model replies with an add_tex_input tool call; the tool writes the file and one input line in main.tex; the server re-checks every .tex file, which passes; and the result returns to you marked done.">
</p>
<p align="center"><sub><b>Illustrative animation</b> of the steps above. The box and tool names and the <code>file_changed</code> and <code>done</code> events match the code; the timing does not.</sub></p>

### The safety net

Here a scripted model deletes `\end{document}` from `main.tex` on purpose, to show what happens when the agent breaks a paper:

<p align="center">
  <img src="docs/media/safety-net-rollback.gif" width="880" alt="A terminal sends 'Tighten the ending of main.tex.' to the chat API and prints the live events: the agent reads main.tex, edits it to remove \end{document}, and replies 'Tightened main.tex.' Then comes 'Verification failed; files restored' and a done line with verified=false and rollback=true, which the caption calls the server's verdict. A card shows the agent's edit striking out \end{document}. Finally, tail on the project's main.tex shows \end{document} is still there.">
</p>
<p align="center"><sub><b>Real event stream and files, scripted mistake.</b> <code>sse_view</code> only colors and shortens the server's events for display; it isn't part of OpenPrism. <code>$CHAT</code> and <code>$P</code> stand for a demo project's chat URL and id. The edit card and captions are overlays.</sub></p>

The model's reply still claims success ("Tightened main.tex."). Models do that, which is why the checks run on the server, outside the agent. The server adds "Verification failed; files restored" to the reply, the final `done` event carries `verified=false rollback=true`, and the Logs tab marks the turn **agent rolled back**.

After each turn the server checks:

- every `.tex` file for balanced braces, matching `\begin`/`\end` pairs, a closing `\end{document}`, no absolute `\includegraphics` paths, and no `\documentclass` inside `sections/`;
- that nothing went missing: every `\section`, `\subsection` and `\subsubsection` heading and every `\input`/`\include` line in any `.tex` file, and the `\documentclass` (options included) and every package in `main.tex`, that existed before the turn;
- that the paper compiles with `pdflatex` (or `latexmk`), but only when one of them is installed.

The checks are blunt, and they have limits you should know about:

- They also undo some changes you asked for. Removing or renaming a section, dropping a package or changing the document class (even just its options) all count as "something went missing", so the turn is rolled back, even if the model's reply says it made the change.
- With TeX installed, the compile check is pass or fail, not a comparison with before the turn. If the project already fails to compile (for example, the example résumé without the `titlesec` package), every turn is rolled back, whatever the agent did.
- The text checks also look only at the result. If any `.tex` file already breaks one (for example, a `subfiles`-style `\documentclass` line in a file under `sections/`, or an absolute `\includegraphics` path), every turn is rolled back, with or without TeX.
- Without TeX installed there is no compile check, only the text and structure checks.
- They only run if the turn finishes while the browser is connected. Closing or reloading the tab mid-turn stops the turn, skips the checks and the restore, writes no trace, and leaves any edit already made on disk.
- A rollback puts back the copy taken at the start of the turn. Anything you saved or uploaded while the turn was running is overwritten or deleted along with the agent's changes.
- They don't judge the writing. A turn that compiles but says something wrong is kept. LaTeX backslashes sent through tool calls can also turn into control characters (`\textbf` becomes a tab followed by `extbf`), and when the model asks for two edits to the same file at once, one of them can be lost. The checks catch neither.

## Quickstart

You need:

| Tool | Needed for |
|---|---|
| Python 3.12 or newer | The backend |
| Node.js 20 or newer (with npm) | The frontend (Next.js 15) |
| A TeX distribution with `pdflatex`: TeX Live, MacTeX or MiKTeX | The Compile button and the compile check. The example résumé also needs the `titlesec` package |
| poppler (`pdftoppm`) | Page previews. Without it you get grey placeholder pages |
| An API key for a hosted model, or Ollama | The agent |

### macOS and Linux

Check that `python3 --version` shows 3.12 or newer. If it doesn't (the `python3` that comes with macOS is older), use `python3.12 -m venv .venv` in the third line below. On Debian or Ubuntu, install `python3-venv` first.

```bash
git clone https://github.com/nvmaditya/openprism.git
cd openprism
python3 -m venv .venv
.venv/bin/pip install -e "./backend[dev]"
cp .env.example .env        # then pick a model: see "Choose your model" below
bash start.sh               # the first run also installs the frontend packages
```

Open <http://127.0.0.1:3000>. Press Ctrl+C to stop both servers. Logs go to `logs/backend.log` and `logs/frontend.log`.

Run it as `bash start.sh`. The script isn't marked executable in git yet, so `./start.sh` stops with "Permission denied".

No API key yet? [docs/development.md](docs/development.md#run-the-app-without-an-api-key) shows how to run the real UI with a scripted model.

### Windows

These Windows steps are untested. In PowerShell (`py -3 --version` must show 3.12 or newer):

```powershell
git clone https://github.com/nvmaditya/openprism.git
cd openprism
py -3 -m venv .venv
.venv\Scripts\pip install -e ".\backend[dev]"
copy .env.example .env
```

Then run `bash start.sh` from Git Bash (it finds `.venv\Scripts\python.exe` by itself), or start the two servers in two terminals as described in [docs/development.md](docs/development.md#run-the-two-servers-yourself).

### Ports and addresses

`start.sh` reads `PRISM_HOST` and `PRISM_PORT` (API, default `127.0.0.1:8000`), `PRISM_FRONTEND_PORT` (UI, default `3000`) and `NEXT_PUBLIC_API_URL` (where the UI looks for the API). For example, `PRISM_PORT=8010 PRISM_FRONTEND_PORT=3010 bash start.sh`. Read [Safety](#safety-keep-it-on-your-own-computer) before you change `PRISM_HOST`.

## Choose your model

Pick a provider (`PRISM_LLM_PROVIDER`) and a model (`PRISM_LLM_MODEL`) in `.env`, and set both. The model in the shipped `.env.example`, Groq's `llama-3.3-70b-versatile`, was retired by Groq on 2026-08-16 ([Groq deprecations](https://console.groq.com/docs/deprecations)), so the agent won't answer until you change it.

| Provider | Also set (besides the model), and what to know |
|---|---|
| `ollama` | Nothing else required. Runs on your machine with a local model (Ollama's `-cloud` models run on Ollama's servers), at `http://127.0.0.1:11434/v1` unless you set `PRISM_LLM_BASE_URL` |
| `groq` (default) | `GROQ_API_KEY`. Hosted |
| `openai` | `PRISM_LLM_API_KEY`. If it's empty but `GROQ_API_KEY` is set, it quietly uses your Groq key instead, and talks to Groq unless `PRISM_LLM_BASE_URL` is set |
| `custom` | `PRISM_LLM_BASE_URL` and `PRISM_LLM_API_KEY`, for any OpenAI-compatible endpoint. If the key is empty but `GROQ_API_KEY` is set, your Groq key is sent to this endpoint |
| `azure` | `PRISM_LLM_BASE_URL` and `PRISM_LLM_API_KEY`. The model is your deployment name. Without `PRISM_LLM_BASE_URL`, requests go to the placeholder host `example.openai.azure.com` |
| `anthropic` | `PRISM_LLM_API_KEY`. Current Claude models reject the request this path sends |

A model on your own computer, through Ollama:

```bash
PRISM_LLM_PROVIDER=ollama
PRISM_LLM_MODEL=qwen3:8b      # any local model you have pulled with `ollama pull` (not a -cloud one)
```

A hosted model on Groq:

```bash
PRISM_LLM_PROVIDER=groq
GROQ_API_KEY=your-key
PRISM_LLM_MODEL=openai/gpt-oss-120b   # Groq's recommended replacement for the retired default
```

Things to know before you pick:

- The automated tests use a scripted model, so they don't check any real provider. If you get one working, please open an issue and say which model you used.
- Expect rough results on small local models.
- This version talks to Ollama through its OpenAI-compatible endpoint, which can silently cut the context to 4,096 tokens. Once the agent has read a file, the oldest messages, including your request, can be dropped.
- With a hosted provider, your message, the list of project files (up to 80 paths), the first 4,000 characters of the open file (including unsaved text) and every file or tool result the agent reads are sent to that provider.
- If no key is set with the default `groq` provider, the agent doesn't run: the bar at the top of the editor says "network error", nothing appears in the chat, and `logs/backend.log` shows `ProviderError: GROQ_API_KEY (or PRISM_LLM_API_KEY) is required for provider=groq`. The other hosted providers don't check: the request goes out with the placeholder key `not-set`, the provider's authentication error appears in the error bar, and the chat says "Agent error (document unchanged)".
- `next dev` sends anonymous Next.js usage telemetry by default. Run `npx next telemetry disable` in `frontend/` to turn it off.

## Status

OpenPrism is a prototype with one maintainer, no release yet, no license and no CI.

The prototype has projects, sandboxed file access, model providers, the agent and its tools, compiling and page previews, the streaming chat, the editor UI, the outline and zip import. For what's still missing, see [What works today, and what doesn't yet](#what-works-today-and-what-doesnt-yet).

## Safety: keep it on your own computer

The prototype assumes it is only reachable from your own machine.

- Keep the API on `127.0.0.1` (the default) and don't expose it on a network. Even on `127.0.0.1` it has no login and accepts requests from any web origin, so a web page open in your browser can send it requests too (some browsers now ask permission first), including reading and writing project files.
- One API route (`POST /api/projects/{id}/tools/run`) passes arbitrary arguments to the TeX programs, and some arguments run commands: `latexmk -e` runs Perl code, and `pdflatex -shell-escape` lets TeX run shell commands.
- Together, these mean any web page open in your browser could make the server run programs on your computer. Run the backend only while you use it, and stop the servers when you're done.
- TeX can run code from a project's files, so only open and import projects you trust.
- `npm audit` reports a critical advisory for Next.js 15.2.4, the version locked in `frontend/package-lock.json`. Upgrading Next.js is planned.

## For contributors

Useful help right now: run a real provider and report whether it works, and try importing a real Prism export. The agent code is likely to change a lot, so please open an issue before a large pull request, especially one that touches `backend/app/agent/`.

The backend tests run offline with a scripted model and need no API key:

```bash
cd backend
../.venv/bin/python -m pytest -q
# 65 passed, 6 skipped  (the skipped tests need pdflatex or kpsewhich)
# Windows (PowerShell): ..\.venv\Scripts\python -m pytest -q
```

<details>
<summary><b>The agent's 8 tools</b></summary>

Every path a tool receives is relative to the project folder. Absolute paths, Windows drive paths and `..` are refused, so the agent can't reach files outside the project.

| Tool | What it does |
|---|---|
| `list_project_files` | Lists the files in the project |
| `read_project_file` | Reads one file |
| `write_project_file` | Creates a file or replaces its whole content |
| `edit_project_file` | Replaces one exact, unique piece of text in a file |
| `add_tex_input` | Writes a new section file and adds `\input{...}` to `main.tex`, just before `\end{document}` |
| `check_latex` | Checks braces and `\begin`/`\end` pairs in the `.tex` files |
| `compile_project` | Compiles the project, if TeX is installed |
| `extract_pdf_text` | Reads the text back out of the compiled PDF |

The code is in [`backend/app/agent/`](backend/app/agent/): `graph.py` builds the agent, `stream.py` runs a turn and streams its events, `verify.py` holds the checks.
</details>

Where things are:

```text
backend/app/api/        HTTP routes: projects, files, compile, logs, previews, chat, skills
backend/app/agent/      the agent: providers, tools, turn streaming, checks
backend/app/compile/    runs TeX and stores compile logs
backend/app/domain/     projects on disk, zip import
backend/app/outline/    heading parser for the outline
backend/app/previews/   PDF pages to PNG with pdftoppm
backend/app/sandbox/    path rules and the no-shell process runner
backend/app/skills/     skills catalog API (not used by the agent)
backend/tests/          71 tests, offline
frontend/app/           Next.js pages: dashboard and editor
frontend/components/    file panel
frontend/lib/api.ts     the browser's API client
docs/                   development guide, README media
```

[docs/development.md](docs/development.md) covers running each server by hand, every setting, the API endpoints and stream events, and how to run the UI offline with a scripted model.

## License

There's no license file yet, so legally the code isn't open for reuse.

---

<sub>OpenPrism is an independent project. It is not affiliated with, endorsed by or sponsored by OpenAI. "Prism" and "OpenAI" are names of OpenAI, used here only to describe the workflow this project recreates. The images on this page show OpenPrism itself, not OpenAI's product.</sub>
