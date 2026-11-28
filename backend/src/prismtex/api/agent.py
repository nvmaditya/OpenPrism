"""The agent's routes: health, models, a Project's agent state and settings, and Turns.

Agent design §10.2. Routes are async: they call the agent on the event loop
and move file reads to the thread pool. Errors are `AgentError`s and
`AppError`s, answered with the one envelope (`prismtex.errors`).
`POST .../turns` returns at once; the Turn's events stream from
`GET .../turns/{turn_id}/events`, which replays from `Last-Event-ID` (or
`?after=`) and then follows the Turn live. A client that disconnects ends
only its stream, never the Turn.
"""

from __future__ import annotations

from typing import Annotated, Any, Final

from fastapi import APIRouter, Header, Query
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from prismtex.agent import Agent, AgentError
from prismtex.agent.providers import ModelPort, ModelResolver, ModelUnavailable
from prismtex.api import agent_shapes as shapes
from prismtex.api.deps import AgentDep, StoreDep
from prismtex.api.sse import sse
from prismtex.compile.tree import TreeCompiler
from prismtex.history import NullHistory
from prismtex.workspace import AgentSettings, ProjectStore

router = APIRouter(prefix="/api", tags=["agent"])

GIT_MISSING: Final = (
    "git is not installed, so no Checkpoints are kept and an accepted change cannot be "
    "undone from History. Install git and restart PrismTeX."
)
TEX_MISSING: Final = (
    "latexmk was not found, so the agent cannot compile its changes to check them. "
    "Install TeX Live or MiKTeX (with Perl) and make sure latexmk is on PATH."
)


def events_url(project_id: str, turn_id: str) -> str:
    return f"/api/projects/{project_id}/turns/{turn_id}/events"


# -- health and models -------------------------------------------------------------------


@router.get("/agent/health")
async def agent_health(agent: AgentDep, probe: bool = False) -> shapes.HealthReport:
    """The agent's configuration. Only `probe=true` makes a request, and only to Ollama.

    `git_missing` and `tex_missing` are warnings: a Turn still runs without
    them, so they do not make `ok` false.
    """
    deps = agent.deps
    report = await deps.models.health(probe=probe)
    warnings: dict[str, str] = {}
    if isinstance(deps.history, NullHistory):
        warnings["git_missing"] = GIT_MISSING
    if await _tex_missing(deps.compiler):
        warnings["tex_missing"] = TEX_MISSING
    return shapes.HealthReport.of(report, extra_issues=warnings)


@router.get("/agent/models")
async def agent_models(agent: AgentDep) -> shapes.ModelList:
    """Every model the server can serve, and the default; makes no network request."""
    report = await agent.deps.models.health(probe=False)
    return shapes.ModelList(
        default_model=report.default_model,
        models=[shapes.ModelInfo.of(info) for info in agent.reader.models()],
    )


async def _tex_missing(compiler: TreeCompiler) -> bool:
    available: Any = getattr(compiler, "tex_available", None)
    if not callable(available):
        return False
    return not await run_in_threadpool(available)


# -- a Project's agent state and settings --------------------------------------------------


@router.get("/projects/{project_id}/agent")
async def agent_state(project_id: str, agent: AgentDep) -> shapes.AgentStateOut:
    """The active Turn (to reattach to), the open Proposal and the agent settings."""
    state = await run_in_threadpool(agent.reader.state, project_id)
    return shapes.AgentStateOut.of(state)


@router.patch("/projects/{project_id}/agent/settings")
async def update_agent_settings(
    project_id: str, body: shapes.AgentSettingsPatch, agent: AgentDep, store: StoreDep
) -> shapes.AgentSettings:
    saved = await run_in_threadpool(_update_settings, agent.deps.models, store, project_id, body)
    return shapes.AgentSettings.model_validate(saved.to_dict())


def _update_settings(
    models: ModelResolver, store: ProjectStore, project_id: str, body: shapes.AgentSettingsPatch
) -> AgentSettings:
    current = store.settings(project_id).agent
    sent = body.model_fields_set
    changed = AgentSettings(
        model=body.model if "model" in sent else current.model,
        profile=body.profile if "profile" in sent else current.profile,
        auto_accept=body.auto_accept if "auto_accept" in sent else current.auto_accept,
    )
    if "model" in sent or "profile" in sent:
        _check_settings(models, changed, check_model="model" in sent)
    return store.update_settings(project_id, agent=changed).agent


def _check_settings(models: ModelResolver, settings: AgentSettings, *, check_model: bool) -> None:
    """Refuse an unknown model and a Profile the model cannot run.

    A model that is known but not available yet (no key, Ollama not running)
    is saved: setting it up is a separate step, and a Turn on it is refused
    with `model_unavailable` until then.
    """
    port: ModelPort | None = None
    try:
        port = models.resolve(settings.model, None)
    except ModelUnavailable as exc:
        if exc.code == "unknown_model" and check_model and settings.model is not None:
            raise AgentError("unknown_model", exc.message, field="model") from exc
        if exc.code == "profile_unfit":
            raise AgentError("profile_unfit", exc.message, field="profile") from exc
    if port is not None and settings.profile == "agentic" and not port.spec.native_tools:
        raise AgentError(
            "profile_unfit",
            f"{port.spec.label} cannot call tools, so it cannot run the agentic profile. "
            "Choose the guided profile or another model.",
            field="profile",
        )


# -- Turns -----------------------------------------------------------------------------


@router.post("/projects/{project_id}/turns", status_code=202)
async def start_turn(project_id: str, body: shapes.TurnBody, agent: AgentDep) -> shapes.TurnStarted:
    """Start a Turn; its events stream from `events_url`."""
    handle = await agent.submit(body.to_request(project_id))
    return shapes.TurnStarted(
        turn_id=handle.turn_id,
        thread_id=handle.thread_id,
        events_url=events_url(project_id, handle.turn_id),
    )


@router.get(
    "/projects/{project_id}/turns/{turn_id}/events",
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}, "description": "The Turn's events."}},
)
async def turn_events(
    project_id: str,
    turn_id: str,
    agent: AgentDep,
    store: StoreDep,
    after: Annotated[int, Query(ge=0)] = 0,
    last_event_id: Annotated[str | None, Header()] = None,
) -> StreamingResponse:
    """Every event after `Last-Event-ID` (or `after`; the header wins), then the Turn live.

    The stream ends after `done`. A client should close it then: an
    EventSource that reconnects after `done` gets an empty stream.
    """
    await run_in_threadpool(store.get, project_id)
    handle = agent.attach(project_id, turn_id)
    return sse(handle.events(after=resume_point(last_event_id, after)))


def resume_point(last_event_id: str | None, after: int) -> int:
    """`Last-Event-ID` when it is a decimal number, else `after`."""
    value = (last_event_id or "").strip()
    if value and value.isascii() and value.isdigit():
        return int(value)
    return after


@router.post("/projects/{project_id}/turns/{turn_id}/cancel", status_code=202)
async def cancel_turn(
    project_id: str, turn_id: str, agent: AgentDep, store: StoreDep
) -> shapes.CancelResult:
    """Stop a running Turn; `cancelled` is false when its work was already over."""
    await run_in_threadpool(store.get, project_id)
    return shapes.CancelResult(cancelled=await agent.attach(project_id, turn_id).cancel())


@router.get("/projects/{project_id}/turns/{turn_id}", response_model_exclude_unset=True)
async def turn_view(
    project_id: str, turn_id: str, agent: AgentDep, store: StoreDep, trace: bool = False
) -> shapes.TurnView:
    """A Turn's state and outcome; with `trace=true`, every event of its Trace too."""
    view = await run_in_threadpool(_turn_view, agent, store, project_id, turn_id, trace)
    return shapes.TurnView.model_validate(view)


def _turn_view(
    agent: Agent, store: ProjectStore, project_id: str, turn_id: str, trace: bool
) -> dict[str, Any]:
    store.get(project_id)
    return agent.reader.turn(project_id, turn_id, trace=trace).to_dict()
