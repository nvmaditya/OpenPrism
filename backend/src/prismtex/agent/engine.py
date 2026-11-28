"""The agent facade: `Agent.submit`, `attach` and `resolve` (agent design §1, §2.2 `engine`, §8).

`Agent` is an async context manager. Entering it recovers the Turns a stopped
process left behind (§8.5); leaving it cancels the active Turns and waits for
their finalization. `submit` runs the steps of §2.2 `engine` in order: (1) sizes,
(2) the Project and the Thread, (3) the editor context, (4) the model, the
Profile and the intent, (5) the cumulative cost stop, (6) the Project's slot,
(7) the Turn's base, (8) the manifest, the `active_turn` marker and
`turn_started`, (9) the Turn as a background task. A failure after step 6
releases the slot. From then on, everything that happens is reported through
the Turn's events and its `TurnOutcome`.

`TurnRegistry` holds the one slot per Project and the live Turns. It is
in-memory, so the server runs as one process. Its methods are synchronous and
run on the event loop, and `submit` does not await between checking the slot
and taking it, so two submits for one Project cannot both get it.
"""

from __future__ import annotations

import asyncio
import json
import secrets
import threading
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from prismtex.agent.budget import DEFAULT_LIMITS, BudgetGuard, Ledger, Limits
from prismtex.agent.context import ContextAssembler, PromptSet, TokenEstimator
from prismtex.agent.errors import (
    AgentError,
    ProjectBusy,
    ThreadNotFound,
    TurnNotFound,
    TurnRejected,
)
from prismtex.agent.events import (
    DecisionRecord,
    DoneEvent,
    Envelope,
    ErrorEvent,
    NoticeEvent,
    TurnLimitsJSON,
    TurnStartedEvent,
)
from prismtex.agent.profiles import Profile, choose_profile, classify_intent, make_profile
from prismtex.agent.proposals import Proposal, ProposalDesk
from prismtex.agent.providers import (
    Message,
    ModelCall,
    ModelEvent,
    ModelPort,
    ModelResolver,
    ModelSpec,
    ModelUnavailable,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from prismtex.agent.providers.catalog import UNKNOWN_MODEL
from prismtex.agent.reader import (
    MARKER_FILE,
    MARKER_VERSION,
    AgentReader,
    outcome_from_trace,
    read_marker,
)
from prismtex.agent.staging import CarryReport, Staging, TurnBase, capture_base
from prismtex.agent.steps import StepRunner
from prismtex.agent.text import known_commands
from prismtex.agent.threads import (
    MESSAGE_CHARS,
    Resolution,
    ThreadInfo,
    ThreadMemory,
    ThreadStore,
    TurnRecord,
)
from prismtex.agent.tools import ToolBox
from prismtex.agent.trace import Manifest, TraceReader, TraceWriter, open_trace, prune_traces
from prismtex.agent.turn import TurnHooks, TurnInfo, TurnPolicy, TurnRunner, TurnScope
from prismtex.agent.types import (
    EditorContext,
    Intent,
    ProfileName,
    ResolveRequest,
    ResolveResult,
    Selection,
    TurnOutcome,
    TurnRequest,
    Usage,
)
from prismtex.agent.verify import DiagnosticView, Verification, Verifier, diagnostic_views
from prismtex.cancel import CancelToken
from prismtex.compile.tree import TreeCompiler
from prismtex.errors import AppError, ProjectNotFound
from prismtex.history import History
from prismtex.layout import DataLayout
from prismtex.outline import Outline, build_outline
from prismtex.settings import Settings
from prismtex.workspace import ProjectSettings, ProjectStore, check_source_path
from prismtex.workspace.store import _atomic_write, _mutate_path  # pyright: ignore[reportPrivateUsage]

__all__ = [
    "CANCEL_GRACE_S",
    "MAX_BUFFER_BYTES",
    "MAX_MESSAGE_CHARS",
    "RETAIN_S",
    "THREAD_TITLE_CHARS",
    "Agent",
    "AgentConfig",
    "AgentDeps",
    "Busy",
    "LiveTurn",
    "Slot",
    "ThreadAdmin",
    "TurnHandle",
    "TurnRegistry",
    "build_agent",
]

MAX_MESSAGE_CHARS: Final = 65_536  # a message is 1 to 65,536 characters
MAX_BUFFER_BYTES: Final = 2 * 2**20  # an unsaved editor buffer is at most 2 MiB of UTF-8
CANCEL_GRACE_S: Final = 2.0  # a cancelled Turn's task is cancelled if it has not stopped by then
RETAIN_S: Final = 600.0  # a finished Turn replays from memory this long, then from its Trace
THREAD_TITLE_CHARS: Final = 60  # a new Thread is titled with the message's first 60 characters
_ID_ATTEMPTS: Final = 16
_INTERRUPTED_SUMMARY: Final = (
    "Interrupted: the app stopped before the turn finished. Nothing was changed."
)
_INTERRUPTED_MESSAGE: Final = "The app stopped while this turn was running. Nothing was changed."


@dataclass(frozen=True)
class AgentConfig:
    """How the agent runs (agent design §2.2 `engine`).

    `ledger_path` None means `<data_dir>/state/ledger.jsonl`: one cost ledger
    for app and eval use. `cost_stop_usd` is the cumulative stop over it.
    `strict_history` makes Anthropic fail any history edit (evals, CI);
    `trace_prompts` keeps the full prompt of every Step in the Trace.
    """

    data_dir: Path
    limits: Mapping[ProfileName, Limits] = DEFAULT_LIMITS
    max_usd_per_turn: float = 1.00
    ledger_path: Path | None = None
    cost_stop_usd: float | None = None
    strict_history: bool = False
    trace_prompts: bool = False
    turn_retention: int = 200
    shutdown_grace_s: float = 15.0

    @classmethod
    def from_settings(cls, settings: Settings) -> AgentConfig:
        """The config of `settings`; an unset ledger path is `<data_dir>/state/ledger.jsonl`."""
        return cls(
            data_dir=settings.data_dir,
            max_usd_per_turn=settings.max_usd_per_turn,
            ledger_path=settings.ledger_path or DataLayout(settings.data_dir).ledger,
            cost_stop_usd=settings.cost_stop_usd,
            trace_prompts=settings.trace_prompts,
        )


@dataclass(frozen=True)
class AgentDeps:
    """What the agent is built from: the Project store, the compiler, History, the models."""

    projects: ProjectStore
    compiler: TreeCompiler
    history: History
    models: ModelResolver


@dataclass(frozen=True)
class Slot:
    """A Project's one active Turn."""

    project_id: str
    turn_id: str
    thread_id: str


@dataclass(frozen=True)
class LiveTurn:
    """A Turn of this process, from `submit` until its in-memory Trace is released."""

    slot: Slot
    task: asyncio.Task[None]
    cancel: CancelToken
    trace: TraceWriter
    outcome: asyncio.Future[TurnOutcome]
    runner: TurnRunner


class Busy(Exception):
    """The Project already has an active Turn: `active_turn_id`."""

    def __init__(self, active_turn_id: str) -> None:
        super().__init__(f"turn {active_turn_id} is active")
        self.active_turn_id = active_turn_id


class TurnRegistry:
    """The per-Project slots and the live Turns of this process (agent design §8.3).

    `acquire` never waits: a Project with an active Turn raises `Busy`. A
    finished Turn stays reachable through `live` until `forget`, so `attach`
    replays it from memory. The finalization tasks it tracks are awaited at
    shutdown. The lock only guards the dictionaries.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._slots: dict[str, Slot] = {}
        self._live: dict[str, LiveTurn] = {}
        self._tracked: set[asyncio.Future[Any]] = set()
        self._timers: dict[str, asyncio.TimerHandle] = {}

    def acquire(self, project_id: str, turn_id: str, thread_id: str) -> Slot:
        with self._lock:
            held = self._slots.get(project_id)
            if held is not None:
                raise Busy(held.turn_id)
            slot = Slot(project_id, turn_id, thread_id)
            self._slots[project_id] = slot
            return slot

    def start(self, live: LiveTurn) -> None:
        """Register the Turn that holds `live.slot`."""
        with self._lock:
            self._live[live.slot.turn_id] = live

    def active(self, project_id: str) -> LiveTurn | None:
        with self._lock:
            slot = self._slots.get(project_id)
            return self._live.get(slot.turn_id) if slot is not None else None

    def active_slot(self, project_id: str) -> Slot | None:
        with self._lock:
            return self._slots.get(project_id)

    def active_turn_id(self, project_id: str) -> str | None:
        slot = self.active_slot(project_id)
        return slot.turn_id if slot is not None else None

    def live(self, turn_id: str) -> LiveTurn | None:
        with self._lock:
            return self._live.get(turn_id)

    def running(self) -> list[LiveTurn]:
        """The live Turns whose outcome is not known yet."""
        with self._lock:
            return [live for live in self._live.values() if not live.outcome.done()]

    def release(self, slot: Slot) -> None:
        """Free the Project's slot if `slot` still holds it; idempotent."""
        with self._lock:
            if self._slots.get(slot.project_id) == slot:
                del self._slots[slot.project_id]

    def track(self, task: asyncio.Future[Any]) -> None:
        """Keep a finalization task until it is done, so shutdown can wait for it."""
        with self._lock:
            self._tracked.add(task)
        task.add_done_callback(self._untrack)

    def tracked(self) -> list[asyncio.Future[Any]]:
        with self._lock:
            return list(self._tracked)

    def retain(self, turn_id: str, seconds: float) -> None:
        """Forget a finished Turn after `seconds`; until then `live` still finds it."""
        handle = asyncio.get_running_loop().call_later(seconds, self.forget, turn_id)
        with self._lock:
            old = self._timers.pop(turn_id, None)
            self._timers[turn_id] = handle
        if old is not None:
            old.cancel()

    def forget(self, turn_id: str) -> None:
        """Drop a finished Turn and its in-memory Trace; readers replay from the file."""
        with self._lock:
            live = self._live.pop(turn_id, None)
            timer = self._timers.pop(turn_id, None)
        if timer is not None:
            timer.cancel()
        if live is not None:
            try:
                live.trace.release()
            except RuntimeError:
                pass  # no `done` was written: the file is all there is anyway

    def forget_finished(self) -> None:
        with self._lock:
            finished = [t for t, live in self._live.items() if live.outcome.done()]
        for turn_id in finished:
            self.forget(turn_id)

    def _untrack(self, task: asyncio.Future[Any]) -> None:
        with self._lock:
            self._tracked.discard(task)


class ThreadAdmin:
    """Creates, renames and deletes Threads (agent design §2.2 `engine`)."""

    def __init__(self, store: ThreadStore, projects: ProjectStore, registry: TurnRegistry) -> None:
        self._store = store
        self._projects = projects
        self._registry = registry

    def create(self, project_id: str, title: str | None = None) -> ThreadInfo:
        """A new Thread; ProjectNotFound, or ValueError for a title outside 1 to 120 characters."""
        self._projects.get(project_id)
        return self._store.create(project_id, title)

    def rename(self, project_id: str, thread_id: str, title: str) -> ThreadInfo:
        """ProjectNotFound, ThreadNotFound, or ValueError for a bad title."""
        self._projects.get(project_id)
        return self._store.rename(project_id, thread_id, title)

    def delete(self, project_id: str, thread_id: str) -> None:
        """Delete a Thread; ProjectBusy while a Turn of that Thread is active."""
        self._projects.get(project_id)
        slot = self._registry.active_slot(project_id)
        if slot is not None and slot.thread_id == thread_id:
            raise ProjectBusy(slot.turn_id)
        self._store.delete(project_id, thread_id)


class TurnHandle:
    """A Turn as callers see it (agent design §1).

    Methods may be called any number of times, in any order, from any task.
    `events(after)` yields every public event with a greater `seq`, follows
    the Turn live, and ends after `done`. `cancel` returns True when the Turn
    was still running. `outcome` resolves after finalization; for a Turn
    replayed from its Trace, `proposal` is set only while it is still open.
    """

    def __init__(
        self,
        turn_id: str,
        thread_id: str,
        *,
        reader: TraceReader,
        live: LiveTurn | None,
        cancel: Callable[[LiveTurn], bool],
        replay: Callable[[TraceReader], TurnOutcome],
    ) -> None:
        self.turn_id = turn_id
        self.thread_id = thread_id
        self._reader = reader
        self._live = live
        self._cancel = cancel
        self._replay = replay

    def events(self, after: int = 0) -> AsyncIterator[Envelope]:
        return self._reader.subscribe(after)

    async def cancel(self) -> bool:
        return self._cancel(self._live) if self._live is not None else False

    async def outcome(self) -> TurnOutcome:
        if self._live is not None:
            return await asyncio.shield(self._live.outcome)
        return self._replay(self._reader)


@dataclass
class _Prepared:
    """What step 7 of `submit` captured for the Turn."""

    base: TurnBase
    staging: Staging
    carry: CarryReport
    carried: Proposal | None
    diagnostics: tuple[DiagnosticView, ...]
    commands: frozenset[str]
    memory: ThreadMemory
    notices: list[NoticeEvent] = field(default_factory=list[NoticeEvent])


@dataclass(frozen=True)
class _Plan:
    """What steps 1 to 6 of `submit` decided."""

    request: TurnRequest
    model: ModelPort
    profile: Profile
    profile_name: ProfileName
    intent: Intent
    settings: ProjectSettings


class Agent:
    """The writing agent of one data directory (agent design §1, §2.1)."""

    reader: AgentReader
    threads: ThreadAdmin

    def __init__(self, config: AgentConfig, deps: AgentDeps) -> None:
        self._config = config
        self._deps = deps
        self._data_dir = Path(config.data_dir)
        self._layout = DataLayout(config.data_dir)
        self._projects = deps.projects
        self._registry = TurnRegistry()
        self._threads = ThreadStore(config.data_dir)
        self._desk = ProposalDesk(
            config.data_dir,
            deps.projects,
            deps.history,
            active_turn=self._registry.active_turn_id,
            on_resolved=self._on_resolved,
        )
        self._ledger = Ledger(config.ledger_path or self._layout.ledger)
        self._prompts = PromptSet.load()
        self._estimators: dict[str, TokenEstimator] = {}
        # Held by a user resolve; a Turn waits for it before reading its base.
        self._resolving: dict[str, asyncio.Lock] = {}
        self._entered = False
        self.reader = AgentReader(
            config.data_dir, deps.projects, self._threads, self._desk, deps.models
        )
        self.threads = ThreadAdmin(self._threads, deps.projects, self._registry)

    @property
    def config(self) -> AgentConfig:
        return self._config

    @property
    def deps(self) -> AgentDeps:
        return self._deps

    # -- entering and leaving (agent design §8.5) ----------------------------------------

    async def __aenter__(self) -> Agent:
        """Close every Turn a stopped process left active, then accept Turns."""
        if not self._entered:
            await asyncio.to_thread(self._recover)
            self._entered = True
        return self

    async def __aexit__(self, *exc: object) -> None:
        """Cancel the active Turns and wait up to `shutdown_grace_s` for their finalization."""
        self._entered = False
        running = self._registry.running()
        for live in running:
            self._cancel(live)
        tasks: set[asyncio.Future[Any]] = {live.task for live in running}
        tasks.update(self._registry.tracked())
        if tasks:
            _, pending = await asyncio.wait(tasks, timeout=self._config.shutdown_grace_s)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.wait(pending, timeout=1.0)
        self._registry.forget_finished()

    # -- submit (agent design §2.2 `engine`, steps 1 to 9) ------------------------------

    async def submit(self, request: TurnRequest) -> TurnHandle:
        """Start a Turn and return its handle at once; raises TurnRejected."""
        if not self._entered:
            raise RuntimeError("enter the Agent with 'async with' before submitting a Turn")
        notices: list[NoticeEvent] = []
        plan = self._plan(request, notices)  # steps 1 to 5
        pid = request.project_id
        active = self._registry.active_turn_id(pid)  # step 6; no await from here to acquire
        if active is not None:
            raise TurnRejected(
                "busy", "The agent is already working on this project.", active_turn_id=active
            )
        turn_id = self._new_turn_id(pid)
        new_thread = request.thread_id is None
        if request.thread_id is None:
            thread_id = self._threads.create(pid, _title(request.message)).thread_id
        else:
            thread_id = request.thread_id
        slot = self._registry.acquire(pid, turn_id, thread_id)
        try:
            # A resolve that passed its busy check before the slot was taken may still be
            # writing; the base is read once it is done. Later resolves get ProjectBusy.
            async with self._resolve_lock(pid):
                pass
            editor = plan.request.editor
            prepared = await asyncio.to_thread(self._prepare, pid, thread_id, editor)  # step 7
            editor = _fit_editor(editor, prepared.base, notices)
            notices.extend(prepared.notices)
            plan = replace(plan, request=replace(plan.request, thread_id=thread_id, editor=editor))
            live = self._launch(slot, plan, prepared, notices)  # steps 8 and 9
        except BaseException as exc:
            self._release_quietly(slot)
            if new_thread:
                try:
                    self._threads.delete(pid, thread_id)
                except (AgentError, OSError):
                    pass
            # The Project or the Thread was deleted while the base was being read.
            if isinstance(exc, ProjectNotFound):
                raise TurnRejected("project_not_found", exc.message, project_id=pid) from exc
            if isinstance(exc, ThreadNotFound):
                raise TurnRejected("thread_not_found", exc.message, thread_id=thread_id) from exc
            raise
        return self._handle(live)

    def _plan(self, request: TurnRequest, notices: list[NoticeEvent]) -> _Plan:
        """Steps 1 to 5: check the request and choose the model, the Profile and the intent."""
        _check_sizes(request)
        pid = request.project_id
        settings = self._project_settings(pid)
        if request.thread_id is not None and not self._threads.exists(pid, request.thread_id):
            raise TurnRejected(
                "thread_not_found", "This thread does not exist.", thread_id=request.thread_id
            )
        editor = self._check_editor(pid, request.editor, notices)
        model = self._resolve(request, settings)
        spec = model.spec
        profile_name = choose_profile(spec, request.profile, settings.agent.profile)
        profile = _new_profile(profile_name)
        intent = classify_intent(request.message, editor)
        if UNKNOWN_MODEL in spec.quirks:
            notices.append(
                NoticeEvent(
                    code="unknown_model",
                    message=f"{spec.label} is not a supported default model, "
                    "so its results may be weaker.",
                )
            )
        self._check_cost(spec)
        return _Plan(
            request=replace(request, editor=editor),
            model=model,
            profile=profile,
            profile_name=profile_name,
            intent=intent,
            settings=settings,
        )

    def _launch(
        self, slot: Slot, plan: _Plan, prepared: _Prepared, notices: list[NoticeEvent]
    ) -> LiveTurn:
        """Steps 8 and 9: the Turn's parts, its marker, its manifest, then its task."""
        pid, turn_id, thread_id = slot.project_id, slot.turn_id, slot.thread_id
        model, spec = plan.model, plan.model.spec
        limits = self._config.limits[plan.profile_name]
        cancel = CancelToken()
        budget = BudgetGuard(
            limits,
            spec,
            self._ledger if spec.paid else None,
            max_usd_per_turn=self._config.max_usd_per_turn,
            cost_stop_usd=self._config.cost_stop_usd,
            project_id=pid,
            turn_id=turn_id,
        )
        staging = prepared.staging
        outline = _staged_outline(staging)
        verifier: Verifier | None = None
        runner: TurnRunner | None = None

        async def check() -> Verification:
            assert verifier is not None
            return await verifier.check(staging, runner.repair_round if runner else 0)

        tools = ToolBox(staging, outline, check, budget, prepared.commands, plan.intent)
        sent = tools.specs(spec.memory) if plan.profile_name == "agentic" else ()
        started_at = _now()
        # The marker first: a Trace whose Turn never ran is then closed at the next startup.
        self._write_marker(pid, turn_id, thread_id, started_at, plan.request.message)
        trace = TraceWriter(
            self._data_dir,
            pid,
            turn_id,
            manifest=Manifest(
                turn_id=turn_id,
                thread_id=thread_id,
                project_id=pid,
                state="accepted",
                model=spec.ref,
                profile=plan.profile_name,
                prompt_version=self._prompts.version(plan.profile_name, sent),
                started_at=started_at,
                finished_at=None,
                status=None,
                outcome=None,
                verdict=None,
                summary=None,
                proposal_id=None,
                usage=Usage(),
                error=None,
            ),
        )
        try:
            limits_json: TurnLimitsJSON = {
                "max_steps": limits.max_steps,
                "max_wall_s": limits.max_wall_s,
                "max_cost_usd": self._config.max_usd_per_turn if spec.paid else None,
            }
            trace.emit(
                TurnStartedEvent(
                    thread_id=thread_id,
                    profile=plan.profile_name,
                    model=spec.ref,
                    intent=plan.intent,
                    limits=limits_json,
                )
            )
            for notice in notices:
                trace.emit(notice)
            trace.emit(DecisionRecord(kind="profile", choice=plan.profile_name))
            trace.emit(DecisionRecord(kind="intent", choice=plan.intent))

            context = ContextAssembler(self._prompts, self._estimator(spec))
            port: ModelPort = _PromptTrace(model, trace) if self._config.trace_prompts else model
            verifier = Verifier(self._deps.compiler, prepared.base, trace, cancel)
            scope = TurnScope(
                turn_id=turn_id,
                request=plan.request,
                intent=plan.intent,
                spec=spec,
                steps=StepRunner(port, context, budget, trace, cancel),
                staging=staging,
                outline=outline,
                diagnostics=prepared.diagnostics,
                context=context,
                memory=prepared.memory,
                tools=tools,
                emit=trace.emit,
                prime_baseline=verifier.prime,
                cancel=cancel,
            )
            runner = TurnRunner(
                scope,
                plan.profile,
                verifier,
                self._desk,
                self._threads,
                trace,
                TurnPolicy(auto_accept=plan.settings.agent.auto_accept),
                info=TurnInfo(
                    project_id=pid,
                    thread_id=thread_id,
                    profile=plan.profile_name,
                    started_at=started_at,
                    limits=limits,
                    carried=prepared.carried,
                    carried_ids=frozenset(prepared.carry.carried),
                ),
                budget=budget,
                hooks=TurnHooks(
                    release=lambda: self._release(slot),
                    cleanup=lambda: self._cleanup(pid, turn_id),
                    prune=lambda: prune_traces(
                        self._data_dir, pid, keep=self._config.turn_retention
                    ),
                    track=self._registry.track,
                ),
            )
            loop = asyncio.get_running_loop()
            future: asyncio.Future[TurnOutcome] = loop.create_future()
            task = loop.create_task(self._drive(runner, future, turn_id), name=f"turn {turn_id}")
        except BaseException:
            _abandon(trace, budget.usage())  # the Trace still ends with `done`
            raise
        live = LiveTurn(slot, task, cancel, trace, future, runner)
        self._registry.start(live)
        return live

    async def _drive(
        self, runner: TurnRunner, future: asyncio.Future[TurnOutcome], turn_id: str
    ) -> None:
        outcome: TurnOutcome | None = None
        try:
            outcome = await runner.run()
        finally:
            if not future.done():
                future.set_result(outcome if outcome is not None else runner.fallback_outcome())
            self._registry.retain(turn_id, RETAIN_S)

    # -- attach and resolve --------------------------------------------------------------

    def attach(self, project_id: str, turn_id: str) -> TurnHandle:
        """The live Turn, or a replay of its Trace; raises TurnNotFound."""
        live = self._registry.live(turn_id)
        if live is not None and live.slot.project_id == project_id:
            return self._handle(live)
        reader = open_trace(self._data_dir, project_id, turn_id)
        try:
            manifest = reader.manifest()
        except (OSError, ValueError):
            raise TurnNotFound(turn_id) from None
        return TurnHandle(
            turn_id,
            manifest.thread_id,
            reader=reader,
            live=None,
            cancel=self._cancel,
            replay=lambda r: outcome_from_trace(r, self._desk, project_id),
        )

    async def resolve(self, request: ResolveRequest) -> ResolveResult:
        """Accept or reject Hunks of the open Proposal; ProjectBusy while a Turn is active."""
        async with self._resolve_lock(request.project_id):
            return await self._desk.resolve(request, by="user")

    @asynccontextmanager
    async def user_write(self, project_id: str) -> AsyncIterator[None]:
        """Serialize a bulk write of the user's with `resolve` and with Turn starts.

        It holds the lock `resolve` holds, so a Turn submitted meanwhile waits
        for the write to finish before it reads its base, and the write never
        interleaves with an accept. It never refuses: the user's writes win
        while a Turn runs (agent design §10.2), and that Turn's Hunks rebase
        onto the new text or go stale at resolve. A History restore uses it.
        """
        async with self._resolve_lock(project_id):
            yield

    def _resolve_lock(self, project_id: str) -> asyncio.Lock:
        lock = self._resolving.get(project_id)
        if lock is None:
            lock = self._resolving[project_id] = asyncio.Lock()
        return lock

    def _handle(self, live: LiveTurn) -> TurnHandle:
        pid = live.slot.project_id
        return TurnHandle(
            live.slot.turn_id,
            live.slot.thread_id,
            reader=live.trace.reader(),
            live=live,
            cancel=self._cancel,
            replay=lambda r: outcome_from_trace(r, self._desk, pid),
        )

    # -- the checks of submit ------------------------------------------------------------

    def _project_settings(self, project_id: str) -> ProjectSettings:
        try:
            return self._projects.settings(project_id)
        except ProjectNotFound as exc:
            raise TurnRejected("project_not_found", exc.message, project_id=project_id) from exc

    def _check_editor(
        self, project_id: str, editor: EditorContext | None, notices: list[NoticeEvent]
    ) -> EditorContext | None:
        """Reject a clean editor on an old version; drop an editor whose file cannot be read."""
        if editor is None:
            return None
        try:
            path = check_source_path(editor.path, for_write=False)
            _, current = self._projects.read_bytes(project_id, path)
        except AppError:
            notices.append(_editor_dropped("its file is not a file of the project"))
            return None
        if editor.buffer is None and editor.version != current:
            raise TurnRejected(
                "editor_out_of_date",
                f"{path} changed since the editor loaded it. Reload it and send again.",
                path=path,
                current_version=current,
            )
        return replace(editor, path=path)

    def _resolve(self, request: TurnRequest, settings: ProjectSettings) -> ModelPort:
        try:
            model = self._deps.models.resolve(request.model, settings.agent.model)
        except ModelUnavailable as exc:
            if exc.code == "unknown_model":
                raise TurnRejected(
                    "invalid_request", exc.message, field="model", reason="unknown_model"
                ) from exc
            if exc.code == "profile_unfit":
                raise TurnRejected(
                    "invalid_request", exc.message, field="profile", reason="profile_unfit"
                ) from exc
            raise TurnRejected("model_unavailable", exc.message, env_var=exc.env_var) from exc
        if self._config.strict_history and getattr(model, "strict_history", None) is False:
            setattr(model, "strict_history", True)  # noqa: B010 - the Anthropic adapter's flag
        return model

    def _check_cost(self, spec: ModelSpec) -> None:
        """Refuse a paid Turn once the ledger's committed amount has reached the stop."""
        stop = self._config.cost_stop_usd
        if not spec.paid or stop is None:
            return
        committed = self._ledger.committed_micro()
        if committed >= round(stop * 1_000_000):
            raise TurnRejected(
                "budget_exhausted",
                f"The cumulative cost stop of ${stop:.2f} has been reached, "
                "so no paid turn can start.",
                spent_usd=committed / 1_000_000,
                stop_usd=stop,
            )

    def _prepare(self, project_id: str, thread_id: str, editor: EditorContext | None) -> _Prepared:
        """Step 7: the Turn's base, the open Proposal laid over it, and what the Turn reads."""
        base = capture_base(self._projects, project_id, editor)
        carried = self._desk.open_proposal(project_id)
        staging, carry = Staging.open(base, carried)
        prepared = _Prepared(
            base=base,
            staging=staging,
            carry=carry,
            carried=carried,
            diagnostics=self._known_diagnostics(base),
            commands=known_commands(
                f.text for path, f in base.files.items() if path.lower().endswith(".tex")
            ),
            memory=self._threads.load(project_id, thread_id),
        )
        if carry.dropped:
            n = len(carry.dropped)
            prepared.notices.append(
                NoticeEvent(
                    code="proposal_carried_partially",
                    message=(
                        f"{n} change of the open proposal no longer applies to the text "
                        "and was left out of this turn."
                        if n == 1
                        else f"{n} changes of the open proposal no longer apply to the text "
                        "and were left out of this turn."
                    ),
                )
            )
        return prepared

    def _known_diagnostics(self, base: TurnBase) -> tuple[DiagnosticView, ...]:
        """The Baseline's Diagnostics when a compile of the same tree is cached, else none."""
        if base.root_file is None:
            return ()
        try:
            tree = base.tree()
            cached = self._deps.compiler.peek(tree.digest)
        except AppError:
            return ()
        return diagnostic_views(cached, tree) if cached is not None else ()

    # -- the slot, the marker and the scratch folder -------------------------------------

    def _new_turn_id(self, project_id: str) -> str:
        """`t_<UTC time>_<4 hex>`, as in "t_20261124T231004_9f3a"; unused in this Project."""
        turns = self._layout.state(project_id) / "turns"
        for _ in range(_ID_ATTEMPTS):
            turn_id = f"t_{datetime.now(UTC):%Y%m%dT%H%M%S}_{secrets.token_hex(2)}"
            if self._registry.live(turn_id) is None and not (turns / f"{turn_id}.json").exists():
                return turn_id
        raise RuntimeError("no unused turn id")

    def _write_marker(
        self, project_id: str, turn_id: str, thread_id: str, started_at: str, message: str
    ) -> None:
        body = {
            "v": MARKER_VERSION,
            "turn_id": turn_id,
            "thread_id": thread_id,
            "started_at": started_at,
            "message": message[:MESSAGE_CHARS],
        }
        target = self._layout.state(project_id) / MARKER_FILE
        target.parent.mkdir(parents=True, exist_ok=True)
        data = json.dumps(body, ensure_ascii=False, indent=2) + "\n"
        _atomic_write(target, data.encode("utf-8", "surrogatepass"), MARKER_FILE)

    def _release(self, slot: Slot) -> None:
        """Free the slot, then remove the marker if it still names this Turn."""
        self._registry.release(slot)
        path = self._layout.state(slot.project_id) / MARKER_FILE
        marker = read_marker(path)
        if marker is None or marker["turn_id"] == slot.turn_id:
            _mutate_path(lambda: path.unlink(missing_ok=True), MARKER_FILE)

    def _release_quietly(self, slot: Slot) -> None:
        self._registry.release(slot)
        try:
            self._release(slot)
        except (AppError, OSError):
            pass  # the next startup closes the Turn the marker names

    def _cleanup(self, project_id: str, turn_id: str) -> None:
        cleanup = getattr(self._deps.compiler, "cleanup", None)
        if callable(cleanup):
            cleanup(project_id, turn_id)

    def _cancel(self, live: LiveTurn) -> bool:
        """Set the Turn's token; False when its work is over (finalizing or done)."""
        if live.outcome.done() or live.runner.finalizing:
            return False
        live.cancel.set()
        asyncio.get_running_loop().call_later(CANCEL_GRACE_S, _force_cancel, live)
        return True

    def _on_resolved(self, project_id: str, thread_id: str, resolution: Resolution) -> None:
        try:
            self._threads.append_resolution(project_id, thread_id, resolution)
        except (AgentError, ValueError):
            pass  # the Thread was deleted; the resolution still happened

    def _estimator(self, spec: ModelSpec) -> TokenEstimator:
        """One estimator per model, so its calibration carries over to later Turns."""
        estimator = self._estimators.get(spec.ref)
        if estimator is None:
            estimator = self._estimators[spec.ref] = TokenEstimator(spec.chars_per_token)
        return estimator

    # -- recovery (agent design §8.5) ----------------------------------------------------

    def _recover(self) -> None:
        """Close each Turn an `active_turn` marker names as interrupted; settle orphans."""
        root = self._layout.state_root
        if root.is_dir():
            for folder in sorted(root.iterdir()):
                marker = folder / MARKER_FILE
                if folder.is_dir() and marker.is_file():
                    self._close_interrupted(folder.name, marker)
        sweep = getattr(self._deps.compiler, "sweep", None)
        if callable(sweep):
            sweep()
        if self._ledger.path.exists():
            self._ledger.recover()

    def _close_interrupted(self, project_id: str, marker_path: Path) -> None:
        """`error(interrupted)`, `done(interrupted)`, the manifest and a Turn record."""
        marker = read_marker(marker_path)
        if marker is not None:
            try:
                self._interrupt(project_id, marker)
            except (AgentError, AppError, OSError, ValueError):
                pass  # an unreadable Turn stays as it is; the marker still goes
        _mutate_path(lambda: marker_path.unlink(missing_ok=True), MARKER_FILE)

    def _interrupt(self, project_id: str, marker: Mapping[str, str]) -> None:
        turn_id, thread_id = marker["turn_id"], marker["thread_id"]
        try:
            manifest = open_trace(self._data_dir, project_id, turn_id).manifest()
        except (TurnNotFound, OSError, ValueError):
            manifest = _lost_manifest(project_id, turn_id, thread_id, marker)
        writer = TraceWriter(self._data_dir, project_id, turn_id, manifest=manifest)
        if any(env.type == "done" for env in writer.reader().envelopes()):
            return  # it finished; only the marker was left
        writer.emit(
            ErrorEvent(
                code="interrupted", message=_INTERRUPTED_MESSAGE, retryable=False, fatal=True
            )
        )
        writer.emit(
            DoneEvent(
                status="interrupted",
                outcome="nothing",
                verdict="no_change",
                summary=_INTERRUPTED_SUMMARY,
                reply="",
                usage=manifest.usage,
                error_code="interrupted",
            )
        )
        writer.close(
            TurnOutcome(
                turn_id=turn_id,
                thread_id=thread_id,
                status="interrupted",
                outcome="nothing",
                verdict="no_change",
                summary=_INTERRUPTED_SUMMARY,
                reply="",
                proposal=None,
                usage=manifest.usage,
                error=None,
            )
        )
        writer.release()
        record = TurnRecord(
            turn_id=turn_id,
            at=manifest.started_at,
            status="interrupted",
            outcome="nothing",
            model=manifest.model,
            profile=manifest.profile,
            message=marker.get("message", ""),
            summary=_INTERRUPTED_SUMMARY,
            proposal_id=None,
            targets=(),
            added_text=None,
        )
        try:
            self._threads.append_turn(project_id, thread_id, record, (), None)
        except (AgentError, ValueError):
            pass  # the Thread is gone
        self._cleanup(project_id, turn_id)


def build_agent(config: AgentConfig, deps: AgentDeps) -> Agent:
    """The Agent of `config` over `deps`; composition only, no I/O."""
    return Agent(config, deps)


# -- helpers ---------------------------------------------------------------------------


def _check_sizes(request: TurnRequest) -> None:
    if not 1 <= len(request.message) <= MAX_MESSAGE_CHARS:
        raise TurnRejected(
            "invalid_request",
            f"A message has 1 to {MAX_MESSAGE_CHARS:,} characters.",
            field="message",
        )
    buffer = request.editor.buffer if request.editor is not None else None
    if buffer is not None and len(buffer.encode("utf-8", "surrogatepass")) > MAX_BUFFER_BYTES:
        raise TurnRejected(
            "invalid_request", "The editor buffer is larger than 2 MiB.", field="editor.buffer"
        )


def _new_profile(name: ProfileName) -> Profile:
    try:
        return make_profile(name)
    except NotImplementedError as exc:
        raise TurnRejected(
            "invalid_request",
            f"The {name} profile is not available yet. Choose another profile.",
            field="profile",
            reason="profile_unavailable",
        ) from exc
    except ValueError as exc:
        raise TurnRejected(
            "invalid_request", "The profile must be agentic or guided.", field="profile"
        ) from exc


def _abandon(trace: TraceWriter, usage: Usage) -> None:
    """End the Trace of a Turn that failed to start with `done`, so no Trace is left open."""
    try:
        trace.emit(
            DoneEvent(
                status="failed",
                outcome="nothing",
                verdict="no_change",
                summary="Failed to start. Nothing was changed.",
                reply="",
                usage=usage,
                error_code="internal",
            )
        )
        trace.set_state("done")
    except Exception:
        return  # the Trace cannot be written at all


def _fit_editor(
    editor: EditorContext | None, base: TurnBase, notices: list[NoticeEvent]
) -> EditorContext | None:
    """The editor context the Turn uses: dropped without its file, with only in-range spans."""
    if editor is None:
        return None
    found = base.files.get(editor.path)
    if found is None:
        notices.append(_editor_dropped("its file is not a text Source file of the project"))
        return None
    lines = found.text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    selection, cursor = editor.selection, editor.cursor_line
    outside: list[str] = []
    if selection is not None and not _selection_fits(selection, lines):
        selection = None
        outside.append("the selection")
    if cursor is not None and not 1 <= cursor <= max(1, len(lines)):
        cursor = None
        outside.append("the cursor")
    if outside:
        notices.append(_editor_dropped(f"{' and '.join(outside)} lay outside the file"))
    return replace(editor, selection=selection, cursor_line=cursor)


def _selection_fits(selection: Selection, lines: list[str]) -> bool:
    total = len(lines)

    def fits(line: int, col: int) -> bool:
        if line == total + 1:
            return col == 1  # "up to the start of line n", just past the last line
        return 1 <= line <= total and 1 <= col <= len(lines[line - 1]) + 1

    start = (selection.start_line, selection.start_col)
    end = (selection.end_line, selection.end_col)
    return fits(*start) and fits(*end) and start <= end


def _editor_dropped(why: str) -> NoticeEvent:
    return NoticeEvent(
        code="editor_context_dropped",
        message=f"The editor context was left out because {why}.",
    )


def _title(message: str) -> str | None:
    title = " ".join(message.split())[:THREAD_TITLE_CHARS].strip()
    return title or None


def _staged_outline(staging: Staging) -> Callable[[], Outline]:
    """The Outline of the staged text, built again only after the staging changed."""
    cache: list[tuple[int, Outline]] = []

    def read(path: str) -> str:
        return staging.read(path).text

    def outline() -> Outline:
        mark = staging.mark()
        if cache and cache[0][0] == mark:
            return cache[0][1]
        built = build_outline(read, staging.paths(), staging.base.root_file or "main.tex")
        cache[:] = [(mark, built)]
        return built

    return outline


def _force_cancel(live: LiveTurn) -> None:
    if not live.runner.finalizing and not live.task.done():
        live.task.cancel()


def _lost_manifest(
    project_id: str, turn_id: str, thread_id: str, marker: Mapping[str, str]
) -> Manifest:
    """A manifest for a marker whose Turn left none."""
    return Manifest(
        turn_id=turn_id,
        thread_id=thread_id,
        project_id=project_id,
        state="accepted",
        model="unknown",
        profile="agentic",
        prompt_version="unknown",
        started_at=marker.get("started_at", _now()),
        finished_at=None,
        status=None,
        outcome=None,
        verdict=None,
        summary=None,
        proposal_id=None,
        usage=Usage(),
        error=None,
    )


class _PromptTrace:
    """A ModelPort that records each request's full prompt in the Trace (`trace_prompts`)."""

    def __init__(self, inner: ModelPort, trace: TraceWriter) -> None:
        self._inner = inner
        self._trace = trace
        self.spec = inner.spec

    def stream(self, call: ModelCall) -> AsyncIterator[ModelEvent]:
        self._trace.emit(
            DecisionRecord(
                kind="prompt",
                choice=self.spec.ref,
                detail={
                    "system": call.system,
                    "tools": [tool.name for tool in call.tools],
                    "messages": [_message_json(m) for m in call.messages],
                    "max_output_tokens": call.max_output_tokens,
                },
            )
        )
        return self._inner.stream(call)

    async def count_tokens(self, call: ModelCall) -> int | None:
        return await self._inner.count_tokens(call)


def _message_json(message: Message) -> dict[str, Any]:
    blocks: list[dict[str, Any]] = []
    for block in message.blocks:
        if isinstance(block, TextBlock):
            blocks.append({"type": "text", "text": block.text})
        elif isinstance(block, ToolUseBlock):
            blocks.append({"type": "tool_use", "id": block.id, "name": block.name})
        elif isinstance(block, ToolResultBlock):
            blocks.append({"type": "tool_result", "id": block.tool_use_id, "text": block.content})
    return {"role": message.role, "blocks": blocks}


def _now() -> str:
    """RFC 3339 UTC with milliseconds, as in "2026-11-24T23:10:04.120Z"."""
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
