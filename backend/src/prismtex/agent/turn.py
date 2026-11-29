"""One Turn from start to `done` (agent design §2.2 `turn`, §8).

`TurnScope` is everything a Profile may touch, and nothing else.
`RepairFeedback` carries the new problems of a Repair round into the next run of
the Profile, and `ProfileResult` is what one run returns.

`TurnRunner.run` drives a Turn through the state machine of §8.1: `preparing`,
`working`, `verifying`, `repairing` and `finalizing`, each written to the
manifest and emitted as `status`. `_work` runs the Profile, verifies what it
staged and, while new compile errors remain, runs up to two Repair rounds
(§7.4, §7.5). Wall time is one `asyncio.timeout` around working, verifying and
repairing. Whatever ends the Turn (the Profile finishing, a cancel, a limit, a
Provider error, a bug) picks a row of the exit table (§8.2), and finalization
(§8.4) runs as its own task under `asyncio.shield`, so a second cancellation
cannot interrupt it. Each finalization step is guarded on its own: a failing
step emits `error(fatal=false, code="internal")`, is recorded in the Trace,
and the steps after it still run. The slot is released before `done`, and
`done` is emitted exactly once, last. `run` never raises.

Finalization computes the Proposal with its change notes (§7.6) and, when the
Project enables auto-accept and the Proposal is eligible, applies it (§6.6).

`summarize` writes the outcome line from facts only (D2b): the status, the
outcome, the Proposal, its verification and notes in plain words;
`note_sentences` and `not_auto_applied` write those notes.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, ClassVar, Final, Literal, cast

from prismtex.agent.budget import BudgetExhausted, BudgetGuard, Limits
from prismtex.agent.context import ContextAssembler, ContextOverflow
from prismtex.agent.events import (
    DecisionRecord,
    DoneEvent,
    ErrorCode,
    ErrorEvent,
    Event,
    NoticeEvent,
    ProposalEvent,
    RemainingJSON,
    ResolvedEvent,
    ResolvedFileJSON,
    StatusEvent,
    StatusState,
    UsageEvent,
)
from prismtex.agent.proposals import (
    ChangeNote,
    NoteKind,
    Proposal,
    ProposalDesk,
    ProposalMeta,
    auto_accept_blockers,
    change_notes,
    compute,
    split_lines,
)
from prismtex.agent.providers import (
    Message,
    ModelSpec,
    ProviderError,
    ProviderErrorCode,
    ToolResultBlock,
    ToolUseBlock,
)
from prismtex.agent.reader import proposal_view
from prismtex.agent.staging import StagedFile, Staging
from prismtex.agent.steps import StepRunner
from prismtex.agent.threads import RegionRef, Segment, ThreadMemory, ThreadStore, TurnRecord
from prismtex.agent.tools import ToolBox
from prismtex.agent.trace import TraceWriter
from prismtex.agent.types import (
    ErrorInfo,
    Intent,
    Outcome,
    ProfileName,
    ResolveRequest,
    ResolveResult,
    TurnOutcome,
    TurnRequest,
    TurnState,
    TurnStatus,
    Verdict,
)
from prismtex.agent.verify import DiagnosticView, Verification, Verifier
from prismtex.cancel import Cancelled, CancelToken
from prismtex.outline import Outline, build_outline

if TYPE_CHECKING:
    from prismtex.agent.profiles import Profile

__all__ = [
    "FINAL_STEPS",
    "MAX_REPAIR_ROUNDS",
    "ProfileResult",
    "ProfileStop",
    "RepairFeedback",
    "TurnHooks",
    "TurnInfo",
    "TurnPolicy",
    "TurnRunner",
    "TurnScope",
    "complete_exchange",
    "not_auto_applied",
    "note_sentences",
    "summarize",
]

MAX_REPAIR_ROUNDS: Final = 2  # Repair rounds per Turn (agent design §4.7)
# Verification after a limit or a Provider error is bounded by this (agent design §8.2).
VERIFY_AFTER_FAILURE_S: Final = 60.0

ProfileStop = Literal["idle", "refused", "gave_up", "clarify"]

# The finalization steps of agent design §8.4, in order. Each one is the method
# `_final_<name>` of TurnRunner and is guarded on its own.
FINAL_STEPS: Final[tuple[str, ...]] = (
    "stop",
    "verify",
    "propose",
    "auto_accept",
    "record",
    "settle",
    "prune",
    "release",
    "done",
)

INTERNAL_MESSAGE: Final = "Something went wrong inside the agent. The turn's trace has the details."
_FINALIZATION_MESSAGE: Final = (
    "Part of finishing the turn failed. The turn's trace has the details."
)
_REFUSED_MESSAGE: Final = "The model declined this request."

_PROVIDER_CODES: Final[Mapping[ProviderErrorCode, ErrorCode]] = {
    "auth": "provider_auth",
    "not_found": "provider_not_found",
    "rate_limited": "provider_rate_limited",
    "overloaded": "provider_overloaded",
    "unreachable": "provider_unreachable",
    "timeout": "provider_timeout",
    "bad_request": "provider_bad_request",
    "context_overflow": "context_overflow",
    "history_rejected": "history_rejected",
}

_NO_CHANGE: Final = Verification("no_change", None, 0, 0, 0, (), (), 0, (), False)
# Host notes that `change_notes` cannot derive from the text; they stay with their file.
_HOST_ONLY: Final[frozenset[NoteKind]] = frozenset({"wrapper_stripped", "equation_no_relation"})


@dataclass(frozen=True)
class TurnScope:
    """Everything a Profile may touch during one Turn.

    `outline` returns the staged Outline (cached by digest); `diagnostics` are the
    last known Baseline Diagnostics and may be empty; `emit` sends an event to the
    Turn's Trace; `prime_baseline` starts the Baseline compile and is idempotent.
    `baseline`, when given, waits for the Baseline compile and returns its
    Diagnostics (empty when it could not compile). `enter`, when given, moves
    the Turn to a state of agent design §8.1 (the guided Profile goes from
    `locating` to `working`).
    """

    turn_id: str
    request: TurnRequest
    intent: Intent
    spec: ModelSpec
    steps: StepRunner
    staging: Staging
    outline: Callable[[], Outline]
    diagnostics: Sequence[DiagnosticView]
    context: ContextAssembler
    memory: ThreadMemory
    tools: ToolBox
    emit: Callable[[Event], object]
    prime_baseline: Callable[[], None]
    cancel: CancelToken
    baseline: Callable[[], Awaitable[tuple[DiagnosticView, ...]]] | None = None
    enter: Callable[[StatusState], None] | None = None


@dataclass(frozen=True)
class RepairFeedback:
    """The problems a Repair round asks the Profile to fix; `round` counts from 1."""

    round: int
    new: tuple[DiagnosticView, ...]
    host_fixes: tuple[str, ...]


@dataclass(frozen=True)
class ProfileResult:
    """What one run of a Profile produced.

    `reply` is the model's prose for the user. `stop` says why the run ended:
    "idle" (the model finished), "refused" (the Provider refused), "gave_up"
    (the repeat guard tripped) or "clarify" (the Profile asked where to edit).
    `edit_intent` is True when the request asked for a change, so a Turn that
    staged nothing ends as `no_change` rather than `answered`.
    """

    reply: str
    stop: ProfileStop
    edit_intent: bool


@dataclass(frozen=True)
class TurnPolicy:
    """How a Turn is verified and offered (agent design §2.2 `turn`).

    `max_repair_rounds` bounds the Repair rounds; `auto_accept` is the
    Project setting; `verify_after_failure_s` bounds the one verification
    after a limit or a Provider error.
    """

    max_repair_rounds: int = MAX_REPAIR_ROUNDS
    auto_accept: bool = False
    verify_after_failure_s: float = VERIFY_AFTER_FAILURE_S


@dataclass(frozen=True)
class TurnInfo:
    """What finalization needs to know about the Turn beyond its scope.

    `carried` is the open Proposal the Turn started from, and `carried_ids`
    the ids of its Hunks that are in the Turn's start text.
    """

    project_id: str
    thread_id: str
    profile: ProfileName
    started_at: str
    limits: Limits
    carried: Proposal | None
    carried_ids: frozenset[str]


@dataclass(frozen=True)
class TurnHooks:
    """What finalization asks of the engine.

    `release` frees the Project's slot and removes the `active_turn`
    marker; it is idempotent. `cleanup` deletes the Turn's scratch
    directory, `prune` deletes Traces beyond the retention, and `track`
    hands the finalization task to the registry.
    """

    release: Callable[[], None]
    cleanup: Callable[[], None]
    prune: Callable[[], object]
    track: Callable[[asyncio.Future[TurnOutcome]], None]


@dataclass(frozen=True)
class _Exit:
    """A row of the exit table (agent design §8.2) and the error that chose it.

    `verify` says what finalization does with changes no verification has
    seen: "bounded" verifies once within the remaining wall time, "timeout"
    marks them `unverified(timeout)`, "none" discards them (a cancel).
    """

    status: TurnStatus
    error: ErrorInfo | None = None
    detail: Mapping[str, Any] | None = None
    verify: Literal["bounded", "timeout", "none"] = "bounded"
    note: str | None = None


_COMPLETED: Final = _Exit("completed")
_CANCELLED: Final = _Exit("cancelled", verify="none")


class TurnRunner:
    """Runs one Turn: the Profile, verification and finalization (agent design §2.2, §8).

    Build one per Turn. `run` returns the TurnOutcome after `done` and never
    raises. `finalizing` turns True once finalization has started, after
    which a cancel no longer changes the Turn.
    """

    FINAL_STEPS: ClassVar[tuple[str, ...]] = FINAL_STEPS

    def __init__(
        self,
        scope: TurnScope,
        profile: Profile,
        verifier: Verifier,
        desk: ProposalDesk,
        threads: ThreadStore,
        trace: TraceWriter,
        policy: TurnPolicy,
        *,
        info: TurnInfo,
        budget: BudgetGuard,
        hooks: TurnHooks,
    ) -> None:
        self.scope = scope
        self.profile = profile
        self.verifier = verifier
        self.desk = desk
        self.threads = threads
        self.trace = trace
        self.policy = policy
        self.info = info
        self.budget = budget
        self.hooks = hooks
        self.verification: Verification | None = None
        self._round = 0
        self._result: ProfileResult | None = None
        self._exit: _Exit = _COMPLETED
        self._start_mark = scope.staging.mark()
        self._verified_mark: int | None = None
        self._timer: asyncio.Timeout | None = None
        self._started = 0.0
        self._finalizing = False
        self._proposal: Proposal | None = None
        self._resolved: ResolveResult | None = None
        self._left: Proposal | None = None  # what a partial auto-accept left open
        self._notes_failed = False  # the change notes could not be computed
        self._notes: list[str] = []
        self._outcome: TurnOutcome | None = None
        self._released = False
        self._done_sent = False
        self._closed = False

    @property
    def finalizing(self) -> bool:
        return self._finalizing

    @property
    def repair_round(self) -> int:
        """The Repair round the Turn is in: 0 before any."""
        return self._round

    # -- the run --------------------------------------------------------------------

    async def run(self) -> TurnOutcome:
        """Run the Turn to `done`; the outcome is returned after finalization."""
        self._started = asyncio.get_running_loop().time()
        try:
            await self._execute()
            if self.scope.cancel.is_set():
                self._exit = _CANCELLED
            elif self._result is not None and self._result.stop == "refused":
                self._exit = self._refused()
        except asyncio.CancelledError:
            self._exit = _CANCELLED
            task = asyncio.current_task()
            if task is not None:
                task.uncancel()
        except Exception as exc:
            self._exit = self._exit_for(exc)
        final: asyncio.Future[TurnOutcome] = asyncio.ensure_future(self._finalize())
        self.hooks.track(final)
        while True:
            try:
                return await asyncio.shield(final)
            except asyncio.CancelledError:
                if final.cancelled():  # the finalization itself was stopped (shutdown)
                    return self.fallback_outcome()
                task = asyncio.current_task()
                if task is not None:
                    task.uncancel()

    def fallback_outcome(self) -> TurnOutcome:
        """The outcome when finalization could not finish: nothing was produced."""
        if self._outcome is not None:
            return self._outcome
        return TurnOutcome(
            turn_id=self.scope.turn_id,
            thread_id=self.info.thread_id,
            status=self._exit.status,
            outcome="nothing",
            verdict="no_change",
            summary="Stopped before the turn could finish.",
            reply="",
            proposal=None,
            usage=self.budget.usage(),
            error=self._exit.error,
        )

    def enter(self, state: StatusState, detail: str | None = None) -> None:
        """Move the Turn to `state`: the manifest, then a `status` event."""
        self._state(state, detail)

    async def _execute(self) -> None:
        self._state("preparing")
        async with asyncio.timeout(self.info.limits.max_wall_s) as timer:
            self._timer = timer
            # The guided Profile locates its Regions first, then enters `working` (§8.1).
            self._state("locating" if self.profile.name == "guided" else "working")
            await self._work()

    async def _work(self) -> ProfileResult:
        """Run the Profile, verify what it staged, and repair new errors (agent design §2.2).

        Nothing staged means no compile at all. While the verdict is
        `regressed`, up to `max_repair_rounds` Repair rounds run the Profile
        again with the new problems, and each round's changes are verified in
        turn. A round that stages nothing leaves the last verification
        standing, counted after that round. A refusal ends the rounds.
        """
        staging = self.scope.staging
        mark = staging.mark()
        result = await self._run_profile(None)
        rounds = 0
        while staging.changed_since(mark):
            self._state("verifying")
            self.verification = await self.verifier.check(staging, rounds)
            self._verified_mark = staging.mark()
            if (
                self.verification.verdict != "regressed"
                or rounds == self.policy.max_repair_rounds
                or result.stop == "refused"
            ):
                break
            rounds += 1
            self._round = rounds
            self._state("repairing", f"Repair round {rounds} of {self.policy.max_repair_rounds}")
            mark = staging.mark()
            feedback = RepairFeedback(rounds, self.verification.new, self.verification.host_fixes)
            result = await self._run_profile(feedback)
            if not staging.changed_since(mark):
                self.verification = replace(self.verification, rounds=rounds)
        return result

    async def _run_profile(self, feedback: RepairFeedback | None) -> ProfileResult:
        result = await self.profile.run(self.scope, feedback)
        self._result = result
        return result

    # -- exits ----------------------------------------------------------------------

    def _exit_for(self, exc: Exception) -> _Exit:
        if isinstance(exc, Cancelled):
            return _CANCELLED
        if isinstance(exc, TimeoutError) and self._timer is not None and self._timer.expired():
            limit = self.info.limits.max_wall_s
            return self._wall_time(f"The turn reached its time limit of {limit:g} s.")
        if isinstance(exc, BudgetExhausted):
            if exc.kind == "wall_time":
                return self._wall_time(exc.message)
            return _Exit(
                "budget_exhausted",
                ErrorInfo("budget_exhausted", exc.message, False),
                {"kind": exc.kind},
                note=exc.message,
            )
        if isinstance(exc, ContextOverflow):
            message = str(exc)
            return _Exit(
                "failed",
                ErrorInfo("context_overflow", message, False),
                {"needed": exc.needed, "limit": exc.limit, "breakdown": dict(exc.breakdown)},
                note=message,
            )
        if isinstance(exc, ProviderError):
            detail = {"retry_after_s": exc.retry_after_s} if exc.retry_after_s else None
            return _Exit(
                "failed",
                ErrorInfo(_PROVIDER_CODES[exc.code], exc.message, exc.retryable),
                detail,
                note=exc.message,
            )
        self._safe_emit(
            DecisionRecord(
                kind="internal_error",
                choice=type(exc).__name__,
                detail={"message": str(exc)[:2000]},
            )
        )
        return _Exit(
            "failed", ErrorInfo("internal", INTERNAL_MESSAGE, False), note=INTERNAL_MESSAGE
        )

    def _wall_time(self, message: str) -> _Exit:
        return _Exit(
            "budget_exhausted",
            ErrorInfo("budget_exhausted", message, False),
            {"kind": "wall_time"},
            verify="timeout",
            note=message,
        )

    def _refused(self) -> _Exit:
        category = getattr(self.profile, "refusal_category", None)
        return _Exit(
            "failed",
            ErrorInfo("provider_refused", _REFUSED_MESSAGE, False),
            {"category": category},
            note=_REFUSED_MESSAGE,
        )

    # -- finalization (agent design §8.4) -------------------------------------------

    async def _finalize(self) -> TurnOutcome:
        self._finalizing = True
        try:
            self._state("finalizing")
        except Exception as exc:
            self._internal("status", exc)
        await self._step("stop")
        await self._step("verify")
        self._emit_fatal()
        await self._step("propose")
        await self._step("auto_accept")
        self._conclude()
        await self._step("record")
        await self._step("settle")
        await self._step("prune")
        await self._step("release")
        if not self._released:
            self._release_quietly()
        await self._step("done")
        if not self._done_sent:
            self._done_quietly()
        await self._close_verifier_quietly()
        assert self._outcome is not None
        return self._outcome

    async def _step(self, name: str) -> None:
        method: Callable[[], Any] = getattr(self, f"_final_{name}")
        try:
            result = method()
            if asyncio.iscoroutine(result):
                await result
        except Exception as exc:
            self._internal(name, exc)

    async def _final_stop(self) -> None:
        """Stop work: cancel compiles, the Baseline included, unless a verification follows."""
        if not self._will_verify():
            await self.verifier.close()

    async def _final_verify(self) -> None:
        """Verify changes no verification has seen, as the exit table says."""
        try:
            if not self._will_verify():
                if self._exit.verify == "timeout" and self._unseen_changes():
                    self.verification = self._unverified("timeout")
                return
            room = min(self.policy.verify_after_failure_s, self._wall_left())
            if room <= 0:
                self.verification = self._unverified("timeout")
                return
            try:
                async with asyncio.timeout(room):
                    self.verification = await self.verifier.check(self.scope.staging, self._round)
            except TimeoutError:
                self.verification = self._unverified("timeout")
            self._verified_mark = self.scope.staging.mark()
        finally:
            await self.verifier.close()

    def _final_propose(self) -> None:
        staging = self.scope.staging
        meta = ProposalMeta(
            turn_id=self.scope.turn_id,
            project_id=self.info.project_id,
            thread_id=self.info.thread_id,
            model=self.scope.spec.ref,
            profile=self.info.profile,
            created_at=_now(),
            status=self._exit.status,
        )
        verification = self.verification
        if verification is None:
            verification = self._unverified(None) if self._unseen_changes() else _NO_CHANGE
        files = staging.files()
        cancelled = self._exit.status == "cancelled"
        notes: tuple[ChangeNote, ...] = ()
        if not cancelled:
            try:
                notes = self._change_notes(files)
            except Exception as exc:  # notes never cost the Proposal; it is then not auto-applied
                self._internal("change_notes", exc)
                self._notes_failed = True
        proposal = compute(files, notes, verification, meta, self.info.carried)
        if proposal is not None and self._notes_failed:
            proposal = replace(proposal, auto_accept_eligible=False)
        if cancelled:
            if proposal is not None:
                discarded = sum(h.id not in self.info.carried_ids for h in proposal.hunks())
                if discarded:
                    were = "was" if discarded == 1 else "were"
                    self._notes.append(
                        f"{_count(discarded, 'unfinished change')} {were} discarded."
                    )
            return
        if proposal is None:
            return  # nothing differs from the start text: the open Proposal stays
        self.desk.publish(proposal)
        if not proposal.undecided:
            self._notes.append("The earlier proposal's changes were taken back.")
            return
        self._proposal = proposal
        self.trace.emit(ProposalEvent(proposal=proposal_view(proposal)))

    async def _final_auto_accept(self) -> None:
        """Apply an eligible Proposal when the Project enables auto-accept (agent design §6.6).

        Hunks of a file saved during the Turn no longer match their base
        version: they go stale and stay open for review. An ineligible
        Proposal stays open and a notice says why, unless a fatal error ended
        the Turn (only the closing events follow one, §9.4).
        """
        proposal = self._proposal
        if proposal is None or not self.policy.auto_accept:
            return
        if not proposal.auto_accept_eligible:
            if self._exit.error is None:
                line = not_auto_applied(self._blockers(proposal))
                self.trace.emit(NoticeEvent(code="auto_accept_skipped", message=line))
            return
        versions = {c.path: c.base_version for c in proposal.files if c.base_version is not None}
        request = ResolveRequest(
            self.info.project_id, proposal.id, accept="all", base_versions=versions
        )
        result = await self.desk.resolve(request, by="auto")
        self._resolved = result
        files = tuple(
            cast(ResolvedFileJSON, {"path": f.path, "version": f.version}) for f in result.files
        )
        self.trace.emit(
            ResolvedEvent(
                proposal_id=proposal.id,
                applied=result.applied,
                stale=result.stale,
                files=files,
                checkpoint_id=result.checkpoint_id,
                by="auto",
            )
        )
        if result.applied and not result.closed:
            self._left = self.desk.get(self.info.project_id, proposal.id)

    def _final_record(self) -> None:
        outcome = self._outcome
        assert outcome is not None
        targets, added = _targets(self._proposal, self.info.carried_ids)
        record = TurnRecord(
            turn_id=self.scope.turn_id,
            at=self.info.started_at,
            status=outcome.status,
            outcome=outcome.outcome,
            model=self.scope.spec.ref,
            profile=self.info.profile,
            message=self.scope.request.message,
            summary=outcome.summary,
            proposal_id=self._proposal.id if self._proposal is not None else None,
            targets=targets,
            added_text=added,
            reply=outcome.reply,
            verdict=outcome.verdict,
        )
        messages, segment = self._transcript()
        self.threads.append_turn(
            self.info.project_id, self.info.thread_id, record, messages, segment
        )

    async def _final_settle(self) -> None:
        for reservation in self.budget.open_reservations():
            await self.budget.settle(reservation, None)
        usage = self.budget.usage()
        remaining = self.budget.remaining()
        left: RemainingJSON = {
            "steps": remaining.steps,
            "tokens": remaining.tokens,
            "cost_usd": remaining.cost_usd,
            "wall_s": remaining.wall_s,
        }
        self.trace.emit(UsageEvent(step=usage.steps, step_usage=None, totals=usage, remaining=left))

    def _final_prune(self) -> None:
        self.hooks.prune()

    def _final_release(self) -> None:
        self.hooks.release()
        self._released = True

    def _final_done(self) -> None:
        self._emit_done()
        self._close_trace()
        self.hooks.cleanup()

    # -- finalization helpers ---------------------------------------------------------

    def _will_verify(self) -> bool:
        return self._exit.verify == "bounded" and self._unseen_changes()

    def _unseen_changes(self) -> bool:
        mark = self._verified_mark if self._verified_mark is not None else self._start_mark
        return self.scope.staging.changed_since(mark)

    def _wall_left(self) -> float:
        spent = asyncio.get_running_loop().time() - self._started
        return self.info.limits.max_wall_s - spent

    def _unverified(self, reason: Literal["timeout"] | None) -> Verification:
        return Verification("unverified", reason, self._round, 0, 0, (), (), 0, (), False)

    def _change_notes(self, files: Sequence[StagedFile]) -> tuple[ChangeNote, ...]:
        """The Proposal's notes: its structural changes, then host notes (agent design §7.6).

        Host notes, this Turn's and the carried Proposal's, are kept for the
        files the Proposal still changes. Without a Root file, no file is
        reported as not included.
        """
        staging = self.scope.staging
        base = staging.base
        root = base.root_file or "main.tex"
        texts = {path: file.text for path, file in base.files.items()}
        before = build_outline(texts.__getitem__, [*texts, *base.assets], root)
        after = build_outline(lambda path: staging.read(path).text, staging.paths(), root)
        notes = [
            note
            for note in change_notes(before, after, files)
            if base.root_file is not None or note.kind != "not_included"
        ]
        changed = _changed_paths(files)
        carried = self.info.carried.notes if self.info.carried is not None else ()
        for note in (*carried, *staging.notes()):
            if note.kind in _HOST_ONLY and note.path in changed and note not in notes:
                notes.append(note)
        return tuple(notes)

    def _blockers(self, proposal: Proposal) -> tuple[str, ...]:
        reasons = auto_accept_blockers(
            self._exit.status, proposal.verification, proposal.notes, proposal.files
        )
        if self._notes_failed:
            reasons = (*reasons, "could not be checked for structural changes")
        return reasons

    def _auto_accept_lines(self, proposal: Proposal) -> list[str]:
        """What auto-accept did, or why it did not, for the outcome line; nothing when it is off."""
        resolved = self._resolved
        if not self.policy.auto_accept:
            return []
        if resolved is None:
            reasons = self._blockers(proposal)
            return [not_auto_applied(reasons)] if reasons else []
        if resolved.closed:
            return []  # summarize writes the "Applied ..." line
        if not resolved.applied:
            paths = list(dict.fromkeys(s.path for s in resolved.stale))
            return [f"Not auto-applied: {_paths(paths)} changed during the turn; review it."]
        stale = len(resolved.stale)
        was, their = ("was", "its file") if stale == 1 else ("were", "their files")
        return [
            f"Auto-accept applied {_count(len(resolved.applied), 'change')}; "
            f"{_count(stale, 'change')} {was} left to review because {their} changed during "
            "the turn.",
            "Undo from History.",
        ]

    def _emit_fatal(self) -> None:
        """The error that ended the Turn, after any verification it still allowed."""
        error = self._exit.error
        if error is None:
            return
        self._safe_emit(
            ErrorEvent(
                code=cast(ErrorCode, error.code),
                message=error.message,
                retryable=error.retryable,
                fatal=True,
                detail=self._exit.detail,
            )
        )

    def _conclude(self) -> None:
        """Decide the outcome, the verdict and the summary from what finalization found."""
        try:
            self._outcome = self._decide()
        except Exception as exc:
            self._internal("conclude", exc)
            self._outcome = self.fallback_outcome()

    def _decide(self) -> TurnOutcome:
        status = self._exit.status
        result = self._result
        proposal = self._proposal
        resolved = self._resolved
        outcome: Outcome
        if proposal is not None and resolved is not None and resolved.applied and resolved.closed:
            outcome = "applied"
        elif proposal is not None:
            outcome = "proposed"
            proposal = self._left or proposal  # after a partial auto-accept, what is still open
        elif result is not None and result.stop == "clarify":
            outcome = "clarify"
        elif result is not None and result.edit_intent:
            outcome = "no_change"
        elif result is not None and result.reply.strip():
            outcome = "answered"
        else:
            outcome = "nothing"
        verdict: Verdict = proposal.verification.verdict if proposal is not None else "no_change"
        notes: list[str] = []
        if proposal is not None:
            notes.extend(note_sentences(proposal.notes))
            notes.extend(self._auto_accept_lines(proposal))
        notes.extend(self._notes)
        if result is not None and result.stop == "gave_up":
            notes.append("Stopped after repeated failed edits.")
        if self._exit.note:
            notes.append(self._exit.note)
        verification = proposal.verification if proposal is not None else _NO_CHANGE
        summary = summarize(status, outcome, proposal, verification, notes)
        return TurnOutcome(
            turn_id=self.scope.turn_id,
            thread_id=self.info.thread_id,
            status=status,
            outcome=outcome,
            verdict=verdict,
            summary=summary,
            reply=result.reply if result is not None else "",
            proposal=proposal,
            usage=self.budget.usage(),
            error=self._exit.error,
        )

    def _transcript(self) -> tuple[tuple[Message, ...], Segment | None]:
        """The messages and the segment the Thread keeps (transcript memory only, §5.4)."""
        if self.scope.spec.memory != "transcript" or self.profile.name != "agentic":
            return (), None
        messages: tuple[Message, ...] = tuple(getattr(self.profile, "messages", ()))
        segment: Segment | None = getattr(self.profile, "segment", None)
        if self._exit.status != "completed":
            messages = complete_exchange(messages)
        if not messages:
            return (), None
        return messages, segment

    def _emit_done(self) -> None:
        outcome = self._outcome or self.fallback_outcome()
        outcome = replace(outcome, usage=self.budget.usage())
        self._outcome = outcome
        error = outcome.error
        self.trace.emit(
            DoneEvent(
                status=outcome.status,
                outcome=outcome.outcome,
                verdict=outcome.verdict,
                summary=outcome.summary,
                reply=outcome.reply,
                proposal_id=outcome.proposal.id if outcome.proposal is not None else None,
                usage=outcome.usage,
                error_code=cast(ErrorCode, error.code) if error is not None else None,
            )
        )
        self._done_sent = True

    def _close_trace(self) -> None:
        assert self._outcome is not None
        self.trace.close(self._outcome)
        self._closed = True

    def _release_quietly(self) -> None:
        try:
            self.hooks.release()
            self._released = True
        except Exception as exc:
            self._internal("release", exc)

    def _done_quietly(self) -> None:
        """`done` after a failed `done` step, so every Turn still ends with exactly one."""
        try:
            self._emit_done()
        except Exception:
            return  # the Trace cannot be written at all
        for action in (self._close_trace, self.hooks.cleanup):
            try:
                action()
            except Exception:
                continue

    async def _close_verifier_quietly(self) -> None:
        try:
            await self.verifier.close()
        except Exception:
            return

    def _internal(self, step: str, exc: Exception) -> None:
        """A finalization step failed: tell the user plainly, keep the detail in the Trace."""
        if self._done_sent:
            return
        self._safe_emit(
            ErrorEvent(code="internal", message=_FINALIZATION_MESSAGE, retryable=False, fatal=False)
        )
        self._safe_emit(
            DecisionRecord(
                kind="finalization_failed",
                choice=step,
                detail={"error": type(exc).__name__, "message": str(exc)[:2000]},
            )
        )

    def _safe_emit(self, event: Event) -> None:
        try:
            self.trace.emit(event)
        except Exception:
            return

    def _state(self, state: TurnState, detail: str | None = None) -> None:
        self.trace.set_state(state)
        if state in _STATUS_STATES:
            self.trace.emit(StatusEvent(state=cast(StatusState, state), detail=detail))


_STATUS_STATES: Final = frozenset(
    {"preparing", "locating", "working", "verifying", "repairing", "finalizing"}
)


def complete_exchange(messages: Sequence[Message]) -> tuple[Message, ...]:
    """The longest prefix that ends with an assistant message and answers every tool call.

    A cancelled or failed Turn's messages are cut back to it (agent design §5.4),
    so a replayed transcript never holds an unanswered tool call.
    """
    pending: set[str] = set()
    keep = 0
    for index, message in enumerate(messages):
        for block in message.blocks:
            if isinstance(block, ToolUseBlock):
                pending.add(block.id)
            elif isinstance(block, ToolResultBlock):
                pending.discard(block.tool_use_id)
        if message.role == "assistant" and not pending:
            keep = index + 1
    return tuple(messages[:keep])


def _targets(
    proposal: Proposal | None, carried: frozenset[str]
) -> tuple[tuple[RegionRef, ...], str | None]:
    """Where this Turn's own Hunks sit in the proposed text, and the text they add."""
    if proposal is None:
        return (), None
    targets: list[RegionRef] = []
    added: list[str] = []
    for change in proposal.files:
        offset = 0
        for hunk in sorted(change.hunks, key=lambda h: (h.index, bool(h.old_lines))):
            start = hunk.index + offset + 1
            if hunk.id not in carried and hunk.origin == "model":
                targets.append(RegionRef(change.path, start, start + len(hunk.new_lines) - 1))
                added.extend(hunk.new_lines)
            offset += len(hunk.new_lines) - len(hunk.old_lines)
    text = "\n".join(added).strip()
    return tuple(targets), text or None


# -- the outcome line ---------------------------------------------------------------

_UNVERIFIED_REASONS: Final[Mapping[str | None, str]] = {
    "tex_unavailable": "TeX was not found",
    "no_root_file": "the Project has no Root file",
    "timeout": "the check ran out of time",
    "masked": "an earlier error stops the compile before the changed text",
    "cancelled": "the check was stopped",
    None: "the check did not run",
}


def summarize(
    status: TurnStatus,
    outcome: Outcome,
    proposal: Proposal | None,
    verification: Verification,
    notes: Sequence[str],
) -> str:
    """The host-written outcome line (D2b), from facts only.

    For example "Proposed 2 changes in main.tex. Compiles with no new errors.",
    "Proposed 1 change in notes.tex. Not compile-checked: the Project has no
    Root file.", "No change made.", "Answered. Nothing was changed." or
    "Stopped. 2 unfinished changes were discarded." `notes` are plain-word
    sentences appended in order.
    """
    parts: list[str] = []
    rest = list(notes)
    if outcome == "applied" and proposal is not None:
        changes = _count(len(proposal.hunks()), "change")
        parts.append(f"Applied {changes} (auto-accept: compiles with no new errors).")
        parts.append("Undo from History.")
    elif outcome == "proposed" and proposal is not None:
        changes = _count(len(proposal.hunks()), "change")
        paths = [change.path for change in proposal.files]
        parts.append(f"Proposed {changes} in {_paths(paths)}.")
        parts.append(_verification_line(verification))
    elif status == "cancelled":
        parts.append("Stopped.")
        if not rest:
            parts.append("Nothing was changed.")
    elif status == "interrupted":
        parts.append("Interrupted: the app stopped before the turn finished.")
        parts.append("Nothing was changed.")
    elif outcome == "answered":
        parts.append("Answered. Nothing was changed.")
    elif outcome == "clarify":
        parts.append("Asked where to make the change. Nothing was changed.")
    elif outcome == "no_change":
        parts.append("No change made.")
    elif status == "failed":
        parts.append("Failed. Nothing was changed.")
    elif status == "budget_exhausted":
        parts.append("Stopped at a limit. Nothing was changed.")
    else:
        parts.append("Nothing was changed.")
    parts.extend(rest)
    return " ".join(part for part in parts if part)


def _verification_line(v: Verification) -> str:
    if v.verdict == "clean":
        return "Compiles with no new errors."
    if v.verdict == "regressed":
        errors = sum(d.severity == "error" for d in v.new)
        count = len(v.new)
        noun = "error" if errors == count else "problem"
        head = f"{_count(count, f'new {noun}')} {'remains' if count == 1 else 'remain'}"
        if v.rounds:
            head += f" after {_count(v.rounds, 'repair round')}"
        if not v.new:
            return head + "."
        first = v.new[0]
        where = ""
        if first.file is not None and first.line is not None:
            where = f" at {first.file}:{first.line}"
        elif first.file is not None:
            where = f" in {first.file}"
        return f"{head}: {first.message.rstrip('.')}{where}."
    return f"Not compile-checked: {_UNVERIFIED_REASONS.get(v.reason, 'the check did not run')}."


def _paths(paths: Sequence[str]) -> str:
    if len(paths) == 1:
        return paths[0]
    if len(paths) <= 3:
        return f"{', '.join(paths[:-1])} and {paths[-1]}"
    return f"{len(paths)} files"


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


# Notes that share a verb share a sentence: "Removes \input{sections/a} and \section{B}."
_VERBS: Final[Mapping[str, str]] = {
    "file_created": "Creates",
    "file_deleted": "Deletes",
    "input_removed": "Removes",
    "heading_removed": "Removes",
    "label_removed": "Removes",
    "package_removed": "Removes",
    "input_added": "Adds",
    "heading_added": "Adds",
    "package_added": "Adds",
}
_LISTED: Final = 4  # items one sentence names before "and N more"


def note_sentences(notes: Sequence[ChangeNote]) -> list[str]:
    """Change notes in plain words, for the outcome line (agent design §2.2 `turn`).

    For example "Removes \\input{sections/skills}." or "Adds a bibliography
    entry written by the model; check it." Notes that share a verb share one
    sentence, and so do bibliography entries; sentences keep the order in
    which their first note appears.
    """
    groups: dict[str, list[str]] = {}
    for note in notes:
        verb = _VERBS.get(note.kind)
        if verb is not None:
            groups.setdefault(verb, []).append(_note_item(note))
        elif note.kind == "bib_entry_added":
            groups.setdefault("", []).append(note.after or "")
        else:
            groups.setdefault(_note_sentence(note), [])
    sentences: list[str] = []
    for key, items in groups.items():
        if key == "":
            sentences.append(
                "Adds a bibliography entry written by the model; check it."
                if len(items) == 1
                else f"Adds {len(items)} bibliography entries written by the model; check them."
            )
        elif key in _VERBS.values():
            sentences.append(f"{key} {_listed(items)}.")
        else:
            sentences.append(key)
    return sentences


def not_auto_applied(reasons: Sequence[str]) -> str:
    """The outcome line's reason a Proposal was left for review (agent design §6.6).

    `reasons` are phrases from `auto_accept_blockers`, as in "Not auto-applied:
    removes a section; review it."
    """
    return f"Not auto-applied: {_listed(reasons)}; review it."


def _note_item(note: ChangeNote) -> str:
    """What a grouped note names: a heading, an \\input, a label, a package or a path."""
    if note.kind in ("file_created", "file_deleted"):
        return note.path
    if note.kind in ("package_added", "package_removed"):
        return f"\\usepackage{{{note.after or note.before}}}"
    if note.kind == "label_removed":
        item = f"\\label{{{note.before}}}"
        if note.dangling_refs:
            refs = note.dangling_refs
            remain = "remains" if refs == 1 else "remain"
            item += f" ({_count(refs, 'reference')} to it {remain})"
        return item
    return note.after or note.before or ""


def _note_sentence(note: ChangeNote) -> str:
    """A note that makes a sentence of its own."""
    path = note.path
    if note.kind in ("heading_renamed", "documentclass_changed") and note.before and note.after:
        verb = "Renames" if note.kind == "heading_renamed" else "Changes"
        return f"{verb} {note.before} to {note.after}."
    if note.kind == "not_included":
        return f"The Root file does not include {path}."
    if note.kind == "wrapper_stripped":
        cut = (note.before or "").split("\n")
        return f"Leaves {_listed(cut)} out of {path}."
    if note.kind == "equation_no_relation":
        at = f" at line {note.line}" if note.line is not None else ""
        return f"An equation in {path}{at} has no relation symbol; check it."
    if note.kind == "documentclass_changed":
        return f"Changes the document class in {path}."
    return f"Changes the preamble of {path}."


def _listed(items: Sequence[str]) -> str:
    """'a', 'a and b', 'a, b and c'; past four items, 'a, b, c, d and 2 more'."""
    names = list(items)
    if len(names) > _LISTED:
        names = [*names[:_LISTED], f"{len(names) - _LISTED} more"]
    if len(names) <= 1:
        return "".join(names)
    return f"{', '.join(names[:-1])} and {names[-1]}"


def _changed_paths(files: Sequence[StagedFile]) -> frozenset[str]:
    """The paths whose staged text exists and differs from the base."""
    return frozenset(
        f.path
        for f in files
        if f.staged is not None
        and (f.base is None or split_lines(f.staged) != split_lines(f.base.text))
    )


def _now() -> str:
    """RFC 3339 UTC with milliseconds, as in "2026-11-24T23:10:04.120Z"."""
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
