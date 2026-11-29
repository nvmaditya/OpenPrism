"""The guided Profile: the host picks Regions, the model rewrites them as plain text (§4.3).

For small local models, which are poor at tool calling. One instance serves one
Turn:

1. **Locate.** `locate` picks the action and at most four Regions (rules 1 to
   7). A compile-fix request waits for the Baseline's Diagnostics first. When
   no rule matches, a `route` Step (rule 8) has the model choose among
   numbered candidates; it replies with indexes only, and a reply that
   cannot be used asks where to change.
2. **Answer.** A question gets one `reply` Step with the forced read as
   `<excerpt>` and the `guided_answer` prompt; nothing is staged or compiled.
3. **Recipes.** Remove, rename, insert and cite run as recipes (`recipes.py`):
   the host does the structural work and hands only new text to the rewrite
   below.
4. **Rewrite.** Otherwise the Baseline starts and each Region gets one `draft`
   Step, in document order: `region`, then the block text as `rewrite_delta`
   and the prose as `token` events. The reply is read by `RewriteParser`; a
   block cut off at the output limit is sent again with the output raised to
   4,096, or split in two; a reply that cannot be read, or text that fails a
   check, is re-asked once (a re-ask is a Step, not a Repair round), and is
   otherwise left out with `notice(malformed_reply)`.
5. **Stage.** Text that passes `check_rewrite` replaces its Region's lines,
   bottom-up within a file; text for an insertion point is set off from the
   lines around it by blank lines; `\\usepackage` lines and packages the new
   text needs become host Hunks in the Root file; host notes go to Staging.
   Each Region's span in the staged text is tracked.
6. **Repair.** Each new problem goes to the target that holds its line, or
   the nearest one before it; that target's first message is sent again
   unchanged, with the reply that was staged and one short message after it.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import ClassVar, Final, Literal

from prismtex.agent.context import PRIORITY, ContextAssembler, Part, TokenBudget
from prismtex.agent.events import DecisionRecord, NoticeEvent, RegionEvent, RewriteDeltaEvent
from prismtex.agent.latex import apply_edits, cite_keys, ensure_package
from prismtex.agent.profiles.locate import (
    CLARIFY_QUESTION,
    NeedsRouter,
    Plan,
    Region,
    in_preamble,
    is_compile_fix,
    line_mapper,
    locate,
    parse_route,
    place_route,
    region_text,
    router_call,
)
from prismtex.agent.profiles.protocol import (
    MAX_REWRITE_OUTPUT,
    Answer,
    BlockText,
    Frame,
    Malformed,
    Rewrite,
    RewriteCheck,
    RewriteParser,
    Truncated,
    check_rewrite,
    cite_key_part,
    malformed_reask,
    markers_part,
    missing_cite_reask,
    region_part,
    render_rewrite,
    rewrite_output,
)
from prismtex.agent.profiles.recipes import (
    heading_title,
    known_bib_keys,
    renamed_heading,
    run_recipe,
)
from prismtex.agent.providers import Message, ModelCall, TextBlock
from prismtex.agent.staging import Staging, ToolError
from prismtex.agent.steps import StepResult
from prismtex.agent.text import known_commands, replace_lines
from prismtex.agent.turn import ProfileResult, RepairFeedback, TurnScope
from prismtex.agent.types import ProfileName
from prismtex.agent.verify import DiagnosticView
from prismtex.errors import RootFileMissing
from prismtex.outline import Outline, build_outline

__all__ = [
    "ANSWER_OUTPUT",
    "EXCERPT_TOKENS",
    "GuidedProfile",
    "repair_message",
]

ANSWER_OUTPUT: Final = 1_024  # output an answer Step reserves (agent design §4.7)
EXCERPT_TOKENS: Final = 9_000  # the forced read of an answer is capped here (§5.2)
REPAIR_SHOWN: Final = 5  # new problems one Repair message shows

# Lines and caps of the parts of a rewrite Step, in estimated tokens (agent design §5.2).
_BEFORE_LINES: Final = 12
_AFTER_LINES: Final = 8
_CONTEXT_CAP: Final = 400  # each of <before> and <after>; 800 together
_OUTLINE_CAP: Final = 600
_DIAGNOSTICS_CAP: Final = 300
_DIAGNOSTICS_SHOWN: Final = 3
_NEAR_LINES: Final = 20  # Baseline problems this close to a Region are shown with it
_MEMORY_CAP: Final = 400
_BIB_KEYS_CAP: Final = 600
_EXCERPT_LINE_CHARS: Final = 100  # a problem line quoted in a Repair message is cut here

_COMMANDS: Final = {
    -1: "part",
    0: "chapter",
    1: "section",
    2: "subsection",
    3: "subsubsection",
    4: "paragraph",
    5: "subparagraph",
}


@dataclass
class _Target:
    """One Region of the Turn: its first message, and where its text is staged now."""

    index: int
    region: Region  # as located, in the Turn's start text
    text: str  # the Region's text in its first message
    frame: Frame
    prompt: Message  # the first message, sent again unchanged in Repair rounds
    span: tuple[int, int] | None = None  # its lines in the staged text, once staged
    reply: Message | None = None  # the reply whose text was staged
    prose: str = ""
    cite: tuple[str, ...] = ()  # keys the new text must cite (the cite recipe)
    retitle: bool = False  # a heading line: only the title of the reply is used (rename)


@dataclass(frozen=True)
class _Accepted:
    """A reply that passed the checks: what to stage, and the message it came in."""

    check: RewriteCheck
    reply: Message


@dataclass(frozen=True)
class _Split:
    """A Region whose reply was cut off at the cap, split in two to try again."""

    pieces: tuple[Region, ...]


@dataclass(frozen=True)
class _Refused:
    """The Provider refused the Step."""


_REFUSED: Final = _Refused()


@dataclass
class _Facts:
    """What the checks of one pass read from the staged state."""

    known_keys: frozenset[str]
    loaded: frozenset[str]
    root: str | None
    root_text: str | None
    commands: frozenset[str]


class GuidedProfile:
    """The guided run of one Turn (agent design §4.3)."""

    name: ClassVar[ProfileName] = "guided"

    def __init__(self) -> None:
        self._started = False
        self._plan: Plan | None = None
        self._system = ""
        self._targets: list[_Target] = []
        self._seen: dict[str, str] = {}  # staged text per path after this Profile's writes
        self._refusal: str | None = None
        self._trimmed_noticed = False
        self._commands: frozenset[str] | None = None
        self._diagnostics: tuple[DiagnosticView, ...] = ()  # the Baseline's, in staged lines
        self._told: list[str] = []  # the host's sentences for the reply (recipes)
        self.new_keys: set[str] = set()  # bibliography keys this Turn adds

    @property
    def plan(self) -> Plan | None:
        """The Plan the Turn located, once it has run."""
        return self._plan

    @property
    def refusal_category(self) -> str | None:
        """The Provider's refusal category when a run ended with `stop="refused"`."""
        return self._refusal

    async def run(self, scope: TurnScope, feedback: RepairFeedback | None) -> ProfileResult:
        if feedback is not None:
            return await self._repair(scope, feedback)
        if self._started:
            return ProfileResult(self.reply(), "idle", True)
        self._started = True
        return await self._first(scope)

    # -- what recipes use (`recipes.Rewriter`) ----------------------------------------

    def tell(self, sentence: str) -> None:
        """Add a sentence of the host's to the Turn's reply."""
        if sentence and sentence not in self._told:
            self._told.append(sentence)

    def reply(self) -> str:
        """The Turn's reply: each target's prose, then the host's sentences."""
        return "\n".join(dict.fromkeys([*(t.prose for t in self._targets if t.prose), *self._told]))

    def refused(self, category: str | None) -> None:
        """Record the category of a refused Step."""
        self._refusal = category

    # -- the first run ---------------------------------------------------------------

    async def _first(self, scope: TurnScope) -> ProfileResult:
        staging = scope.staging
        request = scope.request
        outline = _outline(scope)
        diagnostics = _in_staged_lines(staging, scope.diagnostics)
        editor = request.editor
        selected = editor is not None and editor.selection is not None
        if (
            not diagnostics
            and scope.baseline is not None
            and not selected
            and is_compile_fix(request.message)
        ):
            diagnostics = _in_staged_lines(staging, await scope.baseline())
        found = locate(
            staging,
            outline,
            request,
            scope.memory,
            diagnostics,
            chars_per_token=scope.context.estimator.chars_per_token,
        )
        if isinstance(found, NeedsRouter):
            routed = await self._ask_router(scope, found, outline)
            if isinstance(routed, ProfileResult):
                return routed  # the Provider refused the router Step
            plan = routed
        else:
            plan = found
        scope.emit(
            DecisionRecord(
                kind="locate",
                choice=plan.rule,
                detail={
                    "action": plan.action,
                    "targets": [
                        {"path": r.path, "lines": [r.start_line, r.end_line], "kind": r.kind}
                        for r in plan.targets
                    ],
                },
            )
        )
        self._plan = plan
        for code, message in plan.notices:
            scope.emit(NoticeEvent(code=code, message=message))
        if plan.action not in ("answer", "clarify"):
            scope.prime_baseline()
        if scope.enter is not None:
            scope.enter("working")
        if plan.action == "clarify":
            return ProfileResult(plan.question or CLARIFY_QUESTION, "clarify", True)
        if plan.action == "answer":
            return await self._answer(scope, plan, outline)
        self._diagnostics = tuple(diagnostics)
        result = await run_recipe(plan, scope, self)
        if result is not None:
            return result
        return await self.rewrite(scope, plan)

    async def _ask_router(
        self, scope: TurnScope, needs: NeedsRouter, outline: Outline
    ) -> Plan | ProfileResult:
        """Locate rule 8: one `route` Step chooses among the numbered candidates."""
        scope.emit(
            DecisionRecord(
                kind="locate", choice="router", detail={"candidates": len(needs.candidates)}
            )
        )
        if not needs.candidates or _steps_left(scope) < 1:
            return Plan("clarify", (), "8", question=CLARIFY_QUESTION)
        system = scope.context.system("guided", scope.spec, prompt="router")
        call = router_call(needs.candidates, scope.request.message, system)
        result = await scope.steps.run(call, kind="route")
        if result.stop == "refusal":
            self._refusal = result.refusal_category
            return ProfileResult(result.text.strip(), "refused", True)
        route = parse_route(result.text, needs.candidates)
        return place_route(
            scope.staging,
            outline,
            scope.request,
            route,
            chars_per_token=scope.context.estimator.chars_per_token,
        )

    async def rewrite(
        self, scope: TurnScope, plan: Plan, *, cite: Sequence[str] = (), retitle: bool = False
    ) -> ProfileResult:
        """One draft Step per target of `plan`, in document order, then staging (steps 4 and 5).

        `cite`: keys the new text must cite (the cite recipe), shown as
        `<cite_key>`; text that leaves one out is re-asked once. `retitle`:
        each target is a heading line, and only the title in the reply is
        put into it (the rename recipe).
        """
        outline = _outline(scope)
        self.new_keys.update(cite)
        self._system = scope.context.system("guided", scope.spec)
        facts = self._facts(scope)
        queue = [
            self._target(
                scope, i, region, outline, self._diagnostics, cite=tuple(cite), retitle=retitle
            )
            for i, region in enumerate(plan.targets)
        ]
        self._targets = list(queue)
        accepted: list[tuple[_Target, _Accepted]] = []
        refused = False
        while queue:
            target = queue.pop(0)
            if _steps_left(scope) < 1:
                _left_for_later(scope, [target, *queue])
                break
            outcome = await self._draft(
                scope, target, [target.prompt], facts, waiting=len(queue), first=True
            )
            if outcome is _REFUSED:
                refused = True
                break
            if isinstance(outcome, _Split):
                pieces = [
                    self._target(scope, len(self._targets) + k, piece, outline, self._diagnostics)
                    for k, piece in enumerate(outcome.pieces)
                ]
                self._targets.extend(pieces)
                queue[:0] = pieces
            elif isinstance(outcome, _Accepted):
                accepted.append((target, outcome))
        self._stage(scope, accepted)
        return ProfileResult(self.reply(), "refused" if refused else "idle", True)

    # -- one target ------------------------------------------------------------------

    def _target(
        self,
        scope: TurnScope,
        index: int,
        region: Region,
        outline: Outline,
        diagnostics: Sequence[DiagnosticView],
        *,
        cite: tuple[str, ...] = (),
        retitle: bool = False,
    ) -> _Target:
        """The first message of a Region's Step, packed within the budget (agent design §5.2)."""
        context = scope.context
        staging = scope.staging
        text = region_text(staging, region)
        frame = Frame.for_region(
            text, max_output=rewrite_output(context.estimator.estimate(text, messages=0))
        )
        lines = _file_lines(staging, region.path)
        parts = [
            _outline_part(outline, region, context),
            _diagnostics_part(diagnostics, region, context),
            *_around_parts(lines, region, context),
            region_part(region, text),
            _focus_part(region),
            self._bib_keys_part(scope, region, text, context),
            cite_key_part(cite),
            context.memory_part(scope.memory, profile="guided", cap=_MEMORY_CAP),
            markers_part(frame),
            context.request_part(scope.request.message),
        ]
        kept = [part for part in parts if part is not None]
        budget = TokenBudget.for_spec(scope.spec, frame.max_output)
        fixed = context.estimate(ModelCall(self._system, ()))
        packed = context.pack(kept, budget, fixed=fixed)
        if packed.trimmed and not self._trimmed_noticed:
            self._trimmed_noticed = True
            scope.emit(
                NoticeEvent(
                    code="prompt_trimmed",
                    message="Some context was shortened or left out to fit the model: "
                    + ", ".join(packed.trimmed)
                    + ".",
                )
            )
        scope.emit(
            DecisionRecord(
                kind="context",
                choice="packed",
                detail={
                    "region": index,
                    "parts": dict(packed.parts),
                    "trimmed": list(packed.trimmed),
                },
            )
        )
        sent = [replace(p, text=packed.texts[p.key]) for p in kept if p.key in packed.texts]
        call = render_rewrite(region, sent, frame, self._system)
        return _Target(index, region, text, frame, call.messages[0], cite=cite, retitle=retitle)

    async def _draft(
        self,
        scope: TurnScope,
        target: _Target,
        messages: list[Message],
        facts: _Facts,
        *,
        waiting: int,
        first: bool,
    ) -> _Accepted | _Split | _Refused | None:
        """Steps for one target until its reply passes the checks, or it is left out.

        `waiting` targets still need their first Step, so a re-ask runs only
        while the Step budget keeps one for each of them.
        """
        frame = target.frame
        max_output = frame.max_output
        reasked = raised = False
        current = target.text if target.span is None else _span_text(scope.staging, target)
        while True:
            result, parsed = await self._attempt(scope, target, messages, max_output)
            if result.stop == "refusal":
                self._refusal = result.refusal_category
                return _REFUSED
            spare = _steps_left(scope) > waiting
            if isinstance(parsed, Truncated):
                if max_output < MAX_REWRITE_OUTPUT and not raised and spare:
                    raised, max_output = True, MAX_REWRITE_OUTPUT
                    continue
                # A cite target stays whole: the citation must land in one Step's text.
                pieces = (
                    _halves(scope.staging, target.region) if first and not target.cite else None
                )
                if pieces is not None:
                    scope.emit(
                        NoticeEvent(
                            code="region_split",
                            message=f"The new text for {target.region.label} did not fit the "
                            "output limit, so the region is rewritten in two parts.",
                        )
                    )
                    return _Split(pieces)
                _left_out(scope, target, "was cut off at the output limit")
                return None
            if isinstance(parsed, Malformed):
                if not reasked and spare:
                    reasked = True
                    messages = [*messages, result.message, _user(malformed_reask(frame))]
                    continue
                _left_out(scope, target, "could not be read")
                return None
            if isinstance(parsed, Answer):
                target.prose = parsed.prose
                return None
            new_text: str | None = parsed.text
            if target.retitle:  # only the title is the model's; the line stays the host's
                title = heading_title(parsed.text)
                new_text = renamed_heading(current, title) if title is not None else None
            if new_text is None:
                if not reasked and spare:
                    reasked = True
                    messages = [*messages, result.message, _user(malformed_reask(frame))]
                    continue
                _left_out(scope, target, "could not be read")
                return None
            check = check_rewrite(
                current,
                new_text,
                in_preamble=_in_preamble(facts, target),
                known_keys=facts.known_keys | frozenset(self.new_keys),
                loaded=facts.loaded,
                path=target.region.path,
                commands=facts.commands,
            )
            reask = check.reask
            if reask is None and target.cite:
                cited = set(cite_keys(check.text))
                missing = [key for key in target.cite if key not in cited]
                if missing:
                    reask = missing_cite_reask(missing)
            if reask is not None:
                if not reasked and spare:
                    reasked = True
                    messages = [*messages, result.message, _user(reask)]
                    continue
                _left_out(scope, target, "failed a check: " + reask.split(". ")[0])
                return None
            target.prose = parsed.prose
            if check.unchanged:
                return None
            return _Accepted(check, result.message)

    async def _attempt(
        self, scope: TurnScope, target: _Target, messages: Sequence[Message], max_output: int
    ) -> tuple[StepResult, Rewrite | Answer | Malformed | Truncated]:
        """One draft Step: `region`, then its stream, then the parsed reply."""
        region = target.region
        start, end = target.span or (region.start_line, region.end_line)
        scope.emit(
            RegionEvent(
                index=target.index,
                path=region.path,
                start_line=start,
                end_line=end,
                kind=region.kind,
                label=region.label,
            )
        )
        parser = RewriteParser(target.frame)

        def sink(delta: str) -> str | None:
            prose: list[str] = []
            for item in parser.feed(delta):
                if isinstance(item, BlockText):
                    scope.emit(RewriteDeltaEvent(index=target.index, delta=item.text))
                else:
                    prose.append(item.text)
            return "".join(prose) or None

        call = ModelCall(self._system, tuple(messages), (), max_output_tokens=max_output)
        result = await scope.steps.run(call, kind="draft", sink=sink)
        return result, parser.finish(result.stop)

    # -- staging ---------------------------------------------------------------------

    def _stage(self, scope: TurnScope, accepted: Sequence[tuple[_Target, _Accepted]]) -> None:
        """Stage the first pass: bottom-up within each file, then the host's packages."""
        staging = scope.staging
        by_path: dict[str, list[tuple[_Target, _Accepted]]] = {}
        for target, done in accepted:
            by_path.setdefault(target.region.path, []).append((target, done))
        packages: list[tuple[str, str]] = []
        for path, items in by_path.items():
            items.sort(key=lambda item: item[0].region.start_line, reverse=True)
            try:
                text = staging.read(path).text
            except ToolError:
                continue
            placed: list[tuple[_Target, _Accepted, int, tuple[int, int]]] = []
            floor: int | None = None
            for target, done in items:
                region = target.region
                if floor is not None and region.end_line >= floor:
                    continue  # overlaps a Region staged already
                new, pads = done.check.text, (0, 0)
                if region.insertion:
                    new, pads = _set_off(text, region, new)
                applied = replace_lines(text, region.start_line, region.end_line, new)
                text = applied.text
                placed.append((target, done, applied.end_line - applied.start_line + 1, pads))
                floor = region.start_line
            if not self._write(scope, path, text, by="model"):
                continue
            shift = 0
            for target, done, count, (before, after) in sorted(
                placed, key=lambda p: p[0].region.start_line
            ):
                start = target.region.start_line + shift
                target.span = (start + before, start + count - 1 - after)  # without the blanks
                target.reply = done.reply
                old = target.region.end_line - target.region.start_line + 1
                shift += count - old
                self._notes(staging, target, done.check)
                packages.extend(done.check.packages)
        self._ensure_packages(scope, packages)

    def _stage_one(self, scope: TurnScope, target: _Target, done: _Accepted) -> None:
        """Stage a Repair round's text over the target's span, moving the spans after it."""
        assert target.span is not None
        path = target.region.path
        try:
            text = scope.staging.read(path).text
        except ToolError:
            return
        start, end = target.span
        new = done.check.text
        if target.region.insertion:  # the blank lines around it are staged already
            new = "\n".join(_trimmed(new.split("\n")))
        applied = replace_lines(text, start, end, new)
        if not self._write(scope, path, applied.text, by="model"):
            return
        count = applied.end_line - applied.start_line + 1
        self._shift(path, end, count - (end - start + 1), skip=target)
        target.span = (start, start + count - 1)
        target.reply = done.reply
        self._notes(scope.staging, target, done.check)
        self._ensure_packages(scope, done.check.packages)

    def _write(
        self, scope: TurnScope, path: str, text: str, *, by: Literal["model", "host"]
    ) -> bool:
        try:
            scope.staging.write(path, text, by=by)
        except ToolError as exc:
            scope.emit(
                NoticeEvent(
                    code="malformed_reply",
                    message=f"The new text for {path} could not be used: {exc.message}",
                )
            )
            return False
        self._seen[path] = scope.staging.read(path).text
        return True

    def _notes(self, staging: Staging, target: _Target, check: RewriteCheck) -> None:
        assert target.span is not None
        for note in check.notes:
            line = target.span[0] + note.line - 1 if note.line is not None else None
            staging.note(replace(note, path=target.region.path, line=line))

    def _ensure_packages(self, scope: TurnScope, packages: Sequence[tuple[str, str]]) -> None:
        """`ensure_package` in the Root file for each package, as host Hunks."""
        root = scope.staging.base.root_file
        wanted = dict(reversed(list(packages)))  # the first options given for a name win
        if root is None or not wanted:
            return
        for name in dict.fromkeys(name for name, _ in packages):
            try:
                text = scope.staging.read(root).text
                edit = ensure_package(text, name, wanted[name], root_file=root)
            except (ToolError, ValueError):
                continue
            if edit is None or not edit.lines:
                continue
            if self._write(scope, root, apply_edits(text, [edit]), by="host"):
                self._shift(root, edit.after_line, len(edit.lines))

    def _shift(self, path: str, after: int, count: int, *, skip: _Target | None = None) -> None:
        """Move the spans in `path` that start after line `after` by `count` lines."""
        if not count:
            return
        for target in self._targets:
            if target is skip or target.span is None or target.region.path != path:
                continue
            start, end = target.span
            if start > after:
                target.span = (start + count, end + count)

    # -- Repair rounds (agent design §4.3 step 9) ------------------------------------

    async def _repair(self, scope: TurnScope, feedback: RepairFeedback) -> ProfileResult:
        staged = [t for t in self._targets if t.span is not None and t.reply is not None]
        if not staged:
            return ProfileResult(self.reply(), "idle", True)
        self._remap(scope.staging)
        outline = _outline(scope)
        routed = _route(feedback.new, staged, outline)
        facts = self._facts(scope)
        order = [t for t in staged if t.index in routed]
        for position, target in enumerate(order):
            if _steps_left(scope) < 1:
                break
            assert target.span is not None and target.reply is not None
            message = repair_message(
                routed[target.index],
                path=target.region.path,
                span=target.span,
                frame=target.frame,
                lines=_file_lines(scope.staging, target.region.path),
            )
            outcome = await self._draft(
                scope,
                target,
                [target.prompt, target.reply, _user(message)],
                facts,
                waiting=len(order) - position - 1,
                first=False,
            )
            if outcome is _REFUSED:
                return ProfileResult(self.reply(), "refused", True)
            if isinstance(outcome, _Accepted):
                self._stage_one(scope, target, outcome)
        return ProfileResult(self.reply(), "idle", True)

    def _remap(self, staging: Staging) -> None:
        """Follow host repairs made since this Profile's last write (packages, wrappers)."""
        for path, seen in list(self._seen.items()):
            try:
                now = staging.read(path).text
            except ToolError:
                continue
            if now == seen:
                continue
            mapped = line_mapper(seen, now)
            for target in self._targets:
                if target.span is not None and target.region.path == path:
                    start, end = target.span
                    if start <= end:
                        moved = mapped(start)
                    else:  # an insertion point: follow the line it comes after
                        moved = mapped(end) + 1 if end >= 1 else 1
                    target.span = (moved, moved + (end - start))
            self._seen[path] = now

    # -- answers ---------------------------------------------------------------------

    async def _answer(self, scope: TurnScope, plan: Plan, outline: Outline) -> ProfileResult:
        context = scope.context
        system = context.system("guided", scope.spec, prompt="guided_answer")
        first = plan.targets[0] if plan.targets else None
        parts = [
            _outline_part(outline, first, context) if first is not None else None,
            _diagnostics_part(_in_staged_lines(scope.staging, scope.diagnostics), None, context),
            context.memory_part(scope.memory, profile="guided", cap=_MEMORY_CAP),
            _excerpt_part(scope.staging, plan.targets, context),
            context.request_part(scope.request.message),
        ]
        kept = [part for part in parts if part is not None]
        budget = TokenBudget.for_spec(scope.spec, ANSWER_OUTPUT)
        packed = context.pack(kept, budget, fixed=context.estimate(ModelCall(system, ())))
        call = ModelCall(
            system,
            (Message("user", (TextBlock(packed.text),)),),
            (),
            max_output_tokens=ANSWER_OUTPUT,
        )
        result = await scope.steps.run(call, kind="reply")
        if result.stop == "refusal":
            self._refusal = result.refusal_category
            return ProfileResult(result.text.strip(), "refused", False)
        return ProfileResult(result.text.strip(), "idle", False)

    # -- helpers -----------------------------------------------------------------------

    def _facts(self, scope: TurnScope) -> _Facts:
        staging = scope.staging
        if self._commands is None:
            texts: list[str] = []
            for path in staging.paths():
                if path.lower().endswith(".tex"):
                    try:
                        texts.append(staging.read(path).text)
                    except ToolError:
                        continue
            self._commands = known_commands(texts)
        outline = _outline(scope)
        keys = known_bib_keys(staging, outline)
        root = staging.base.root_file
        root_text: str | None = None
        if root is not None:
            try:
                root_text = staging.read(root).text
            except ToolError:
                root_text = None
        return _Facts(keys, outline.packages, root, root_text, self._commands)

    def _bib_keys_part(
        self, scope: TurnScope, region: Region, text: str, context: ContextAssembler
    ) -> Part | None:
        """`<bib_keys>` for a citation request, or a Region that cites."""
        plan = self._plan
        if not (plan is not None and plan.action == "cite") and not cite_keys(text):
            return None
        keys = sorted(self._facts(scope).known_keys | self.new_keys)
        renderings: list[str] = []
        for limit in (len(keys), 120, 40):
            shown = keys[:limit]
            more = len(keys) - len(shown)
            body = ", ".join(shown) if shown else "(none)"
            if more:
                body += f", and {more} more"
            renderings.append(f"<bib_keys>\n{body}\n</bib_keys>")
        return _fitting("bib_keys", list(dict.fromkeys(renderings)), context, _BIB_KEYS_CAP)


# -- the Repair message ------------------------------------------------------------------


def repair_message(
    problems: Sequence[DiagnosticView],
    *,
    path: str,
    span: tuple[int, int],
    frame: Frame,
    lines: Sequence[str],
) -> str:
    """The short message of a guided Repair round (agent design §4.3 step 9).

    "Your new text causes this compile error:", then each problem as
    "region line N: message" (or "file line N" outside the Region) with its
    line quoted after "  > ", then "Reply with the corrected complete region in
    the same <<<REPLACEMENT ... REPLACEMENT>>> form." Warnings make it say
    "problem"; at most five problems are shown.
    """
    count = len(problems)
    noun = "error" if all(d.severity == "error" for d in problems) else "problem"
    if count == 1:
        head = f"Your new text causes this compile {noun}:"
    else:
        head = f"Your new text causes these {count} compile {noun}s:"
    out = [head]
    start, end = span
    for d in problems[:REPAIR_SHOWN]:
        message = " ".join(d.message.split())
        quoted: str | None = d.excerpt
        if d.file == path and d.line is not None and start <= d.line <= max(start, end):
            out.append(f"region line {d.line - start + 1}: {message}")
        elif d.file is not None and d.line is not None:
            out.append(f"{d.file} line {d.line}: {message}")
        else:
            out.append(message)
        if d.file == path and d.line is not None and 1 <= d.line <= len(lines):
            quoted = lines[d.line - 1]
        if quoted and quoted.strip():
            out.append(f"  > {_cut(quoted.strip())}")
    if count > REPAIR_SHOWN:
        out.append(f"[{count - REPAIR_SHOWN} more not shown.]")
    out.append(
        f"Reply with the corrected complete region in the same {frame.open} ... {frame.close} form."
    )
    return "\n".join(out)


def _cut(line: str) -> str:
    if len(line) <= _EXCERPT_LINE_CHARS:
        return line
    return line[: _EXCERPT_LINE_CHARS - 4].rstrip() + " ..."


def _route(
    problems: Sequence[DiagnosticView], staged: Sequence[_Target], outline: Outline
) -> dict[int, list[DiagnosticView]]:
    """Each problem to the target holding its line, else the nearest one before, else the first."""

    def position(target: _Target) -> int:
        assert target.span is not None
        return outline.order(target.region.path, target.span[0])

    routed: dict[int, list[DiagnosticView]] = {}
    for d in problems:
        chosen: _Target | None = None
        if d.file is not None and d.line is not None:
            for target in staged:
                assert target.span is not None
                start, end = target.span
                if target.region.path == d.file and start <= d.line <= max(start, end):
                    chosen = target
                    break
            if chosen is None:
                here = outline.order(d.file, d.line)
                before = [t for t in staged if position(t) <= here]
                if before:
                    chosen = max(before, key=position)
        if chosen is None:
            chosen = staged[0]
        routed.setdefault(chosen.index, []).append(d)
    return routed


# -- parts of a rewrite Step's message (agent design §5.2) -------------------------------


def _element(tag: str, body: str, **attrs: str) -> str:
    head = "".join(f' {name}="{value}"' for name, value in attrs.items())
    return f"<{tag}{head}>\n{body}\n</{tag}>"


def _fitting(key: str, renderings: Sequence[str], context: ContextAssembler, cap: int) -> Part:
    """A part whose first rendering within `cap` is its text, with the smaller ones as shrinks."""
    fits = [
        i
        for i, text in enumerate(renderings)
        if context.estimator.estimate(text, messages=0) <= cap
    ]
    first = fits[0] if fits else len(renderings) - 1
    rest = tuple(_constant(text) for text in renderings[first + 1 :])
    return Part(key, renderings[first], False, PRIORITY[key], rest)


def _constant(text: str) -> Callable[[], str]:
    return lambda: text


def _outline_part(
    outline: Outline, region: Region | None, context: ContextAssembler
) -> Part | None:
    """The headings of the Region's file, the one around it marked, and one line per other file."""
    if region is None:
        return None
    path = region.path
    own = [h for h in outline.headings if h.path == path]
    if not own:
        return None
    around = outline.section_at(
        path, max(1, region.start_line if not region.insertion else region.end_line)
    )
    lines = []
    for heading in own:
        command = _COMMANDS.get(heading.level, "section")
        mark = "  <- region" if heading == around else ""
        lines.append(f"L{heading.line}-L{heading.end_line} \\{command}{{{heading.title}}}{mark}")
    others: dict[str, int] = {}
    for heading in outline.headings:
        if heading.path != path:
            others[heading.path] = others.get(heading.path, 0) + 1
    extra = [f"{p}: {n} heading{'s' if n != 1 else ''}" for p, n in others.items()]
    marked = [line for line in lines if line.endswith("<- region")]
    renderings = [
        _element("outline", "\n".join([*lines, *extra]), file=path),
        _element("outline", "\n".join(lines), file=path),
    ]
    if marked:
        renderings.append(_element("outline", "\n".join(marked), file=path))
    return _fitting("outline", list(dict.fromkeys(renderings)), context, _OUTLINE_CAP)


def _diagnostics_part(
    diagnostics: Sequence[DiagnosticView], region: Region | None, context: ContextAssembler
) -> Part | None:
    """Baseline problems in or near the Region (any, for an answer), at most three."""
    near: list[DiagnosticView] = []
    for d in diagnostics:
        if region is not None:
            if d.file != region.path or d.line is None:
                continue
            if not region.start_line - _NEAR_LINES <= d.line <= region.end_line + _NEAR_LINES:
                continue
        near.append(d)
    near.sort(key=lambda d: {"error": 0, "warning": 1}.get(d.severity, 2))
    if not near:
        return None

    def line(d: DiagnosticView) -> str:
        where = f"{d.file}:{d.line}" if d.file and d.line else (d.file or "(no file)")
        return f"{where}: {d.severity}: {' '.join(d.message.split())}"

    head = "Known compile problems before this turn:"
    renderings = [
        _element("diagnostics", "\n".join([head, *(line(d) for d in near[:count])]))
        for count in (_DIAGNOSTICS_SHOWN, 1)
    ]
    return _fitting("diagnostics", list(dict.fromkeys(renderings)), context, _DIAGNOSTICS_CAP)


def _around_parts(lines: Sequence[str], region: Region, context: ContextAssembler) -> list[Part]:
    """`<before>` and `<after>`: 12 and 8 plain lines around the Region, fewer when long."""
    first = region.start_line  # the first line of the Region, or the one after the point
    last = region.end_line
    parts: list[Part] = []
    for key, sizes in (("before", (_BEFORE_LINES, 6, 3)), ("after", (_AFTER_LINES, 4, 2))):
        renderings: list[str] = []
        for size in sizes:
            if key == "before":
                a, b = max(1, first - size), first - 1
            else:
                a, b = last + 1, min(len(lines), last + size)
            if a > b:
                continue
            body = "\n".join(lines[a - 1 : b])
            renderings.append(_element(key, body, lines=f"{a}-{b}"))
        if renderings:
            parts.append(_fitting(key, list(dict.fromkeys(renderings)), context, _CONTEXT_CAP))
    return parts


def _focus_part(region: Region) -> Part | None:
    if region.focus is None:
        return None
    return Part("focus", _element("focus", region.focus), False, PRIORITY["focus"])


def _excerpt_part(
    staging: Staging, regions: Sequence[Region], context: ContextAssembler
) -> Part | None:
    """The forced read as plain lines, each span under its file and line numbers."""
    views: list[str] = []
    for region in regions:
        text = region_text(staging, region)
        if text:
            views.append(f"{region.path} lines {region.start_line}-{region.end_line}:\n{text}")
    if not views:
        return None
    body = "\n\n".join(views)
    renderings = [
        _element("excerpt", _cut_to(body, cap, context))
        for cap in (EXCERPT_TOKENS, EXCERPT_TOKENS // 2, EXCERPT_TOKENS // 4)
    ]
    return _fitting("excerpt", list(dict.fromkeys(renderings)), context, EXCERPT_TOKENS)


def _cut_to(body: str, cap: int, context: ContextAssembler) -> str:
    if context.estimator.estimate(body, messages=0) <= cap:
        return body
    note = f"[The excerpt was cut at about {cap:,} tokens.]"
    room = math.floor(cap * context.estimator.chars_per_token) - len(note) - 8
    cut = body.rfind("\n", 0, room)
    return body[: cut if cut > 0 else room] + "\n" + note


# -- small helpers -------------------------------------------------------------------------


def _user(text: str) -> Message:
    return Message("user", (TextBlock(text),))


def _steps_left(scope: TurnScope) -> int:
    return scope.steps.remaining().steps


def _outline(scope: TurnScope) -> Outline:
    try:
        return scope.outline()
    except RootFileMissing:
        staging = scope.staging
        return build_outline(lambda p: staging.read(p).text, staging.paths(), "main.tex")


def _file_lines(staging: Staging, path: str) -> list[str]:
    try:
        text = staging.read(path).text
    except ToolError:
        return []
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def _span_text(staging: Staging, target: _Target) -> str:
    assert target.span is not None
    start, end = target.span
    return "\n".join(_file_lines(staging, target.region.path)[start - 1 : end])


def _in_preamble(facts: _Facts, target: _Target) -> bool:
    if facts.root is None or facts.root_text is None or target.region.path != facts.root:
        return False
    start = target.span[0] if target.span is not None else target.region.start_line
    return in_preamble(facts.root_text, start)


def _in_staged_lines(
    staging: Staging, diagnostics: Sequence[DiagnosticView]
) -> tuple[DiagnosticView, ...]:
    """Baseline Diagnostics with their lines moved from the base text to the staged text."""
    out: list[DiagnosticView] = []
    for d in diagnostics:
        base = staging.base.files.get(d.file) if d.file is not None else None
        if base is None or d.line is None:
            out.append(d)
            continue
        try:
            text = staging.read(base.path).text
        except ToolError:
            out.append(d)
            continue
        out.append(replace(d, line=line_mapper(base.text, text)(d.line)))
    return tuple(out)


def _trimmed(lines: Sequence[str]) -> list[str]:
    """The lines without blank lines at either end."""
    first = next((i for i, line in enumerate(lines) if line.strip()), len(lines))
    last = next((i for i in range(len(lines) - 1, -1, -1) if lines[i].strip()), -1)
    return list(lines[first : last + 1])


def _set_off(text: str, region: Region, new: str) -> tuple[str, tuple[int, int]]:
    """Text for an insertion point, with one blank line against each text line beside it.

    Returns the text and how many blank lines it gained before and after.
    """
    body = _trimmed(new.split("\n"))
    if not body:
        return new, (0, 0)
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    above = lines[region.end_line - 1] if 1 <= region.end_line <= len(lines) else ""
    below = lines[region.start_line - 1] if 1 <= region.start_line <= len(lines) else ""
    before = 1 if above.strip() else 0
    after = 1 if below.strip() else 0
    return "\n".join([*([""] * before), *body, *([""] * after)]), (before, after)


def _halves(staging: Staging, region: Region) -> tuple[Region, ...] | None:
    """The Region in two parts at the blank line nearest its middle; None without one."""
    if region.insertion:
        return None
    lines = _file_lines(staging, region.path)
    blanks = [
        n
        for n in range(region.start_line + 1, region.end_line)
        if 1 <= n <= len(lines) and not lines[n - 1].strip()
    ]
    if not blanks:
        return None
    middle = (region.start_line + region.end_line) / 2
    cut = min(blanks, key=lambda n: abs(n - middle))
    first = (region.start_line, cut - 1)
    second = (cut + 1, region.end_line)
    while first[1] >= first[0] and not lines[first[1] - 1].strip():
        first = (first[0], first[1] - 1)
    while second[0] <= second[1] and not lines[second[0] - 1].strip():
        second = (second[0] + 1, second[1])
    if first[0] > first[1] or second[0] > second[1]:
        return None
    return tuple(
        replace(
            region, start_line=a, end_line=b, label=f"{region.label}, part {i} of 2", focus=None
        )
        for i, (a, b) in enumerate((first, second), start=1)
    )


def _left_out(scope: TurnScope, target: _Target, why: str) -> None:
    scope.emit(
        NoticeEvent(
            code="malformed_reply",
            message=f"The model's text for {target.region.label} {why}, so that part was "
            "left unchanged.",
        )
    )


def _left_for_later(scope: TurnScope, targets: Sequence[_Target]) -> None:
    first = targets[0].region
    scope.emit(
        NoticeEvent(
            code="continued_later",
            message=f"This turn ran out of steps before {first.label}. Ask again to continue "
            f"from {first.path} line {first.start_line}.",
        )
    )
