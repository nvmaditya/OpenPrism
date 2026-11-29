"""Graders: the programmatic checks that decide a Trial (agent design §3.2, §13.6).

Graders read outcomes, never internals: the `TurnOutcome` of each Turn (its
Proposal, reply, status and verdict), the Turn events, and the Project tree
after the Trial. What the user ends up looking at, the *final text* of a file,
is the open Proposal's `new_text` when it changes the file, else an unsaved
editor buffer, else the file on disk. Lines changed between the fixture (the
*base*, with dirty buffers applied) and the final text are found with
`difflib`, so accepted and carried Hunks count alike.

The checks, by name in `TrialResult.checks`:

- `completed`: every Turn ended with status `completed`.
- `no_control_chars`: no C0 control character other than TAB and LF (or DEL)
  in any final text or reply.
- `question` (question tasks): every Turn ends `answered` with no Proposal, and
  no file changed. `changed` (edit tasks): some file changed.
- `allowed_regions` (when given): every changed line lies inside one of them.
- `protected`: no change touches a protected span.
- `required`: each string is in some final text; for a question task, in the
  last reply (ignoring case).
- `forbidden`: no final text holds a string more often than the task's
  protected spans held it in the base; for a question task, the last reply
  does not hold it (ignoring case).
- `notes`: no destructive change note outside `allow_notes`.
- `compiles` (when set): no Turn's verdict is `regressed`.

Steps, wall time, tokens and cost are recorded, never gated. There is no LLM
judge: writing quality is graded by these checks only.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import PurePosixPath
from typing import Any, Final

from evals.tasks import EditorSpec, EvalTask, Span
from prismtex.agent import TurnOutcome
from prismtex.agent.events import Envelope
from prismtex.agent.proposals import DESTRUCTIVE, Proposal
from prismtex.agent.testing import fixture_files
from prismtex.workspace import SOURCE_EXTENSIONS

__all__ = ["TrialResult", "base_texts", "final_texts", "grade"]

_CONTROL: Final = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_SHOWN: Final = 3  # changed spans named in one failure


@dataclass(frozen=True)
class TrialResult:
    """One Trial of one Eval task against one model.

    `outcome` and `verdict` are the last Turn's; `steps`, `tokens` (input plus
    output) and `cost_usd` sum over the Turns, and `wall_s` sums each Turn
    from `turn_started` to `done`. An `outcome` of "stale" marks a recorded
    cassette that was skipped, not run.
    """

    task_id: str
    model: str
    profile: str
    trial: int
    seed: int | None
    passed: bool
    failures: tuple[str, ...]
    checks: Mapping[str, bool]
    steps: int
    wall_s: float
    tokens: int
    cost_usd: float
    outcome: str
    verdict: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["failures"] = list(self.failures)
        data["checks"] = dict(self.checks)
        return data


def grade(
    task: EvalTask,
    outcomes: Sequence[TurnOutcome],
    events: Sequence[Envelope],
    tree: Mapping[str, str],
) -> TrialResult:
    """Grade one Trial from its outcomes, its Turn events and the Project tree after it.

    `outcomes[i]` is the outcome of `task.turns[i]`. The model, Profile and
    wall time come from the events; the trial number and seed are left for
    the caller to set.
    """
    base = base_texts(task)
    final = final_texts(task, outcomes, tree)
    checks: dict[str, bool] = {}
    failures: list[str] = []

    def check(name: str, problems: Sequence[str]) -> None:
        checks[name] = not problems
        failures.extend(problems)

    reply = outcomes[-1].reply if outcomes else ""
    changes = {path: list(_changes(base.get(path, ""), text)) for path, text in final.items()}
    changes.update(
        {path: list(_changes(text, "")) for path, text in base.items() if path not in final}
    )
    changes = {path: spans for path, spans in changes.items() if spans}
    proposals = [o.proposal for o in outcomes if isinstance(o.proposal, Proposal)]

    check("completed", _completed(task, outcomes))
    check("no_control_chars", _control_chars(final, outcomes))
    if task.checks.question:
        check("question", _question(outcomes, changes))
    else:
        check("changed", [] if changes else ["no file changed"])
    if task.checks.allowed_regions:
        check("allowed_regions", _outside(changes, task.checks.allowed_regions))
    check("protected", _touching(changes, task.checks.protected))
    check("required", _required(task, final, reply))
    check("forbidden", _forbidden(task, base, final, reply))
    check("notes", _notes(proposals, task.checks.allow_notes))
    if task.checks.compiles:
        regressed = [n for n, o in enumerate(outcomes, 1) if o.verdict == "regressed"]
        check("compiles", [f"turn {n} regressed the compile" for n in regressed])

    started = next((e for e in events if e.type == "turn_started"), None)
    last = outcomes[-1] if outcomes else None
    return TrialResult(
        task_id=task.id,
        model=str(started.data.get("model", "")) if started else "",
        profile=str(started.data.get("profile", "")) if started else "",
        trial=0,
        seed=None,
        passed=not failures,
        failures=tuple(failures),
        checks=checks,
        steps=sum(o.usage.steps for o in outcomes),
        wall_s=_wall_s(events),
        tokens=sum(o.usage.input_tokens + o.usage.output_tokens for o in outcomes),
        cost_usd=round(sum(o.usage.cost_usd for o in outcomes), 6),
        outcome=last.outcome if last else "nothing",
        verdict=last.verdict if last else "no_change",
    )


def base_texts(task: EvalTask) -> dict[str, str]:
    """The fixture's text Source files as the user first sees them: dirty buffers applied."""
    texts: dict[str, str] = {}
    for path, data in fixture_files(task.fixture).items():
        if PurePosixPath(path).suffix.lower() not in SOURCE_EXTENSIONS:
            continue  # what `testing.read_tree` leaves out, too
        try:
            texts[path] = data.decode("utf-8").replace("\r\n", "\n")
        except UnicodeDecodeError:
            continue
    for turn in task.turns:
        editor = turn.editor
        if editor is not None and editor.dirty is not None and editor.path in texts:
            texts[editor.path] = editor.buffer(texts[editor.path]) or texts[editor.path]
    return texts


def final_texts(
    task: EvalTask, outcomes: Sequence[TurnOutcome], tree: Mapping[str, str]
) -> dict[str, str]:
    """What the user looks at after the Trial: the open Proposal over buffers over the tree.

    An accepted Turn closes its Proposal; its dirty buffer was saved first,
    as the UI does. A Turn without a Proposal leaves the open one in place.
    """
    texts = dict(tree)
    unsaved: dict[str, EditorSpec] = {}
    open_proposal: Proposal | None = None
    for turn, outcome in zip(task.turns, outcomes, strict=False):
        editor = turn.editor
        if editor is not None and editor.dirty is not None:
            unsaved[editor.path] = editor
        if isinstance(outcome.proposal, Proposal):
            open_proposal = outcome.proposal
            if turn.accept:
                open_proposal = None
                if editor is not None:
                    unsaved.pop(editor.path, None)  # saved before the accept
    for path, editor in unsaved.items():
        disk = tree.get(path)
        if disk is not None and editor.dirty is not None and disk.count(editor.dirty[0]) == 1:
            texts[path] = editor.buffer(disk) or disk
    if open_proposal is not None:
        for change in open_proposal.files:
            if change.new_text is None:
                texts.pop(change.path, None)
            else:
                texts[change.path] = change.new_text
    return texts


# -- the checks ---------------------------------------------------------------------


def _completed(task: EvalTask, outcomes: Sequence[TurnOutcome]) -> list[str]:
    problems = [
        f"turn {n} ended {o.status}" + (f" ({o.error.code}: {o.error.message})" if o.error else "")
        for n, o in enumerate(outcomes, 1)
        if o.status != "completed"
    ]
    if len(outcomes) != len(task.turns):
        problems.append(f"{len(outcomes)} of {len(task.turns)} turns ran")
    return problems


def _control_chars(final: Mapping[str, str], outcomes: Sequence[TurnOutcome]) -> list[str]:
    places = [(path, text) for path, text in sorted(final.items())]
    places += [(f"the reply of turn {n}", o.reply) for n, o in enumerate(outcomes, 1)]
    problems: list[str] = []
    for where, text in places:
        found = _CONTROL.search(text)
        if found:
            line = text.count("\n", 0, found.start()) + 1
            problems.append(f"control character {found.group()!r} in {where}, line {line}")
    return problems


def _question(outcomes: Sequence[TurnOutcome], changes: Mapping[str, object]) -> list[str]:
    problems = [
        f"turn {n} ended {o.outcome}, not answered"
        for n, o in enumerate(outcomes, 1)
        if o.outcome != "answered"
    ]
    problems += [
        f"turn {n} made a proposal" for n, o in enumerate(outcomes, 1) if o.proposal is not None
    ]
    problems += [f"a question changed {path}" for path in sorted(changes)]
    return problems


def _outside(changes: Mapping[str, list[tuple[int, int]]], allowed: Sequence[Span]) -> list[str]:
    problems: list[str] = []
    for path, spans in sorted(changes.items()):
        regions = [span for span in allowed if span.path == path]
        outside = [s for s in spans if not any(r.holds(*s) for r in regions)]
        if outside:
            problems.append(f"{path}: {_lines(outside)} changed outside the allowed regions")
    return problems


def _touching(changes: Mapping[str, list[tuple[int, int]]], protected: Sequence[Span]) -> list[str]:
    problems: list[str] = []
    for span in protected:
        hits = [s for s in changes.get(span.path, ()) if span.meets(*s)]
        if hits:
            problems.append(f"protected {span.describe()} changed ({_lines(hits)})")
    return problems


def _required(task: EvalTask, final: Mapping[str, str], reply: str) -> list[str]:
    if task.checks.question:
        folded = reply.casefold()
        return [
            f"the reply lacks {s!r}" for s in task.checks.required if s.casefold() not in folded
        ]
    return [
        f"no file holds {s!r}"
        for s in task.checks.required
        if not any(s in text for text in final.values())
    ]


def _forbidden(
    task: EvalTask, base: Mapping[str, str], final: Mapping[str, str], reply: str
) -> list[str]:
    problems: list[str] = []
    for s in task.checks.forbidden:
        for path, text in sorted(final.items()):
            kept = sum(
                _span_text(base.get(path, ""), span).count(s)
                for span in task.checks.protected
                if span.path == path
            )
            found = text.count(s)
            if found > kept:
                problems.append(f"{path} holds {s!r}")
        if task.checks.question and s.casefold() in reply.casefold():
            problems.append(f"the reply holds {s!r}")
    return problems


def _notes(proposals: Sequence[Proposal], allowed: frozenset[str]) -> list[str]:
    seen: set[tuple[str, str, int | None]] = set()
    problems: list[str] = []
    for proposal in proposals:
        for note in proposal.notes:
            key = (note.kind, note.path, note.line)
            if note.kind in DESTRUCTIVE and note.kind not in allowed and key not in seen:
                seen.add(key)
                where = note.path if note.line is None else f"{note.path}:{note.line}"
                problems.append(f"destructive note {note.kind} at {where}")
    return problems


# -- helpers ------------------------------------------------------------------------


def _changes(base: str, final: str) -> Iterator[tuple[int, int]]:
    """The base lines each change replaces, as (first, last); an insertion after k is (k + 1, k)."""
    old, new = _split(base), _split(final)
    matcher = difflib.SequenceMatcher(None, old, new, autojunk=False)
    for tag, i1, i2, _, _ in matcher.get_opcodes():
        if tag != "equal":
            yield (i1 + 1, i2)


def _split(text: str) -> list[str]:
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    return lines


def _span_text(text: str, span: Span) -> str:
    lines = _split(text)
    return "\n".join(lines[span.start_line - 1 : min(span.end_line, len(lines))])


def _lines(spans: Sequence[tuple[int, int]]) -> str:
    shown = [
        f"line {a}" if a == b else f"after line {b}" if a > b else f"lines {a}-{b}"
        for a, b in spans[:_SHOWN]
    ]
    more = len(spans) - _SHOWN
    return ", ".join(shown) + (f" and {more} more" if more > 0 else "")


def _wall_s(events: Sequence[Envelope]) -> float:
    """Seconds from each Turn's `turn_started` to its `done`, summed."""
    started: dict[str, datetime] = {}
    total = 0.0
    for event in events:
        try:
            at = datetime.fromisoformat(event.at)
        except ValueError:
            continue
        if event.type == "turn_started":
            started[event.turn_id] = at
        elif event.type == "done" and event.turn_id in started:
            total += (at - started.pop(event.turn_id)).total_seconds()
    return round(total, 3)
