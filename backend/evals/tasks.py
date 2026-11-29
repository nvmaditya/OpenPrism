r"""Eval tasks: a fixture Project, the Turns of a request, and the checks (agent design §13.6).

Each task is one TOML file in `tasks/`, read with `tomllib`:

```toml
id = "sel_concise"                    # the file name without ".toml"
fixture = "three_paragraph_intro"     # a folder under fixtures/
profile = "guided"                    # optional; the model's catalog default otherwise
needs_tex = false                     # true: compiled with real TeX (the `tex` lane)
tags = ["guided", "starter", "pr", "smoke"]

[[compile_rules]]                     # optional: Diagnostics of the TeX-free compiler
pattern = '\\(toprule|midrule)\b'     # a regex over each Source line (a FakeRule)
kind = "undefined_control_sequence"
message = 'Undefined control sequence {match}'  # {match} is the matched text; braces as {{ }}
unless = '\\usepackage\{booktabs\}'   # the rule is off when this matches anywhere

[[turns]]
message = "Make this paragraph more concise."
accept = false                        # accept the Turn's whole Proposal
[turns.editor]                        # or inline: editor = { path = ..., ... }
path = "main.tex"
selection = { start_line = 10, start_col = 1, end_line = 11, end_col = 1 }
# editor may also give cursor_line = N and dirty = ["old", "new"]: an unsaved buffer that
# is the file's disk text with "old" (found exactly once) replaced by "new".

[checks]
allowed_regions = [{ path = "main.tex", start_line = 10, end_line = 10 }]
required = []
forbidden = ['\documentclass']
protected = [{ path = "main.tex", start_line = 1, end_line = 6 }]
question = false
compiles = false
allow_notes = []
```

Line numbers are 1-based in the fixture's LF text, with an earlier Turn's
dirty buffer applied to its file. A span without lines is the whole file; a
span whose `end_line` is `start_line - 1` is only the insertion point between
those two lines. `graders.grade` gives every check its meaning.

`model_slug` names a model's folder of cassettes; `EvalTask.cassette` prefers a
recorded cassette over the scripted one.
"""

from __future__ import annotations

import sys
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, cast, get_args

from prismtex.agent import EditorContext, ProfileName, Selection
from prismtex.agent.proposals import NoteKind
from prismtex.compile.fake import FakeRule
from prismtex.compile.logparse import Severity
from prismtex.workspace import ProjectStore

__all__ = [
    "END_OF_FILE",
    "EVALS_DIR",
    "Checks",
    "EditorSpec",
    "EvalTask",
    "EvalTurn",
    "Span",
    "load_task",
    "load_tasks",
    "model_slug",
    "select_tasks",
]

EVALS_DIR: Final = Path(__file__).resolve().parent
END_OF_FILE: Final = sys.maxsize  # the end_line of a span that runs to the end of its file

_PROFILES: Final = frozenset(get_args(ProfileName))
_NOTE_KINDS: Final = frozenset(get_args(NoteKind))
_SEVERITIES: Final = frozenset(get_args(Severity))


@dataclass(frozen=True)
class EditorSpec:
    """What the editor shows when a Turn is sent: a file, a selection, a cursor, a dirty buffer."""

    path: str
    selection: Selection | None = None
    cursor_line: int | None = None
    dirty: tuple[str, str] | None = None  # (old, new) applied to the disk text as an unsaved buffer

    def buffer(self, text: str) -> str | None:
        """The unsaved buffer over the file's LF `text`, or None when the buffer is clean."""
        if self.dirty is None:
            return None
        old, new = self.dirty
        if text.count(old) != 1:
            raise ValueError(f"the dirty edit of {self.path} must match its text exactly once")
        return text.replace(old, new, 1)


@dataclass(frozen=True)
class EvalTurn:
    """One request of an Eval task; `accept` accepts its whole Proposal before the next Turn."""

    message: str
    editor: EditorSpec | None = None
    accept: bool = False

    def editor_for(self, projects: ProjectStore, project_id: str) -> EditorContext | None:
        """The editor context as the UI would send it now, against the file on disk."""
        if self.editor is None:
            return None
        current = projects.read(project_id, self.editor.path)
        return EditorContext(
            path=self.editor.path,
            version=current.version,
            cursor_line=self.editor.cursor_line,
            selection=self.editor.selection,
            buffer=self.editor.buffer(current.text),
        )


@dataclass(frozen=True)
class Span:
    """Lines `start_line` to `end_line` of one file, 1-based and inclusive."""

    path: str
    start_line: int = 1
    end_line: int = END_OF_FILE

    def holds(self, first: int, last: int) -> bool:
        """Whether a change of base lines `first` to `last` lies inside the span.

        A pure insertion after line k is the change (k + 1, k).
        """
        return self.start_line <= first and last <= self.end_line

    def meets(self, first: int, last: int) -> bool:
        """Whether a change of base lines `first` to `last` touches the span.

        An insertion at either edge of the span does not touch it.
        """
        return first <= self.end_line and last >= self.start_line

    def describe(self) -> str:
        if self.end_line == END_OF_FILE:
            return self.path if self.start_line == 1 else f"{self.path}:{self.start_line}-"
        return f"{self.path}:{self.start_line}-{self.end_line}"


@dataclass(frozen=True)
class Checks:
    """What a Trial must satisfy (`graders.grade` applies them)."""

    allowed_regions: tuple[Span, ...] = ()
    required: tuple[str, ...] = ()
    forbidden: tuple[str, ...] = ()
    protected: tuple[Span, ...] = ()
    question: bool = False
    compiles: bool = False
    allow_notes: frozenset[str] = frozenset()


@dataclass(frozen=True)
class EvalTask:
    """A fixture Project, the Turns of one request, and its checks.

    `profile` None runs the model's catalog default. `compile_rules` drive the
    TeX-free compiler when `needs_tex` is False. `root` is the evals folder
    the task's fixture, scripts and cassettes live in.
    """

    id: str
    fixture: Path
    profile: ProfileName | None
    needs_tex: bool
    tags: frozenset[str]
    turns: tuple[EvalTurn, ...]
    checks: Checks
    compile_rules: tuple[FakeRule, ...] = ()
    root: Path = field(default=EVALS_DIR, compare=False)

    def cassette(self, model_ref: str) -> Path:
        """`cassettes/recorded/<slug>/<id>.jsonl` if present, else `cassettes/scripted/...`."""
        recorded = self.recorded_cassette(model_ref)
        return recorded if recorded.exists() else self.scripted_cassette(model_ref)

    def recorded_cassette(self, model_ref: str) -> Path:
        return self.root / "cassettes" / "recorded" / model_slug(model_ref) / f"{self.id}.jsonl"

    def scripted_cassette(self, model_ref: str) -> Path:
        return self.root / "cassettes" / "scripted" / model_slug(model_ref) / f"{self.id}.jsonl"

    def script(self, model_ref: str) -> Path:
        """The scripted replies of the `scripted` lane: `scripts/<id>.<slug>.json`."""
        return self.root / "scripts" / f"{self.id}.{model_slug(model_ref)}.json"


def model_slug(ref: str) -> str:
    """The folder name of a model ref: lowercased, with ":" and "/" as "-"."""
    return ref.lower().replace(":", "-").replace("/", "-")


def load_tasks(directory: Path) -> list[EvalTask]:
    """Every `*.toml` task in `directory`, by id; the evals folder is its parent."""
    tasks = [load_task(path, root=directory.parent) for path in sorted(directory.glob("*.toml"))]
    return sorted(tasks, key=lambda task: task.id)


def load_task(path: Path, *, root: Path = EVALS_DIR) -> EvalTask:
    """One task file; raises ValueError naming the file and the problem."""
    try:
        with path.open("rb") as file:
            data = tomllib.load(file)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"{path.name}: {exc}") from None
    where = path.name
    _only(
        data,
        {"id", "fixture", "profile", "needs_tex", "tags", "compile_rules", "turns", "checks"},
        where,
    )
    task_id = _str(data, "id", where)
    if task_id != path.stem:
        raise ValueError(f"{where}: id {task_id!r} must match the file name")
    fixture = root / "fixtures" / _str(data, "fixture", where)
    if not fixture.is_dir():
        raise ValueError(f"{where}: fixture folder {fixture.name!r} does not exist")
    profile = data.get("profile")
    if profile is not None and profile not in _PROFILES:
        raise ValueError(f"{where}: profile must be one of {sorted(_PROFILES)}")
    turns = tuple(
        _turn(entry, f"{where} turn {n}")
        for n, entry in enumerate(_tables(data, "turns", where), 1)
    )
    if not turns:
        raise ValueError(f"{where}: a task needs at least one [[turns]] entry")
    return EvalTask(
        id=task_id,
        fixture=fixture,
        profile=cast(ProfileName | None, profile),
        needs_tex=_bool(data, "needs_tex", where, default=False),
        tags=frozenset(_strs(data, "tags", where)),
        turns=turns,
        checks=_checks(_table(data, "checks", where), f"{where} [checks]"),
        compile_rules=tuple(
            _rule(entry, f"{where} compile rule {n}")
            for n, entry in enumerate(_tables(data, "compile_rules", where), 1)
        ),
        root=root,
    )


def select_tasks(tasks: Iterable[EvalTask], selectors: Sequence[str] | None) -> list[EvalTask]:
    """The tasks whose id or one of whose tags is among `selectors`; all of them for None.

    Raises ValueError for a selector that matches no task.
    """
    every = list(tasks)
    if not selectors:
        return every
    unknown = [s for s in selectors if not any(s == t.id or s in t.tags for t in every)]
    if unknown:
        raise ValueError(f"no task has the id or tag {', '.join(map(repr, unknown))}")
    wanted = set(selectors)
    return [t for t in every if t.id in wanted or t.tags & wanted]


# -- parsing ------------------------------------------------------------------------


def _turn(data: Mapping[str, Any], where: str) -> EvalTurn:
    _only(data, {"message", "editor", "accept"}, where)
    editor = data.get("editor")
    return EvalTurn(
        message=_str(data, "message", where),
        editor=None if editor is None else _editor(_as_table(editor, f"{where} editor"), where),
        accept=_bool(data, "accept", where, default=False),
    )


def _editor(data: Mapping[str, Any], where: str) -> EditorSpec:
    where = f"{where} editor"
    _only(data, {"path", "selection", "cursor_line", "dirty"}, where)
    selection = data.get("selection")
    dirty = data.get("dirty")
    if dirty is not None and (
        not isinstance(dirty, list)
        or len(cast(list[Any], dirty)) != 2
        or not all(isinstance(s, str) for s in cast(list[Any], dirty))
    ):
        raise ValueError(f"{where}: dirty must be [old, new], two strings")
    pair = cast(list[str] | None, dirty)
    return EditorSpec(
        path=_str(data, "path", where),
        selection=None
        if selection is None
        else _selection(_as_table(selection, f"{where} selection"), where),
        cursor_line=_int(data, "cursor_line", where) if "cursor_line" in data else None,
        dirty=None if pair is None else (pair[0], pair[1]),
    )


def _selection(data: Mapping[str, Any], where: str) -> Selection:
    where = f"{where} selection"
    keys = ("start_line", "start_col", "end_line", "end_col")
    _only(data, set(keys), where)
    start_line, start_col, end_line, end_col = (_int(data, key, where) for key in keys)
    return Selection(start_line, start_col, end_line, end_col)


def _checks(data: Mapping[str, Any], where: str) -> Checks:
    names = {
        "allowed_regions",
        "required",
        "forbidden",
        "protected",
        "question",
        "compiles",
        "allow_notes",
    }
    _only(data, names, where)
    notes = frozenset(_strs(data, "allow_notes", where))
    unknown = sorted(notes - _NOTE_KINDS)
    if unknown:
        raise ValueError(f"{where}: unknown note kinds {', '.join(unknown)}")
    return Checks(
        allowed_regions=tuple(
            _span(entry, f"{where} allowed_regions")
            for entry in _tables(data, "allowed_regions", where)
        ),
        required=tuple(_strs(data, "required", where)),
        forbidden=tuple(_strs(data, "forbidden", where)),
        protected=tuple(
            _span(entry, f"{where} protected") for entry in _tables(data, "protected", where)
        ),
        question=_bool(data, "question", where, default=False),
        compiles=_bool(data, "compiles", where, default=False),
        allow_notes=notes,
    )


def _span(data: Mapping[str, Any], where: str) -> Span:
    _only(data, {"path", "start_line", "end_line"}, where)
    path = _str(data, "path", where)
    if ("start_line" in data) != ("end_line" in data):
        raise ValueError(f"{where}: give both start_line and end_line, or neither")
    if "start_line" not in data:
        return Span(path)
    start, end = _int(data, "start_line", where), _int(data, "end_line", where)
    if start < 1 or end < start - 1:
        raise ValueError(f"{where}: lines {start}-{end} are not a span")
    return Span(path, start, end)


def _rule(data: Mapping[str, Any], where: str) -> FakeRule:
    _only(data, {"pattern", "kind", "message", "severity", "unless", "fatal", "no_pdf"}, where)
    severity = data.get("severity", "error")
    if severity not in _SEVERITIES:
        raise ValueError(f"{where}: severity must be one of {sorted(_SEVERITIES)}")
    unless = data.get("unless")
    if unless is not None and not isinstance(unless, str):
        raise ValueError(f"{where}: unless must be a string")
    message = _str(data, "message", where)
    try:
        message.format(match="")
    except (KeyError, IndexError, ValueError):
        raise ValueError(
            f"{where}: message is a format string whose only field is {{match}}; "
            "write a literal brace twice"
        ) from None
    return FakeRule(
        pattern=_str(data, "pattern", where),
        kind=_str(data, "kind", where),
        message=message,
        severity=cast(Severity, severity),
        unless=unless,
        fatal=_bool(data, "fatal", where, default=False),
        no_pdf=_bool(data, "no_pdf", where, default=False),
    )


def _only(data: Mapping[str, Any], allowed: set[str], where: str) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"{where}: unknown keys {', '.join(unknown)}")


def _str(data: Mapping[str, Any], key: str, where: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{where}: {key} must be a non-empty string")
    return value


def _int(data: Mapping[str, Any], key: str, where: str) -> int:
    value = data.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{where}: {key} must be a whole number from 1")
    return value


def _bool(data: Mapping[str, Any], key: str, where: str, *, default: bool) -> bool:
    value = data.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"{where}: {key} must be true or false")
    return value


def _strs(data: Mapping[str, Any], key: str, where: str) -> list[str]:
    value = data.get(key, [])
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item for item in cast(list[Any], value)
    ):
        raise ValueError(f"{where}: {key} must be a list of non-empty strings")
    return cast(list[str], value)


def _as_table(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be a table")
    return cast(dict[str, Any], value)


def _table(data: Mapping[str, Any], key: str, where: str) -> Mapping[str, Any]:
    return _as_table(data.get(key, {}), f"{where}: {key}")


def _tables(data: Mapping[str, Any], key: str, where: str) -> list[Mapping[str, Any]]:
    value = data.get(key, [])
    if not isinstance(value, list):
        raise ValueError(f"{where}: {key} must be a list of tables")
    return [_as_table(item, f"{where}: each of {key}") for item in cast(list[Any], value)]
