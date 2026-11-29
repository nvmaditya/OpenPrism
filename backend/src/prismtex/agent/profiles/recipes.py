"""Guided recipes: structural requests the host plans itself (agent design §4.3 step 3).

The 4B model fails structural requests, so for these shapes the host does the
structure (where text goes, packages, the bibliography) and the model writes at
most the new text, or one BibTeX entry:

- **Remove section X** (no Step): when the section is all its file holds and
  the Root file includes that file by one `\\input` or `\\include` line, that
  line goes and the file stays; otherwise the heading line to the heading's
  `end_line` goes.
- **Rename section X to Y** (no Step, or one when Y is not in the message):
  only the title of the heading line changes; its star, short title,
  `\\label` and comment stay.
- **Add a table, figure, equation or paragraph to X** (one Step): the model
  writes only the new text for the empty Region at `insertion_point(X,
  "end")`; the host sets it off with blank lines and loads the packages it
  uses with `ensure_package`.
- **Cite work W** (one or two Steps): a pasted entry is used as given, a key
  the message names is cited as it is, and otherwise one Step writes an
  entry between `<<<BIBTEX` and `BIBTEX>>>`; then `add_bib_entry`,
  `wire_bibliography`, and a rewrite of the target that must cite the key.

`run_recipe` returns None for a Plan that is no recipe, or whose target does
not fit one (removing part of a paragraph is a rewrite). Every model text goes
through the same checks as a rewrite before it is staged. An entry the model
writes keeps only what the message gives (`ground_entry`): a field, an author
or a given name the message does not hold is left out and the reply says so,
and the entry is staged as model text, so its note reads as unverified. An
entry and its bibliography wiring are staged only once the target cites it.
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Final, Literal, Protocol

from prismtex.agent.events import NoticeEvent
from prismtex.agent.latex import (
    BibEntry,
    BibError,
    BibResult,
    add_bib_entry,
    apply_edits,
    bib_entries,
    bib_keys,
    find_bib_entry,
    parse_bib_entry,
    wire_bibliography,
)
from prismtex.agent.profiles.locate import Plan, Region
from prismtex.agent.profiles.protocol import bibtex_block, bibtex_reask
from prismtex.agent.providers import Message, ModelCall, TextBlock
from prismtex.agent.staging import Staging, ToolError
from prismtex.agent.text import replace_lines
from prismtex.agent.turn import ProfileResult, TurnScope
from prismtex.errors import RootFileMissing
from prismtex.outline import Heading, Outline, build_outline
from prismtex.workspace.text import strip_comment

__all__ = [
    "BIBTEX_OUTPUT",
    "NO_WORK_QUESTION",
    "Grounded",
    "Rewriter",
    "ground_entry",
    "heading_title",
    "known_bib_keys",
    "renamed_heading",
    "run_recipe",
]

BIBTEX_OUTPUT: Final = 512  # output the cite recipe's entry Step reserves
NO_WORK_QUESTION: Final = (
    "Which work should I cite? Give its authors and title, or paste its BibTeX entry."
)

_COMMANDS: Final = {
    -1: "part",
    0: "chapter",
    1: "section",
    2: "subsection",
    3: "subsubsection",
    4: "paragraph",
    5: "subparagraph",
}
_HEADING = re.compile(
    r"\\(?:part|chapter|section|subsection|subsubsection|paragraph|subparagraph)\*?(?![A-Za-z])"
)
_LABEL = re.compile(r"\\label\s*\{[^{}]*\}")
_INCLUDE = re.compile(r"\\(?:input|include)\s*\{([^{}]*)\}")
_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_:.+/-]*")
_TOKEN = re.compile(r"[^\W_]+")
_LATEX_COMMAND = re.compile(r"\\[A-Za-z]+\*?|\\.")
_AND = re.compile(r"\s+and\s+")
_PEOPLE: Final = frozenset({"author", "editor"})
_IDENTIFIERS: Final = frozenset({"doi", "url", "eprint", "isbn", "issn"})
# A field that names the work; without one of them an entry identifies nothing.
_IDENTITY: Final = _PEOPLE | _IDENTIFIERS | {"title"}
_MIN_NAMED_KEY: Final = 3  # shorter keys are not looked for in the message


class Rewriter(Protocol):
    """What a recipe needs from the guided Profile that runs it."""

    async def rewrite(
        self, scope: TurnScope, plan: Plan, *, cite: Sequence[str] = (), retitle: bool = False
    ) -> ProfileResult:
        """One draft Step per target of `plan`, checked and staged as a rewrite.

        `cite`: keys the new text must cite, shown as `<cite_key>`; text that
        leaves one out is re-asked once. `retitle`: each target is a heading
        line, and only the title the model writes is taken from its reply.
        """
        ...

    def tell(self, sentence: str) -> None:
        """Add a sentence of the host's to the Turn's reply."""
        ...

    def reply(self) -> str:
        """The Turn's reply so far: the model's prose, then the host's sentences."""
        ...

    def refused(self, category: str | None) -> None:
        """Record that the Provider refused a Step of the recipe."""
        ...


async def run_recipe(plan: Plan, scope: TurnScope, rewriter: Rewriter) -> ProfileResult | None:
    """Run the recipe of `plan`; None when the Plan is no recipe or its target fits none."""
    if not plan.targets:
        return None
    if plan.action == "remove":
        return _remove(plan, scope, rewriter)
    if plan.action == "rename":
        return await _rename(plan, scope, rewriter)
    if plan.action == "insert":
        return await rewriter.rewrite(scope, plan)
    if plan.action == "cite":
        return await _cite(plan, scope, rewriter)
    return None


# -- remove ------------------------------------------------------------------------------


def _remove(plan: Plan, scope: TurnScope, rewriter: Rewriter) -> ProfileResult | None:
    found = _heading_of(scope, plan.targets[0])
    if found is None:
        return None  # not a whole section: the rewrite takes the text out
    heading, outline = found
    staging = scope.staging
    root = staging.base.root_file
    what = f"the {heading.title} {_COMMANDS.get(heading.level, 'section')}"
    line = _sole_include(staging, outline, heading, root)
    if root is not None and line is not None:
        path, start, end = root, line, line
        told = (
            f"Removed {what}: {root} no longer includes {heading.path}, which stays in the project."
        )
    else:
        path, start, end = heading.path, heading.line, heading.end_line
        told = f"Removed {what} ({path} lines {start}-{end})."
        lines = _lines(staging, path)
        if 1 < start and end < len(lines) and not lines[start - 2].strip():
            if not lines[end].strip():
                end += 1  # one blank line between the neighbours is enough
    try:
        text = staging.read(path).text
        staging.write(path, replace_lines(text, start, end, "").text, by="host")
    except (ToolError, ValueError):
        return None
    rewriter.tell(told)
    return ProfileResult(rewriter.reply(), "idle", True)


def _sole_include(
    staging: Staging, outline: Outline, heading: Heading, root: str | None
) -> int | None:
    """The Root file's one `\\input` line of the heading's file, when the section is all it holds.

    The heading is the file's first, no other heading of its level or a
    higher one follows it in the file, and only blank lines and comments
    lie outside its span. The line holds nothing but that command.
    """
    if root is None or heading.path == root:
        return None
    own = [h for h in outline.headings if h.path == heading.path]
    if not own or own[0] != heading or any(h.level <= heading.level for h in own[1:]):
        return None
    lines = _lines(staging, heading.path)
    outside = [*lines[: heading.line - 1], *lines[heading.end_line :]]
    if any(strip_comment(line).strip() for line in outside):
        return None
    hits: list[int] = []
    for number, line in enumerate(_lines(staging, root), start=1):
        for match in _INCLUDE.finditer(strip_comment(line)):
            if _names(match[1], heading.path):
                hits.append(number)
    if len(hits) != 1:
        return None
    [number] = hits
    code = strip_comment(_lines(staging, root)[number - 1]).strip()
    return number if _INCLUDE.fullmatch(code) else None


def _names(argument: str, path: str) -> bool:
    """True when `\\input{argument}` names `path` (".tex" may be left out)."""
    name = argument.strip()
    if not name:
        return False
    normal = posixpath.normpath(name)
    return path in (normal, f"{normal}.tex")


# -- rename ------------------------------------------------------------------------------


async def _rename(plan: Plan, scope: TurnScope, rewriter: Rewriter) -> ProfileResult | None:
    found = _heading_of(scope, plan.targets[0])
    if found is None:
        return None
    heading, _ = found
    staging = scope.staging
    lines = _lines(staging, heading.path)
    if not 1 <= heading.line <= len(lines):
        return None
    line = lines[heading.line - 1]
    command = _COMMANDS.get(heading.level, "section")
    if renamed_heading(line, "x") is None:  # the title runs past its line
        rewriter.tell(
            f"The title of the {heading.title} {command} runs over more than one line, so it was "
            f"left as it is; change it at {heading.path} line {heading.line}."
        )
        return ProfileResult(rewriter.reply(), "idle", True)
    if plan.new_title is None:
        target = Region(heading.path, heading.line, heading.line, "section", heading.title)
        return await rewriter.rewrite(scope, replace(plan, targets=(target,)), retitle=True)
    new = renamed_heading(line, plan.new_title)
    if new is None or new == line:
        rewriter.tell(f"The {command} is already titled {heading.title}.")
        return ProfileResult(rewriter.reply(), "idle", True)
    try:
        text = staging.read(heading.path).text
        staging.write(
            heading.path, replace_lines(text, heading.line, heading.line, new).text, by="host"
        )
    except (ToolError, ValueError):
        return None
    rewriter.tell(f"Renamed the {heading.title} {command} to {plan.new_title}.")
    return ProfileResult(rewriter.reply(), "idle", True)


def renamed_heading(line: str, title: str) -> str | None:
    """The heading line with its title replaced; None when the line holds no whole heading.

    Only the braced title changes: the star, the short title, a `\\label`
    inside or after the title, and a comment stay as they are. A title
    with no backslash and no `$` has `&`, `%`, `#` and `_` escaped.
    """
    span = _title_span(line)
    if span is None or "\n" in title:
        return None
    start, end = span
    labels = "".join(m[0] for m in _LABEL.finditer(line[start:end]))
    return line[:start] + _latex_title(title.strip()) + labels + line[end:]


def heading_title(text: str) -> str | None:
    """The title a model wrote for a heading line: its braced title, or the text's one line."""
    lines = [line for line in text.split("\n") if line.strip()]
    for line in lines:
        span = _title_span(line)
        if span is not None:
            title = " ".join(_LABEL.sub("", line[span[0] : span[1]]).split())
            return title or None
    if len(lines) == 1 and not lines[0].lstrip().startswith("\\"):
        return lines[0].strip().strip("\"'“”") or None
    return None


def _latex_title(title: str) -> str:
    if "\\" in title or "$" in title:
        return title
    return re.sub(r"([&%#_])", r"\\\1", title)


def _title_span(line: str) -> tuple[int, int] | None:
    """The start and end offsets of a heading command's braced title on the line, if it closes."""
    code = strip_comment(line)
    found = _HEADING.search(code)
    if found is None:
        return None
    at = _skip_space(code, found.end())
    if at < len(code) and code[at] == "[":
        close = _closing(code, at)
        if close is None:
            return None
        at = _skip_space(code, close + 1)
    if at >= len(code) or code[at] != "{":
        return None
    close = _closing(code, at)
    return None if close is None else (at + 1, close)


def _skip_space(text: str, at: int) -> int:
    while at < len(text) and text[at] in " \t":
        at += 1
    return at


def _closing(text: str, at: int) -> int | None:
    """The offset of the bracket closing the `{` or `[` at `text[at]`; escapes are skipped."""
    square = text[at] == "["
    depth = 0
    i = at + 1 if square else at
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return None
            if depth == 0 and not square:
                return i
        elif ch == "]" and square and depth == 0:
            return i
        i += 1
    return None


# -- cite --------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Refused:
    category: str | None
    text: str


async def _cite(plan: Plan, scope: TurnScope, rewriter: Rewriter) -> ProfileResult | None:
    staging = scope.staging
    message = scope.request.message
    outline = _outline(scope)
    texts = _texts(staging)
    target = replace(plan, targets=plan.targets[:1])  # the citation goes in one place
    added: BibResult | None = None
    origin: Literal["model", "host"] = "host"
    left_out: str | None = None
    bib_path: str | None = None  # the .bib file the document must read

    pasted = find_bib_entry(message)
    entry = _parsed(pasted) if pasted is not None else None
    if pasted is not None and entry is not None:
        try:
            added = add_bib_entry(texts, outline, pasted)
        except BibError as exc:
            rewriter.tell(exc.message)
            return ProfileResult(rewriter.reply(), "idle", True)
        keys: tuple[str, ...] = (added.key,)
    elif named := _named_keys(message, known_bib_keys(staging, outline)):
        keys = named
        bib_path = next(
            (
                path
                for path, text in texts.items()
                if path.lower().endswith(".bib") and named[0] in bib_keys(text)
            ),
            None,
        )
    else:
        written = await _entry_step(scope, message)
        if isinstance(written, _Refused):
            rewriter.refused(written.category)
            return ProfileResult(written.text, "refused", True)
        if isinstance(written, str):
            return ProfileResult(written, "clarify", True)
        if written is None:
            scope.emit(
                NoticeEvent(
                    code="malformed_reply",
                    message="The model's bibliography entry could not be read, so nothing was "
                    "cited.",
                )
            )
            return ProfileResult(rewriter.reply(), "idle", True)
        grounded = ground_entry(written, message)
        if grounded.text is None:
            return ProfileResult(NO_WORK_QUESTION, "clarify", True)
        try:
            added = _add_written(texts, outline, grounded)
        except BibError as exc:
            rewriter.tell(exc.message)
            return ProfileResult(rewriter.reply(), "idle", True)
        origin = "model"
        keys = (added.key,)
        if added.edits:
            left_out = _left_out(grounded, added.key)

    mark = staging.mark()
    result = await rewriter.rewrite(scope, target, cite=keys)
    if result.stop == "refused" or not staging.changed_since(mark):
        return result  # no entry and no wiring without the citation
    if added is not None:
        _stage_entry(scope, added, origin)
        bib_path = added.path
    if bib_path is not None:
        _wire(scope, bib_path, rewriter)
    if left_out is not None:
        rewriter.tell(left_out)
    return replace(result, reply=rewriter.reply())


def known_bib_keys(staging: Staging, outline: Outline) -> frozenset[str]:
    """The keys the Project's bibliography holds; every `.bib` file counts when none is wired."""
    if outline.bib_files:
        return outline.bib_keys
    found: set[str] = set()
    for path in staging.paths():
        if path.lower().endswith(".bib"):
            try:
                found.update(bib_keys(staging.read(path).text))
            except ToolError:
                continue
    return frozenset(found)


def _named_keys(message: str, known: frozenset[str]) -> tuple[str, ...]:
    """Bibliography keys the message names, in the order it names them."""
    hits: list[tuple[int, str]] = []
    for key in known:
        if len(key) < _MIN_NAMED_KEY:
            continue
        found = re.search(rf"(?<![\w:.+/-]){re.escape(key)}(?![\w:+/-])(?!\.\w)", message)
        if found is not None:
            hits.append((found.start(), key))
    return tuple(key for _, key in sorted(hits))


async def _entry_step(scope: TurnScope, message: str) -> BibEntry | str | _Refused | None:
    """One Step (and one re-ask) that writes an entry.

    Returns the parsed entry; the model's question when it wrote prose and no
    entry; None when the entry could not be read twice, or no Step is left.
    """
    system = scope.context.system("guided", scope.spec, prompt="bibtex")
    messages: list[Message] = [_user(f"<request>\n{message}\n</request>")]
    for attempt in range(2):
        if scope.steps.remaining().steps < 1:
            return None
        call = ModelCall(system, tuple(messages), (), max_output_tokens=BIBTEX_OUTPUT)
        result = await scope.steps.run(call, kind="draft", sink=_silent)
        if result.stop == "refusal":
            return _Refused(result.refusal_category, result.text.strip())
        text = bibtex_block(result.text)
        if text is None:
            prose = result.text.strip()
            return prose if prose and attempt == 0 else None
        try:
            return parse_bib_entry(text)
        except BibError as exc:
            if attempt == 0:
                messages = [*messages, result.message, _user(bibtex_reask(exc.message))]
    return None


def _silent(delta: str) -> str | None:
    """The entry Step streams nothing: its text is checked before anything is shown."""
    del delta
    return None


def _add_written(texts: Mapping[str, str], outline: Outline, grounded: Grounded) -> BibResult:
    """`add_bib_entry` for a model's entry: a taken key is the same work, or gets a free key.

    The key names the same work when every field of the new entry agrees
    with the entry under that key; then that entry is cited and nothing is
    added. Otherwise a letter goes after the key, as in kipf2017a.
    """
    text = grounded.text
    assert text is not None
    try:
        return add_bib_entry(texts, outline, text)
    except BibError as exc:
        if exc.reason != "duplicate_key":
            raise
    taken: dict[str, tuple[str, BibEntry]] = {}
    used: set[str] = set()
    for path, bib in texts.items():
        if path.lower().endswith(".bib"):
            used.update(key.casefold() for key in bib_keys(bib))
            for entry in bib_entries(bib):
                taken.setdefault(entry.key.casefold(), (path, entry))
    if grounded.key.casefold() in taken:
        path, existing = taken[grounded.key.casefold()]
        if _same_work(grounded.fields, existing):
            return BibResult(key=existing.key, path=path, edits=(), created=False, reused=True)
    for letter in "abcdefghijklmnopqrstuvwxyz":
        free = f"{grounded.key}{letter}"
        if free.casefold() not in used:
            renamed = replace(grounded, key=free).text
            assert renamed is not None
            return add_bib_entry(texts, outline, renamed)
    raise BibError("duplicate_key", f"Every key from {grounded.key}a to {grounded.key}z is taken.")


def _same_work(fields: Mapping[str, str], existing: BibEntry) -> bool:
    for name, value in fields.items():
        have = existing.fields.get(name)
        if have is None:
            return False
        if not _words(_plain(value)) - {"and", "others"} <= _words(_plain(have)):
            return False
    return True


def _stage_entry(scope: TurnScope, added: BibResult, origin: Literal["model", "host"]) -> None:
    staging = scope.staging
    for edit in added.edits:
        try:
            if added.created:
                staging.create(edit.path, apply_edits("", [edit]), by=origin)
            else:
                text = staging.read(edit.path).text
                staging.write(edit.path, apply_edits(text, [edit]), by=origin)
        except (ToolError, ValueError) as exc:
            reason = exc.message if isinstance(exc, ToolError) else str(exc)
            scope.emit(
                NoticeEvent(
                    code="malformed_reply",
                    message=f"The bibliography entry {added.key} could not be added: {reason}",
                )
            )


def _wire(scope: TurnScope, bib_path: str, rewriter: Rewriter) -> None:
    """`wire_bibliography` in the Root file, as host edits applied bottom-up."""
    staging = scope.staging
    root = staging.base.root_file
    if root is None or not bib_path:
        return
    try:
        edits = wire_bibliography(
            staging.read(root).text, _outline(scope), bib_path, root_file=root
        )
        for edit in sorted(edits, key=lambda e: e.after_line, reverse=True):
            if edit.lines:
                text = staging.read(root).text
                staging.write(root, apply_edits(text, [edit]), by="host")
    except (ToolError, ValueError):
        rewriter.tell(f"Add {bib_path} to the bibliography of {root} to resolve the citation.")


def _left_out(grounded: Grounded, key: str) -> str | None:
    """The reply's sentence on what a model's entry left out, if anything."""
    parts: list[str] = []
    if grounded.dropped:
        fields = "field" if len(grounded.dropped) == 1 else "fields"
        parts.append(f"the {_listed(grounded.dropped)} {fields}")
    if grounded.dropped_authors:
        count = grounded.dropped_authors
        parts.append(f"{count} author{'' if count == 1 else 's'}")
    if not parts:
        return None
    return (
        f"The new bibliography entry {key} holds only what the request gives: it leaves out "
        f"{' and '.join(parts)}."
    )


def _listed(items: Sequence[str]) -> str:
    if len(items) == 1:
        return items[0]
    return f"{', '.join(items[:-1])} and {items[-1]}"


def _parsed(text: str) -> BibEntry | None:
    try:
        return parse_bib_entry(text)
    except BibError:
        return None


# -- grounding -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Grounded:
    """A model's BibTeX entry with only what the message gives.

    `fields` are the kept fields (lowercased names, BibTeX values), in entry
    order; `dropped` the fields left out; `dropped_authors` the names left
    out of a people field that was kept ("others" stands in for them).
    `text` is None when no author, editor, title or identifier is left.
    """

    kind: str
    key: str
    fields: Mapping[str, str]
    dropped: tuple[str, ...]
    dropped_authors: int

    @property
    def text(self) -> str | None:
        if not self.fields.keys() & _IDENTITY:
            return None
        body = [f"  {name} = {value}," for name, value in self.fields.items()]
        return "\n".join([f"@{self.kind}{{{self.key},", *body, "}"])


def ground_entry(entry: BibEntry, message: str) -> Grounded:
    """`entry` cut down to what `message` gives (the cite recipe never invents a detail).

    - author and editor: each name whose surname is in the message stays,
      with its given names only when the message holds them all (an initial
      such as "S." only when the message writes it so); names left out
      become "others";
    - doi, url, eprint, isbn and issn: kept when the message holds the value;
    - any other field (title, venue, year, pages, ...): kept when the message
      holds every word of it.

    Words compare without case, LaTeX commands or braces. A key that is no
    plain BibTeX key is replaced by the first author's surname and the year.
    """
    words = _words(message)
    flat = _flat(message)
    kept: dict[str, str] = {}
    dropped: list[str] = []
    lost = 0
    for name, value in entry.fields.items():
        if name in _PEOPLE:
            people, missing = _ground_people(value, words, message)
            if people is None:
                dropped.append(name)
            else:
                kept[name] = people
                lost += missing
        elif name in _IDENTIFIERS:
            plain = _flat(value.replace("{", "").replace("}", ""))
            if plain and plain in flat:
                kept[name] = value
            else:
                dropped.append(name)
        else:
            found = _words(_plain(value))
            if found and found <= words:
                kept[name] = value
            else:
                dropped.append(name)
    key = entry.key if _KEY.fullmatch(entry.key) else _made_key(kept)
    return Grounded(entry.kind, key, kept, tuple(dropped), lost)


def _ground_people(value: str, words: frozenset[str], message: str) -> tuple[str | None, int]:
    inner = value[1:-1] if value.startswith("{") and value.endswith("}") else value
    names: list[str] = []
    missing = 0
    others = False
    for name in _split_names(inner):
        if name.strip().casefold() == "others":
            others = True
            continue
        grounded = _ground_name(name, words, message)
        if grounded is None:
            missing += 1
        else:
            names.append(grounded)
    if not names:
        return None, 0
    if missing or others:
        names.append("others")
    return "{" + " and ".join(names) + "}", missing


def _split_names(text: str) -> list[str]:
    """Names joined by "and" outside braces."""
    names: list[str] = []
    depth = 0
    start = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        elif depth == 0 and (found := _AND.match(text, i)) is not None:
            names.append(text[start:i])
            start = i = found.end()
            continue
        i += 1
    names.append(text[start:])
    return [name.strip() for name in names if name.strip()]


def _ground_name(name: str, words: frozenset[str], message: str) -> str | None:
    if name.startswith("{") and name.endswith("}"):  # an organization: whole or not at all
        found = _words(_plain(name))
        return name if found and found <= words else None
    if "," in name:
        surname, _, given = name.partition(",")
    else:
        parts = name.split()
        surname, given = parts[-1], " ".join(parts[:-1])
    surname, given = surname.strip(), given.strip()
    found = _words(_plain(surname))
    if not found or not found <= words:
        return None
    if given and all(_given_in(part, words, message) for part in given.split()):
        return f"{surname}, {given}"
    return surname


def _given_in(part: str, words: frozenset[str], message: str) -> bool:
    letters = _TOKEN.findall(_plain(part))
    if len(letters) == 1 and len(letters[0]) == 1:  # an initial: written as one in the message
        return re.search(rf"(?<![^\W\d_]){re.escape(letters[0])}\.", message) is not None
    return bool(letters) and {w.casefold() for w in letters} <= words


def _made_key(fields: Mapping[str, str]) -> str:
    people = fields.get("author") or fields.get("editor") or ""
    first = _split_names(people[1:-1] if people.startswith("{") else people)
    surname = first[0].partition(",")[0] if first else ""
    letters = "".join(ch for ch in _plain(surname).casefold() if "a" <= ch <= "z")
    year = "".join(ch for ch in _plain(fields.get("year", "")) if ch.isdigit())[:4]
    return f"{letters or 'ref'}{year}"


def _plain(value: str) -> str:
    return _LATEX_COMMAND.sub(" ", value).replace("{", " ").replace("}", " ").replace("#", " ")


def _words(text: str) -> frozenset[str]:
    return frozenset(word.casefold() for word in _TOKEN.findall(text))


def _flat(text: str) -> str:
    return "".join(text.split()).casefold()


# -- helpers ---------------------------------------------------------------------------------


def _heading_of(scope: TurnScope, region: Region) -> tuple[Heading, Outline] | None:
    """The heading on a target's first line, with the Outline it is in."""
    outline = _outline(scope)
    for heading in outline.headings:
        if heading.path == region.path and heading.line == region.start_line:
            return heading, outline
    staging = scope.staging
    try:
        staging.read(region.path)
    except ToolError:
        return None
    alone = build_outline(lambda p: staging.read(p).text, [region.path], region.path)
    for heading in alone.headings:
        if heading.line == region.start_line:
            return heading, alone
    return None


def _outline(scope: TurnScope) -> Outline:
    try:
        return scope.outline()
    except RootFileMissing:
        staging = scope.staging
        return build_outline(lambda p: staging.read(p).text, staging.paths(), "main.tex")


def _texts(staging: Staging) -> dict[str, str]:
    texts: dict[str, str] = {}
    for path in staging.paths():
        try:
            texts[path] = staging.read(path).text
        except ToolError:
            continue
    return texts


def _lines(staging: Staging, path: str) -> list[str]:
    try:
        text = staging.read(path).text
    except ToolError:
        return []
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def _user(text: str) -> Message:
    return Message("user", (TextBlock(text),))
