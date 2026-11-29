"""Where a guided Turn works, and what it does there (agent design §4.3 steps 1 and 2).

`locate` reads the request against the staged text and returns a `Plan`: the
action, at most four Regions in document order, and the rule that found them.
The first rule that matches with confidence wins:

1. a selection: its lines, widened to the environments it cuts; `focus` is the
   selected text when the selection lies inside one line;
2. an anaphor ("it", "that sentence", "again", "shorter") with an earlier Turn
   record that has targets: those targets, found again in the staged text by
   the text the Turn added, or by their line span while that Turn's Proposal is
   still open and untouched;
3. a deictic phrase ("this paragraph", "this equation", "this table", "this
   section", "here") and the cursor: the paragraph, environment or section
   around the cursor;
4. a compile-fix request ("fix the errors", "doesn't compile"): ±6 lines around
   each Baseline error, merged and widened to whole environments;
5. a quoted phrase, or a run of 4 or more words of the message, found exactly
   once (the active file first): its paragraph;
6. a heading title, label or ordinal the message names (the active file first):
   that section;
7. a whole-document or whole-file request ("proofread the document"): the
   paragraphs in document order, as many as one Turn may rewrite.

A Region holds at most 2,500 estimated tokens or 120 lines; a larger one is
split at blank lines outside environments (`notice(region_split)`). A Plan has
at most 4 targets; work left over gets `notice(continued_later)`. When no rule
matches, `locate` returns `NeedsRouter` with numbered candidates.

8. The router Step (§4.3 step 4): `router_call` lists the candidates, the
   headings and paragraph openings of the active file, at most 40, and asks
   for JSON that `ROUTE_SCHEMA` constrains. `parse_route` reads the reply,
   which carries indexes only; invalid JSON or an index that is not listed
   gives `clarify`. `place_route` shapes the chosen places as the rules do:
   a heading stands for its section.

The action comes from the message: `answer` for a question (its targets are the
forced read of §4.1), `insert`, `remove`, `rename` and `cite` for the recipe
shapes, `rewrite` otherwise. "Add a sentence" rewrites the last paragraph of
the target. A section name that matches more than one heading gives a recipe
request `clarify`, naming the headings. `locate` is pure: it reads only what it
is given.
"""

from __future__ import annotations

import bisect
import difflib
import json
import math
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Final, Literal, cast

from prismtex.agent.events import NoticeCode, RegionKind
from prismtex.agent.latex import insertion_point
from prismtex.agent.profiles import classify_intent
from prismtex.agent.providers import Message, ModelCall, TextBlock
from prismtex.agent.staging import Staging, ToolError
from prismtex.agent.threads import RegionRef, ThreadMemory, TurnRecord
from prismtex.agent.types import EditorContext, TurnRequest
from prismtex.agent.verify import DiagnosticView
from prismtex.outline import EnvSpan, Heading, Outline, build_outline
from prismtex.workspace.text import strip_comment

__all__ = [
    "CLARIFY_QUESTION",
    "DIAGNOSTIC_RADIUS",
    "MAX_CANDIDATES",
    "MAX_TARGETS",
    "REGION_LINES",
    "REGION_TOKENS",
    "ROUTER_OUTPUT",
    "ROUTE_SCHEMA",
    "Action",
    "Candidate",
    "NeedsRouter",
    "Plan",
    "Region",
    "candidates",
    "in_preamble",
    "is_compile_fix",
    "line_mapper",
    "locate",
    "parse_new_title",
    "parse_route",
    "place_route",
    "region_text",
    "router_call",
]

REGION_TOKENS: Final = 2_500  # estimated tokens a Region may hold (agent design §4.7)
REGION_LINES: Final = 120
MAX_TARGETS: Final = 4
DIAGNOSTIC_RADIUS: Final = 6  # lines on each side of a Baseline error (rule 4)
MAX_CANDIDATES: Final = 40  # numbered candidates of a router Step
ROUTER_OUTPUT: Final = 256  # output a router Step reserves (agent design §4.7)
CLARIFY_QUESTION: Final = "Which part should I change? Select it or name the section."

Action = Literal["rewrite", "insert", "answer", "remove", "rename", "cite", "clarify"]
RouteAction = Literal["rewrite", "insert", "answer", "clarify"]

# The JSON a router Step replies with (agent design §4.3 step 4). It carries
# indexes into the numbered candidates, never LaTeX.
ROUTE_SCHEMA: Final[Mapping[str, Any]] = MappingProxyType(
    {
        "type": "object",
        "properties": MappingProxyType(
            {
                "action": MappingProxyType(
                    {"type": "string", "enum": ("rewrite", "insert", "answer", "clarify")}
                ),
                "targets": MappingProxyType(
                    {"type": "array", "items": MappingProxyType({"type": "integer"})}
                ),
                "question": MappingProxyType(
                    {
                        "anyOf": (
                            MappingProxyType({"type": "string"}),
                            MappingProxyType({"type": "null"}),
                        )
                    }
                ),
            }
        ),
        "required": ("action", "targets", "question"),
        "additionalProperties": False,
    }
)

_MEMORY_RECORDS: Final = 3  # Turn records rule 2 looks back over (the guided <memory>)
_RUN_WORDS: Final = (4, 12)  # word runs rule 5 tries, longest first
_RUN_SOURCE_WORDS: Final = 60  # words of the message rule 5 reads
_OPENING_CHARS: Final = 80  # characters of a paragraph opening in a candidate
_DEFAULT_CHARS_PER_TOKEN: Final = 3.0
_RECIPES: Final[frozenset[Action]] = frozenset({"insert", "remove", "rename", "cite"})
_WHICH_SHOWN: Final = 4  # headings a "which section" question names
_QUESTION_CHARS: Final = 300  # a router's question is cut here
_TITLE_CHARS: Final = 120  # a parsed rename title is at most this long


# -- records -------------------------------------------------------------------------


@dataclass(frozen=True)
class Region:
    """The span of a Source file a guided Step may change.

    Lines are 1-based and inclusive; `start_line == end_line + 1` marks an
    insertion point after `end_line`. `label` names it for people
    ("Introduction, paragraph 2"); `focus` is the exact text to change inside
    it, when the user selected part of one line.
    """

    path: str
    start_line: int
    end_line: int
    kind: RegionKind
    label: str
    focus: str | None = None

    @property
    def insertion(self) -> bool:
        return self.start_line == self.end_line + 1


@dataclass(frozen=True)
class Plan:
    """What a guided Turn does: an action, its targets in document order, and why.

    `rule` is the locate rule that fired ("1" to "8", or "excerpt" for a
    question's forced read), for the Trace. `question` is the clarifying
    question of a `clarify` Plan. `new_title` is a rename's parsed title.
    `notices` are (code, message) pairs to emit, such as `region_split`.
    """

    action: Action
    targets: tuple[Region, ...]
    rule: str
    question: str | None = None
    new_title: str | None = None
    notices: tuple[tuple[NoticeCode, str], ...] = ()


@dataclass(frozen=True)
class Candidate:
    """A numbered place a router Step may choose: a heading or a paragraph opening.

    A heading's lines are its whole section; `text` is the heading line, or
    the paragraph's opening words.
    """

    index: int  # 1-based
    path: str
    start_line: int
    end_line: int
    text: str
    kind: Literal["section", "paragraph"] = "paragraph"


@dataclass(frozen=True)
class NeedsRouter:
    """No rule matched: a router Step chooses among `candidates` (rule 8)."""

    candidates: tuple[Candidate, ...]


# -- message shapes ------------------------------------------------------------------

_ANAPHOR = re.compile(
    r"\b(?:it|its|them|again|instead|the same)\b"
    r"|\bth(?:at|ose|ese)\s+(?:sentences?|paragraphs?|parts?|text|changes?|edits?|lines?"
    r"|bits?|versions?|ones?|words?)\b"
    r"|\bthat\W*$",
    re.IGNORECASE,
)
_COMPARATIVE = re.compile(
    r"\b(?:more|less|shorter|longer|simpler|clearer|briefer|tighter|better|smoother"
    r"|formal|informal|concise)\b",
    re.IGNORECASE,
)
_DEICTIC = re.compile(
    r"\bth(?:is|e current)\s+(paragraph|sentence|line|item|equation|formula|table|figure"
    r"|list|environment|section|subsection|chapter)\b|\b(here)\b",
    re.IGNORECASE,
)
_COMPILE_FIX = re.compile(
    r"\b(?:fix|repair|resolve|correct|solve)\w*\b[^.?!]{0,40}?\b(?:errors?|compil\w*|build)\b"
    r"|\b(?:does(?:n't| not)|won't|will not|can't|cannot|fails? to|failing to)\s+"
    r"(?:compile|build)\b"
    r"|\bcompil(?:e|ation)\s+(?:errors?|fail\w*)",
    re.IGNORECASE,
)
_WHOLE_FILE = re.compile(r"\b(?:th(?:is|e)|whole|entire|full|complete)\s+file\b", re.IGNORECASE)
_WHOLE_DOCUMENT = re.compile(
    r"\b(?:whole|entire|full|complete)\s+(?:document|paper|text|manuscript|thesis|article"
    r"|report|draft|thing)\b"
    r"|\b(?:the|this|my|our)\s+(?:document|paper|manuscript|thesis|article|report|draft)\b"
    r"|\beverything\b|\bthroughout\b|\ball\s+(?:the\s+)?(?:sections|paragraphs|text)\b",
    re.IGNORECASE,
)
_INSERT = re.compile(
    r"\b(?:add|insert|append|include|put|create)\w*\b[^.?!]{0,60}?"
    r"\b(?:tables?|figures?|equations?|paragraphs?|algorithms?|listings?)\b",
    re.IGNORECASE,
)
_SENTENCE = re.compile(
    r"\b(?:add|insert|append|write|include)\w*\b[^.?!]{0,40}?\bsentences?\b", re.IGNORECASE
)
_REMOVE = re.compile(
    r"\b(?:remove|delete|drop)\w*\b[^.?!]{0,60}?\b(?:sections?|subsections?|chapters?|parts?)\b",
    re.IGNORECASE,
)
# Something smaller than a section named before it: "remove the first paragraph of
# the Method section" removes that paragraph, which is a rewrite, not the recipe.
_PART_OF_SECTION = re.compile(
    r"\b(?:paragraphs?|sentences?|lines?|words?|items?|bullets?|figures?|tables?|equations?"
    r"|citations?|references?|footnotes?|examples?)\b",
    re.IGNORECASE,
)
_RENAME = re.compile(r"\b(?:renam\w*|retitl\w*)\b", re.IGNORECASE)
# What a rename names when it is not a heading: "rename the variable x to y" is a rewrite.
_NOT_A_HEADING = re.compile(
    r"\b(?:variables?|symbols?|macros?|commands?|labels?|keys?|figures?|tables?|equations?"
    r"|notations?|terms?|words?|functions?|parameters?|files?|methods? (?:called|named))\b",
    re.IGNORECASE,
)
_CITE = re.compile(
    r"\bcit(?:e|es|ed|ing|ation|ations)\b|\badd\w*\b[^.?!]{0,30}?\breferences?\b"
    r"|@[A-Za-z]+\s*\{",
    re.IGNORECASE,
)
_QUOTED = re.compile(
    r'"([^"\n]{2,})"|“([^”\n]{2,})”|‘([^’\n]{2,})’|``([^\n]{2,}?)\'\''
    r"|(?<![\w'])'([^'\n]{2,})'(?![\w'])"
)
_ORDINALS: Final = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
}
_NUMBERED = re.compile(r"\b(chapter|section|subsection)\s+(\d+(?:\.\d+)*)\b", re.IGNORECASE)
_ORDINAL = re.compile(
    r"\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last|\d+(?:st|nd|rd|th))"
    r"\s+(chapter|section|subsection)\b",
    re.IGNORECASE,
)
_LEVELS: Final = {"chapter": 0, "section": 1, "subsection": 2}
_MATH_ENVIRONMENTS: Final = frozenset(
    {"equation", "align", "gather", "multline", "eqnarray", "displaymath", "flalign", "alignat"}
)
_TABLE_ENVIRONMENTS: Final = ("table", "longtable", "tabularx", "tabular")
_FIGURE_ENVIRONMENTS: Final = ("figure", "wrapfigure", "subfigure")
_LIST_ENVIRONMENTS: Final = frozenset({"itemize", "enumerate", "description"})
_BEGIN_DOCUMENT = re.compile(r"\\begin\s*\{document\}")
_END_DOCUMENT = re.compile(r"\\end\s*\{document\}")
_PROSE_COMMAND = re.compile(r"\\[A-Za-z@]+\*?(?:\[[^\]]*\])?(?:\{[^{}]*\})*|\$[^$]*\$|[{}]")
_PROSE_WORD = re.compile(r"[A-Za-z]{3,}")
_EDGE_PUNCTUATION = ".,;:!?()[]{}\"'“”‘’`"
_HEADING_COMMANDS: Final = {
    -1: "part",
    0: "chapter",
    1: "section",
    2: "subsection",
    3: "subsubsection",
    4: "paragraph",
    5: "subparagraph",
}
# A rename's new title: a quoted phrase after "to", else what follows the last "to".
_TITLE_QUOTED = re.compile(
    r"\bto\s+(?:\"([^\"\n]+)\"|“([^”\n]+)”|‘([^’\n]+)’|``([^\n]+?)''|'([^'\n]+)')",
    re.IGNORECASE,
)
_TITLE_TO = re.compile(r"\bto\s+", re.IGNORECASE)
_TITLE_END = re.compile(r"(?:\s*,?\s*please)?\s*[.!]*\s*$", re.IGNORECASE)
# Words that start a description of a title, not a title: "to something shorter".
_NOT_A_TITLE: Final = frozenset(
    {
        "a",
        "an",
        "anything",
        "be",
        "better",
        "describe",
        "fit",
        "less",
        "make",
        "match",
        "more",
        "read",
        "reflect",
        "say",
        "show",
        "something",
        "sound",
        "suit",
        "use",
    }
)


def is_compile_fix(message: str) -> bool:
    """True when the message asks to fix compile errors (rule 4), which waits for the Baseline."""
    return _COMPILE_FIX.search(message) is not None


def parse_new_title(message: str) -> str | None:
    """A rename's new title: `to "..."`, else `to X` at the end of the message; None if neither.

    A trailing "please" and full stop are dropped. Text that reads as a
    description of a title ("to something shorter", "to be clearer") is no
    title, so the recipe asks the model for one.
    """
    quoted = list(_TITLE_QUOTED.finditer(message))
    if quoted:
        title = " ".join(next(g for g in quoted[-1].groups() if g).split())
        return title or None
    found = list(_TITLE_TO.finditer(message))
    if not found:
        return None
    tail = _TITLE_END.sub("", message[found[-1].end() :])
    if "\n" in tail.strip():
        return None
    title = " ".join(tail.split()).strip("\"'“”‘’`.,;:!")
    if not title or len(title) > _TITLE_CHARS:
        return None
    if title.split()[0].casefold() in _NOT_A_TITLE:
        return None
    return title


def _action(message: str, question: bool) -> tuple[Action, bool]:
    """The action of a request, and whether it adds a sentence (§4.3 step 2)."""
    if question:
        return "answer", False
    rename = _RENAME.search(message)
    if rename is not None:
        named = message[rename.end() :]
        to = list(_TITLE_TO.finditer(named))
        if not _NOT_A_HEADING.search(named[: to[-1].start()] if to else named):
            return "rename", False
    remove = _REMOVE.search(message)
    if remove is not None and not _PART_OF_SECTION.search(remove[0]):
        return "remove", False
    if _INSERT.search(message):
        return "insert", False
    if _CITE.search(message):
        return "cite", False
    return "rewrite", _SENTENCE.search(message) is not None


# -- the document ----------------------------------------------------------------------


@dataclass
class _Doc:
    """The staged text as the rules see it, with per-file Outlines built on demand."""

    view: Staging
    outline: Outline
    chars_per_token: float
    _texts: dict[str, str | None] = field(default_factory=lambda: {})
    _outlines: dict[str, Outline] = field(default_factory=lambda: {})
    _document: tuple[str, ...] | None = None

    def text(self, path: str) -> str | None:
        if path not in self._texts:
            try:
                self._texts[path] = self.view.read(path).text
            except ToolError:
                self._texts[path] = None
        return self._texts[path]

    def lines(self, path: str) -> list[str]:
        text = self.text(path)
        if not text:
            return []
        lines = text.split("\n")
        if lines[-1] == "":
            lines.pop()
        return lines

    def document(self) -> tuple[str, ...]:
        """The Root file and the files it includes, in the order they first appear."""
        if self._document is None:
            order: list[str] = []

            def visit(path: str) -> None:
                if path in order or self.text(path) is None:
                    return
                order.append(path)
                for target in self.outline.inputs.get(path, ()):
                    visit(target)

            visit(self.outline.root_file)
            self._document = tuple(order)
        return self._document

    def tex_files(self) -> list[str]:
        """Every readable `.tex` file: the document's first, then the others by path."""
        others = [
            p
            for p in self.view.paths()
            if p.lower().endswith(".tex") and p not in self.document() and self.text(p) is not None
        ]
        return [*self.document(), *others]

    def outline_of(self, path: str) -> Outline:
        """The document's Outline for a file in the document, else one of that file alone."""
        if path in self.document():
            return self.outline
        if path not in self._outlines:
            self._outlines[path] = build_outline(
                lambda p: self.text(p) or "", [path] if self.text(path) is not None else [], path
            )
        return self._outlines[path]

    def order(self, path: str, line: int) -> tuple[int, int, int]:
        """A sort key in document order; files outside the document follow, by path."""
        if path in self.document():
            return (0, self.outline.order(path, line), 0)
        return (1, self.tex_files().index(path) if path in self.tex_files() else 0, line)

    def environments(self, path: str) -> list[EnvSpan]:
        return [e for e in self.outline_of(path).environments if e.path == path]

    def paragraph(self, path: str, line: int) -> tuple[int, int] | None:
        return self.outline_of(path).paragraph_at(path, line)

    def headings(self, path: str | None = None) -> tuple[Heading, ...]:
        if path is None:
            return self.outline.headings
        return tuple(h for h in self.outline_of(path).headings if h.path == path)

    def section_at(self, path: str, line: int) -> Heading | None:
        return self.outline_of(path).section_at(path, line)

    def body(self, path: str) -> tuple[int, int]:
        """The lines of a file that hold the document body: after `\\begin{document}` in it."""
        lines = self.lines(path)
        first, last = 1, len(lines)
        for n, line in enumerate(lines, start=1):
            code = strip_comment(line)
            if _BEGIN_DOCUMENT.search(code):
                first = n + 1
            elif _END_DOCUMENT.search(code):
                last = n - 1
                break
        return first, last

    def tokens(self, path: str, start: int, end: int) -> int:
        lines = self.lines(path)[start - 1 : end]
        return math.ceil(len("\n".join(lines)) / self.chars_per_token)

    def fits(self, path: str, start: int, end: int) -> bool:
        return end - start + 1 <= REGION_LINES and self.tokens(path, start, end) <= REGION_TOKENS

    def label(self, path: str, start: int, end: int, kind: RegionKind) -> str:
        heading = self.section_at(path, start)
        place = heading.title if heading is not None and heading.title else path
        if kind == "paragraph" and heading is not None:
            return f"{place}, paragraph {self._paragraph_number(heading, start)}"
        if kind == "section":
            return place
        span = f"L{start}" if start >= end else f"L{start}-L{end}"
        return f"{place}, {path} {span}"

    def _paragraph_number(self, heading: Heading, line: int) -> int:
        count, previous = 0, None
        for n in range(heading.line + 1, line + 1):
            found = self.paragraph(heading.path, n)
            if found is not None and found != previous:
                count += 1
                previous = found
        return max(count, 1)


def in_preamble(text: str, line: int) -> bool:
    """True when the line comes before the text's `\\begin{document}` line."""
    for n, code in enumerate(text.split("\n"), start=1):
        if _BEGIN_DOCUMENT.search(strip_comment(code)):
            return line < n
    return False


def region_text(view: Staging, region: Region) -> str:
    """The staged text of a Region's lines; empty for an insertion point."""
    if region.insertion:
        return ""
    try:
        text = view.read(region.path).text
    except ToolError:
        return ""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines[region.start_line - 1 : region.end_line])


# -- the rules -------------------------------------------------------------------------


@dataclass(frozen=True)
class _Found:
    """What a rule found: spans with their kind, and the heading of a section target."""

    rule: str
    spans: tuple[tuple[str, int, int, RegionKind, Heading | None, str | None], ...]
    notices: tuple[tuple[NoticeCode, str], ...] = ()
    more: tuple[str, int] | None = None  # where work left for later starts
    question: str | None = None  # the rule matched more than one place: ask which


def locate(
    view: Staging,
    outline: Outline,
    request: TurnRequest,
    memory: ThreadMemory,
    diagnostics: Sequence[DiagnosticView],
    *,
    chars_per_token: float = _DEFAULT_CHARS_PER_TOKEN,
) -> Plan | NeedsRouter:
    """The Plan of a guided Turn, or NeedsRouter when no rule matches (see the module doc).

    `diagnostics` are the Baseline's, in staged lines; `chars_per_token` sizes
    Regions against the cap.
    """
    doc = _Doc(view, outline, chars_per_token)
    message = request.message
    editor = _usable_editor(doc, request.editor)
    question = classify_intent(message, request.editor) == "question"
    action, sentence = _action(message, question)
    if not doc.tex_files():
        return Plan("clarify", (), "none", question=CLARIFY_QUESTION)
    if action == "answer":
        return Plan("answer", _forced_read(doc, editor, message), "excerpt")
    title = parse_new_title(message) if action == "rename" else None
    where = message.replace(title, " ") if title else message  # a new title names no place

    rules: tuple[Callable[[], _Found | None], ...] = (
        lambda: _rule_selection(doc, editor),
        lambda: _rule_anaphor(doc, editor, message, memory),
        lambda: _rule_deictic(doc, editor, message),
        lambda: _rule_compile_fix(doc, message, diagnostics),
        lambda: _rule_phrase(doc, editor, where),
        lambda: _rule_heading(doc, editor, where, action),
        lambda: _rule_whole(doc, editor, message),
    )
    found = next((f for f in (rule() for rule in rules) if f is not None), None)
    if found is None:
        active = editor.path if editor is not None else None
        return NeedsRouter(candidates(view, outline, active))
    return _plan(doc, action, sentence, found, new_title=title)


def _usable_editor(doc: _Doc, editor: EditorContext | None) -> EditorContext | None:
    if editor is None or doc.text(editor.path) is None:
        return None
    return editor


def _plan(
    doc: _Doc, action: Action, sentence: bool, found: _Found, *, new_title: str | None = None
) -> Plan:
    """Shape what a rule found for the action, cap the Regions, and order them."""
    if found.question is not None:
        return Plan("clarify", (), found.rule, question=found.question)
    notices = list(found.notices)
    regions: list[Region] = []
    for path, start, end, kind, heading, focus in found.spans:
        shaped = _shape(doc, action, sentence, path, start, end, kind, heading)
        if shaped is None:
            continue
        path, start, end, kind = shaped
        regions.extend(_capped(doc, path, start, end, kind, focus, notices))
    regions.sort(key=lambda r: doc.order(r.path, r.start_line))
    more = found.more
    if len(regions) > MAX_TARGETS:
        cut = regions[MAX_TARGETS]
        regions = regions[:MAX_TARGETS]
        more = (cut.path, cut.start_line)
    if more is not None:
        last = regions[-1] if regions else None
        upto = f", up to {last.path} line {last.end_line}" if last is not None else ""
        notices.append(
            (
                "continued_later",
                f"This turn changes {len(regions)} part{'s' if len(regions) != 1 else ''}"
                f"{upto}. Ask again to continue from {more[0]} line {more[1]}.",
            )
        )
    if not regions:
        return Plan("clarify", (), found.rule, question=CLARIFY_QUESTION, notices=tuple(notices))
    return Plan(
        action,
        tuple(regions),
        found.rule,
        new_title=new_title,
        notices=tuple(dict.fromkeys(notices)),
    )


def _shape(
    doc: _Doc,
    action: Action,
    sentence: bool,
    path: str,
    start: int,
    end: int,
    kind: RegionKind,
    heading: Heading | None,
) -> tuple[str, int, int, RegionKind] | None:
    """The span the action works on: a section's heading, its end, or its last paragraph."""
    if action == "remove" and heading is not None:
        return path, heading.line, heading.end_line, "section"
    if action == "rename" and heading is not None:
        return path, heading.line, heading.line, "section"
    if action == "insert":
        after = end
        if heading is not None:
            try:
                after = insertion_point(doc.outline_of(path), heading, where="end")[1]
            except ValueError:  # pragma: no cover: the heading comes from that Outline
                after = heading.end_line
        return path, after + 1, after, "insertion"
    if sentence and kind in ("section", "file"):
        last = _last_paragraph(doc, path, start, end)
        if last is not None:
            return path, last[0], last[1], "paragraph"
    if start > end:
        return path, start, end, "insertion"
    return path, start, end, kind


def _last_paragraph(doc: _Doc, path: str, start: int, end: int) -> tuple[int, int] | None:
    for line in range(end, start - 1, -1):
        found = doc.paragraph(path, line)
        if found is not None:
            return max(found[0], start), min(found[1], end)
    return None


def _capped(
    doc: _Doc,
    path: str,
    start: int,
    end: int,
    kind: RegionKind,
    focus: str | None,
    notices: list[tuple[NoticeCode, str]],
) -> list[Region]:
    """The span as Regions within the cap, split at blank lines when it is larger."""
    if kind == "insertion" or doc.fits(path, start, end):
        return [Region(path, start, end, kind, doc.label(path, start, end, kind), focus)]
    pieces = _split(doc, path, start, end)
    notices.append(
        (
            "region_split",
            f"{path} lines {start}-{end} are too long for one step, so they are rewritten "
            f"in {len(pieces)} parts.",
        )
    )
    label = doc.label(path, start, end, kind)
    return [
        Region(path, a, b, kind, f"{label}, part {i} of {len(pieces)}")
        for i, (a, b) in enumerate(pieces, start=1)
    ]


def _split(doc: _Doc, path: str, start: int, end: int) -> list[tuple[int, int]]:
    """Consecutive pieces within the cap, cut at blank lines outside environments.

    A paragraph that alone exceeds the cap is cut at line boundaries.
    """
    lines = doc.lines(path)
    inside = [
        (e.start, e.end) for e in doc.environments(path) if e.name != "document" and e.end > e.start
    ]

    def free(n: int) -> bool:
        return not lines[n - 1].strip() and not any(a < n < b for a, b in inside)

    chunks: list[tuple[int, int]] = []
    first: int | None = None
    for n in range(start, end + 1):
        if free(n):
            if first is not None:
                chunks.append((first, n - 1))
                first = None
        elif first is None:
            first = n
    if first is not None:
        chunks.append((first, end))

    pieces: list[tuple[int, int]] = []
    for a, b in chunks:
        if pieces and doc.fits(path, pieces[-1][0], b):
            pieces[-1] = (pieces[-1][0], b)
        elif doc.fits(path, a, b):
            pieces.append((a, b))
        else:
            pieces.extend(_cut_lines(doc, path, a, b))
    return pieces


def _cut_lines(doc: _Doc, path: str, start: int, end: int) -> list[tuple[int, int]]:
    pieces: list[tuple[int, int]] = []
    a = start
    while a <= end:
        b = a
        while b < end and doc.fits(path, a, b + 1):
            b += 1
        pieces.append((a, b))
        a = b + 1
    return pieces


# Rule 1 --------------------------------------------------------------------------------


def _rule_selection(doc: _Doc, editor: EditorContext | None) -> _Found | None:
    if editor is None or editor.selection is None:
        return None
    sel = editor.selection
    if (sel.start_line, sel.start_col) == (sel.end_line, sel.end_col):
        return None  # an empty selection is a cursor
    path = editor.path
    last = sel.end_line - 1 if sel.end_col == 1 and sel.end_line > sel.start_line else sel.end_line
    to_staged = _to_staged(doc, path)
    start, end = to_staged(sel.start_line), to_staged(max(last, sel.start_line))
    start, end = _widened(doc, path, start, max(start, end))
    focus = None
    if sel.start_line == last and sel.end_line == sel.start_line:
        base = doc.view.base.files.get(path)
        base_lines = (base.text if base is not None else doc.text(path) or "").split("\n")
        if 1 <= sel.start_line <= len(base_lines):
            line = base_lines[sel.start_line - 1]
            picked = line[sel.start_col - 1 : sel.end_col - 1]
            staged = doc.lines(path)[start - 1] if start == end else ""
            if picked.strip() and picked != line and picked in staged:
                focus = picked
    return _Found("1", ((path, start, end, "selection", None, focus),))


def _widened(doc: _Doc, path: str, start: int, end: int) -> tuple[int, int]:
    """The span grown until it cuts no environment (other than `document`)."""
    spans = [(e.start, e.end) for e in doc.environments(path) if e.name != "document"]
    changed = True
    while changed:
        changed = False
        for a, b in spans:
            cuts = (start <= a <= end) != (start <= b <= end)
            if cuts:
                start, end = min(start, a), max(end, b)
                changed = True
    return start, end


def _to_staged(doc: _Doc, path: str) -> Callable[[int], int]:
    """Maps a line of the file's base text to its line in the staged text."""
    base = doc.view.base.files.get(path)
    return line_mapper(base.text if base is not None else "", doc.text(path) or "")


def line_mapper(old: str, new: str) -> Callable[[int], int]:
    """Maps a 1-based line of `old` to the matching line of `new`.

    Unchanged lines map exactly; a changed line maps to the nearest line of
    the text that replaced it; a line past the end maps to the last line.
    """
    if old == new:
        return lambda line: line
    old_lines, new_lines = old.split("\n"), new.split("\n")
    opcodes = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False).get_opcodes()
    last = max(1, len(new_lines) - (1 if new_lines and new_lines[-1] == "" else 0))

    def mapped(line: int) -> int:
        index = line - 1
        for tag, i1, i2, j1, j2 in opcodes:
            if i1 <= index < i2:
                if tag == "equal":
                    return j1 + (index - i1) + 1
                return min(j1 + (index - i1), max(j2 - 1, j1)) + 1
        return last

    return mapped


# Rule 2 --------------------------------------------------------------------------------


def _rule_anaphor(
    doc: _Doc, editor: EditorContext | None, message: str, memory: ThreadMemory
) -> _Found | None:
    if editor is not None and editor.selection is not None:
        return None
    words = message.split()
    anaphor = _ANAPHOR.search(message) is not None or (
        len(words) <= 5 and _COMPARATIVE.search(message) is not None
    )
    if not anaphor:
        return None
    recent = memory.records[-_MEMORY_RECORDS:]
    record = next((r for r in reversed(recent) if r.targets), None)
    if record is None:
        return None
    # A phrase or a heading the message names is a more specific target.
    if _QUOTED.search(message) or _named_headings(doc, None, message):
        return None
    spans: list[tuple[str, int, int, RegionKind, Heading | None, str | None]] = []
    unchanged = record is memory.records[-1] and not memory.since_last_turn
    # After a citation, "it" is the cited text, not the bibliography entry the Turn added.
    texts = any(not ref.path.lower().endswith(".bib") for ref in record.targets)
    for ref, added in zip(record.targets, _added_chunks(record), strict=True):
        if texts and ref.path.lower().endswith(".bib"):
            continue
        found = _refind(doc, ref, added, unchanged=unchanged)
        if found is not None:
            spans.append((ref.path, found[0], found[1], "previous", None, None))
    return _Found("2", tuple(spans)) if spans else None


def _added_chunks(record: TurnRecord) -> list[list[str]]:
    """The added text of each target of a Turn record, as stripped lines, in target order."""
    text = record.added_text
    lines = [line.strip() for line in text.split("\n")] if text else []
    chunks: list[list[str]] = []
    at = 0
    for ref in record.targets:
        count = max(0, ref.end_line - ref.start_line + 1)
        chunks.append(lines[at : at + count])
        at += count
    return chunks


def _refind(
    doc: _Doc, ref: RegionRef, added: Sequence[str], *, unchanged: bool
) -> tuple[int, int] | None:
    lines = [line.strip() for line in doc.lines(ref.path)]
    if not lines:
        return None
    wanted = list(added)
    if any(wanted):
        k = len(wanted)
        hits = [
            p
            for p in range(len(lines) - k + 1)
            if lines[p : p + k - 1] == wanted[:-1]
            and (lines[p + k - 1] == wanted[-1] or lines[p + k - 1].startswith(wanted[-1]))
        ]
        if hits:
            p = min(hits, key=lambda h: abs(h + 1 - ref.start_line))
            return p + 1, p + k
    if unchanged and 1 <= ref.start_line <= ref.end_line <= len(lines):
        base = doc.view.base.files.get(ref.path)
        if base is not None and base.text != doc.text(ref.path):  # the open Proposal is here
            return ref.start_line, ref.end_line
    return None


# Rule 3 --------------------------------------------------------------------------------


def _rule_deictic(doc: _Doc, editor: EditorContext | None, message: str) -> _Found | None:
    if editor is None:
        return None
    cursor = editor.cursor_line
    if cursor is None and editor.selection is not None:
        cursor = editor.selection.start_line  # an empty selection
    found = _DEICTIC.search(message)
    if cursor is None or found is None:
        return None
    what = (found[1] or found[2]).lower()
    path = editor.path
    line = min(max(1, _to_staged(doc, path)(cursor)), max(1, len(doc.lines(path))))
    if what in ("section", "subsection", "chapter"):
        heading = doc.section_at(path, line)
        if heading is None:
            return None
        start, end = _section_body(doc, heading)
        return _Found("3", ((heading.path, start, end, "section", heading, None),))
    if what in ("equation", "formula"):
        env = _environment_at(doc, path, line, lambda name: name.rstrip("*") in _MATH_ENVIRONMENTS)
    elif what == "table":
        env = _environment_at(doc, path, line, _named(_TABLE_ENVIRONMENTS))
    elif what == "figure":
        env = _environment_at(doc, path, line, _named(_FIGURE_ENVIRONMENTS))
    elif what == "list":
        env = _environment_at(doc, path, line, lambda name: name in _LIST_ENVIRONMENTS)
    elif what == "environment":
        env = _environment_at(doc, path, line, lambda name: name != "document", outer=False)
    else:
        span = _paragraph_near(doc, path, line)
        if span is None:
            return None
        return _Found("3", ((path, span[0], span[1], "paragraph", None, None),))
    if env is None:
        return None
    return _Found("3", ((path, env.start, env.end, "environment", None, None),))


def _named(names: Sequence[str]) -> Callable[[str], bool]:
    """Matches the first name of `names` that an environment has, starred or not."""
    return lambda name: name.rstrip("*") in names


def _environment_at(
    doc: _Doc, path: str, line: int, wanted: Callable[[str], bool], *, outer: bool = True
) -> EnvSpan | None:
    """The outermost (or innermost) wanted environment around the line."""
    around = [e for e in doc.environments(path) if e.start <= line <= e.end and wanted(e.name)]
    if not around:
        return None
    around.sort(key=lambda e: (e.start, -e.end))
    return around[0] if outer else around[-1]


def _paragraph_near(doc: _Doc, path: str, line: int) -> tuple[int, int] | None:
    """The paragraph holding the line, else the nearest one above it, else below it."""
    total = len(doc.lines(path))
    for n in [*range(line, 0, -1), *range(line + 1, total + 1)]:
        found = doc.paragraph(path, n)
        if found is not None:
            return found
    return None


def _section_body(doc: _Doc, heading: Heading) -> tuple[int, int]:
    """A heading's body: after its line and its `\\label` line, without blank edges."""
    start = heading.line + 1
    info = doc.outline_of(heading.path).labels.get(heading.label) if heading.label else None
    if info is not None and info.path == heading.path and info.line == start:
        start += 1
    end = heading.end_line
    lines = doc.lines(heading.path)
    while start <= end and not lines[start - 1].strip():
        start += 1
    while end >= start and not lines[end - 1].strip():
        end -= 1
    return start, end


# Rule 4 --------------------------------------------------------------------------------


def _rule_compile_fix(
    doc: _Doc, message: str, diagnostics: Sequence[DiagnosticView]
) -> _Found | None:
    if not is_compile_fix(message):
        return None
    by_path: dict[str, list[tuple[int, int]]] = {}
    for d in diagnostics:
        if d.severity != "error" or d.file is None or d.line is None:
            continue
        total = len(doc.lines(d.file))
        if not total:
            continue
        line = min(max(1, d.line), total)
        a, b = max(1, line - DIAGNOSTIC_RADIUS), min(total, line + DIAGNOSTIC_RADIUS)
        by_path.setdefault(d.file, []).append(_widened(doc, d.file, a, b))
    spans: list[tuple[str, int, int, RegionKind, Heading | None, str | None]] = []
    for path, found in by_path.items():
        merged: list[tuple[int, int]] = []
        for a, b in sorted(found):
            if merged and a <= merged[-1][1] + 1:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        spans.extend((path, a, b, "diagnostic", None, None) for a, b in merged)
    return _Found("4", tuple(spans)) if spans else None


# Rule 5 --------------------------------------------------------------------------------


def _rule_phrase(doc: _Doc, editor: EditorContext | None, message: str) -> _Found | None:
    files = doc.tex_files()
    if editor is not None and editor.path in files:
        files = [editor.path, *[p for p in files if p != editor.path]]
    quotes = [next(g for g in m.groups() if g) for m in _QUOTED.finditer(message)]
    for quote in quotes:
        hit = _find_once(doc, files, quote.split())
        if hit is not None:
            return _phrase_found(doc, *hit)
    rest = _QUOTED.sub(" ", message)
    words = [w.strip(_EDGE_PUNCTUATION) for w in rest.split()][:_RUN_SOURCE_WORDS]
    words = [w for w in words if w]
    low, high = _RUN_WORDS
    for size in range(min(high, len(words)), low - 1, -1):
        for at in range(len(words) - size + 1):
            hit = _find_once(doc, files, words[at : at + size])
            if hit is not None:
                return _phrase_found(doc, *hit)
    return None


def _find_once(
    doc: _Doc, files: Sequence[str], words: Sequence[str]
) -> tuple[str, int, int] | None:
    """The one place the words appear (spacing aside, any case): the active file first."""
    if not words:
        return None
    pattern = re.compile(r"\s+".join(re.escape(w) for w in words), re.IGNORECASE)
    found: list[tuple[str, int, int]] = []
    for index, path in enumerate(files):
        text = doc.text(path) or ""
        starts = _line_starts(text)
        for match in pattern.finditer(text):
            first = bisect.bisect_right(starts, match.start())
            last = bisect.bisect_right(starts, max(match.start(), match.end() - 1))
            found.append((path, first, last))
            if len(found) > 1:
                return None
        if index == 0 and found:
            return found[0]
    return found[0] if len(found) == 1 else None


def _line_starts(text: str) -> list[int]:
    return [0, *(m.end() for m in re.finditer(r"\n", text))]


def _phrase_found(doc: _Doc, path: str, first: int, last: int) -> _Found:
    a = doc.paragraph(path, first)
    b = doc.paragraph(path, last)
    start = a[0] if a is not None else first
    end = b[1] if b is not None else last
    return _Found("5", ((path, start, max(start, end), "paragraph", None, None),))


# Rule 6 --------------------------------------------------------------------------------


def _rule_heading(
    doc: _Doc, editor: EditorContext | None, message: str, action: Action
) -> _Found | None:
    named = _named_headings(doc, editor.path if editor is not None else None, message)
    if len(named) > 1 and action in _RECIPES:
        return _Found("6", (), question=_which_section(named))
    if len(named) != 1:
        return None
    [heading] = named
    start, end = _section_body(doc, heading)
    return _Found("6", ((heading.path, start, end, "section", heading, None),))


def _which_section(headings: Sequence[Heading]) -> str:
    """The question a recipe asks when a section name matches several headings."""
    shown = [f"{_heading_text(h)} ({h.path} line {h.line})" for h in headings[:_WHICH_SHOWN]]
    more = len(headings) - len(shown)
    if more:
        listed = f"{', '.join(shown)} or {more} more"
    else:
        listed = f"{', '.join(shown[:-1])} or {shown[-1]}"
    return f"Which section do you mean: {listed}? Select it, or name it by its label or number."


def _heading_text(heading: Heading) -> str:
    return f"\\{_HEADING_COMMANDS.get(heading.level, 'section')}{{{heading.title}}}"


def _named_headings(doc: _Doc, active: str | None, message: str) -> list[Heading]:
    """The headings the message names, best first; more than one means it is ambiguous."""
    headings = doc.headings()
    if not headings:
        return []
    by_label = [
        h
        for h in headings
        if h.label and re.search(rf"(?<![\w:.-]){re.escape(h.label)}(?![\w:.-])", message)
    ]
    if by_label:
        return _prefer(by_label, active)
    labels = doc.outline.labels
    for key, info in labels.items():
        if re.search(rf"(?<![\w:.-]){re.escape(key)}(?![\w:.-])", message):
            heading = doc.section_at(info.path, info.line)
            if heading is not None:
                return [heading]
    by_number = _by_ordinal(headings, message)
    if by_number is not None:
        return [by_number]
    return _prefer(_by_title(headings, message), active)


def _prefer(headings: Sequence[Heading], active: str | None) -> list[Heading]:
    unique = list(dict.fromkeys(headings))
    if len(unique) > 1 and active is not None:
        own = [h for h in unique if h.path == active]
        if len(own) == 1:
            return own
    return unique


def _by_ordinal(headings: Sequence[Heading], message: str) -> Heading | None:
    found = _NUMBERED.search(message)
    if found is not None:
        return _numbered_heading(headings, found[1].lower(), [int(n) for n in found[2].split(".")])
    found = _ORDINAL.search(message)
    if found is None:
        return None
    word, kind = found[1].lower(), found[2].lower()
    level = _level(headings, kind)
    if level is None:
        return None
    at_level = [h for h in headings if h.level == level]
    if word == "last":
        return at_level[-1] if at_level else None
    number = _ORDINALS.get(word) or int(re.sub(r"\D", "", word) or 0)
    return at_level[number - 1] if 1 <= number <= len(at_level) else None


def _level(headings: Sequence[Heading], kind: str) -> int | None:
    """The level "section", "subsection" or "chapter" names in this document."""
    levels = sorted({h.level for h in headings if h.level >= 0})
    if not levels:
        return None
    wanted = _LEVELS[kind]
    return wanted if wanted in levels else None


def _numbered_heading(headings: Sequence[Heading], kind: str, numbers: list[int]) -> Heading | None:
    """'Section 2.1': the first subsection of the second section, in document order.

    With chapters, a dotted section number counts from the chapter: section
    2.1 is the first section of chapter 2.
    """
    level = _level(headings, kind)
    if level is None:
        return None
    if level - (len(numbers) - 1) in {h.level for h in headings}:
        level -= len(numbers) - 1
    scope = list(headings)
    found: Heading | None = None
    for depth, number in enumerate(numbers):
        at_level = [h for h in scope if h.level == level + depth]
        if not 1 <= number <= len(at_level):
            return None
        found = at_level[number - 1]
        after = headings.index(found)
        scope = []
        for h in headings[after + 1 :]:
            if h.level <= found.level:
                break
            scope.append(h)
    return found


def _by_title(headings: Sequence[Heading], message: str) -> list[Heading]:
    """Headings whose title the message holds, exactly or at a similarity of at least 0.8."""
    text = " ".join(message.casefold().split())
    words = [w.strip(_EDGE_PUNCTUATION) for w in text.split()]
    exact: list[tuple[int, Heading]] = []
    close: list[tuple[float, Heading]] = []
    for heading in headings:
        title = " ".join(heading.title.casefold().split())
        if len(title) < 3:
            continue
        if re.search(rf"(?<!\w){re.escape(title)}(?!\w)", text):
            exact.append((len(title), heading))
            continue
        size = len(title.split())
        best = 0.0
        for width in {max(1, size - 1), size, size + 1}:
            for at in range(len(words) - width + 1):
                window = " ".join(words[at : at + width])
                if len(window) < 3:
                    continue
                best = max(best, difflib.SequenceMatcher(None, window, title).ratio())
        if best >= 0.8:
            close.append((best, heading))
    if exact:
        longest = max(length for length, _ in exact)
        return [h for length, h in exact if length == longest]
    if close:
        top = max(score for score, _ in close)
        return [h for score, h in close if score == top]
    return []


# Rule 7 --------------------------------------------------------------------------------


def _rule_whole(doc: _Doc, editor: EditorContext | None, message: str) -> _Found | None:
    if _WHOLE_FILE.search(message):
        files = [editor.path if editor is not None else doc.outline.root_file]
    elif _WHOLE_DOCUMENT.search(message):
        files = list(doc.document()) or ([editor.path] if editor is not None else [])
    else:
        return None
    spans: list[tuple[str, int, int]] = []
    for path in files:
        if doc.text(path) is None:
            continue
        first, last = doc.body(path) if path == doc.outline.root_file else (1, len(doc.lines(path)))
        previous: tuple[int, int] | None = None
        for n in range(first, last + 1):
            found = doc.paragraph(path, n)
            if found is None or found == previous:
                continue
            previous = found
            a, b = max(found[0], first), min(found[1], last)
            if _has_prose(doc.lines(path)[a - 1 : b]):
                spans.append((path, a, b))
    if not spans:
        return None
    spans.sort(key=lambda s: doc.order(s[0], s[1]))
    kept = spans[:MAX_TARGETS]
    more = (spans[MAX_TARGETS][0], spans[MAX_TARGETS][1]) if len(spans) > MAX_TARGETS else None
    return _Found("7", tuple((p, a, b, "paragraph", None, None) for p, a, b in kept), more=more)


def _has_prose(lines: Iterable[str]) -> bool:
    """True when the lines hold words outside commands and inline math."""
    text = " ".join(strip_comment(line) for line in lines)
    return len(_PROSE_WORD.findall(_PROSE_COMMAND.sub(" ", text))) >= 2


# -- the forced read of a question (agent design §4.1) ---------------------------------


def _forced_read(doc: _Doc, editor: EditorContext | None, message: str) -> tuple[Region, ...]:
    """The selection; the section at the cursor; a named heading; the active file; the document."""
    if editor is not None:
        path = editor.path
        to_staged = _to_staged(doc, path)
        sel = editor.selection
        if sel is not None and (sel.start_line, sel.start_col) != (sel.end_line, sel.end_col):
            last = (
                sel.end_line - 1
                if sel.end_col == 1 and sel.end_line > sel.start_line
                else sel.end_line
            )
            a, b = to_staged(sel.start_line), to_staged(max(last, sel.start_line))
            return (Region(path, a, max(a, b), "selection", doc.label(path, a, b, "selection")),)
        cursor = editor.cursor_line
        if cursor is not None:
            heading = doc.section_at(path, to_staged(cursor))
            if heading is not None:
                return (_whole_section(doc, heading),)
    named = _named_headings(doc, editor.path if editor is not None else None, message)
    if len(named) == 1:
        return (_whole_section(doc, named[0]),)
    paths = [editor.path] if editor is not None else list(doc.document()) or doc.tex_files()[:1]
    return tuple(
        Region(p, 1, len(doc.lines(p)), "file", p) for p in paths if doc.text(p) is not None
    )


def _whole_section(doc: _Doc, heading: Heading) -> Region:
    return Region(heading.path, heading.line, heading.end_line, "section", heading.title)


# -- router candidates -----------------------------------------------------------------


def candidates(view: Staging, outline: Outline, active: str | None) -> tuple[Candidate, ...]:
    """Numbered places of the active file (else the Root file): headings and paragraph openings.

    In line order, at most `MAX_CANDIDATES`, numbered from 1.
    """
    doc = _Doc(view, outline, _DEFAULT_CHARS_PER_TOKEN)
    path = active if active is not None and doc.text(active) is not None else outline.root_file
    lines = doc.lines(path)
    if not lines:
        return ()
    places: list[tuple[int, int, str, Literal["section", "paragraph"]]] = [
        (h.line, h.end_line, lines[h.line - 1].strip(), "section") for h in doc.headings(path)
    ]
    first, last = doc.body(path) if path == outline.root_file else (1, len(lines))
    previous: tuple[int, int] | None = None
    for n in range(first, last + 1):
        found = doc.paragraph(path, n)
        if found is None or found == previous:
            continue
        previous = found
        if _has_prose(lines[found[0] - 1 : found[1]]):
            opening = " ".join(lines[found[0] - 1].split())
            if len(opening) > _OPENING_CHARS:
                opening = opening[: _OPENING_CHARS - 3].rstrip() + "..."
            places.append((found[0], found[1], opening, "paragraph"))
    places.sort(key=lambda place: place[0])
    return tuple(
        Candidate(i, path, a, b, text, kind)
        for i, (a, b, text, kind) in enumerate(places[:MAX_CANDIDATES], start=1)
    )


# -- the router Step (rule 8) ----------------------------------------------------------


def router_call(candidates: Sequence[Candidate], request: str, system: str) -> ModelCall:
    """The call of a router Step: the numbered candidates and the request, JSON out.

    One user message, no tools, `ROUTER_OUTPUT` output tokens and
    `response_schema=ROUTE_SCHEMA`. At most `MAX_CANDIDATES` are listed.
    """
    listed = "\n".join(f"{c.index}. {c.text}" for c in candidates[:MAX_CANDIDATES])
    text = f"<candidates>\n{listed}\n</candidates>\n<request>\n{request}\n</request>"
    return ModelCall(
        system=system,
        messages=(Message("user", (TextBlock(text),)),),
        tools=(),
        max_output_tokens=ROUTER_OUTPUT,
        response_schema=ROUTE_SCHEMA,
    )


def parse_route(reply: str, candidates: Sequence[Candidate]) -> Plan:
    """The Plan a router reply names, with rule "8"; `clarify` when the reply cannot be used.

    The reply's first JSON object with an "action" is read, after prose or a
    code fence before it; a trailing comma, a missing closing brace and
    Python's None, True and False are forgiven. `targets` must be indexes of
    `candidates` (an integer, or a list of them); text, an index that is not
    listed, or no target for an edit gives `clarify`. The targets are the
    candidates' own lines, in document order, at most 4; an insertion keeps
    only the first index given. A `clarify` reply's question is used when it
    has one.
    """
    data = _route_json(reply)
    if data is None:
        return _CLARIFY_ROUTE
    action = data.get("action")
    if not isinstance(action, str):
        return _CLARIFY_ROUTE
    action = action.strip().casefold()
    if action == "clarify":
        asked = data.get("question")
        question = " ".join(asked.split())[:_QUESTION_CHARS] if isinstance(asked, str) else ""
        return Plan("clarify", (), "8", question=question or CLARIFY_QUESTION)
    routed = _ROUTE_ACTIONS.get(action)
    indexes = _indexes(data.get("targets"))
    by_index = {c.index: c for c in candidates}
    if routed is None or not indexes or any(i not in by_index for i in indexes):
        return _CLARIFY_ROUTE
    if routed == "insert":
        chosen = [by_index[indexes[0]]]
    else:
        chosen = [by_index[i] for i in sorted(set(indexes))][:MAX_TARGETS]
    regions = tuple(Region(c.path, c.start_line, c.end_line, c.kind, c.text) for c in chosen)
    return Plan(routed, regions, "8")


def place_route(
    view: Staging,
    outline: Outline,
    request: TurnRequest,
    route: Plan,
    *,
    chars_per_token: float = _DEFAULT_CHARS_PER_TOKEN,
) -> Plan:
    """The Plan of a router's choice, shaped for the request as the locate rules shape theirs.

    A heading candidate stands for its section: an answer reads the whole
    section, an edit gets its body, an insertion its end. The message's own
    action wins when it is a recipe (insert, remove, rename, cite) or "add a
    sentence"; otherwise the router's action is used.
    """
    if route.action == "clarify" or not route.targets:
        return route
    doc = _Doc(view, outline, chars_per_token)
    if route.action == "answer":
        regions: list[Region] = []
        for region in route.targets:
            heading = _heading_at(doc, region) if region.kind == "section" else None
            if heading is not None:
                regions.append(_whole_section(doc, heading))
            else:
                a, b = region.start_line, region.end_line
                label = doc.label(region.path, a, b, "paragraph")
                regions.append(Region(region.path, a, b, "paragraph", label))
        return Plan("answer", tuple(regions), "8")
    action, sentence = _action(request.message, False)
    if action == "rewrite" and not sentence:
        action = route.action
    spans: list[tuple[str, int, int, RegionKind, Heading | None, str | None]] = []
    for region in route.targets:
        heading = _heading_at(doc, region) if region.kind == "section" else None
        if heading is not None:
            start, end = _section_body(doc, heading)
            spans.append((heading.path, start, end, "section", heading, None))
        else:
            spans.append((region.path, region.start_line, region.end_line, "paragraph", None, None))
    title = parse_new_title(request.message) if action == "rename" else None
    plan = _plan(doc, action, sentence, _Found("8", tuple(spans)), new_title=title)
    kept: list[Region] = []
    for region in plan.targets:  # a paragraph inside a chosen section is not a second target
        if not any(k.path == region.path and _overlap(k, region) for k in kept):
            kept.append(region)
    return replace(plan, targets=tuple(kept))


_CLARIFY_ROUTE: Final = Plan("clarify", (), "8", question=CLARIFY_QUESTION)
_ROUTE_ACTIONS: Final[Mapping[str, RouteAction]] = MappingProxyType(
    {"rewrite": "rewrite", "insert": "insert", "answer": "answer"}
)
_TRAILING_COMMA = re.compile(r",(\s*[}\]])")
_PYTHON_LITERAL = re.compile(r"\b(None|True|False)\b")
_JSON_LITERALS: Final = {"None": "null", "True": "true", "False": "false"}


def _heading_at(doc: _Doc, region: Region) -> Heading | None:
    return next((h for h in doc.headings(region.path) if h.line == region.start_line), None)


def _overlap(a: Region, b: Region) -> bool:
    """True when two Regions of one file share a line, or an insertion point lies in the other."""
    return max(a.start_line, b.start_line) <= min(
        max(a.end_line, a.start_line), max(b.end_line, b.start_line)
    )


def _route_json(reply: str) -> dict[str, Any] | None:
    """The first JSON object in the reply that has an "action" key, repaired a little."""
    decoder = json.JSONDecoder()
    for start in (m.start() for m in re.finditer(r"\{", reply)):
        for text in _repairs(reply[start:]):
            try:
                value, _ = decoder.raw_decode(text)
            except ValueError:
                continue
            if isinstance(value, dict) and "action" in value:
                return cast(dict[str, Any], value)
            break
    return None


def _repairs(text: str) -> Iterator[str]:
    """The text as written, then with small mistakes mended, then with its brackets closed."""
    yield text
    fixed = text.split("```", 1)[0]  # a fence after the object ends it
    fixed = _TRAILING_COMMA.sub(r"\1", fixed)
    fixed = _PYTHON_LITERAL.sub(lambda m: _JSON_LITERALS[m[1]], fixed)
    if '"' not in fixed:
        fixed = fixed.replace("'", '"')
    yield fixed
    yield fixed.rstrip() + _closers(fixed)


def _closers(text: str) -> str:
    """The brackets that close what `text` leaves open, outside strings."""
    stack: list[str] = []
    in_string = escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack:
            stack.pop()
    return ('"' if in_string else "") + "".join(reversed(stack))


def _indexes(value: object) -> list[int] | None:
    """Candidate indexes: an integer, or a list of integers (digit strings count); else None."""
    items = cast(list[object], value) if isinstance(value, list) else [value]
    found: list[int] = []
    for item in items:
        if isinstance(item, bool):
            return None
        if isinstance(item, int):
            found.append(item)
        elif isinstance(item, str) and item.strip().isascii() and item.strip().isdigit():
            found.append(int(item.strip()))
        else:
            return None
    return found
