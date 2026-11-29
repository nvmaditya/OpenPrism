"""The guided replacement-block protocol (agent design §4.3 steps 5 to 7).

The model writes the new text of a Region as plain text between a line
`<<<REPLACEMENT` and a line `REPLACEMENT>>>`, then one sentence saying what it
changed. LaTeX never passes through JSON, so nothing is unescaped.

- `Frame` holds the markers of one Step: plain, or with a 4-hex-digit code
  (`<<<REPLACEMENT 7f3a` and `REPLACEMENT 7f3a>>>`) when the Region itself
  holds a line that reads like a marker.
- `render_rewrite` builds the Step's call from the packed parts, in a fixed order.
- `RewriteParser` reads the reply as it streams. Prose streams as `Prose`, block
  text as `BlockText` for the live preview; a partial line that may still turn
  into a marker, a code fence or a `NN| ` prefix is held back until it is
  complete. `finish` decides: `Rewrite`, `Answer`, `Malformed` or `Truncated`.
  It tolerates leading and trailing prose, spaces around a marker, CRLF line
  ends, code-fence lines around the block (dropped from the prose), one code
  fence around the whole body and a uniform `NN| ` line-number prefix.
- `check_rewrite` runs the checks of §4.3 step 7, cheapest first, before
  anything is staged.
- `bibtex_block` reads the reply of the cite recipe's entry Step: one entry
  between a line `<<<BIBTEX` and a line `BIBTEX>>>`, with the same tolerance
  for prose, fences and close markers written like an XML tag.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

from prismtex.agent.context import PRIORITY, Part
from prismtex.agent.latex import (
    cite_keys,
    environments_balanced,
    find_bib_entry,
    packages_needed,
    split_usepackages,
    strip_fragment_wrappers,
    unbalanced_environment,
)
from prismtex.agent.profiles.locate import Region
from prismtex.agent.proposals import ChangeNote
from prismtex.agent.providers import Message, ModelCall, TextBlock
from prismtex.agent.text import escape_damage, known_commands
from prismtex.workspace.text import strip_comment

__all__ = [
    "BIBTEX_CLOSE",
    "BIBTEX_OPEN",
    "MAX_REWRITE_OUTPUT",
    "PART_ORDER",
    "REWRITE_HEADROOM",
    "Answer",
    "BlockText",
    "Frame",
    "Malformed",
    "MalformedReason",
    "Prose",
    "Rewrite",
    "RewriteCheck",
    "RewriteParser",
    "Truncated",
    "bibtex_block",
    "bibtex_reask",
    "check_rewrite",
    "cite_key_part",
    "malformed_reask",
    "markers_part",
    "missing_cite_reask",
    "region_part",
    "render_rewrite",
    "rewrite_output",
]

OPEN_WORD: Final = "<<<REPLACEMENT"
CLOSE_WORD: Final = "REPLACEMENT"
BIBTEX_OPEN: Final = "<<<BIBTEX"
BIBTEX_CLOSE: Final = "BIBTEX>>>"
MAX_REWRITE_OUTPUT: Final = 4_096  # the output cap of a rewrite Step (agent design §4.7)
REWRITE_HEADROOM: Final = 256  # output a rewrite reserves beyond 1.5 times its Region

# The order of the parts of a rewrite Step's message (agent design §4.3 step 5).
PART_ORDER: Final = (
    "outline",
    "diagnostics",
    "before",
    "region",
    "after",
    "focus",
    "bib_keys",
    "cite_key",
    "memory",
    "markers",
    "request",
)

_OPEN_LINE = re.compile(r"<<<\s*REPLACEMENT(?:\s+([0-9A-Fa-f]{4}))?")
# Small models often close the block like an XML tag (`</REPLACEMENT>>>`,
# `</REPLACEMENT>>`, `</REPLACEMENT>`), so a slash prefix and one to three
# `>` also close it.
_CLOSE_LINE = re.compile(r"(?:<?/\s*)?REPLACEMENT(?:\s+([0-9A-Fa-f]{4}))?\s*>{1,3}")
_CLOSE_STARTS: Final = ("REPLACEMENT", "/REPLACEMENT", "</REPLACEMENT")
# The BibTeX block of the cite recipe drifts the same way.
_BIBTEX_OPEN_LINE = re.compile(r"<{2,3}\s*BIBTEX|<\s*BIBTEX\s*>", re.IGNORECASE)
_BIBTEX_CLOSE_LINE = re.compile(r"(?:<?/\s*)?BIBTEX\s*>{1,3}", re.IGNORECASE)
_FENCE_OPEN = re.compile(r"\s*```[\w+#.-]*\s*")
_FENCE_CLOSE = re.compile(r"\s*```\s*")
_NUMBER_PREFIX = re.compile(r"[ \t]*(?:>[ \t]*)?(\d+)\|(?: |$)")
# A line start that may still become a line-number prefix: digits, then "|".
_NUMBER_START = re.compile(r"(?:>\s*)?\d*\|?")
_KNOWN_KEYS_SHOWN: Final = 60


def rewrite_output(region_tokens: int) -> int:
    """The output a rewrite Step reserves: min(4,096, ceil(1.5 × Region tokens) + 256)."""
    return min(MAX_REWRITE_OUTPUT, math.ceil(1.5 * max(0, region_tokens)) + REWRITE_HEADROOM)


# -- the frame -------------------------------------------------------------------------


@dataclass(frozen=True)
class Frame:
    """The markers and the output cap of one rewrite Step.

    `nonce` is 4 hex digits, set only when the Region holds a line that reads
    as a marker; the markers then carry it, and plain markers are body text.
    """

    nonce: str | None
    max_output: int

    @property
    def open(self) -> str:
        return OPEN_WORD if self.nonce is None else f"{OPEN_WORD} {self.nonce}"

    @property
    def close(self) -> str:
        return f"{CLOSE_WORD}>>>" if self.nonce is None else f"{CLOSE_WORD} {self.nonce}>>>"

    @classmethod
    def for_region(cls, region_text: str, *, max_output: int) -> Frame:
        """The frame of a Region: plain markers, or coded ones when the Region holds a marker.

        The code comes from the Region's text, so the same Region always gets
        the same markers, and it never names a marker the Region holds.
        """
        lines = region_text.split("\n")
        if not any(_marker(line) is not None for line in lines):
            return cls(None, max_output)
        taken = {
            (found[1] or "").lower()
            for line in lines
            if (found := _marker(line)) is not None and found[1] is not None
        }
        digest = hashlib.sha256(region_text.encode("utf-8", "surrogatepass")).hexdigest()
        for counter in range(1_000):
            if counter:
                seed = f"{counter}:{region_text}".encode("utf-8", "surrogatepass")
                digest = hashlib.sha256(seed).hexdigest()
            for at in range(0, len(digest) - 3):
                nonce = digest[at : at + 4]
                if nonce not in taken:
                    return cls(nonce, max_output)
        raise AssertionError("no free marker code")  # pragma: no cover: 65,536 codes


def _marker(line: str) -> tuple[Literal["open", "close"], str | None] | None:
    """Whether a line is an open or a close marker, and its code if it has one."""
    stripped = line.strip()
    found = _OPEN_LINE.fullmatch(stripped)
    if found:
        return "open", found[1]
    found = _CLOSE_LINE.fullmatch(stripped)
    if found:
        return "close", found[1]
    return None


def markers_part(frame: Frame) -> Part | None:
    """The `<markers>` part naming a coded frame's markers; None for plain markers."""
    if frame.nonce is None:
        return None
    return Part("markers", f"<markers>\n{frame.open}\n{frame.close}\n</markers>", True, 0)


def malformed_reask(frame: Frame) -> str:
    """The one re-ask after a reply whose block could not be read (agent design §4.3)."""
    return f"Write the complete new text between a line {frame.open} and a line {frame.close}."


def missing_cite_reask(keys: Sequence[str]) -> str:
    """The one re-ask after text that leaves out a key the cite recipe gave."""
    cites = " and ".join(f"\\cite{{{key}}}" for key in keys)
    listed = ", ".join(keys)
    return f"Your text does not cite {listed}. Add {cites} where the request asks. {_REWRITE_AGAIN}"


def cite_key_part(keys: Sequence[str]) -> Part | None:
    """`<cite_key>`: the keys a cite recipe's text must cite; None without keys."""
    if not keys:
        return None
    text = "<cite_key>\n" + ", ".join(keys) + "\n</cite_key>"
    return Part("cite_key", text, True, PRIORITY["request"])


def region_part(region: Region, text: str) -> Part:
    """The `<region>` part: the Region's file, its lines (or the line it follows) and its text.

    An insertion point (`start_line == end_line + 1`) is written with an
    `after` attribute and an empty body: the new text goes there.
    """
    return Part("region", f"{_region_head(region)}\n{text}\n</region>", True, PRIORITY["region"])


def _region_head(region: Region) -> str:
    if region.start_line == region.end_line + 1:
        return f'<region file="{region.path}" after="{region.end_line}">'
    return f'<region file="{region.path}" lines="{region.start_line}-{region.end_line}">'


def render_rewrite(region: Region, parts: Sequence[Part], frame: Frame, system: str) -> ModelCall:
    """The call of one rewrite Step: one user message, no tools, the frame's output cap.

    `parts` are the packed parts of the message, in any order; they are
    written in `PART_ORDER` (other keys go before the request, in the order
    given), and a coded frame's `<markers>` part is added when missing. The
    parts must hold the request and the `region_part` of `region`; a region
    part of another Region raises ValueError.
    """
    given = {part.key: part for part in parts}
    if "request" not in given:
        raise ValueError("a rewrite message needs its request part")
    if "region" not in given or not given["region"].text.startswith(_region_head(region) + "\n"):
        raise ValueError("a rewrite message needs the region part of its Region")
    markers = markers_part(frame)
    if markers is not None and "markers" not in given:
        given["markers"] = markers
    known = [given[key] for key in PART_ORDER if key in given and key != "request"]
    others = [part for key, part in given.items() if key not in PART_ORDER]
    ordered = [*known, *others, given["request"]]
    text = "\n".join(part.text for part in ordered if part.text)
    return ModelCall(
        system=system,
        messages=(Message("user", (TextBlock(text),)),),
        tools=(),
        max_output_tokens=frame.max_output,
    )


# -- the parser --------------------------------------------------------------------------


@dataclass(frozen=True)
class Prose:
    """Prose outside the block, to stream as `token` events."""

    text: str


@dataclass(frozen=True)
class BlockText:
    """Block text for the live preview (`rewrite_delta`); not what is staged."""

    text: str


@dataclass(frozen=True)
class Rewrite:
    """One complete block: the new text of the Region, and the prose around it."""

    text: str
    prose: str


@dataclass(frozen=True)
class Answer:
    """A reply with no block: prose only."""

    prose: str


MalformedReason = Literal["unclosed", "two_blocks", "close_without_open", "markers_without_code"]


@dataclass(frozen=True)
class Malformed:
    """A block that cannot be read: left open (not at the output cap), repeated, or stray."""

    reason: MalformedReason
    prose: str = ""


@dataclass(frozen=True)
class Truncated:
    """A block left open by a `max_tokens` stop; nothing of it may be staged."""

    prose: str = ""


_State = Literal["before", "inside", "after"]


class RewriteParser:
    """Reads one rewrite reply as it streams (agent design §4.3 step 6).

    `feed` returns what can be shown so far; `finish` returns the result once
    the Step has stopped, with the Step's stop reason. Lines are taken
    verbatim; a CR before a line break is dropped.
    """

    def __init__(self, frame: Frame) -> None:
        self._frame = frame
        self._state: _State = "before"
        self._pending = ""  # the current line, not yet complete
        self._shown = 0  # characters of the current line already streamed
        self._decided = False  # the current line is known to be content
        self._blocks = 0
        self._body: list[str] = []
        self._prose: list[str] = []
        self._stray_close = False
        self._plain_markers = False
        # Streaming state: prose whitespace waits until more prose follows it.
        self._prose_started = False
        self._prose_space = ""
        self._body_lines = 0  # body lines streamed (or skipped) so far
        self._line_streamed = False  # part of the current body line was streamed
        self._numbered: bool | None = None  # the first body line had a `NN| ` prefix
        self._finished = False

    def feed(self, delta: str) -> list[Prose | BlockText]:
        """Read more of the reply; returns the prose and block text it completes."""
        if self._finished:
            raise RuntimeError("the parser has finished")
        out: list[Prose | BlockText] = []
        self._pending += delta
        while "\n" in self._pending:
            line, self._pending = self._pending.split("\n", 1)
            self._complete(line.removesuffix("\r"), out)
        self._partial(out)
        return _merged(out)

    def finish(self, stop: str) -> Rewrite | Answer | Malformed | Truncated:
        """The result of the reply, given the Step's stop reason ("end", "max_tokens", ...)."""
        if self._finished:
            raise RuntimeError("the parser has finished")
        if self._pending:
            self._complete(self._pending.removesuffix("\r"), [])
            self._pending = ""
        self._finished = True
        prose = "\n".join(self._prose).strip()
        if self._state == "inside":
            if self._blocks == 1:
                return Truncated(prose) if stop == "max_tokens" else Malformed("unclosed", prose)
            return Malformed("two_blocks", prose)
        if self._blocks >= 2:
            return Malformed("two_blocks", prose)
        if self._blocks == 1:
            return Rewrite(_clean_body(self._body), prose)
        if self._stray_close:
            return Malformed("close_without_open", prose)
        if self._plain_markers:
            return Malformed("markers_without_code", prose)
        return Answer(prose)

    # -- lines ---------------------------------------------------------------------------

    def _kind(self, line: str) -> Literal["open", "close", "other"]:
        """Whether a complete line is one of this frame's markers."""
        found = _marker(line)
        if found is None:
            return "other"
        kind, nonce = found
        if self._frame.nonce is None:
            return kind  # a stray code on a plain frame is harmless: no body line reads so
        if nonce is not None and nonce.lower() == self._frame.nonce.lower():
            return kind
        if nonce is None:
            self._plain_markers = True
        return "other"

    def _complete(self, line: str, out: list[Prose | BlockText]) -> None:
        kind = self._kind(line)
        if self._state == "inside":
            if kind == "close":
                self._state = "after"
            else:
                if self._blocks == 1:
                    self._body.append(line)
                self._stream_body(line, out, complete=True)
        elif kind == "open":
            self._blocks += 1
            self._state = "inside"
        elif kind == "close":
            self._stray_close = True
        elif _marker(line) is not None or _is_fence(line):
            pass  # a marker of another code, or a fence around the block: never prose
        else:
            self._prose.append(line)
            self._stream_prose(line[self._shown :], out)
            self._stream_prose("\n", out)
        self._shown = 0
        self._decided = False
        self._line_streamed = False

    def _partial(self, out: list[Prose | BlockText]) -> None:
        """Stream the current partial line once it can no longer be a marker, fence or prefix."""
        line = self._pending.removesuffix("\r")
        if not line or len(line) <= self._shown:
            return
        if not self._decided:
            if self._undecided(line):
                return
            self._decided = True
        if self._state == "inside":
            self._stream_body(line, out, complete=False)
        else:
            self._stream_prose(line[self._shown :], out)
            self._shown = len(line)

    def _undecided(self, line: str) -> bool:
        start = line.lstrip()
        if not start:
            return True
        could_close = any(w.startswith(start) or start.startswith(w) for w in _CLOSE_STARTS)
        could_fence = "```".startswith(start) or start.startswith("```")
        if self._state == "inside":
            number = _NUMBER_START.fullmatch(start) is not None
            return could_close or could_fence or number
        could_open = "<<<".startswith(start) or start.startswith("<<<")
        return could_open or could_close or could_fence

    # -- streaming -----------------------------------------------------------------------

    def _stream_prose(self, text: str, out: list[Prose | BlockText]) -> None:
        if not text:
            return
        if not self._prose_started:
            text = text.lstrip()
            if not text:
                return
        core = text.rstrip()
        if core:
            out.append(Prose(self._prose_space + core))
            self._prose_started = True
            self._prose_space = text[len(core) :]
        else:
            self._prose_space += text

    def _stream_body(self, line: str, out: list[Prose | BlockText], *, complete: bool) -> None:
        if self._blocks != 1:
            return  # only the first block is previewed
        if _is_fence(line) and complete and not self._line_streamed:
            self._shown = len(line)
            return  # a fence line is left out of the preview
        start = self._shown
        if not self._line_streamed:
            prefix = _NUMBER_PREFIX.match(line)
            if self._numbered is None:
                self._numbered = prefix is not None
            if prefix is not None and self._numbered:
                start = max(start, prefix.end())
        text = line[start:]
        self._shown = len(line)
        if not self._line_streamed:
            if not text and not complete:
                return
            text = ("\n" if self._body_lines else "") + text
            self._line_streamed = True
            self._body_lines += 1
        if text:
            out.append(BlockText(text))


def _is_fence(line: str) -> bool:
    return _FENCE_OPEN.fullmatch(line) is not None


# -- the BibTeX block --------------------------------------------------------------------


def bibtex_block(reply: str) -> str | None:
    """The entry text of a cite recipe's reply; None when the reply holds no entry.

    The body of the first `<<<BIBTEX` block, without fence lines; a block
    that is never closed runs to the end of the reply. A close marker may
    be written like an XML tag (`</BIBTEX>>>`, `</BIBTEX>`). With no block,
    the first balanced `@type{...}` entry in the reply. The text is not
    parsed here: an entry that does not parse gets one re-ask.
    """
    lines = reply.replace("\r\n", "\n").split("\n")
    start = next(
        (i for i, line in enumerate(lines) if _BIBTEX_OPEN_LINE.fullmatch(line.strip())), None
    )
    if start is None:
        found = find_bib_entry(reply)
        return found.strip() if found is not None else None
    end = next(
        (j for j in range(start + 1, len(lines)) if _BIBTEX_CLOSE_LINE.fullmatch(lines[j].strip())),
        len(lines),
    )
    body = "\n".join(line for line in lines[start + 1 : end] if not _is_fence(line)).strip()
    return body or None


def bibtex_reask(reason: str) -> str:
    """The one re-ask after a BibTeX block that could not be read."""
    return (
        f"Your entry could not be read: {reason} Write exactly one BibTeX entry between a line "
        f"{BIBTEX_OPEN} and a line {BIBTEX_CLOSE}."
    )


def _merged(items: list[Prose | BlockText]) -> list[Prose | BlockText]:
    merged: list[Prose | BlockText] = []
    for item in items:
        if merged and type(merged[-1]) is type(item):
            merged[-1] = type(item)(merged[-1].text + item.text)
        else:
            merged.append(item)
    return merged


def _clean_body(lines: Sequence[str]) -> str:
    """The block body without one fence around it and without a uniform `NN| ` prefix."""
    body = list(lines)
    if len(body) >= 2 and _FENCE_OPEN.fullmatch(body[0]) and _FENCE_CLOSE.fullmatch(body[-1]):
        body = body[1:-1]
    prefixes = [_NUMBER_PREFIX.match(line) for line in body]
    if body and all(prefixes):
        numbers = [int(m[1]) for m in prefixes if m is not None]
        if all(a < b for a, b in zip(numbers, numbers[1:], strict=False)):
            body = [line[m.end() :] for line, m in zip(body, prefixes, strict=True) if m]
    return "\n".join(body)


# -- checks ------------------------------------------------------------------------------


@dataclass(frozen=True)
class RewriteCheck:
    """What `check_rewrite` found.

    `text` is the text to stage (wrappers and `\\usepackage` lines removed);
    `reask` is the message of the one re-ask a failed check calls for (then
    nothing is staged); `notes` are host notes for the review; `packages` are
    (name, options) pairs for `ensure_package` in the Root file; `unchanged`
    means the text equals the Region, so there is nothing to stage.
    """

    text: str
    reask: str | None
    notes: tuple[ChangeNote, ...]
    packages: tuple[tuple[str, str], ...]
    unchanged: bool


_MATH_DISPLAY = re.compile(
    r"\\begin\s*\{(equation|align|gather|multline|eqnarray|displaymath|flalign|alignat)(\*?)\}"
    r"(.*?)\\end\s*\{\1\2\}"
    r"|\\\[(.*?)\\\]"
    r"|\$\$(.*?)\$\$",
    re.DOTALL,
)
_RELATION = re.compile(
    r"[=<>]|\\(?:le|leq|ge|geq|leqslant|geqslant|ne|neq|approx|sim|simeq|cong|propto|equiv)"
    r"(?![A-Za-z])"
)
_WRAPPER = re.compile(r"\\documentclass(?![A-Za-z])|\\(?:begin|end)\s*\{document\}")


def check_rewrite(
    region_text: str,
    new_text: str,
    *,
    in_preamble: bool,
    known_keys: frozenset[str],
    loaded: frozenset[str],
    path: str = "",
    commands: frozenset[str] | None = None,
) -> RewriteCheck:
    """The checks a rewrite passes before it is staged (agent design §4.3 step 7).

    Cheapest first:

    1. a control character other than TAB and LF, or LaTeX that lost its
       backslash (a TAB before a command's letters, a literal `\\n`), on a
       line the Region did not hold: re-ask once;
    2. `\\documentclass`, `\\begin{document}` or `\\end{document}` that the
       Region lacked: stripped, with a `wrapper_stripped` note;
    3. `\\usepackage` lines outside the preamble: removed, and returned in
       `packages` for the Root file;
    4. a new `\\cite` key that is not in `known_keys`: re-ask once, listing them;
    5. environments balanced in the Region but not in the new text: re-ask
       once, naming the environment;
    6. text equal to the Region: `unchanged`;
    7. macros or environments whose package is not in `loaded`, which the
       Region did not use already: added to `packages`;
    8. a new display equation with no relation symbol: an
       `equation_no_relation` note whose `line` counts from the Region's first
       line (1); it never blocks.

    `path` goes into the notes; `commands` are the known LaTeX commands
    (`known_commands`; the shipped list when None). A LF followed by letters
    is a line break here, not JSON damage, so that check is left out.
    """
    known = commands if commands is not None else known_commands(())
    old_lines = set(region_text.split("\n"))
    new_lines = new_text.split("\n")

    for number, line in enumerate(new_lines, start=1):
        if line in old_lines:
            continue
        damage = escape_damage(line, known, skip=frozenset({"lf_letters"}))
        if damage is not None:
            return _failed(new_text, _damage_reask(number, line, damage.kind, damage.command))

    notes: list[ChangeNote] = []
    text = new_text
    if not _WRAPPER.search(_strip_comments(region_text)):
        stripped, removed = strip_fragment_wrappers(text)
        if removed:
            text = stripped
            notes.append(
                ChangeNote(
                    "wrapper_stripped",
                    path,
                    None,
                    "\n".join(dict.fromkeys(removed)),
                    None,
                    origin="host",
                )
            )

    packages: dict[str, str] = {}
    if not in_preamble:
        text, pairs = split_usepackages(text)
        for name, options in pairs:
            packages.setdefault(name, options)

    had = set(cite_keys(region_text))
    unknown = [key for key in cite_keys(text) if key not in had and key not in known_keys]
    if unknown:
        return _failed(new_text, _cite_reask(unknown, known_keys))

    if environments_balanced(region_text) and not environments_balanced(text):
        name = unbalanced_environment(text) or "an"
        return _failed(
            new_text,
            f"Your text does not close the {name} environment properly: every "
            f"\\begin{{{name}}} needs its own \\end{{{name}}} inside the region. " + _REWRITE_AGAIN,
        )

    if text.rstrip("\n") == region_text.rstrip("\n"):
        return RewriteCheck(region_text, None, (), (), True)

    already = set(packages_needed(region_text, loaded))
    for name in packages_needed(text, loaded | frozenset(packages)):
        if name not in already:
            packages.setdefault(name, "")

    old_equations = {_flat(m[0]) for m in _MATH_DISPLAY.finditer(region_text)}
    for found in _MATH_DISPLAY.finditer(text):
        if _flat(found[0]) in old_equations:
            continue
        body = next(group for group in (found[3], found[4], found[5]) if group is not None)
        if not _RELATION.search(_strip_comments(body)):
            line = text.count("\n", 0, found.start()) + 1
            notes.append(ChangeNote("equation_no_relation", path, line, None, None, origin="host"))

    return RewriteCheck(text, None, tuple(notes), tuple(packages.items()), False)


_REWRITE_AGAIN: Final = "Write the complete region again, corrected, between the same markers."


def _strip_comments(text: str) -> str:
    """The text without `%` comments, line by line."""
    return "\n".join(strip_comment(line) for line in text.split("\n"))


def _flat(text: str) -> str:
    return " ".join(text.split())


def _failed(text: str, reask: str) -> RewriteCheck:
    return RewriteCheck(text, reask, (), (), False)


def _damage_reask(number: int, line: str, kind: str, command: str | None) -> str:
    if kind == "control_char":
        offset = next(i for i, ch in enumerate(line) if ord(ch) < 32 and ch != "\t")
        code = f"U+{ord(line[offset]):04X}"
        lost = f" where {command} was meant" if command else ""
        head = f"Line {number} of your text holds the control character {code}{lost}."
    elif kind == "tab_letters":
        head = (
            f"Line {number} of your text has a TAB where {command} was meant: "
            "write every LaTeX command with its backslash."
        )
    else:
        head = f"Line {number} of your text holds a literal \\n: write a real line break instead."
    return f"{head} {_REWRITE_AGAIN}"


def _cite_reask(unknown: Sequence[str], known_keys: frozenset[str]) -> str:
    cited = ", ".join(unknown)
    verb = "is" if len(unknown) == 1 else "are"
    if not known_keys:
        listed = "The bibliography has no entries, so cite nothing."
    else:
        keys = sorted(known_keys)
        shown = ", ".join(keys[:_KNOWN_KEYS_SHOWN])
        more = len(keys) - _KNOWN_KEYS_SHOWN
        tail = f", and {more} more" if more > 0 else ""
        listed = f"Cite only these keys: {shown}{tail}. If none fits, leave the citation out."
    return f"You cited {cited}, which {verb} not in the bibliography. {listed} {_REWRITE_AGAIN}"
