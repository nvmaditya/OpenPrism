"""Locate rules 1 to 7, the action of a request, and router candidates (agent design §4.3)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from prismtex.agent import testing
from prismtex.agent.profiles.locate import (
    CLARIFY_QUESTION,
    MAX_TARGETS,
    NeedsRouter,
    Plan,
    Region,
    candidates,
    locate,
)
from prismtex.agent.staging import Staging, capture_base
from prismtex.agent.threads import RegionRef, ThreadMemory, TurnRecord
from prismtex.agent.types import EditorContext, Selection, TurnRequest
from prismtex.agent.verify import DiagnosticView
from prismtex.layout import DataLayout
from prismtex.outline import Outline, build_outline
from prismtex.workspace import ProjectStore

DOC = (
    "\\documentclass{article}\n"  # 1
    "\\usepackage{amsmath}\n"  # 2
    "\\begin{document}\n"  # 3
    "\\section{Introduction}\\label{sec:intro}\n"  # 4
    "Graph networks learn from structured data.\n"  # 5
    "They are widely used in chemistry.\n"  # 6
    "\n"  # 7
    "We study over-smoothing in deep graph networks.\n"  # 8
    "\\begin{equation}\n"  # 9
    "  h = \\sigma(W x)\n"  # 10
    "\\end{equation}\n"  # 11
    "The update above is applied at every layer.\n"  # 12
    "\n"  # 13
    "\\section{Method}\\label{sec:method}\n"  # 14
    "We aggregate neighbour features.\n"  # 15
    "\\begin{itemize}\n"  # 16
    "\\item Sum pooling.\n"  # 17
    "\\item Mean pooling.\n"  # 18
    "\\end{itemize}\n"  # 19
    "\n"  # 20
    "\\section{Results}\n"  # 21
    "Our model reaches the best accuracy on all three benchmarks.\n"  # 22
    "\\end{document}\n"  # 23
)
EMPTY = ThreadMemory("th_1", (), None, (), ())


class Project:
    """A seeded Project and its staged view, for calling `locate` directly."""

    def __init__(self, tmp_path: Path, files: Mapping[str, str]) -> None:
        layout = DataLayout(tmp_path / "data")
        layout.ensure()
        self.store = ProjectStore(layout)
        self.pid = testing.seed(self.store, files)

    def view(self, editor: EditorContext | None = None) -> tuple[Staging, Outline]:
        staging, _ = Staging.open(capture_base(self.store, self.pid, editor), None)
        outline = build_outline(
            lambda p: staging.read(p).text, staging.paths(), staging.base.root_file or "main.tex"
        )
        return staging, outline

    def plan(
        self,
        message: str,
        *,
        editor: EditorContext | None = None,
        memory: ThreadMemory = EMPTY,
        diagnostics: Sequence[DiagnosticView] = (),
    ) -> Plan | NeedsRouter:
        staging, outline = self.view(editor)
        request = TurnRequest(self.pid, message, editor=editor)
        return locate(staging, outline, request, memory, diagnostics)


def spans(found: Plan | NeedsRouter) -> list[tuple[str, int, int, str]]:
    assert isinstance(found, Plan), found
    return [(r.path, r.start_line, r.end_line, r.kind) for r in found.targets]


def selection(a: int, b: int, c: int, d: int) -> EditorContext:
    return EditorContext("main.tex", "v", selection=Selection(a, b, c, d))


def cursor(line: int) -> EditorContext:
    return EditorContext("main.tex", "v", cursor_line=line)


def record(targets: tuple[RegionRef, ...], added: str | None) -> TurnRecord:
    return TurnRecord(
        turn_id="t_1",
        at="2026-11-28T10:00:00Z",
        status="completed",
        outcome="proposed",
        model="ollama:qwen3:4b-instruct-2507-q4_K_M",
        profile="guided",
        message="Add a sentence about results.",
        summary="Proposed 1 change in main.tex.",
        proposal_id="t_1",
        targets=targets,
        added_text=added,
    )


def test_locate_rules_1_to_7(tmp_path: Path) -> None:
    project = Project(tmp_path, {"main.tex": DOC})

    # 1. A selection, widened to the environments it cuts.
    found = project.plan("Tighten this", editor=selection(17, 1, 20, 1))
    assert spans(found) == [("main.tex", 16, 19, "selection")]
    assert isinstance(found, Plan) and found.rule == "1" and found.action == "rewrite"
    # ... and inside one line, the selected text is the focus.
    found = project.plan("Use a better word", editor=selection(5, 7, 5, 15))
    assert isinstance(found, Plan) and spans(found) == [("main.tex", 5, 5, "selection")]
    assert found.targets[0].focus == "networks"

    # 2. An anaphor: the earlier Turn's target, found again by the text it added.
    added = "Our model reaches the best accuracy on all three benchmarks."
    memory = ThreadMemory("th_1", (record((RegionRef("main.tex", 30, 30),), added),), None, (), ())
    found = project.plan("Make it shorter", memory=memory)
    assert isinstance(found, Plan) and found.rule == "2"
    assert spans(found) == [("main.tex", 22, 22, "previous")]

    # 3. A deictic phrase and the cursor: the paragraph, environment or section around it.
    found = project.plan("Tighten this paragraph", editor=cursor(6))
    assert isinstance(found, Plan) and found.rule == "3"
    assert spans(found) == [("main.tex", 5, 6, "paragraph")]
    assert found.targets[0].label == "Introduction, paragraph 1"
    assert spans(project.plan("Fix this equation", editor=cursor(10))) == [
        ("main.tex", 9, 11, "environment")
    ]
    assert spans(project.plan("Shorten this section", editor=cursor(17))) == [
        ("main.tex", 15, 19, "section")
    ]

    # 4. A compile-fix request: ±6 lines around each Baseline error, merged and widened.
    errors = [
        DiagnosticView("main.tex", 10, "error", "undefined_control_sequence", "x", None),
        DiagnosticView("main.tex", 12, "error", "undefined_control_sequence", "y", None),
        DiagnosticView("main.tex", 5, "warning", "undefined_reference", "z", None),
    ]
    found = project.plan("Fix the errors", diagnostics=errors)
    assert isinstance(found, Plan) and found.rule == "4"
    assert spans(found) == [("main.tex", 4, 19, "diagnostic")]

    # 5. A quoted phrase, or a run of 4 or more words, found exactly once: its paragraph.
    found = project.plan('Rewrite "widely used in chemistry" more formally')
    assert isinstance(found, Plan) and found.rule == "5"
    assert spans(found) == [("main.tex", 5, 6, "paragraph")]
    found = project.plan("Shorten the sentence on over-smoothing in deep graph networks")
    assert spans(found) == [("main.tex", 8, 8, "paragraph")]

    # 6. A heading title, label or ordinal: that section's body.
    found = project.plan("Shorten the Method section")
    assert isinstance(found, Plan) and found.rule == "6"
    assert spans(found) == [("main.tex", 15, 19, "section")]
    assert spans(project.plan("Polish sec:intro")) == [("main.tex", 5, 12, "section")]
    assert spans(project.plan("Polish the third section")) == [("main.tex", 22, 22, "section")]
    assert spans(project.plan("Improve section 1")) == [("main.tex", 5, 12, "section")]

    # 7. A whole-document request: the paragraphs in document order, then continued later.
    found = project.plan("Proofread the document")
    assert isinstance(found, Plan) and found.rule == "7"
    assert spans(found) == [
        ("main.tex", 5, 6, "paragraph"),
        ("main.tex", 8, 8, "paragraph"),
        ("main.tex", 12, 12, "paragraph"),
        ("main.tex", 15, 15, "paragraph"),
    ]
    [(code, message)] = found.notices
    assert code == "continued_later" and "main.tex line 17" in message


def test_rule_order_selection_beats_everything_and_anaphors_need_an_earlier_target(
    tmp_path: Path,
) -> None:
    project = Project(tmp_path, {"main.tex": DOC})
    added = "Our model reaches the best accuracy on all three benchmarks."
    memory = ThreadMemory("th_1", (record((RegionRef("main.tex", 22, 22),), added),), None, (), ())
    found = project.plan("Make it shorter", editor=selection(5, 1, 6, 1), memory=memory)
    assert spans(found) == [("main.tex", 5, 5, "selection")]
    # Without an earlier Turn with targets, "it" is no anaphor: nothing matches.
    assert isinstance(project.plan("Make it shorter"), NeedsRouter)
    # A heading the message names is more specific than "it".
    found = project.plan("Make it as short as the Method section", memory=memory)
    assert isinstance(found, Plan) and found.rule == "6"


def test_actions_follow_the_message_shape(tmp_path: Path) -> None:
    project = Project(tmp_path, {"main.tex": DOC})
    # A question reads the forced read: here the section at the cursor, with its heading.
    found = project.plan("What does this section say?", editor=cursor(15))
    assert isinstance(found, Plan) and found.action == "answer" and found.rule == "excerpt"
    assert spans(found) == [("main.tex", 14, 19, "section")]
    whole = project.plan("Why is the accuracy so high?")
    assert isinstance(whole, Plan) and spans(whole) == [("main.tex", 1, 23, "file")]
    # "Add a sentence" rewrites the target's last paragraph.
    found = project.plan("Add a sentence about cost to the introduction")
    assert isinstance(found, Plan) and found.action == "rewrite"
    assert spans(found) == [("main.tex", 12, 12, "paragraph")]
    # The recipe shapes: insert at the section's end, remove it whole, rename its heading.
    found = project.plan("Add a table to the Method section")
    assert isinstance(found, Plan) and found.action == "insert"
    [point] = found.targets
    assert point.insertion and point.end_line == 19
    found = project.plan("Remove the Results section")
    assert isinstance(found, Plan) and found.action == "remove"
    assert spans(found) == [("main.tex", 21, 22, "section")]
    found = project.plan("Rename the Method section to Approach")
    assert isinstance(found, Plan) and found.action == "rename"
    assert spans(found) == [("main.tex", 14, 14, "section")]
    found = project.plan("Cite the GCN paper in the Results section")
    assert isinstance(found, Plan) and found.action == "cite"


def test_no_match_needs_the_router_with_numbered_candidates(tmp_path: Path) -> None:
    project = Project(tmp_path, {"main.tex": DOC})
    found = project.plan("Improve the flow")
    assert isinstance(found, NeedsRouter)
    texts = [(c.index, c.start_line, c.text) for c in found.candidates]
    assert texts[:3] == [
        (1, 4, "\\section{Introduction}\\label{sec:intro}"),
        (2, 5, "Graph networks learn from structured data."),
        (3, 8, "We study over-smoothing in deep graph networks."),
    ]
    assert [c.index for c in found.candidates] == list(range(1, len(found.candidates) + 1))
    many = (
        "\\documentclass{article}\n\\begin{document}\n"
        + "".join(f"Paragraph number {n} has some words.\n\n" for n in range(60))
        + "\\end{document}\n"
    )
    staging, outline = Project(tmp_path / "many", {"main.tex": many}).view()
    assert len(candidates(staging, outline, None)) == 40
    # A Project with no .tex file at all asks where to change.
    bare = Project(tmp_path / "bare", {"notes.txt": "x\n"})
    found = bare.plan("Improve the flow")
    assert isinstance(found, Plan) and found.action == "clarify"
    assert found.question == CLARIFY_QUESTION


def test_a_region_over_the_cap_is_split_at_blank_lines_and_capped_at_four(tmp_path: Path) -> None:
    body = "".join(f"Line {n} of a long paragraph.\n" for n in range(1, 101))
    long = (
        "\\documentclass{article}\n\\begin{document}\n\\section{Long}\n"
        + body
        + "\n"
        + body
        + "\n"
        + body
        + "\\end{document}\n"
    )
    project = Project(tmp_path, {"main.tex": long})
    found = project.plan("Shorten the Long section")
    assert isinstance(found, Plan)
    # 300 lines in three 100-line paragraphs: each piece holds at most 120 lines.
    assert [(r.start_line, r.end_line) for r in found.targets] == [(4, 103), (105, 204), (206, 305)]
    assert [r.label for r in found.targets] == [
        "Long, part 1 of 3",
        "Long, part 2 of 3",
        "Long, part 3 of 3",
    ]
    [(code, _)] = found.notices
    assert code == "region_split"
    huge = (
        "\\documentclass{article}\n\\begin{document}\n\\section{Huge}\n"
        + "".join(body + "\n" for _ in range(6))
        + "\\end{document}\n"
    )
    found = Project(tmp_path / "huge", {"main.tex": huge}).plan("Shorten the Huge section")
    assert isinstance(found, Plan) and len(found.targets) == MAX_TARGETS
    assert [code for code, _ in found.notices] == ["region_split", "continued_later"]


def test_rules_work_in_an_included_file_and_one_the_root_never_includes(tmp_path: Path) -> None:
    files = {
        "main.tex": "\\documentclass{article}\n\\begin{document}\n\\input{sections/method}\n"
        "\\end{document}\n",
        "sections/method.tex": "\\section{Method}\nWe aggregate features.\nThey are summed.\n",
        "notes.tex": "Draft notes.\n\nA second idea here.\n",
    }
    project = Project(tmp_path, files)
    assert spans(project.plan("Shorten the Method section")) == [
        ("sections/method.tex", 2, 3, "section")
    ]
    editor = EditorContext("notes.tex", "v", cursor_line=3)
    assert spans(project.plan("Polish this paragraph", editor=editor)) == [
        ("notes.tex", 3, 3, "paragraph")
    ]
    region = Region("notes.tex", 3, 3, "paragraph", "x")
    assert region.insertion is False
