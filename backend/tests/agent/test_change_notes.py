"""Change notes: the structural changes a Proposal makes (agent design §6.1, §7.6)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pytest

from prismtex.agent import TurnRequest, testing
from prismtex.agent.proposals import DESTRUCTIVE, ChangeNote, Proposal, change_notes
from prismtex.agent.providers.fake import FakeModel, say, step, tool
from prismtex.agent.staging import BaseFile, StagedFile
from prismtex.outline import Outline, build_outline
from prismtex.workspace import content_version

Texts = Mapping[str, str]

INTRO_BEFORE = (
    "\\documentclass{article}\n"
    "\\begin{document}\n"
    "\\section{Introduction}\\label{sec:intro}\n"
    "Text about graphs.\n"
    "\\section{Background}\n"
    "Earlier work.\n"
    "\\section{Results}\\label{sec:results}\n"
    "See Section~\\ref{sec:results} and Table~\\ref{sec:results}.\n"
    "\\input{sections/method}\n"
    "\\input{sections/skills}\n"
    "\\end{document}\n"
)
INTRO_AFTER = (
    "\\documentclass{article}\n"
    "\\begin{document}\n"
    "\\section{Overview}\\label{sec:intro}\n"
    "Text about graphs.\n"
    "\\section{Backgrounds}\n"
    "Earlier work.\n"
    "See Section~\\ref{sec:results} and Table~\\ref{sec:results}.\n"
    "\\section{Discussion}\n"
    "We discuss.\n"
    "\\input{sections/method}\n"
    "\\input{sections/new}\n"
    "\\end{document}\n"
)
METHOD = "\\section{Method}\\label{sec:method}\nWe aggregate.\n"
SKILLS = "\\section{Skills}\\label{sec:skills}\nPython.\n"

PREAMBLE_BEFORE = (
    "\\documentclass{article}\n"
    "\\usepackage{amsmath}\n"
    "\\usepackage{graphicx}\n"
    "\\newcommand{\\R}{\\mathbb{R}}\n"
    "\\begin{document}\n"
    "Helo\n"
    "\\bibliography{refs}\n"
    "\\end{document}\n"
)
BIB_BEFORE = "@article{a1,\n  title = {A},\n}\n"


def outline_of(texts: Texts) -> Outline:
    return build_outline(texts.__getitem__, list(texts), "main.tex")


def staged_files(
    before: Texts, after: Texts, host: Mapping[str, tuple[str, ...]] | None = None
) -> list[StagedFile]:
    files: list[StagedFile] = []
    for path in sorted({*before, *after}):
        old, new = before.get(path), after.get(path)
        if old == new:
            continue
        base = None
        if old is not None:
            base = BaseFile(path, old, content_version(old.encode()), "lf", "disk")
        files.append(StagedFile(path, base, old, new, (host or {}).get(path, ())))
    return files


def notes_for(
    before: Texts, after: Texts, host: Mapping[str, tuple[str, ...]] | None = None
) -> tuple[ChangeNote, ...]:
    return change_notes(outline_of(before), outline_of(after), staged_files(before, after, host))


def test_change_notes_detect_removed_renamed_and_added_headings_inputs_and_dangling_labels() -> (
    None
):
    before = {
        "main.tex": INTRO_BEFORE,
        "sections/method.tex": METHOD,
        "sections/skills.tex": SKILLS,
    }
    after = {
        **before,
        "main.tex": INTRO_AFTER,
        "sections/new.tex": "\\section{New Work}\nFresh.\n",
        "sections/orphan.tex": "Orphan text.\n",
    }
    assert notes_for(before, after) == (
        ChangeNote("file_created", "sections/new.tex", None, None, None),
        ChangeNote("file_created", "sections/orphan.tex", None, None, None),
        ChangeNote("not_included", "sections/orphan.tex", None, None, None),
        # Skills leaves the document with its \input line: reported once, as input_removed.
        ChangeNote("input_removed", "main.tex", 10, "\\input{sections/skills}", None),
        ChangeNote("input_added", "main.tex", 11, None, "\\input{sections/new}"),
        ChangeNote("heading_removed", "main.tex", 7, "\\section{Results}", None),
        # Matched by the unchanged \label, then by position and title similarity.
        ChangeNote(
            "heading_renamed", "main.tex", 3, "\\section{Introduction}", "\\section{Overview}"
        ),
        ChangeNote(
            "heading_renamed", "main.tex", 5, "\\section{Background}", "\\section{Backgrounds}"
        ),
        ChangeNote("heading_added", "main.tex", 8, None, "\\section{Discussion}"),
        ChangeNote("label_removed", "main.tex", 7, "sec:results", None, dangling_refs=2),
    )


def test_change_notes_report_a_dropped_file_once_unless_its_labels_are_still_referenced() -> None:
    main = INTRO_BEFORE.replace("\\input{sections/skills}\n", "")
    before = {"main.tex": main, "sections/method.tex": METHOD}
    dropped = {"main.tex": main.replace("\\input{sections/method}\n", "")}
    assert notes_for(before, dropped) == (
        ChangeNote("file_deleted", "sections/method.tex", None, None, None),
        ChangeNote("input_removed", "main.tex", 9, "\\input{sections/method}", None),
    )

    cited = main.replace("Text about graphs.", "Text about graphs, as in \\ref{sec:method}.")
    before = {"main.tex": cited, "sections/method.tex": METHOD}
    after = {**before, "main.tex": cited.replace("\\input{sections/method}\n", "")}
    assert notes_for(before, after) == (
        ChangeNote("input_removed", "main.tex", 9, "\\input{sections/method}", None),
        ChangeNote("label_removed", "sections/method.tex", 1, "sec:method", None, dangling_refs=1),
    )

    commented = {**before, "main.tex": cited.replace("\\input{sections/method}", "% \\input{x}")}
    assert [n.kind for n in notes_for(before, commented)] == ["input_removed", "label_removed"]


def test_change_notes_detect_preamble_documentclass_and_package_changes() -> None:
    before = {"main.tex": PREAMBLE_BEFORE, "refs.bib": BIB_BEFORE}
    main = (
        PREAMBLE_BEFORE.replace("\\documentclass{article}", "\\documentclass[11pt]{report}")
        .replace("{graphicx}", "{booktabs}")
        .replace("\\mathbb{R}", "\\mathbf{R}")
    )
    bib = BIB_BEFORE + "@book{b2,\n  title = {B},\n}\n@misc{c3, title = {C}}\n"
    after = {"main.tex": main, "refs.bib": bib}
    host = {
        "main.tex": ("\\usepackage{booktabs}",),
        "refs.bib": ("@book{b2,", "  title = {B},", "}"),
    }
    assert notes_for(before, after, host) == (
        ChangeNote(
            "documentclass_changed",
            "main.tex",
            1,
            "\\documentclass{article}",
            "\\documentclass[11pt]{report}",
        ),
        ChangeNote("preamble_changed", "main.tex", 4, None, None),
        ChangeNote("package_removed", "main.tex", 3, "graphicx", None),
        ChangeNote("package_added", "main.tex", 3, None, "booktabs", origin="host"),
        ChangeNote("bib_entry_added", "refs.bib", 4, None, "b2", origin="host"),
        ChangeNote("bib_entry_added", "refs.bib", 7, None, "c3"),
    )

    # A loaded package and a comment are no preamble change, so nothing blocks auto-accept.
    plumbed = PREAMBLE_BEFORE.replace(
        "\\usepackage{amsmath}\n", "\\usepackage{amsmath} % maths\n\\usepackage{booktabs}\n"
    )
    notes = notes_for(before, {**before, "main.tex": plumbed}, host)
    assert notes == (ChangeNote("package_added", "main.tex", 3, None, "booktabs", origin="host"),)
    assert not any(note.kind in DESTRUCTIVE for note in notes)

    # Editing the body text changes no structure.
    assert notes_for(before, {**before, "main.tex": PREAMBLE_BEFORE.replace("Helo", "Hello")}) == ()


@pytest.mark.anyio
async def test_host_notes_and_new_files_reach_the_proposal_and_its_summary(tmp_path: Path) -> None:
    fragment = "\\section{Results}\nWe report.\n\\end{document}\n"
    model = FakeModel(
        [
            step(tool("create", json.dumps({"path": "sections/new.tex", "text": fragment}))),
            step(
                tool(
                    "str_replace",
                    json.dumps(
                        {
                            "path": "main.tex",
                            "old_str": "\\input{sections/method}",
                            "new_str": "\\input{sections/method}\n\\input{sections/new}",
                        }
                    ),
                )
            ),
            step(say("Added a results section.")),
        ]
    )
    agent, env = testing.make_test_agent(tmp_path, model=model, fixture="paper", profile="agentic")
    async with agent:
        outcome = await (await agent.submit(TurnRequest(env.pid, "Add results"))).outcome()
    assert isinstance(outcome.proposal, Proposal)
    assert outcome.proposal.notes == (
        ChangeNote("file_created", "sections/new.tex", None, None, None),
        ChangeNote("input_added", "main.tex", 13, None, "\\input{sections/new}"),
        ChangeNote(
            "wrapper_stripped", "sections/new.tex", None, "\\end{document}", None, 0, "host"
        ),
    )
    assert outcome.summary == (
        "Proposed 2 changes in main.tex and sections/new.tex. Compiles with no new errors. "
        "Creates sections/new.tex. Adds \\input{sections/new}. "
        "Leaves \\end{document} out of sections/new.tex."
    )
