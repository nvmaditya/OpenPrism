"""Auto-accept and the outcome line (agent design §2.2 `turn`, §6.6, §8.4 step 4)."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from prismtex.agent import EditorContext, TurnOutcome, TurnRequest, testing, turn
from prismtex.agent.events import Envelope
from prismtex.agent.proposals import (
    ChangeNote,
    FileChange,
    Hunk,
    Proposal,
    auto_accept_blockers,
)
from prismtex.agent.providers.fake import FakeModel, Step, say, step, tool
from prismtex.agent.reader import AgentState
from prismtex.agent.turn import not_auto_applied, note_sentences, summarize
from prismtex.agent.verify import DiagnosticView, UnverifiedReason, Verification
from prismtex.history import GitShadowHistory
from prismtex.workspace import AgentSettings

CLEAN = Verification("clean", None, 0, 0, 0, (), (), 0, (), True)
NO_CHANGE = Verification("no_change", None, 0, 0, 0, (), (), 0, (), False)
CONCLUSION = "\\section{Conclusion}\nWe summarized the method in Section~\\ref{sec:intro}.\n"
GILMER = (
    "@article{gilmer2017,\n  author = {Gilmer, Justin},\n"
    "  title = {Neural Message Passing for Quantum Chemistry},\n  year = {2017},\n}"
)


def replace_call(path: str, old: str, new: str) -> str:
    return json.dumps({"path": path, "old_str": old, "new_str": new})


@dataclass
class Run:
    outcome: TurnOutcome
    events: list[Envelope]
    env: testing.TestEnv
    state: AgentState

    def of(self, kind: str) -> list[Mapping[str, Any]]:
        return [e.data for e in self.events if e.type == kind]


async def auto_turn(
    tmp: Path,
    script: Sequence[Step],
    *,
    fixture: str = "paper",
    editor: Callable[[testing.TestEnv], EditorContext] | None = None,
    meanwhile: Callable[[testing.TestEnv], None] | None = None,
) -> Run:
    """One agentic Turn in a Project with auto-accept on."""
    agent, env = testing.make_test_agent(
        tmp, model=FakeModel(list(script)), fixture=fixture, profile="agentic"
    )
    env.store.update_settings(env.pid, agent=AgentSettings(profile="agentic", auto_accept=True))
    async with agent:
        request = TurnRequest(env.pid, "Edit it", editor=editor(env) if editor else None)
        handle = await agent.submit(request)
        if meanwhile is not None:
            meanwhile(env)  # before the Turn's task first runs: a save during the Turn
        events = [e async for e in handle.events()]
        outcome = await handle.outcome()
        state = agent.reader.state(env.pid)
    return Run(outcome, events, env, state)


@pytest.mark.anyio
async def test_auto_accept_applies_only_clean_non_destructive_disk_based_proposals(
    tmp_path: Path,
) -> None:
    typo = await auto_turn(
        tmp_path / "typo",
        [
            step(tool("str_replace", replace_call("main.tex", "summarized", "summarised"))),
            step(say("Fixed the spelling.")),
        ],
    )
    assert isinstance(typo.outcome.proposal, Proposal)
    [resolved] = typo.of("resolved")
    assert resolved["by"] == "auto" and resolved["stale"] == []
    assert resolved["applied"] == [h.id for h in typo.outcome.proposal.hunks()]
    order = [e.type for e in typo.events]
    assert order.index("proposal") < order.index("resolved") < order.index("done")
    assert (typo.outcome.status, typo.outcome.outcome, typo.outcome.verdict) == (
        "completed",
        "applied",
        "clean",
    )
    assert typo.outcome.summary == (
        "Applied 1 change (auto-accept: compiles with no new errors). Undo from History."
    )
    assert b"We summarised the method" in typo.env.read("main.tex")
    assert typo.state.open_proposal is None and typo.of("notice") == []
    history = GitShadowHistory.detect(typo.env.store.layout.history_root, typo.env.store)
    assert history is not None
    [auto] = [c for c in await history.list(typo.env.pid) if c.reason == "auto_accept"]
    assert auto.id == resolved["checkpoint_id"] and auto.proposal_id == typo.outcome.proposal.id

    removal = await auto_turn(
        tmp_path / "removal",
        [step(tool("str_replace", replace_call("main.tex", CONCLUSION, ""))), step(say("Cut."))],
    )
    bib = await auto_turn(
        tmp_path / "bib",
        [step(tool("add_bib_entry", json.dumps({"bibtex": GILMER}))), step(say("Added."))],
    )

    def dirty(env: testing.TestEnv) -> EditorContext:
        disk = env.store.read(env.pid, "main.tex")
        return EditorContext(
            "main.tex", disk.version, buffer=disk.text.replace("Hello", "Hello there")
        )

    buffer = await auto_turn(
        tmp_path / "buffer",
        [
            step(tool("str_replace", replace_call("main.tex", "Hello there", "Hi there"))),
            step(say("Changed.")),
        ],
        fixture="blank",
        editor=dirty,
    )
    expected = {
        "removes a section": (removal, "Removes \\section{Conclusion}. "),
        "adds a bibliography entry": (
            bib,
            "Adds a bibliography entry written by the model; check it. ",
        ),
        "edits a file with unsaved changes": (buffer, ""),
    }
    for reason, (run, notes) in expected.items():
        line = f"Not auto-applied: {reason}; review it."
        proposal = run.outcome.proposal
        assert isinstance(proposal, Proposal) and not proposal.auto_accept_eligible
        assert run.of("resolved") == [] and run.outcome.outcome == "proposed"
        assert run.of("notice") == [{"code": "auto_accept_skipped", "message": line}]
        assert run.outcome.summary.endswith(f"Compiles with no new errors. {notes}{line}")
        assert run.state.open_proposal is not None
        assert run.state.open_proposal.id == proposal.id
    assert b"\\section{Conclusion}" in removal.env.read("main.tex")
    assert b"gilmer2017" not in bib.env.read("refs.bib")


@pytest.mark.anyio
async def test_a_failure_in_the_change_notes_keeps_the_proposal_but_never_auto_applies_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object) -> tuple[ChangeNote, ...]:
        raise RuntimeError("notes failed")

    monkeypatch.setattr(turn, "change_notes", broken)
    run = await auto_turn(
        tmp_path,
        [
            step(tool("str_replace", replace_call("main.tex", "summarized", "summarised"))),
            step(say("Fixed the spelling.")),
        ],
    )
    line = "Not auto-applied: could not be checked for structural changes; review it."
    assert run.outcome.outcome == "proposed" and run.of("resolved") == []
    assert [e["code"] for e in run.of("error")] == ["internal"]
    assert run.of("notice") == [{"code": "auto_accept_skipped", "message": line}]
    assert run.outcome.summary.endswith(line)
    assert b"We summarized the method" in run.env.read("main.tex")


@pytest.mark.anyio
async def test_auto_accept_leaves_hunks_of_a_file_saved_during_the_turn_for_review(
    tmp_path: Path,
) -> None:
    def save_method(env: testing.TestEnv) -> None:
        current = env.store.read(env.pid, "sections/method.tex")
        env.store.write(
            env.pid,
            "sections/method.tex",
            current.text + "Saved by the user.\n",
            base_version=current.version,
        )

    run = await auto_turn(
        tmp_path,
        [
            step(
                tool("str_replace", replace_call("main.tex", "summarized", "summarised")),
                tool(
                    "str_replace",
                    replace_call("sections/method.tex", "neighbour", "neighbor"),
                ),
            ),
            step(say("Fixed the spelling.")),
        ],
        meanwhile=save_method,
    )
    [resolved] = run.of("resolved")
    proposal = run.outcome.proposal
    assert isinstance(proposal, Proposal) and len(proposal.hunks()) == 1
    [left] = proposal.hunks()
    assert left.path == "sections/method.tex"
    assert resolved["stale"] == [
        {"hunk_id": left.id, "path": "sections/method.tex", "reason": "version_mismatch"}
    ]
    assert len(resolved["applied"]) == 1
    assert run.outcome.outcome == "proposed"
    assert run.state.open_proposal is not None and run.state.open_proposal.undecided == {left.id}
    assert b"We summarised the method" in run.env.read("main.tex")
    assert b"neighbour" in run.env.read("sections/method.tex")
    assert run.outcome.summary == (
        "Proposed 1 change in sections/method.tex. Compiles with no new errors. "
        "Auto-accept applied 1 change; 1 change was left to review because its file changed "
        "during the turn. Undo from History."
    )


def proposal_with(counts: dict[str, int], verification: Verification) -> Proposal:
    files: list[FileChange] = []
    for path, count in counts.items():
        hunks = tuple(
            Hunk(f"h{path}{i}", path, i + 1, ("old",), ("new",), (), (), "model")
            for i in range(count)
        )
        files.append(FileChange(path, "modify", "v1", "disk", hunks, "new\n", count, count))
    return Proposal(
        id="t_1",
        project_id="p1",
        thread_id="th_1",
        turn_ids=("t_1",),
        supersedes=None,
        model="fake:m",
        profile="agentic",
        created_at="2026-11-28T00:00:00.000Z",
        files=tuple(files),
        notes=(),
        verification=verification,
        undecided=frozenset(h.id for change in files for h in change.hunks),
        auto_accept_eligible=False,
    )


def unverified(reason: UnverifiedReason) -> Verification:
    return Verification("unverified", reason, 0, 0, 0, (), (), 0, (), False)


def test_summary_reports_remaining_errors_auto_accept_and_change_notes() -> None:
    undefined = DiagnosticView(
        "main.tex", 42, "error", "undefined_control_sequence", "Undefined control sequence", None
    )
    regressed = Verification("regressed", None, 2, 0, 1, (undefined,), (), 0, (), True)
    two = proposal_with({"main.tex": 2}, CLEAN)
    lines = [
        summarize("completed", "proposed", two, CLEAN, ()),
        summarize(
            "completed",
            "proposed",
            proposal_with({"main.tex": 2, "refs.bib": 1}, regressed),
            regressed,
            (),
        ),
        summarize(
            "completed",
            "proposed",
            proposal_with({"sections/method.tex": 1}, CLEAN),
            unverified("tex_unavailable"),
            (),
        ),
        summarize(
            "completed",
            "proposed",
            proposal_with({"notes.tex": 1}, CLEAN),
            unverified("no_root_file"),
            (),
        ),
        summarize(
            "completed", "no_change", None, NO_CHANGE, ["Stopped after repeated failed edits."]
        ),
        summarize("completed", "answered", None, NO_CHANGE, ()),
        summarize("completed", "applied", two, CLEAN, ()),
        summarize(
            "cancelled", "nothing", None, NO_CHANGE, ["2 unfinished changes were discarded."]
        ),
    ]
    assert lines == [
        "Proposed 2 changes in main.tex. Compiles with no new errors.",
        "Proposed 3 changes in main.tex and refs.bib. 1 new error remains after 2 repair rounds: "
        "Undefined control sequence at main.tex:42.",
        "Proposed 1 change in sections/method.tex. Not compile-checked: TeX was not found.",
        "Proposed 1 change in notes.tex. Not compile-checked: the Project has no Root file.",
        "No change made. Stopped after repeated failed edits.",
        "Answered. Nothing was changed.",
        "Applied 2 changes (auto-accept: compiles with no new errors). Undo from History.",
        "Stopped. 2 unfinished changes were discarded.",
    ]

    skills = ChangeNote("input_removed", "main.tex", 6, "\\input{sections/skills}", None)
    entry = ChangeNote("bib_entry_added", "refs.bib", 7, None, "gilmer2017", origin="host")
    assert note_sentences([skills]) == ["Removes \\input{sections/skills}."]
    assert note_sentences([entry]) == ["Adds a bibliography entry written by the model; check it."]

    removed = ChangeNote("heading_removed", "main.tex", 13, "\\section{Conclusion}", None)
    reasons = auto_accept_blockers("completed", CLEAN, [removed], two.files)
    assert reasons == ("removes a section",)
    notes = [*note_sentences([removed]), not_auto_applied(reasons)]
    one = proposal_with({"main.tex": 1}, CLEAN)
    assert summarize("completed", "proposed", one, CLEAN, notes) == (
        "Proposed 1 change in main.tex. Compiles with no new errors. "
        "Removes \\section{Conclusion}. Not auto-applied: removes a section; review it."
    )

    # Notes of one kind, or of one verb, share a sentence; the rest follow in order.
    grouped = note_sentences(
        [
            ChangeNote("file_created", "sections/new.tex", None, None, None),
            ChangeNote("input_removed", "main.tex", 6, "\\input{sections/skills}", None),
            ChangeNote("heading_removed", "main.tex", 9, "\\subsection{Setup}", None),
            ChangeNote("label_removed", "main.tex", 9, "sec:setup", None, dangling_refs=2),
            ChangeNote("heading_renamed", "main.tex", 3, "\\section{A}", "\\section{B}"),
            ChangeNote("package_added", "main.tex", 2, None, "booktabs", origin="host"),
            entry,
            replace(entry, after="other2020"),
        ]
    )
    assert grouped == [
        "Creates sections/new.tex.",
        "Removes \\input{sections/skills}, \\subsection{Setup} and \\label{sec:setup} "
        "(2 references to it remain).",
        "Renames \\section{A} to \\section{B}.",
        "Adds \\usepackage{booktabs}.",
        "Adds 2 bibliography entries written by the model; check them.",
    ]
    stopped = auto_accept_blockers("failed", regressed, [removed], two.files)
    assert stopped == (
        "comes from a turn that did not finish",
        "has new compile errors",
        "removes a section",
    )
