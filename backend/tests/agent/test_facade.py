"""The agent facade: submit, resolve and what a Turn leaves behind (agent design §3.3, §13.1)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import pytest

from prismtex.agent import (
    AgentConfig,
    EditorContext,
    ResolveRequest,
    Selection,
    StaleHunk,
    TurnOutcome,
    TurnRejected,
    TurnRequest,
    build_agent,
    testing,
)
from prismtex.agent.proposals import Hunk, Proposal
from prismtex.agent.providers import TextBlock
from prismtex.agent.providers.fake import FakeModel, FakeResolver, say, step, tool
from prismtex.history import Checkpoint, CheckpointReason, GitShadowHistory, NullHistory
from prismtex.workspace import AgentSettings, content_version, encode_text

PAPER_LINE_9 = "In this paper we propose, after much consideration, a method that is simpler."
PAPER_LINE_14 = r"We summarized the method in Section~\ref{sec:intro}."


def replace_call(path: str, old: str, new: str) -> str:
    return json.dumps({"path": path, "old_str": old, "new_str": new})


def proposal_of(outcome: TurnOutcome) -> Proposal:
    assert isinstance(outcome.proposal, Proposal)
    return outcome.proposal


def hunks_of(proposal: Proposal) -> list[Hunk]:
    return list(proposal.hunks())


def two_paper_edits() -> FakeModel:
    """Two edits far apart in the paper's main.tex: lines 9 and 14, two Hunks."""
    return FakeModel(
        [
            step(
                tool("str_replace", replace_call("main.tex", PAPER_LINE_9, "We propose a method.")),
                tool("str_replace", replace_call("main.tex", "summarized", "summarised")),
            ),
            step(say("Tightened line 9 and fixed a spelling.")),
        ]
    )


@pytest.mark.anyio
async def test_edit_turn_leaves_project_bytes_untouched_until_accept(tmp_path):
    model = FakeModel(
        [
            step(tool("view", '{"path": "main.tex", "start_line": null, "end_line": null}')),
            step(
                tool(
                    "str_replace",
                    r'{"path": "main.tex", "old_str": "Hello", '
                    r'"new_str": "Hello \\textbf{world}"}',
                )
            ),
            step(say("I bolded the greeting.")),
        ]
    )
    agent, env = testing.make_test_agent(
        tmp_path, model=model, fixture="blank_crlf", profile="agentic"
    )
    async with agent:
        before = env.project_bytes()
        outcome = await (await agent.submit(TurnRequest(env.pid, "Bold the greeting"))).outcome()
        assert env.project_bytes() == before and outcome.outcome == "proposed"  # I1
        assert outcome.proposal is not None
        result = await agent.resolve(ResolveRequest(env.pid, outcome.proposal.id, accept="all"))
        assert env.read("main.tex").count(b"\r\n") == before["main.tex"].count(b"\r\n")
        assert result.checkpoint_id and result.closed


@pytest.mark.anyio
async def test_question_turn_stages_nothing_and_never_compiles(tmp_path: Path) -> None:
    model = FakeModel([step(say("It says Hello."))])
    agent, env = testing.make_test_agent(tmp_path, model=model, fixture="blank", profile="agentic")
    async with agent:
        handle = await agent.submit(TurnRequest(env.pid, "What does the document say?"))
        outcome = await handle.outcome()
    assert (outcome.status, outcome.outcome, outcome.verdict) == (
        "completed",
        "answered",
        "no_change",
    )
    assert outcome.proposal is None and outcome.reply == "It says Hello."
    assert outcome.summary == "Answered. Nothing was changed."
    assert env.compiler.calls == []
    [first] = model.calls[0].messages
    block = first.blocks[0]
    assert isinstance(block, TextBlock)
    assert "<excerpt>" in block.text and "3| Hello" in block.text  # the forced read


@pytest.mark.anyio
async def test_accept_all_preserves_crlf_and_creates_one_accept_checkpoint(tmp_path: Path) -> None:
    model = FakeModel(
        [
            step(tool("str_replace", replace_call("main.tex", "Hello", r"Hello \textbf{world}"))),
            step(say("Bolded.")),
        ]
    )
    agent, env = testing.make_test_agent(
        tmp_path, model=model, fixture="blank_crlf", profile="agentic"
    )
    async with agent:
        proposal = proposal_of(
            await (await agent.submit(TurnRequest(env.pid, "Bold it"))).outcome()
        )
        result = await agent.resolve(ResolveRequest(env.pid, proposal.id, accept="all"))
    assert env.read("main.tex") == (
        b"\\documentclass{article}\r\n\\begin{document}\r\n"
        b"Hello \\textbf{world}\r\n\\end{document}\r\n"
    )
    history = GitShadowHistory.detect(env.store.layout.history_root, env.store)
    assert history is not None
    accepts = [c for c in await history.list(env.pid) if c.reason == "accept"]
    assert len(accepts) == 1 and accepts[0].id == result.checkpoint_id
    assert (accepts[0].proposal_id, accepts[0].model) == (proposal.id, "fake:m")
    assert result.files[0].text is not None and "\\textbf{world}" in result.files[0].text


@pytest.mark.anyio
async def test_accept_one_hunk_leaves_the_others_undecided(tmp_path: Path) -> None:
    agent, env = testing.make_test_agent(
        tmp_path, model=two_paper_edits(), fixture="paper", profile="agentic"
    )
    async with agent:
        outcome = await (await agent.submit(TurnRequest(env.pid, "Tighten the intro"))).outcome()
        proposal = proposal_of(outcome)
        first, second = hunks_of(proposal)
        result = await agent.resolve(
            ResolveRequest(env.pid, proposal.id, accept=frozenset({first.id}))
        )
        assert (result.applied, result.undecided, result.closed) == (
            (first.id,),
            (second.id,),
            False,
        )
        still = agent.reader.state(env.pid).open_proposal
        assert still is not None and still.id == proposal.id and still.undecided == {second.id}
    assert (env.data_dir / "state" / env.pid / "proposals" / f"{proposal.id}.json").is_file()
    text = env.read("main.tex").decode()
    assert "We propose a method." in text and "We summarized the method" in text
    assert outcome.summary == "Proposed 2 changes in main.tex. Compiles with no new errors."


@pytest.mark.anyio
async def test_resolve_with_mismatched_base_version_writes_nothing(tmp_path: Path) -> None:
    model = FakeModel(
        [step(tool("str_replace", replace_call("main.tex", "Hello", "Hi"))), step(say("Done."))]
    )
    agent, env = testing.make_test_agent(tmp_path, model=model, fixture="blank", profile="agentic")
    async with agent:
        proposal = proposal_of(await (await agent.submit(TurnRequest(env.pid, "Say hi"))).outcome())
        before = env.project_bytes()
        result = await agent.resolve(
            ResolveRequest(env.pid, proposal.id, accept="all", base_versions={"main.tex": "0" * 64})
        )
    [hunk] = hunks_of(proposal)
    assert result.stale == (StaleHunk(hunk.id, "main.tex", "version_mismatch"),)
    assert (result.applied, result.files, result.closed) == ((), (), False)
    assert env.project_bytes() == before


@pytest.mark.anyio
async def test_resolve_rebases_after_an_unrelated_user_save_and_marks_overlap_stale(
    tmp_path: Path,
) -> None:
    agent, env = testing.make_test_agent(
        tmp_path, model=two_paper_edits(), fixture="paper", profile="agentic"
    )
    async with agent:
        proposal = proposal_of(
            await (await agent.submit(TurnRequest(env.pid, "Tighten"))).outcome()
        )
        moved, overlapped = hunks_of(proposal)
        current = env.store.read(env.pid, "main.tex")
        saved = current.text.replace(
            "\\usepackage{graphicx}\n", "\\usepackage{graphicx}\n\\usepackage{booktabs}\n"
        ).replace("We summarized the method", "We described the method")
        env.store.write(env.pid, "main.tex", saved, base_version=current.version)
        result = await agent.resolve(ResolveRequest(env.pid, proposal.id, accept="all"))
    assert result.applied == (moved.id,)
    assert result.stale == (StaleHunk(overlapped.id, "main.tex", "context_changed"),)
    text = env.read("main.tex").decode()
    assert "\\usepackage{booktabs}\n" in text and "We propose a method." in text
    assert "We described the method" in text and "summarised" not in text


@pytest.mark.anyio
async def test_dirty_buffer_is_the_base_and_is_never_written(tmp_path: Path) -> None:
    model = FakeModel(
        [
            step(
                tool("str_replace", replace_call("main.tex", "Hello there", "Hello there, world"))
            ),
            step(say("Extended the greeting.")),
        ]
    )
    agent, env = testing.make_test_agent(tmp_path, model=model, fixture="blank", profile="agentic")
    disk = env.store.read(env.pid, "main.tex")
    buffer = disk.text.replace("Hello", "Hello there")
    editor = EditorContext("main.tex", disk.version, cursor_line=3, buffer=buffer)
    async with agent:
        before = env.project_bytes()
        outcome = await (
            await agent.submit(TurnRequest(env.pid, "Extend the greeting", editor=editor))
        ).outcome()
    [change] = proposal_of(outcome).files
    assert change.base_source == "buffer"
    assert change.base_version == content_version(encode_text(buffer, "lf"))
    assert change.new_text is not None and "Hello there, world" in change.new_text
    assert env.project_bytes() == before


@pytest.mark.anyio
async def test_clean_editor_with_stale_version_is_rejected_editor_out_of_date(
    tmp_path: Path,
) -> None:
    model = FakeModel([step(say("Never called."))])
    agent, env = testing.make_test_agent(tmp_path, model=model, fixture="blank", profile="agentic")
    current = env.store.read(env.pid, "main.tex").version
    async with agent:
        with pytest.raises(TurnRejected) as caught:
            await agent.submit(
                TurnRequest(env.pid, "Fix it", editor=EditorContext("main.tex", "0" * 64))
            )
        assert agent.reader.state(env.pid).active_turn is None
    assert caught.value.code == "editor_out_of_date"
    assert caught.value.detail == {"path": "main.tex", "current_version": current}
    assert model.calls == [] and agent.reader.threads(env.pid) == []


@pytest.mark.anyio
async def test_outcome_is_no_change_when_the_model_claims_success_but_staged_nothing(
    tmp_path: Path,
) -> None:
    model = FakeModel([step(say("I removed the section."))])
    agent, env = testing.make_test_agent(tmp_path, model=model, fixture="paper", profile="agentic")
    async with agent:
        handle = await agent.submit(TurnRequest(env.pid, "Remove the conclusion section"))
        outcome = await handle.outcome()
    assert (outcome.status, outcome.outcome, outcome.verdict) == (
        "completed",
        "no_change",
        "no_change",
    )
    assert outcome.summary == "No change made."
    assert outcome.reply == "I removed the section."  # the model's words, shown as the model's
    assert outcome.proposal is None and env.compiler.calls == []


@pytest.mark.anyio
async def test_submit_rejects_what_it_cannot_start(tmp_path: Path) -> None:
    model = FakeModel([step(say("ok"))])
    agent, env = testing.make_test_agent(tmp_path, model=model, fixture="blank", profile="agentic")

    async def code(request: TurnRequest) -> tuple[str, dict[str, object]]:
        with pytest.raises(TurnRejected) as caught:
            await agent.submit(request)
        return caught.value.code, caught.value.detail

    big = EditorContext("main.tex", "0" * 64, buffer="x" * (2 * 2**20 + 1))
    async with agent:
        assert await code(TurnRequest(env.pid, "")) == ("invalid_request", {"field": "message"})
        assert await code(TurnRequest(env.pid, "x" * 65_537)) == (
            "invalid_request",
            {"field": "message"},
        )
        assert await code(TurnRequest(env.pid, "Fix it", editor=big)) == (
            "invalid_request",
            {"field": "editor.buffer"},
        )
        assert (await code(TurnRequest("0" * 32, "Fix it")))[0] == "project_not_found"
        assert await code(TurnRequest(env.pid, "Fix it", thread_id="th_missing")) == (
            "thread_not_found",
            {"thread_id": "th_missing"},
        )
        assert await code(TurnRequest(env.pid, "Fix it", profile="guided")) == (
            "invalid_request",
            {"field": "profile", "reason": "profile_unavailable"},
        )
    assert model.calls == []


@pytest.mark.anyio
async def test_editor_context_out_of_range_is_dropped_with_a_notice(tmp_path: Path) -> None:
    model = FakeModel([step(say("It says Hello."))])
    agent, env = testing.make_test_agent(tmp_path, model=model, fixture="blank", profile="agentic")
    version = env.store.read(env.pid, "main.tex").version
    editor = EditorContext("main.tex", version, selection=Selection(40, 1, 41, 1))
    async with agent:
        handle = await agent.submit(TurnRequest(env.pid, "What is this?", editor=editor))
        events = [e async for e in handle.events()]
        outcome = await handle.outcome()
    notices = [e.data for e in events if e.type == "notice"]
    assert [n["code"] for n in notices] == ["editor_context_dropped"]
    assert "selection" in notices[0]["message"] and outcome.outcome == "answered"


class _SlowHistory(NullHistory):
    """A History whose Checkpoints take a while, so a resolve is caught mid-way."""

    async def checkpoint(
        self,
        project_id: str,
        *,
        reason: CheckpointReason,
        message: str,
        trailers: Mapping[str, str] | None = None,
    ) -> Checkpoint | None:
        await asyncio.sleep(0.2)
        return await super().checkpoint(
            project_id, reason=reason, message=message, trailers=trailers
        )


@pytest.mark.anyio
async def test_submit_waits_for_a_resolve_in_progress_before_reading_its_base(
    tmp_path: Path,
) -> None:
    model = FakeModel(
        [
            step(tool("str_replace", replace_call("main.tex", "Hello", "Hi"))),
            step(say("Done.")),
            step(say("It says Hi.")),
        ]
    )
    deps = testing.make_deps(tmp_path, models=FakeResolver(model), history="null")
    deps = replace(deps, history=_SlowHistory())
    pid = testing.seed(deps.projects, "blank")
    deps.projects.update_settings(pid, agent=AgentSettings(profile="agentic"))
    async with build_agent(AgentConfig(data_dir=tmp_path), deps) as agent:
        proposal = proposal_of(await (await agent.submit(TurnRequest(pid, "Say hi"))).outcome())
        accepting = asyncio.create_task(
            agent.resolve(ResolveRequest(pid, proposal.id, accept="all"))
        )
        await asyncio.sleep(0.05)  # the resolve has passed its busy check and is writing
        question = await agent.submit(TurnRequest(pid, "What does it say?"))
        await question.outcome()
        result = await accepting
    assert result.closed and result.applied == tuple(h.id for h in proposal.hunks())
    opening = model.calls[2].messages[0].blocks[0]
    assert isinstance(opening, TextBlock)
    assert "3| Hi" in opening.text and "<proposal>" not in opening.text


@pytest.mark.anyio
async def test_submit_rejects_an_unknown_profile(tmp_path: Path) -> None:
    agent, env = testing.make_test_agent(tmp_path, model=FakeModel([]), profile="agentic")
    async with agent:
        with pytest.raises(TurnRejected) as caught:
            await agent.submit(TurnRequest(env.pid, "Say hi", profile="chatty"))  # pyright: ignore[reportArgumentType]
    assert (caught.value.code, caught.value.detail) == ("invalid_request", {"field": "profile"})
