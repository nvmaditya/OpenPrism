"""Startup recovery, restarts with an open Proposal, and shutdown (agent design §8.5)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from prismtex.agent import Agent, AgentConfig, ResolveRequest, TurnRequest, build_agent, testing
from prismtex.agent.budget import Ledger, ReserveRow
from prismtex.agent.proposals import Proposal
from prismtex.agent.providers.fake import FakeModel, FakeResolver, say, step, tool

HI = json.dumps({"path": "main.tex", "old_str": "Hello", "new_str": "Hi"})


def restarted(data_dir: Path, model: FakeModel | None = None) -> Agent:
    """A new Agent over the same data directory, as after a restart."""
    deps = testing.make_deps(data_dir, models=FakeResolver(model or FakeModel([])))
    return build_agent(AgentConfig(data_dir=data_dir), deps)


@pytest.mark.anyio
async def test_interrupted_turn_is_closed_at_startup(tmp_path: Path) -> None:
    model = FakeModel([step(tool("str_replace", HI)), step(say("Done."), delay_ms=800)])
    agent, env = testing.make_test_agent(tmp_path, model=model, profile="agentic")
    crashed = tmp_path / "crashed"
    async with agent:
        handle = await agent.submit(TurnRequest(env.pid, "Say hi"))
        async for envelope in handle.events():
            if envelope.type == "tool_result":
                break
        # What a process that stopped right now would leave on disk.
        shutil.copytree(env.data_dir, crashed)
        await handle.cancel()
        await handle.outcome()
    marker = crashed / "state" / env.pid / "active_turn"
    assert marker.is_file()
    project = crashed / "projects" / env.pid
    before = {p.relative_to(project).as_posix(): p.read_bytes() for p in project.rglob("*")}

    again = restarted(crashed)
    async with again:
        events = [e async for e in again.attach(env.pid, handle.turn_id).events()]
        view = again.reader.turn(env.pid, handle.turn_id)
        state = again.reader.state(env.pid)
        thread = again.reader.thread(env.pid, handle.thread_id)
    assert [e.type for e in events[-2:]] == ["error", "done"]
    assert events[-2].data["code"] == "interrupted"
    assert (events[-1].data["status"], events[-1].data["outcome"]) == ("interrupted", "nothing")
    assert [e.seq for e in events] == list(range(1, len(events) + 1))
    assert (view.state, view.status) == ("done", "interrupted")
    assert state.active_turn is None and state.open_proposal is None and not marker.exists()
    assert [(t["turn_id"], t["status"]) for t in thread.turns] == [(handle.turn_id, "interrupted")]
    assert thread.turns[0]["message"] == "Say hi"
    after = {p.relative_to(project).as_posix(): p.read_bytes() for p in project.rglob("*")}
    assert after == before  # the Project was never written


@pytest.mark.anyio
async def test_open_proposal_survives_a_restart_and_can_be_accepted(tmp_path: Path) -> None:
    model = FakeModel([step(tool("str_replace", HI)), step(say("Changed it."))])
    agent, env = testing.make_test_agent(tmp_path, model=model, profile="agentic")
    async with agent:
        outcome = await (await agent.submit(TurnRequest(env.pid, "Say hi"))).outcome()
    proposal = outcome.proposal
    assert isinstance(proposal, Proposal)

    again = restarted(env.data_dir)
    async with again:
        state = again.reader.state(env.pid)
        assert state.open_proposal is not None
        assert state.open_proposal.id == proposal.id
        assert state.open_proposal.undecided == proposal.undecided
        replayed = await again.attach(env.pid, outcome.turn_id).outcome()
        assert replayed.proposal is not None and replayed.proposal.id == proposal.id
        result = await again.resolve(ResolveRequest(env.pid, proposal.id, accept="all"))
        assert again.reader.state(env.pid).open_proposal is None
    assert result.closed and result.applied == tuple(h.id for h in proposal.hunks())
    assert result.checkpoint_id is not None
    assert (
        env.read("main.tex")
        == b"\\documentclass{article}\n\\begin{document}\nHi\n\\end{document}\n"
    )


@pytest.mark.anyio
async def test_startup_settles_orphaned_ledger_reservations(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    ledger_path = data_dir / "state" / "ledger.jsonl"
    Ledger(ledger_path).append(
        ReserveRow(id="r_orphan", project_id="p", turn_id="t", step=1, model="m", micro_usd=1_234)
    )
    async with restarted(data_dir):
        pass
    rows = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines()]
    settles = [row for row in rows if row["kind"] == "settle"]
    assert [(r["id"], r["micro_usd"], r["estimated"]) for r in settles] == [
        ("r_orphan", 1_234, True)
    ]


@pytest.mark.anyio
async def test_shutdown_cancels_an_active_turn_and_waits_for_its_finalization(
    tmp_path: Path,
) -> None:
    model = FakeModel([step(tool("str_replace", HI)), step(say("Done."), delay_ms=800)])
    agent, env = testing.make_test_agent(tmp_path, model=model, profile="agentic")
    async with agent:
        handle = await agent.submit(TurnRequest(env.pid, "Say hi"))
        async for envelope in handle.events():
            if envelope.type == "tool_result":
                break
    outcome = await handle.outcome()  # resolved by the time the context exits
    assert outcome.status == "cancelled"
    assert not (env.data_dir / "state" / env.pid / "active_turn").exists()
    async with restarted(env.data_dir) as again:
        events = [e async for e in again.attach(env.pid, handle.turn_id).events()]
    assert events[-1].type == "done" and events[-1].data["status"] == "cancelled"
