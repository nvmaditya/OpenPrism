"""The Turn lifecycle: slot, cancel, replay, finalization and exits (agent design §8)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from prismtex.agent import (
    AgentConfig,
    ProjectBusy,
    TurnRejected,
    TurnRequest,
    build_agent,
    testing,
)
from prismtex.agent.budget import Ledger, ReserveRow, SettleRow
from prismtex.agent.events import Envelope
from prismtex.agent.proposals import Proposal
from prismtex.agent.providers import ProviderError
from prismtex.agent.providers.fake import (
    FakeModel,
    FakeResolver,
    anthropic_like,
    fail,
    fake_spec,
    say,
    step,
    tool,
)
from prismtex.agent.turn import FINAL_STEPS, TurnRunner
from prismtex.settings import Settings
from prismtex.workspace import ProjectStore

BLANK = "\\documentclass{article}\n\\begin{document}\nHello\n\\end{document}\n"
VIEW_MAIN = '{"path": "main.tex", "start_line": null, "end_line": null}'


def replace_call(path: str, old: str, new: str) -> str:
    return json.dumps({"path": path, "old_str": old, "new_str": new})


HI = replace_call("main.tex", "Hello", "Hi")


async def collect(events: Any) -> list[Envelope]:
    return [envelope async for envelope in events]


def types(envelopes: list[Envelope]) -> list[str]:
    return [envelope.type for envelope in envelopes]


def trace_lines(data_dir: Path, pid: str, turn_id: str) -> list[dict[str, Any]]:
    path = data_dir / "state" / pid / "turns" / f"{turn_id}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.anyio
async def test_second_submit_while_active_is_rejected_busy_with_active_turn_id(
    tmp_path: Path,
) -> None:
    model = FakeModel([step(say("Thinking it over."), delay_ms=300), step(say("Done."))])
    agent, env = testing.make_test_agent(tmp_path, model=model, profile="agentic")
    async with agent:
        first = await agent.submit(TurnRequest(env.pid, "What does it say?"))
        with pytest.raises(TurnRejected) as caught:
            await agent.submit(TurnRequest(env.pid, "And now?"))
        assert caught.value.code == "busy"
        assert caught.value.detail == {"active_turn_id": first.turn_id}
        state = agent.reader.state(env.pid)
        assert state.active_turn is not None and state.active_turn.turn_id == first.turn_id
        with pytest.raises(ProjectBusy):
            agent.threads.delete(env.pid, first.thread_id)
        assert (await first.outcome()).status == "completed"
        assert agent.reader.state(env.pid).active_turn is None
        # The slot is released before `done`, so the next message never gets busy.
        second = await agent.submit(TurnRequest(env.pid, "And now?", thread_id=first.thread_id))
        assert (await second.outcome()).status == "completed"
    assert len(agent.reader.threads(env.pid)) == 1


@pytest.mark.anyio
async def test_cancel_discards_staging_finalizes_and_frees_the_project(tmp_path: Path) -> None:
    model = FakeModel(
        [
            step(tool("str_replace", HI)),
            step(say("Done.")),
            step(tool("str_replace", replace_call("main.tex", "{article}", "[11pt]{article}"))),
            step(say("Still working."), delay_ms=800),
            step(say("Answered.")),
        ]
    )
    agent, env = testing.make_test_agent(tmp_path, model=model, profile="agentic")
    async with agent:
        first = await (await agent.submit(TurnRequest(env.pid, "Say hi"))).outcome()
        assert isinstance(first.proposal, Proposal)
        open_before = agent.reader.state(env.pid).open_proposal
        handle = await agent.submit(
            TurnRequest(env.pid, "Change the environment", thread_id=first.thread_id)
        )
        async for envelope in handle.events():
            if envelope.type == "tool_result" and envelope.data["changed"]:
                break
        assert await handle.cancel() is True
        outcome = await handle.outcome()
        assert await handle.cancel() is False  # a finished Turn
        events = await collect(agent.attach(env.pid, handle.turn_id).events())
        state = agent.reader.state(env.pid)
        thread = agent.reader.thread(env.pid, first.thread_id)
        nxt = await agent.submit(TurnRequest(env.pid, "What is it?", thread_id=first.thread_id))
        assert (await nxt.outcome()).status == "completed"
    assert (outcome.status, outcome.outcome, outcome.verdict) == (
        "cancelled",
        "nothing",
        "no_change",
    )
    assert outcome.proposal is None
    assert outcome.summary == "Stopped. 1 unfinished change was discarded."
    assert types(events)[-1] == "done" and types(events).count("done") == 1
    assert events[-1].data["status"] == "cancelled" and "proposal" not in types(events)
    assert [turn["status"] for turn in thread.turns] == ["completed", "cancelled"]
    assert state.open_proposal == open_before and state.active_turn is None
    assert env.read("main.tex") == BLANK.encode()  # the Project was never written


@pytest.mark.anyio
async def test_events_replay_from_any_seq_for_live_and_finished_turns(tmp_path: Path) -> None:
    model = FakeModel(
        [
            step(tool("view", VIEW_MAIN), delay_ms=50),
            step(tool("str_replace", HI), delay_ms=50),
            step(say("Changed the greeting to Hi."), delay_ms=50),
        ]
    )
    agent, env = testing.make_test_agent(tmp_path, model=model, profile="agentic")
    async with agent:
        handle = await agent.submit(TurnRequest(env.pid, "Say hi"))
        live = await asyncio.gather(*(collect(handle.events(after=k)) for k in range(6)))
        full = await collect(handle.events())
        finished = [
            await collect(agent.attach(env.pid, handle.turn_id).events(k)) for k in range(6)
        ]
    assert [e.seq for e in full] == list(range(1, len(full) + 1))
    assert full[0].type == "turn_started" and full[-1].type == "done"
    for k in range(6):
        assert [e.to_json() for e in live[k]] == [e.to_json() for e in full[k:]]
        assert [e.to_json() for e in finished[k]] == [e.to_json() for e in full[k:]]

    # A new process replays the same events from the Trace on disk.
    deps = testing.make_deps(env.data_dir, models=FakeResolver(FakeModel([])))
    async with build_agent(AgentConfig(data_dir=env.data_dir), deps) as again:
        for k in (0, 3, len(full) - 1, len(full)):
            replayed = await collect(again.attach(env.pid, handle.turn_id).events(after=k))
            assert [e.to_json() for e in replayed] == [e.to_json() for e in full[k:]]
        outcome = await again.attach(env.pid, handle.turn_id).outcome()
        assert outcome.outcome == "proposed" and outcome.reply == "Changed the greeting to Hi."
        assert outcome.proposal is not None and outcome.proposal.id == handle.turn_id


def _boom(name: str) -> Any:
    def boom(self: TurnRunner) -> None:
        raise RuntimeError(f"failure injected into {name}")

    return boom


@pytest.mark.anyio
@pytest.mark.parametrize("scenario", ["edit", "provider_error"])
@pytest.mark.parametrize("name", FINAL_STEPS)
async def test_exactly_one_done_and_it_is_last_under_fault_injection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, scenario: str
) -> None:
    monkeypatch.setattr(TurnRunner, f"_final_{name}", _boom(name))
    script = (
        [step(tool("str_replace", HI)), step(say("Done."))]
        if scenario == "edit"
        else [step(tool("str_replace", HI)), fail(ProviderError("unreachable"))]
    )
    model = FakeModel([*script, step(say("It says Hello."))])
    agent, env = testing.make_test_agent(tmp_path, model=model, profile="agentic")
    async with agent:
        handle = await agent.submit(TurnRequest(env.pid, "Say hi"))
        events = await collect(handle.events())
        outcome = await asyncio.wait_for(handle.outcome(), 10)
        later = await agent.submit(TurnRequest(env.pid, "What does it say?"))
        assert (await later.outcome()).status == "completed"
    assert types(events).count("done") == 1 and types(events)[-1] == "done"
    assert [e.seq for e in events] == list(range(1, len(events) + 1))
    internal = [e for e in events if e.type == "error" and e.data["code"] == "internal"]
    assert internal and all(e.data["fatal"] is False for e in internal)
    assert outcome.status == ("completed" if scenario == "edit" else "failed")
    lines = trace_lines(env.data_dir, env.pid, handle.turn_id)
    assert lines[-1]["type"] == "done"
    assert any(line.get("kind") == "finalization_failed" for line in lines)
    assert agent.reader.state(env.pid).active_turn is None


@pytest.mark.anyio
async def test_unsubscribed_turn_still_finalizes_trace_thread_and_proposal(tmp_path: Path) -> None:
    model = FakeModel([step(tool("str_replace", HI)), step(say("Done."))])
    agent, env = testing.make_test_agent(tmp_path, model=model, profile="agentic")
    async with agent:
        handle = await agent.submit(TurnRequest(env.pid, "Say hi"))
        outcome = await handle.outcome()
        state = agent.reader.state(env.pid)
        view = agent.reader.turn(env.pid, handle.turn_id)
    assert trace_lines(env.data_dir, env.pid, handle.turn_id)[-1]["type"] == "done"
    assert [turn["turn_id"] for turn in agent.reader.thread(env.pid, handle.thread_id).turns] == [
        handle.turn_id
    ]
    assert state.open_proposal is not None and state.open_proposal.id == handle.turn_id
    assert (view.state, view.status, view.outcome) == ("done", "completed", "proposed")
    assert view.summary == outcome.summary and view.reply == "Done."


@pytest.mark.anyio
async def test_context_overflow_is_refused_before_any_model_call(tmp_path: Path) -> None:
    model = FakeModel([step(say("Never sent."))], spec=replace(fake_spec, context_window=2_000))
    agent, env = testing.make_test_agent(tmp_path, model=model, profile="agentic")
    async with agent:
        handle = await agent.submit(TurnRequest(env.pid, "Say hi"))
        events = await collect(handle.events())
        outcome = await handle.outcome()
    assert model.calls == []
    errors = [e for e in events if e.type == "error"]
    assert [e.data["code"] for e in errors] == ["context_overflow"] and errors[0].data["fatal"]
    assert set(errors[0].data["detail"]) == {"needed", "limit", "breakdown"}
    assert types(events).index("error") < types(events).index("done") == len(events) - 1
    assert events[-1].data["status"] == "failed" and events[-1].data["error_code"] == (
        "context_overflow"
    )
    assert outcome.status == "failed" and outcome.error is not None
    assert outcome.error.code == "context_overflow"


def _committed_never_crosses(rows: list[dict[str, Any]], stop: int) -> bool:
    reserved: dict[str, int] = {}
    settled: dict[str, int] = {}
    for row in rows:
        if row["kind"] == "reserve":
            reserved[row["id"]] = row["micro_usd"]
        else:
            settled.setdefault(row["id"], row["micro_usd"])
        open_micro = sum(m for rid, m in reserved.items() if rid not in settled)
        if sum(settled.values()) + open_micro > stop:
            return False
    return True


@pytest.mark.anyio
async def test_cost_guard_stops_before_the_cumulative_stop(tmp_path: Path) -> None:
    model = FakeModel([step(tool("view", VIEW_MAIN))], spec=anthropic_like, loop=True)
    config = AgentConfig(data_dir=tmp_path / "data", cost_stop_usd=0.004)
    agent, env = testing.make_test_agent(
        tmp_path, model=model, fixture="paper", profile="agentic", config=config
    )
    async with agent:
        handle = await agent.submit(TurnRequest(env.pid, "Look through the paper"))
        events = await collect(handle.events())
        outcome = await handle.outcome()
    ledger = env.data_dir / "state" / "ledger.jsonl"
    rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    reserves = [row for row in rows if row["kind"] == "reserve"]
    settles = {row["id"] for row in rows if row["kind"] == "settle"}
    assert len(model.calls) == len(reserves) >= 2  # every call was reserved first
    assert {row["id"] for row in reserves} == settles  # and every reservation was settled
    assert all(row["turn_id"] == handle.turn_id for row in reserves)
    assert _committed_never_crosses(rows, 4_000)
    assert outcome.status == "budget_exhausted" and outcome.error is not None
    [error] = [e for e in events if e.type == "error"]
    assert error.data["detail"] == {"kind": "cost_total"}


@pytest.mark.anyio
async def test_submit_refuses_a_paid_turn_once_the_ledger_reached_the_stop(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    ledger = Ledger(data_dir / "state" / "ledger.jsonl")
    ledger.append(
        ReserveRow(id="r1", project_id="p", turn_id="t", step=1, model="m", micro_usd=4_000)
    )
    ledger.append(SettleRow(id="r1", micro_usd=4_000, usage=None, estimated=True))
    model = FakeModel([step(say("Never sent."))], spec=anthropic_like)
    config = AgentConfig(data_dir=data_dir, cost_stop_usd=0.004)
    agent, env = testing.make_test_agent(tmp_path, model=model, profile="agentic", config=config)
    async with agent:
        with pytest.raises(TurnRejected) as caught:
            await agent.submit(TurnRequest(env.pid, "Say hi"))
    assert caught.value.code == "budget_exhausted"
    assert caught.value.detail == {"spent_usd": 0.004, "stop_usd": 0.004}
    assert model.calls == []


@pytest.mark.anyio
async def test_turn_in_a_project_whose_root_file_is_not_main_tex_compiles_that_root(
    tmp_path: Path,
) -> None:
    fixture = {"thesis.tex": BLANK, "chapters/notes.tex": "Notes.\n"}
    model = FakeModel(
        [step(tool("str_replace", replace_call("thesis.tex", "Hello", "Hi"))), step(say("Ok."))]
    )
    agent, env = testing.make_test_agent(tmp_path, model=model, fixture=fixture, profile="agentic")
    assert env.store.settings(env.pid).root_file == "thesis.tex"
    async with agent:
        outcome = await (await agent.submit(TurnRequest(env.pid, "Say hi"))).outcome()
    purposes = [purpose for _, purpose in env.compiler.calls]
    assert purposes == ["baseline", "proposal"]
    assert all(tree.root_file == "thesis.tex" for tree, _ in env.compiler.calls)
    assert (outcome.outcome, outcome.verdict) == ("proposed", "clean")


@pytest.mark.anyio
async def test_non_utf8_source_file_does_not_block_a_turn_and_reads_as_binary(
    tmp_path: Path,
) -> None:
    fixture = {"main.tex": BLANK, "old.bib": "@misc{k, author = {Müller}}\n".encode("latin-1")}
    model = FakeModel(
        [
            step(tool("view", '{"path": "old.bib", "start_line": null, "end_line": null}')),
            step(tool("str_replace", HI)),
            step(say("Changed it.")),
        ]
    )
    agent, env = testing.make_test_agent(tmp_path, model=model, fixture=fixture, profile="agentic")
    async with agent:
        handle = await agent.submit(TurnRequest(env.pid, "Say hi"))
        events = await collect(handle.events())
        outcome = await handle.outcome()
    results = [e.data for e in events if e.type == "tool_result"]
    assert [(r["ok"], r.get("error_code")) for r in results] == [(False, "binary"), (True, None)]
    assert (outcome.status, outcome.outcome, outcome.verdict) == ("completed", "proposed", "clean")
    assert env.read("old.bib") == "@misc{k, author = {Müller}}\n".encode("latin-1")


@pytest.mark.anyio
async def test_turn_in_a_project_without_a_root_file_proposes_unverified_no_root_file(
    tmp_path: Path,
) -> None:
    model = FakeModel(
        [step(tool("str_replace", replace_call("notes.tex", "Hello", "Hi"))), step(say("Ok."))]
    )
    agent, env = testing.make_test_agent(
        tmp_path, model=model, fixture={"notes.tex": "Some notes.\nHello\n"}, profile="agentic"
    )
    assert env.store.settings(env.pid).root_file is None
    async with agent:
        outcome = await (await agent.submit(TurnRequest(env.pid, "Say hi"))).outcome()
    assert env.compiler.calls == []
    assert outcome.outcome == "proposed" and outcome.verdict == "unverified"
    assert isinstance(outcome.proposal, Proposal)
    assert outcome.proposal.verification.reason == "no_root_file"
    assert outcome.summary == (
        "Proposed 1 change in notes.tex. Not compile-checked: the Project has no Root file."
    )


@pytest.mark.anyio
async def test_provider_error_keeps_staged_work_as_a_verified_proposal(tmp_path: Path) -> None:
    model = FakeModel([step(tool("str_replace", HI)), fail(ProviderError("unreachable"))])
    agent, env = testing.make_test_agent(tmp_path, model=model, profile="agentic")
    async with agent:
        handle = await agent.submit(TurnRequest(env.pid, "Say hi"))
        events = await collect(handle.events())
        outcome = await handle.outcome()
    assert (outcome.status, outcome.outcome, outcome.verdict) == ("failed", "proposed", "clean")
    assert outcome.error is not None and outcome.error.code == "provider_unreachable"
    assert outcome.error.retryable
    assert isinstance(outcome.proposal, Proposal) and not outcome.proposal.auto_accept_eligible
    order = types(events)
    # §9.4: after the fatal error only the final usage, the proposal and done follow.
    assert order[order.index("error") :] == ["error", "proposal", "usage", "done"]
    assert outcome.summary == (
        "Proposed 1 change in main.tex. Compiles with no new errors. "
        "The provider could not be reached."
    )


@pytest.mark.anyio
async def test_thread_admin_and_reader_round_trip(tmp_path: Path) -> None:
    model = FakeModel([step(say("It says Hello."))])
    agent, env = testing.make_test_agent(tmp_path, model=model, profile="agentic")
    async with agent:
        handle = await agent.submit(TurnRequest(env.pid, "  What does\nit say?  "))
        await handle.outcome()
        made = agent.threads.create(env.pid, "Empty thread")
        renamed = agent.threads.rename(env.pid, handle.thread_id, "Greeting")
        view = agent.reader.turn(env.pid, handle.turn_id, trace=True)
        listed = agent.reader.threads(env.pid)
        agent.threads.delete(env.pid, made.thread_id)
    assert handle.turn_id.startswith("t_") and handle.thread_id.startswith("th_")
    assert renamed.title == "Greeting" and renamed.turns == 1
    assert {t.thread_id for t in listed} == {handle.thread_id, made.thread_id}
    assert [t.thread_id for t in agent.reader.threads(env.pid)] == [handle.thread_id]
    body = view.to_dict()
    assert set(body) == {
        "turn_id",
        "thread_id",
        "state",
        "status",
        "outcome",
        "verdict",
        "summary",
        "reply",
        "model",
        "profile",
        "started_at",
        "finished_at",
        "usage",
        "proposal_id",
        "error",
        "events",
    }
    assert body["reply"] == "It says Hello." and body["status"] == "completed"
    assert any(event.get("internal") for event in body["events"])  # model_call, decision
    assert [m.ref for m in agent.reader.models()] == ["fake:m"]


def test_a_new_thread_is_titled_with_the_first_sixty_characters(tmp_path: Path) -> None:
    async def run() -> str:
        model = FakeModel([step(say("Sure."))])
        agent, env = testing.make_test_agent(tmp_path, model=model, profile="agentic")
        message = "Explain   the\nintroduction " + "in great detail " * 10
        async with agent:
            handle = await agent.submit(TurnRequest(env.pid, message))
            await handle.outcome()
            return agent.reader.thread(env.pid, handle.thread_id).title

    title = asyncio.run(run())
    assert title == ("Explain the introduction " + "in great detail " * 10)[:60].strip()


def test_seed_writes_exactly_the_fixture_files(tmp_path: Path) -> None:
    projects = ProjectStore(
        testing.make_deps(tmp_path, models=FakeResolver(FakeModel([]))).projects.layout
    )
    pid = testing.seed(projects, "paper")
    assert sorted(testing.read_tree(projects, pid)) == [
        "main.tex",
        "refs.bib",
        "sections/method.tex",
    ]
    text = testing.read_tree(projects, pid)["main.tex"]
    assert len(text.splitlines()) == 17 and text.splitlines()[11] == "\\input{sections/method}"
    crlf = testing.seed(projects, "blank_crlf")
    assert projects.read_bytes(crlf, "main.tex")[0].count(b"\r\n") == 4


def test_config_from_settings_reads_the_cost_and_trace_settings(
    tmp_path: Path, make_settings: Callable[..., Settings]
) -> None:
    settings = make_settings(
        data_dir=tmp_path, max_usd_per_turn=0.5, cost_stop_usd=9.5, trace_prompts=True
    )
    config = AgentConfig.from_settings(settings)
    assert (config.data_dir, config.max_usd_per_turn, config.cost_stop_usd) == (tmp_path, 0.5, 9.5)
    assert config.trace_prompts is True and config.strict_history is False
    assert config.ledger_path == tmp_path.resolve() / "state" / "ledger.jsonl"
    elsewhere = tmp_path / "ledger" / "spend.jsonl"
    settings = make_settings(data_dir=tmp_path, ledger_path=elsewhere)
    assert AgentConfig.from_settings(settings).ledger_path == elsewhere


class _StrictModel(FakeModel):
    """A fake with the Anthropic adapter's `strict_history` flag."""

    strict_history = False


@pytest.mark.anyio
async def test_strict_history_and_trace_prompts_reach_the_model_and_the_trace(
    tmp_path: Path,
) -> None:
    model = _StrictModel([step(say("It says Hello."))])
    config = AgentConfig(data_dir=tmp_path / "data", strict_history=True, trace_prompts=True)
    agent, env = testing.make_test_agent(tmp_path, model=model, profile="agentic", config=config)
    async with agent:
        handle = await agent.submit(TurnRequest(env.pid, "What does it say?"))
        await handle.outcome()
    assert model.strict_history is True
    prompts = [
        line
        for line in trace_lines(env.data_dir, env.pid, handle.turn_id)
        if line.get("kind") == "prompt"
    ]
    assert len(prompts) == 1 and prompts[0]["internal"] is True
    assert prompts[0]["detail"]["system"] == model.calls[0].system
    assert "What does it say?" in json.dumps(prompts[0]["detail"]["messages"])
