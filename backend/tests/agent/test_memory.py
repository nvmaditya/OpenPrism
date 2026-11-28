"""Thread memory across Turns: transcripts, carried Proposals, segments (agent design §5.4)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from prismtex.agent import ProposalClosed, ResolveRequest, TurnRequest, testing
from prismtex.agent.proposals import Proposal
from prismtex.agent.providers import Message, TextBlock, ToolResultBlock, ToolUseBlock
from prismtex.agent.providers.fake import FakeModel, anthropic_like, refuse, say, step, tool
from prismtex.agent.threads import ThreadStore, earlier_turns

VIEW_MAIN = '{"path": "main.tex", "start_line": null, "end_line": null}'
PAPER_LINE_9 = "In this paper we propose, after much consideration, a method that is simpler."


def replace_call(path: str, old: str, new: str) -> str:
    return json.dumps({"path": path, "old_str": old, "new_str": new})


def text_of(message: Message) -> str:
    return "".join(block.text for block in message.blocks if isinstance(block, TextBlock))


def thread_lines(data_dir: Path, pid: str, thread_id: str) -> list[dict[str, Any]]:
    path = data_dir / "state" / pid / "threads" / f"{thread_id}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.anyio
async def test_followup_replays_the_segment_transcript_byte_for_byte(tmp_path: Path) -> None:
    model = FakeModel(
        [
            step(tool("view", VIEW_MAIN)),
            step(say("It says Hello.")),
            step(say("Still Hello.")),
        ],
        spec=anthropic_like,
    )
    agent, env = testing.make_test_agent(tmp_path, model=model, profile="agentic")
    async with agent:
        first = await (await agent.submit(TurnRequest(env.pid, "What does it say?"))).outcome()
        second = await (
            await agent.submit(TurnRequest(env.pid, "And now?", thread_id=first.thread_id))
        ).outcome()
    assert (first.status, second.status) == ("completed", "completed")
    turn_one, follow_up = model.calls[1], model.calls[2]
    # Turn 2 starts with Turn 1's messages exactly as sent and received ...
    assert follow_up.messages[: len(turn_one.messages)] == turn_one.messages
    reply = follow_up.messages[len(turn_one.messages)]
    assert reply.role == "assistant" and text_of(reply) == "It says Hello."
    assert reply.native is not None
    thinking = reply.native["content"][0]
    assert thinking["type"] == "thinking" and thinking["signature"]  # opaque payload kept
    # ... then its own first message; the system string and the tools never change.
    assert len(follow_up.messages) == len(turn_one.messages) + 2
    assert (follow_up.system, follow_up.tools) == (turn_one.system, turn_one.tools)
    assert turn_one.messages[1].native is not None  # the tool call's message, thinking included


@pytest.mark.anyio
async def test_followup_builds_on_the_open_proposal_and_supersedes_it(tmp_path: Path) -> None:
    model = FakeModel(
        [
            step(
                tool("str_replace", replace_call("main.tex", PAPER_LINE_9, "We propose a method."))
            ),
            step(say("Tightened it.")),
            step(tool("str_replace", replace_call("main.tex", "summarized", "summarised"))),
            step(say("Fixed the spelling too.")),
        ]
    )
    agent, env = testing.make_test_agent(tmp_path, model=model, fixture="paper", profile="agentic")
    async with agent:
        first = await (await agent.submit(TurnRequest(env.pid, "Tighten line 9"))).outcome()
        older = first.proposal
        assert isinstance(older, Proposal)
        second = await (
            await agent.submit(
                TurnRequest(env.pid, "Fix the spelling too", thread_id=first.thread_id)
            )
        ).outcome()
        newer = second.proposal
        assert isinstance(newer, Proposal)
        with pytest.raises(ProposalClosed) as caught:
            await agent.resolve(ResolveRequest(env.pid, older.id, accept="all"))
        state = agent.reader.state(env.pid)
    [carried] = older.hunks()
    assert carried.id in {h.id for h in newer.hunks()} and len(newer.hunks()) == 2
    assert newer.supersedes == older.id and newer.turn_ids == (older.id, newer.id)
    assert caught.value.detail["open_proposal_id"] == newer.id
    assert state.open_proposal is not None and state.open_proposal.id == newer.id
    assert second.summary == "Proposed 2 changes in main.tex. Compiles with no new errors."
    # The follow-up saw the text the user is reviewing: the carried change, and a note on it.
    opening = text_of(model.calls[2].messages[0])
    assert "<proposal>" in opening and "<memory>" in opening


@pytest.mark.anyio
async def test_segment_rolls_over_at_seventy_percent_with_a_deterministic_summary(
    tmp_path: Path,
) -> None:
    # Turn 1 fits the 8,000-token input cap; Turn 1's transcript plus Turn 2's opening
    # message pass 70% of it, so Turn 2 opens a new segment instead of replaying.
    spec = replace(anthropic_like, input_cap=8_000)
    model = FakeModel([step(say("Explained.")), step(say("Explained again."))], spec=spec)
    agent, env = testing.make_test_agent(tmp_path, model=model, profile="agentic")
    long_question = "Explain this: " + "alpha beta gamma delta " * 520
    async with agent:
        first = await (await agent.submit(TurnRequest(env.pid, long_question))).outcome()
        memory = ThreadStore(env.data_dir).load(env.pid, first.thread_id)
        follow = "Explain once more: " + "epsilon zeta eta theta " * 200
        second = await (
            await agent.submit(TurnRequest(env.pid, follow, thread_id=first.thread_id))
        ).outcome()
    assert (first.status, second.status) == ("completed", "completed")
    [opening] = model.calls[1].messages  # nothing earlier is replayed
    expected = earlier_turns(memory.records, memory.resolutions)
    assert expected.startswith("<earlier_turns>")
    assert text_of(opening).startswith(expected)
    segments = [line for line in thread_lines(env.data_dir, env.pid, first.thread_id)]
    opened = [line["opened_by"] for line in segments if line["type"] == "segment"]
    assert opened == ["new_thread", "rollover"]


@pytest.mark.anyio
async def test_cancelled_turn_keeps_only_the_last_complete_exchange(tmp_path: Path) -> None:
    model = FakeModel(
        [
            step(tool("view", VIEW_MAIN)),
            step(say("Looking."), delay_ms=800),
            step(say("Here is the answer.")),
        ],
        spec=anthropic_like,
    )
    agent, env = testing.make_test_agent(tmp_path, model=model, profile="agentic")
    async with agent:
        handle = await agent.submit(TurnRequest(env.pid, "What does it say?"))
        async for envelope in handle.events():
            if envelope.type == "tool_result":
                break
        await handle.cancel()
        stopped = await handle.outcome()
        nxt = await agent.submit(TurnRequest(env.pid, "Try again", thread_id=handle.thread_id))
        await nxt.outcome()
    assert stopped.status == "cancelled"
    lines = thread_lines(env.data_dir, env.pid, handle.thread_id)
    assert not any(
        line["type"] == "messages" and line["turn_id"] == handle.turn_id for line in lines
    )
    # The next Turn replays nothing unanswered and hears that the last one was stopped.
    [opening] = model.calls[2].messages
    assert "Your previous turn was stopped before it finished." in text_of(opening)


@pytest.mark.anyio
async def test_refused_turn_fails_with_the_category_and_keeps_its_exchange(tmp_path: Path) -> None:
    model = FakeModel([refuse("cyber")], spec=anthropic_like)
    agent, env = testing.make_test_agent(tmp_path, model=model, profile="agentic")
    async with agent:
        handle = await agent.submit(TurnRequest(env.pid, "What does it say?"))
        events = [e async for e in handle.events()]
        outcome = await handle.outcome()
    assert outcome.status == "failed" and outcome.error is not None
    assert outcome.error.code == "provider_refused"
    [error] = [e for e in events if e.type == "error"]
    assert error.data["detail"] == {"category": "cyber"} and error.data["fatal"] is True
    kept = [
        line
        for line in thread_lines(env.data_dir, env.pid, handle.thread_id)
        if line["type"] == "messages"
    ]
    assert [m["role"] for m in kept[0]["messages"]] == ["user", "assistant"]


def test_complete_exchange_cuts_an_unanswered_tool_call() -> None:
    from prismtex.agent.turn import complete_exchange

    ask = Message("user", (TextBlock("q"),))
    use = Message("assistant", (ToolUseBlock("c1", "view", {}),))
    result = Message("user", (ToolResultBlock("c1", "ok"),))
    answer = Message("assistant", (TextBlock("a"),))
    repair = Message("user", (TextBlock("fix it"),))
    assert complete_exchange((ask, use)) == ()
    assert complete_exchange((ask, use, result)) == ()
    assert complete_exchange((ask, use, result, answer, repair, use)) == (ask, use, result, answer)
