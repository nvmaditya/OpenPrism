"""The router Step, locate rule 8: numbered candidates in, indexes out (agent design §4.3)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pytest

from prismtex.agent import TurnOutcome, TurnRequest, testing
from prismtex.agent.context import PromptSet
from prismtex.agent.events import Envelope
from prismtex.agent.profiles.locate import (
    CLARIFY_QUESTION,
    MAX_CANDIDATES,
    ROUTE_SCHEMA,
    ROUTER_OUTPUT,
    Candidate,
    Plan,
    candidates,
    parse_route,
    place_route,
    router_call,
)
from prismtex.agent.proposals import Proposal
from prismtex.agent.providers import ModelCall, TextBlock, catalog
from prismtex.agent.providers.fake import FakeModel, Step, say, step
from prismtex.agent.staging import Staging, capture_base
from prismtex.layout import DataLayout
from prismtex.outline import Outline, build_outline
from prismtex.workspace import ProjectStore

QWEN = catalog.spec("ollama:qwen3:4b-instruct-2507-q4_K_M")


def proposal_of(outcome: TurnOutcome) -> Proposal:
    assert isinstance(outcome.proposal, Proposal), outcome.summary
    return outcome.proposal


def text_of(call: ModelCall) -> str:
    block = call.messages[-1].blocks[0]
    assert isinstance(block, TextBlock)
    return block.text


def route(action: str, targets: list[int], question: str | None = None) -> Step:
    return step(say(json.dumps({"action": action, "targets": targets, "question": question})))


async def run_turn(
    tmp_path: Path, script: list[Step], message: str, *, fixture: str | Mapping[str, str] = "paper"
) -> tuple[TurnOutcome, list[Envelope], FakeModel, testing.TestEnv]:
    model = FakeModel(script, spec=QWEN)
    agent, env = testing.make_test_agent(tmp_path, model=model, fixture=fixture, profile="guided")
    async with agent:
        handle = await agent.submit(TurnRequest(env.pid, message))
        events = [e async for e in handle.events()]
        outcome = await handle.outcome()
    return outcome, events, model, env


def view(tmp_path: Path, files: Mapping[str, str]) -> tuple[Staging, Outline]:
    layout = DataLayout(tmp_path / "data")
    layout.ensure()
    store = ProjectStore(layout)
    pid = testing.seed(store, files)
    staging, _ = Staging.open(capture_base(store, pid, None), None)
    outline = build_outline(lambda p: staging.read(p).text, staging.paths(), "main.tex")
    return staging, outline


PAPER_CANDIDATES = (
    "<candidates>\n"
    "1. \\section{Introduction}\\label{sec:intro}\n"
    "2. Graph neural networks learn from structured data.\n"
    "3. Prior work relies on message passing \\cite{kipf2017}.\n"
    "4. \\section{Conclusion}\n"
    "5. We summarized the method in Section~\\ref{sec:intro}.\n"
    "</candidates>"
)


@pytest.mark.anyio
async def test_router_reply_carries_indexes_only_and_selects_the_named_section(
    tmp_path: Path,
) -> None:
    new = "We have summarized the method of Section~\\ref{sec:intro}."
    script = [
        route("rewrite", [4]),
        step(say(f"<<<REPLACEMENT\n{new}\nREPLACEMENT>>>\nReworded the conclusion.")),
    ]
    outcome, events, model, _ = await run_turn(tmp_path, script, "Improve the flow")
    router, draft = model.calls
    assert router.response_schema == ROUTE_SCHEMA and router.tools == ()
    assert router.system == PromptSet.load().text("router")
    assert router.max_output_tokens == ROUTER_OUTPUT == 256
    assert text_of(router) == PAPER_CANDIDATES + "\n<request>\nImprove the flow\n</request>"
    assert draft.response_schema is None
    assert '<region file="main.tex" lines="14-14">' in text_of(draft)
    [region] = [e.data for e in events if e.type == "region"]
    assert (region["path"], region["start_line"], region["end_line"], region["kind"]) == (
        "main.tex",
        14,
        14,
        "section",
    )
    [change] = proposal_of(outcome).files
    [hunk] = change.hunks
    assert hunk.old_lines == ("We summarized the method in Section~\\ref{sec:intro}.",)
    assert hunk.new_lines == (new,)
    assert outcome.reply == "Reworded the conclusion."
    # A target written as text, not as an index, is not a route.
    numbered = (Candidate(1, "main.tex", 13, 14, "\\section{Conclusion}", "section"),)
    text_route = '{"action": "rewrite", "targets": ["Conclusion"], "question": null}'
    assert parse_route(text_route, numbered).action == "clarify"


@pytest.mark.anyio
async def test_router_candidates_are_capped_at_40_with_256_output_tokens(tmp_path: Path) -> None:
    many = (
        "\\documentclass{article}\n\\begin{document}\n"
        + "".join(f"Paragraph number {n} has some words.\n\n" for n in range(60))
        + "\\end{document}\n"
    )
    outcome, _, model, env = await run_turn(
        tmp_path, [route("clarify", [])], "Improve the flow", fixture={"main.tex": many}
    )
    [call] = model.calls
    assert call.max_output_tokens == 256 and call.response_schema == ROUTE_SCHEMA
    listed = text_of(call).split("\n</candidates>")[0].split("\n")[1:]
    assert len(listed) == MAX_CANDIDATES == 40
    assert listed[0] == "1. Paragraph number 0 has some words."
    assert listed[-1] == "40. Paragraph number 39 has some words."
    assert (outcome.outcome, outcome.reply) == ("clarify", CLARIFY_QUESTION)
    assert env.compiler.calls == []  # a clarify route never compiles


@pytest.mark.anyio
async def test_router_clarify_asks_its_question_and_answer_reads_the_chosen_places(
    tmp_path: Path,
) -> None:
    question = "Do you mean the introduction or the conclusion?"
    outcome, _, model, _ = await run_turn(
        tmp_path, [route("clarify", [], question)], "Make the story stronger"
    )
    assert len(model.calls) == 1 and (outcome.outcome, outcome.reply) == ("clarify", question)

    answer = "It relies on message passing."
    outcome, _, model, env = await run_turn(
        tmp_path / "answer", [route("answer", [3]), step(say(answer))], "The prior work part"
    )
    router, reply = model.calls
    assert reply.system == PromptSet.load().text("guided_answer")
    assert "main.tex lines 11-11:\nPrior work relies on message passing" in text_of(reply)
    assert (outcome.outcome, outcome.reply) == ("answered", answer)
    assert env.compiler.calls == []


def test_parse_route_reads_drifted_json_and_refuses_anything_but_indexes() -> None:
    numbered = tuple(
        Candidate(i, "main.tex", 2 * i, 2 * i, f"Paragraph {i}.", "paragraph") for i in range(1, 6)
    )
    fenced = 'Here you go:\n```json\n{"action": "Rewrite", "targets": [4, 2, 4],}\n```'
    plan = parse_route(fenced, numbered)
    assert plan.action == "rewrite" and plan.rule == "8"
    assert [r.start_line for r in plan.targets] == [4, 8]  # document order, each once
    assert (
        parse_route('{"action": "insert", "targets": 3, "question": null', numbered)
        .targets[0]
        .start_line
        == 6
    )  # one index, and a missing closing brace
    insert = parse_route('{"action": "insert", "targets": [5, 1], "question": null}', numbered)
    assert [r.start_line for r in insert.targets] == [10]  # an insertion has one place
    for bad in (
        '{"action": "rewrite", "targets": [6], "question": null}',  # out of range
        '{"action": "rewrite", "targets": [0], "question": null}',
        '{"action": "rewrite", "targets": [true], "question": null}',
        '{"action": "rewrite", "targets": [], "question": null}',
        '{"action": "delete", "targets": [1], "question": null}',
        "rewrite paragraph 2",
        "",
    ):
        found = parse_route(bad, numbered)
        assert (found.action, found.targets, found.question) == ("clarify", (), CLARIFY_QUESTION)
    asked = parse_route(
        '{"action": "clarify", "targets": [], "question": "  Which one?  "}', numbered
    )
    assert asked.question == "Which one?"


DOC = (
    "\\documentclass{article}\n"  # 1
    "\\begin{document}\n"  # 2
    "\\section{Introduction}\n"  # 3
    "Graph networks learn from structured data.\n"  # 4
    "\n"  # 5
    "We study over-smoothing.\n"  # 6
    "\\section{Method}\n"  # 7
    "We aggregate neighbour features.\n"  # 8
    "\\end{document}\n"  # 9
)


def test_place_route_shapes_targets_and_keeps_a_recipe_action(tmp_path: Path) -> None:
    staging, outline = view(tmp_path, {"main.tex": DOC})
    numbered = candidates(staging, outline, None)
    assert [(c.index, c.kind, c.start_line, c.end_line) for c in numbered] == [
        (1, "section", 3, 6),
        (2, "paragraph", 4, 4),
        (3, "paragraph", 6, 6),
        (4, "section", 7, 8),
        (5, "paragraph", 8, 8),
    ]
    call = router_call(numbered, "Make it better", "SYSTEM")
    assert call.system == "SYSTEM" and call.tools == () and call.response_schema == ROUTE_SCHEMA

    def placed(message: str, reply: str) -> Plan:
        request = TurnRequest("p", message)
        return place_route(staging, outline, request, parse_route(reply, numbered))

    # A heading stands for its section: a rewrite gets its body, an insertion its end.
    plan = placed("Make it better", '{"action": "rewrite", "targets": [1], "question": null}')
    assert [(r.start_line, r.end_line, r.kind) for r in plan.targets] == [(4, 6, "section")]
    plan = placed("Put a figure in", '{"action": "insert", "targets": [1], "question": null}')
    assert (plan.action, plan.targets[0].start_line, plan.targets[0].end_line) == ("insert", 7, 6)
    # The action of a recipe request stays; the router only picks the place.
    plan = placed(
        "Cite Kipf and Welling", '{"action": "rewrite", "targets": [3], "question": null}'
    )
    assert plan.action == "cite" and [(r.start_line, r.kind) for r in plan.targets] == [
        (6, "paragraph")
    ]
    plan = placed("Drop that part", '{"action": "rewrite", "targets": [4], "question": null}')
    assert plan.action == "remove" and plan.targets[0].start_line == 7
    plan = placed("The method", '{"action": "answer", "targets": [4], "question": null}')
    assert plan.action == "answer" and (plan.targets[0].start_line, plan.targets[0].end_line) == (
        7,
        8,
    )
