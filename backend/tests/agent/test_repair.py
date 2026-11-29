"""Repair rounds, host repairs first, and verifying after a stop (agent design §7.5, §8.2)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from prismtex.agent import AgentConfig, TurnRequest, testing
from prismtex.agent.budget import DEFAULT_LIMITS, Limits
from prismtex.agent.events import Envelope
from prismtex.agent.profiles.agentic import repair_message
from prismtex.agent.proposals import Proposal
from prismtex.agent.providers import TextBlock
from prismtex.agent.providers.fake import FakeModel, FakeResolver, say, step, tool
from prismtex.agent.staging import Staging, capture_base
from prismtex.agent.turn import RepairFeedback
from prismtex.agent.types import ProfileName
from prismtex.agent.verify import DiagnosticView
from prismtex.compile.fake import FakeRule

UNDEFINED = FakeRule(
    r"\\textbff", "undefined_control_sequence", "Undefined control sequence {match}"
)


def bad(n):  # a valid JSON edit that leaves an undefined macro in main.tex line 3
    old = "Hello" if n == 0 else f"Hello \\\\textbff{{v{n - 1}}}"
    return step(
        tool(
            "str_replace",
            f'{{"path": "main.tex", "old_str": "{old}", "new_str": "Hello \\\\textbff{{v{n}}}"}}',
        )
    )


def replace_call(path: str, old: str, new: str) -> str:
    return json.dumps({"path": path, "old_str": old, "new_str": new})


def last_text(model: FakeModel, index: int) -> str:
    block = model.calls[index].messages[-1].blocks[-1]
    assert isinstance(block, TextBlock)
    return block.text


def proposal_compiles(env: testing.TestEnv) -> int:
    return [purpose for _, purpose in env.compiler.calls].count("proposal")


def statuses(events: list[Envelope]) -> list[Mapping[str, Any]]:
    return [e.data for e in events if e.type == "status"]


def limited(tmp_path: Path, max_steps: int) -> AgentConfig:
    limits: dict[ProfileName, Limits] = {
        **DEFAULT_LIMITS,
        "agentic": replace(DEFAULT_LIMITS["agentic"], max_steps=max_steps),
    }
    return AgentConfig(data_dir=tmp_path / "data", limits=limits)


@pytest.mark.anyio
async def test_new_error_gets_two_repair_rounds_then_regressed_and_kept(tmp_path):
    model = FakeModel(
        [
            bad(0),
            step(say("Added.")),
            bad(1),
            step(say("Tried again.")),
            bad(2),
            step(say("Still there.")),
        ]
    )
    agent, env = testing.make_test_agent(
        tmp_path, model=model, fixture="blank", profile="agentic", compile_rules=[UNDEFINED]
    )
    async with agent:
        outcome = await (
            await agent.submit(TurnRequest(env.pid, "Make the greeting bold"))
        ).outcome()
    assert [p for _, p in env.compiler.calls].count("proposal") == 3
    for i in (2, 4):  # the first call of each repair round
        text = last_text(model, i)
        assert "repair round" in text and "Undefined control sequence" in text
        assert "> 3| Hello \\textbff" in text
    assert outcome.outcome == "proposed" and outcome.verdict == "regressed"
    assert isinstance(outcome.proposal, Proposal)
    assert (
        outcome.proposal.verification.rounds == 2 and outcome.proposal.auto_accept_eligible is False
    )
    assert "1 new error remains after 2 repair rounds" in outcome.summary


@pytest.mark.anyio
async def test_repair_round_that_fixes_the_error_ends_clean_with_repairing_status(
    tmp_path: Path,
) -> None:
    fix = replace_call("main.tex", "Hello \\textbff{v0}", "Hello \\textbf{v0}")
    model = FakeModel(
        [bad(0), step(say("Added.")), step(tool("str_replace", fix)), step(say("Fixed it."))]
    )
    agent, env = testing.make_test_agent(
        tmp_path, model=model, fixture="blank", profile="agentic", compile_rules=[UNDEFINED]
    )
    async with agent:
        handle = await agent.submit(TurnRequest(env.pid, "Make the greeting bold"))
        events = [e async for e in handle.events()]
        outcome = await handle.outcome()
    assert last_text(model, 2) == (
        "Your changes introduced 1 new compile error (repair round 1 of 2):\n"
        "main.tex:3: Undefined control sequence \\textbff\n"
        "   2| \\begin{document}\n"
        " > 3| Hello \\textbff{v0}\n"
        "   4| \\end{document}\n"
        "Fix the error with the edit tools and change nothing else."
    )
    assert proposal_compiles(env) == 2 and len(model.calls) == 4
    assert {"state": "repairing", "detail": "Repair round 1 of 2"} in statuses(events)
    states = [s["state"] for s in statuses(events)]
    assert states.index("verifying") < states.index("repairing")
    rounds = [e.data["round"] for e in events if e.type == "diagnostics"]
    assert rounds == [0, 1]
    assert (outcome.outcome, outcome.verdict, outcome.reply) == ("proposed", "clean", "Fixed it.")
    assert isinstance(outcome.proposal, Proposal) and outcome.proposal.verification.rounds == 1
    assert outcome.summary == "Proposed 1 change in main.tex. Compiles with no new errors."


@pytest.mark.anyio
async def test_repair_round_that_stages_nothing_keeps_the_regressed_verdict(
    tmp_path: Path,
) -> None:
    model = FakeModel([bad(0), step(say("Added.")), step(say("I cannot see a problem."))])
    agent, env = testing.make_test_agent(
        tmp_path, model=model, fixture="blank", profile="agentic", compile_rules=[UNDEFINED]
    )
    async with agent:
        outcome = await (await agent.submit(TurnRequest(env.pid, "Make it bold"))).outcome()
    assert proposal_compiles(env) == 1 and len(model.calls) == 3
    assert isinstance(outcome.proposal, Proposal)
    assert (outcome.verdict, outcome.proposal.verification.rounds) == ("regressed", 1)
    assert outcome.summary == (
        "Proposed 1 change in main.tex. 1 new error remains after 1 repair round: "
        "Undefined control sequence \\textbff at main.tex:3."
    )


@pytest.mark.anyio
async def test_known_missing_package_is_fixed_by_the_host_before_any_model_repair(
    tmp_path: Path,
) -> None:
    rule = FakeRule(
        r"\\toprule",
        "undefined_control_sequence",
        "Undefined control sequence {match}",
        unless=r"\\usepackage\{booktabs\}",
    )
    model = FakeModel(
        [
            step(tool("str_replace", replace_call("main.tex", "Hello", "Hello \\toprule"))),
            step(say("Added a rule.")),
        ]
    )
    agent, env = testing.make_test_agent(
        tmp_path, model=model, fixture="blank", profile="agentic", compile_rules=[rule]
    )
    async with agent:
        handle = await agent.submit(TurnRequest(env.pid, "Add a table rule"))
        events = [e async for e in handle.events()]
        outcome = await handle.outcome()
    assert len(model.calls) == 2  # no Repair round
    assert "repairing" not in [s["state"] for s in statuses(events)]
    assert isinstance(outcome.proposal, Proposal)
    verification = outcome.proposal.verification
    assert (verification.verdict, verification.rounds) == ("clean", 0)
    assert verification.host_fixes == ("added \\usepackage{booktabs}",)
    [host] = [h for h in outcome.proposal.hunks() if h.origin == "host"]
    assert host.new_lines == ("\\usepackage{booktabs}",)
    assert [(n.kind, n.after, n.origin) for n in outcome.proposal.notes] == [
        ("package_added", "booktabs", "host")
    ]
    assert outcome.summary == (
        "Proposed 2 changes in main.tex. Compiles with no new errors. Adds \\usepackage{booktabs}."
    )


@pytest.mark.anyio
async def test_preexisting_error_does_not_make_an_unrelated_fix_regressed(tmp_path: Path) -> None:
    fixture = {
        "main.tex": "\\documentclass{article}\n\\begin{document}\n\\badmacro here.\n"
        "Helo world.\n\\end{document}\n"
    }
    rule = FakeRule(
        r"\\badmacro", "undefined_control_sequence", "Undefined control sequence {match}"
    )
    model = FakeModel(
        [
            step(tool("str_replace", replace_call("main.tex", "Helo world.", "Hello world."))),
            step(say("Fixed the typo.")),
        ]
    )
    agent, env = testing.make_test_agent(
        tmp_path, model=model, fixture=fixture, profile="agentic", compile_rules=[rule]
    )
    async with agent:
        outcome = await (await agent.submit(TurnRequest(env.pid, "Fix the typo"))).outcome()
    assert len(model.calls) == 2 and proposal_compiles(env) == 1
    assert isinstance(outcome.proposal, Proposal)
    verification = outcome.proposal.verification
    assert (verification.verdict, verification.baseline_errors, verification.errors) == (
        "clean",
        1,
        1,
    )
    assert verification.new == () and verification.rounds == 0


@pytest.mark.anyio
async def test_budget_stop_keeps_staged_work_verified_once_without_repair(tmp_path: Path) -> None:
    model = FakeModel([bad(0), step(say("Never sent."))])
    agent, env = testing.make_test_agent(
        tmp_path,
        model=model,
        fixture="blank",
        profile="agentic",
        compile_rules=[UNDEFINED],
        config=limited(tmp_path, 1),
    )
    async with agent:
        handle = await agent.submit(TurnRequest(env.pid, "Make it bold"))
        events = [e async for e in handle.events()]
        outcome = await handle.outcome()
    assert len(model.calls) == 1 and proposal_compiles(env) == 1
    assert "repairing" not in [s["state"] for s in statuses(events)]
    assert (outcome.status, outcome.outcome, outcome.verdict) == (
        "budget_exhausted",
        "proposed",
        "regressed",
    )
    assert isinstance(outcome.proposal, Proposal) and outcome.proposal.verification.rounds == 0
    assert outcome.summary == (
        "Proposed 1 change in main.tex. 1 new error remains: Undefined control sequence "
        "\\textbff at main.tex:3. The turn reached its limit of 1 model calls."
    )


@pytest.mark.anyio
async def test_budget_stop_in_a_repair_round_verifies_that_round_once_and_stops(
    tmp_path: Path,
) -> None:
    model = FakeModel([bad(0), step(say("Added.")), bad(1), step(say("Never sent."))])
    agent, env = testing.make_test_agent(
        tmp_path,
        model=model,
        fixture="blank",
        profile="agentic",
        compile_rules=[UNDEFINED],
        config=limited(tmp_path, 3),
    )
    async with agent:
        handle = await agent.submit(TurnRequest(env.pid, "Make it bold"))
        events = [e async for e in handle.events()]
        outcome = await handle.outcome()
    assert len(model.calls) == 3 and proposal_compiles(env) == 2
    assert [e.data["round"] for e in events if e.type == "diagnostics"] == [0, 1]
    assert (outcome.status, outcome.verdict) == ("budget_exhausted", "regressed")
    assert isinstance(outcome.proposal, Proposal) and outcome.proposal.verification.rounds == 1
    staged = outcome.proposal.files[0].new_text
    assert staged is not None and "\\textbff{v1}" in staged


def test_repair_message_names_every_kind_of_new_problem_and_shows_at_most_five(
    tmp_path: Path,
) -> None:
    deps = testing.make_deps(tmp_path, models=FakeResolver(FakeModel([])), history="null")
    pid = testing.seed(deps.projects, {"main.tex": "\\documentclass{article}\nSee \\cite{x}.\n"})
    staging, _ = Staging.open(capture_base(deps.projects, pid, None), None)
    error = DiagnosticView(
        "main.tex", 2, "error", "undefined_control_sequence", "Undefined control sequence", None
    )
    citation = DiagnosticView(
        "main.tex", 2, "warning", "undefined_citation", "Citation `x' undefined", None
    )
    mixed = repair_message(RepairFeedback(2, (error, citation), ()), staging)
    assert mixed.splitlines()[0] == (
        "Your changes introduced 2 new compile problems (repair round 2 of 2):"
    )
    assert "main.tex:2: Citation `x' undefined\n   1| \\documentclass{article}\n" in mixed
    assert mixed.endswith("Fix the problems with the edit tools and change nothing else.")

    many = repair_message(RepairFeedback(1, (error,) * 7, ()), staging)
    assert many.splitlines()[0] == (
        "Your changes introduced 7 new compile errors (repair round 1 of 2):"
    )
    assert many.count("main.tex:2: Undefined control sequence") == 5
    assert "\n[2 more not shown.]\nFix the errors with" in many
