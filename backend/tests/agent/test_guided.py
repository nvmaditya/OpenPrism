"""The guided Profile at the facade: locate, rewrite, check, stage, answer (agent design §4.3)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from prismtex.agent import (
    AgentConfig,
    EditorContext,
    Selection,
    TurnOutcome,
    TurnRequest,
    testing,
)
from prismtex.agent.budget import DEFAULT_LIMITS, Limits
from prismtex.agent.context import PromptSet
from prismtex.agent.events import Envelope
from prismtex.agent.profiles.locate import CLARIFY_QUESTION
from prismtex.agent.proposals import Proposal
from prismtex.agent.providers import ModelCall, TextBlock, catalog
from prismtex.agent.providers.fake import FakeModel, Step, refuse, say, step, truncate
from prismtex.agent.types import ProfileName
from prismtex.compile.fake import FakeRule

QWEN = catalog.spec("ollama:qwen3:4b-instruct-2507-q4_K_M")
LINE = "In this paper we propose, after much consideration, a method that is simpler."
CITED = "Prior work relies on message passing \\cite{kipf2017}."  # main.tex line 11


def proposal_of(outcome: TurnOutcome) -> Proposal:
    assert isinstance(outcome.proposal, Proposal), outcome.summary
    return outcome.proposal


def line_editor(env: testing.TestEnv, path: str, first: int, last: int) -> EditorContext:
    """Lines first..last of `path` selected, as the editor sends them."""
    version = env.store.read(env.pid, path).version
    return EditorContext(path, version, selection=Selection(first, 1, last + 1, 1))


def text_of(call: ModelCall, index: int = -1) -> str:
    block = call.messages[index].blocks[0]
    assert isinstance(block, TextBlock)
    return block.text


async def run_turn(
    tmp_path: Path,
    script: list[Step],
    message: str,
    *,
    lines: tuple[str, int, int] | None = ("main.tex", 9, 9),
    rules: tuple[FakeRule, ...] = (),
    fixture: testing.Fixture = "paper",
) -> tuple[TurnOutcome, list[Envelope], FakeModel, testing.TestEnv]:
    model = FakeModel(script, spec=QWEN)
    agent, env = testing.make_test_agent(
        tmp_path, model=model, fixture=fixture, profile="guided", compile_rules=rules
    )
    async with agent:
        editor = line_editor(env, *lines) if lines is not None else None
        handle = await agent.submit(TurnRequest(env.pid, message, editor=editor))
        events = [e async for e in handle.events()]
        outcome = await handle.outcome()
    return outcome, events, model, env


@pytest.mark.anyio
async def test_selection_edit_is_one_step_without_tools_and_one_hunk(tmp_path):
    reply = "<<<REPLACEMENT\nWe propose a simpler method.\nREPLACEMENT>>>\nShortened the sentence."
    model = FakeModel([step(say(reply))], spec=QWEN)
    agent, env = testing.make_test_agent(tmp_path, model=model, fixture="paper", profile="guided")
    async with agent:
        fv = env.store.read(env.pid, "main.tex")
        n = fv.text.splitlines().index(LINE) + 1  # line 9
        editor = EditorContext(
            path="main.tex",
            version=fv.version,
            selection=Selection(start_line=n, start_col=1, end_line=n + 1, end_col=1),
        )
        outcome = await (
            await agent.submit(TurnRequest(env.pid, "Make this more concise", editor=editor))
        ).outcome()
    assert len(model.calls) == 1 and model.calls[0].tools == ()
    assert 256 < model.calls[0].max_output_tokens <= 4096
    [change] = proposal_of(outcome).files
    [hunk] = change.hunks
    assert (change.path, hunk.old_start, hunk.old_lines, hunk.new_lines) == (
        "main.tex",
        9,
        (LINE,),
        ("We propose a simpler method.",),
    )
    assert outcome.reply == "Shortened the sentence."
    assert outcome.summary == "Proposed 1 change in main.tex. Compiles with no new errors."


@pytest.mark.anyio
async def test_guided_system_prompt_is_byte_identical_across_turns_and_projects(
    tmp_path: Path,
) -> None:
    block = "<<<REPLACEMENT\nShorter.\nREPLACEMENT>>>\nDone."
    systems: list[str] = []
    for fixture, lines in (("paper", ("main.tex", 9, 9)), ("blank", ("main.tex", 3, 3))):
        model = FakeModel([step(say(block)), step(say(block))], spec=QWEN)
        agent, env = testing.make_test_agent(
            tmp_path / fixture, model=model, fixture=fixture, profile="guided"
        )
        async with agent:
            for message in ("Make this shorter", "Tighten this"):
                editor = line_editor(env, *lines)
                handle = await agent.submit(TurnRequest(env.pid, message, editor=editor))
                await handle.outcome()
        systems.extend(call.system for call in model.calls)
    expected = PromptSet.load().text("guided_rewrite")
    assert len(systems) == 4 and all(s.encode() == expected.encode() for s in systems)
    for text in ("Graph Networks", "main.tex", "Hello", "kipf2017"):
        assert text not in expected


@pytest.mark.anyio
async def test_latex_in_replacement_block_round_trips_exactly(tmp_path: Path) -> None:
    new = "We propose \\textbf{x}, with $\\frac{1}{2}$, \\beta, \\newline and \\rho."
    reply = f"<<<REPLACEMENT\n{new}\nREPLACEMENT>>>\nAdded the symbols."
    outcome, _, _, env = await run_turn(tmp_path, [step(say(reply))], "Rewrite this with math")
    [change] = proposal_of(outcome).files
    [hunk] = change.hunks
    assert hunk.new_lines == (new,)
    staged = change.new_text or ""
    assert new in staged.split("\n")
    assert not any(ord(c) < 32 and c not in "\t\n" for c in staged)
    assert env.read("main.tex").decode().split("\n")[8] == LINE  # nothing written yet


@pytest.mark.anyio
async def test_rewrite_streams_region_then_rewrite_deltas_then_proposal(tmp_path: Path) -> None:
    reply = "<<<REPLACEMENT\nWe propose a simpler method.\nREPLACEMENT>>>\nShortened the sentence."
    outcome, events, _, _ = await run_turn(tmp_path, [step(say(reply))], "Make this more concise")
    types = [e.type for e in events]
    assert types[0] == "turn_started" and types[-1] == "done" and types.count("done") == 1
    states = [e.data["state"] for e in events if e.type == "status"]
    assert states == ["preparing", "locating", "working", "verifying", "finalizing"]

    [region] = [e for e in events if e.type == "region"]
    assert {k: region.data[k] for k in ("index", "path", "start_line", "end_line", "kind")} == {
        "index": 0,
        "path": "main.tex",
        "start_line": 9,
        "end_line": 9,
        "kind": "selection",
    }
    deltas = [e for e in events if e.type == "rewrite_delta"]
    assert deltas and all(d.data["index"] == 0 and d.seq > region.seq for d in deltas)
    assert "".join(d.data["delta"] for d in deltas) == "We propose a simpler method."

    started = next(e for e in events if e.type == "message_started")
    tokens = [e for e in events if e.type == "token"]
    completed = next(e for e in events if e.type == "message_completed")
    assert started.seq < min(t.seq for t in tokens) and max(t.seq for t in tokens) < completed.seq
    assert "".join(t.data["delta"] for t in tokens) == "Shortened the sentence."
    assert completed.data["text"] == "Shortened the sentence."
    first_usage = next(e for e in events if e.type == "usage")
    assert completed.seq < first_usage.seq and max(d.seq for d in deltas) < first_usage.seq

    compiled = [e for e in events if e.type == "compile" and e.data["stage"] == "proposal"]
    [proposal] = [e for e in events if e.type == "proposal"]
    assert compiled and compiled[-1].seq < proposal.seq < events[-1].seq
    assert outcome.outcome == "proposed"


@pytest.mark.anyio
async def test_end_document_in_a_fragment_is_stripped_and_noted(tmp_path: Path) -> None:
    reply = (
        "<<<REPLACEMENT\n"
        "We aggregate neighbour features with a learned matrix.\n"
        "\\end{document}\n"
        "REPLACEMENT>>>\n"
        "Merged the two sentences."
    )
    outcome, _, _, _ = await run_turn(
        tmp_path,
        [step(say(reply))],
        "Merge these two sentences",
        lines=("sections/method.tex", 2, 3),
    )
    proposal = proposal_of(outcome)
    [change] = proposal.files
    assert change.path == "sections/method.tex"
    assert all("\\end{document}" not in line for h in change.hunks for line in h.new_lines)
    assert "\\end{document}" not in (change.new_text or "")
    [note] = [n for n in proposal.notes if n.kind == "wrapper_stripped"]
    assert (note.path, note.before) == ("sections/method.tex", "\\end{document}")
    assert "Leaves \\end{document} out of sections/method.tex." in outcome.summary


@pytest.mark.anyio
async def test_unknown_cite_key_is_reasked_with_the_known_keys(tmp_path: Path) -> None:
    compiles_at_reask: list[list[str]] = []
    holder: list[testing.TestEnv] = []

    def second(call: ModelCall) -> Step:
        compiles_at_reask.append([purpose for _, purpose in holder[0].compiler.calls])
        return step(
            say("<<<REPLACEMENT\nEarlier work passes messages \\cite{kipf2017}.\nREPLACEMENT>>>")
        )

    bad = (
        "<<<REPLACEMENT\n"
        "Prior work relies on message passing \\cite{kipf2017,smith2020}.\n"
        "REPLACEMENT>>>"
    )
    model = FakeModel([step(say(bad)), second], spec=QWEN)
    agent, env = testing.make_test_agent(tmp_path, model=model, fixture="paper", profile="guided")
    holder.append(env)
    async with agent:
        editor = line_editor(env, "main.tex", 11, 11)
        outcome = await (
            await agent.submit(TurnRequest(env.pid, "Rephrase this", editor=editor))
        ).outcome()
    assert len(model.calls) == 2
    reask = text_of(model.calls[1])
    assert "smith2020" in reask and "kipf2017" in reask
    assert model.calls[1].messages[0] == model.calls[0].messages[0]
    assert model.calls[1].messages[1].role == "assistant"
    [compiled] = compiles_at_reask  # a re-ask is a Step, not a Repair round
    assert "proposal" not in compiled
    [change] = proposal_of(outcome).files
    [hunk] = change.hunks
    assert hunk.old_lines == (CITED,)
    assert hunk.new_lines == ("Earlier work passes messages \\cite{kipf2017}.",)


@pytest.mark.anyio
async def test_malformed_reply_is_reasked_once_then_no_change(tmp_path: Path) -> None:
    unclosed = "<<<REPLACEMENT\nWe propose a simpler method.\n"
    outcome, events, model, env = await run_turn(
        tmp_path, [step(say(unclosed)), step(say(unclosed))], "Make this more concise"
    )
    assert len(model.calls) == 2
    assert text_of(model.calls[1]) == (
        "Write the complete new text between a line <<<REPLACEMENT and a line REPLACEMENT>>>."
    )
    assert (outcome.outcome, outcome.verdict, outcome.proposal) == ("no_change", "no_change", None)
    notices = [e.data["code"] for e in events if e.type == "notice"]
    assert notices.count("malformed_reply") == 1
    assert [p for _, p in env.compiler.calls].count("proposal") == 0


@pytest.mark.anyio
async def test_block_cut_off_at_the_output_limit_is_sent_again_with_the_cap(tmp_path: Path) -> None:
    good = "<<<REPLACEMENT\nWe propose a simpler method.\nREPLACEMENT>>>"
    outcome, _, model, _ = await run_turn(
        tmp_path,
        [step(say("<<<REPLACEMENT\nWe propose a"), truncate()), step(say(good))],
        "Make this more concise",
    )
    assert len(model.calls) == 2
    assert model.calls[0].max_output_tokens < 4096 == model.calls[1].max_output_tokens
    assert model.calls[1].messages == model.calls[0].messages
    assert outcome.outcome == "proposed"


@pytest.mark.anyio
async def test_repair_round_resends_the_prompt_with_the_reply_and_a_short_error(
    tmp_path: Path,
) -> None:
    rule = FakeRule(
        r"\\textbff", "undefined_control_sequence", "Undefined control sequence {match}"
    )
    broken = "<<<REPLACEMENT\nWe propose a \\textbff{simpler} method.\nREPLACEMENT>>>\nBolded it."
    fixed = "<<<REPLACEMENT\nWe propose a \\textbf{simpler} method.\nREPLACEMENT>>>\nFixed it."
    outcome, events, model, env = await run_turn(
        tmp_path,
        [step(say(broken)), step(say(fixed))],
        "Make simpler bold",
        rules=(rule,),
    )
    assert len(model.calls) == 2
    first, repair = model.calls
    assert repair.system == first.system and repair.messages[0] == first.messages[0]
    assert repair.messages[1].role == "assistant" and text_of(repair, 1) == broken
    assert text_of(repair) == (
        "Your new text causes this compile error:\n"
        "region line 1: Undefined control sequence \\textbff\n"
        "  > We propose a \\textbff{simpler} method.\n"
        "Reply with the corrected complete region in the same "
        "<<<REPLACEMENT ... REPLACEMENT>>> form."
    )
    assert [p for _, p in env.compiler.calls].count("proposal") == 2
    assert [e.data["index"] for e in events if e.type == "region"] == [0, 0]
    assert (outcome.outcome, outcome.verdict, outcome.reply) == ("proposed", "clean", "Fixed it.")
    [change] = proposal_of(outcome).files
    [hunk] = change.hunks
    assert hunk.new_lines == ("We propose a \\textbf{simpler} method.",)


@pytest.mark.anyio
async def test_usepackage_and_needed_packages_become_host_hunks_in_the_root_file(
    tmp_path: Path,
) -> None:
    reply = (
        "<<<REPLACEMENT\n"
        "\\usepackage{xcolor}\n"
        "We propose a \\textcolor{red}{simpler} method.\n"
        "REPLACEMENT>>>"
    )
    outcome, _, _, _ = await run_turn(tmp_path, [step(say(reply))], "Make simpler red")
    proposal = proposal_of(outcome)
    hunks = proposal.hunks()
    [host] = [h for h in hunks if h.origin == "host"]
    assert host.new_lines == ("\\usepackage{xcolor}",)
    [model_hunk] = [h for h in hunks if h.origin == "model"]
    assert model_hunk.old_start == 9  # in the base text, before the package line moves it
    assert model_hunk.new_lines == ("We propose a \\textcolor{red}{simpler} method.",)
    assert [(n.kind, n.after) for n in proposal.notes] == [("package_added", "xcolor")]


@pytest.mark.anyio
async def test_question_turn_answers_from_the_forced_read_and_never_compiles(
    tmp_path: Path,
) -> None:
    outcome, events, model, env = await run_turn(
        tmp_path,
        [step(say("It aggregates neighbour features."))],
        "What does the method aggregate?",
        lines=None,
    )
    [call] = model.calls
    assert call.system == PromptSet.load().text("guided_answer") and call.tools == ()
    assert call.max_output_tokens == 1024
    text = text_of(call)
    assert "<excerpt>" in text and "We aggregate neighbour features" in text
    assert text.endswith("<request>\nWhat does the method aggregate?\n</request>")
    assert env.compiler.calls == []
    assert (outcome.outcome, outcome.reply) == ("answered", "It aggregates neighbour features.")
    assert "token" in [e.type for e in events] and "region" not in [e.type for e in events]


@pytest.mark.anyio
async def test_edit_with_no_target_routes_and_a_clarify_route_asks_where(tmp_path: Path) -> None:
    route = '{"action": "clarify", "targets": [], "question": null}'
    outcome, _, model, env = await run_turn(
        tmp_path, [step(say(route))], "Improve the flow", lines=None
    )
    [call] = model.calls  # the router Step only
    assert call.system == PromptSet.load().text("router") and env.compiler.calls == []
    assert (outcome.outcome, outcome.reply) == ("clarify", CLARIFY_QUESTION)
    assert outcome.summary == "Asked where to make the change. Nothing was changed."


@pytest.mark.anyio
async def test_edit_in_a_project_with_no_place_to_route_asks_where_without_a_model_step(
    tmp_path: Path,
) -> None:
    empty = {"main.tex": "\\documentclass{article}\n\\begin{document}\n\\end{document}\n"}
    outcome, _, model, _ = await run_turn(
        tmp_path, [], "Improve the flow", lines=None, fixture=empty
    )
    assert model.calls == []
    assert (outcome.outcome, outcome.reply) == ("clarify", CLARIFY_QUESTION)


@pytest.mark.anyio
async def test_two_regions_are_rewritten_in_order_and_staged_bottom_up(tmp_path: Path) -> None:
    def reply(text: str) -> Step:
        return step(say(f"<<<REPLACEMENT\n{text}\nREPLACEMENT>>>"))

    script = [
        reply("Graph networks learn from structure.\nWe propose a simpler method.\nA new line."),
        reply("Prior work passes messages \\cite{kipf2017}."),
        reply("We aggregate features."),  # sections/method.tex comes third in document order
        reply("We conclude with Section~\\ref{sec:intro}."),
    ]
    outcome, events, model, _ = await run_turn(
        tmp_path, script, "Proofread the whole document", lines=None
    )
    assert len(model.calls) == 4
    regions = [
        (e.data["index"], e.data["path"], e.data["start_line"])
        for e in events
        if e.type == "region"
    ]
    assert regions == [
        (0, "main.tex", 8),
        (1, "main.tex", 11),
        (2, "sections/method.tex", 2),
        (3, "main.tex", 14),
    ]
    proposal = proposal_of(outcome)
    main = next(c for c in proposal.files if c.path == "main.tex")
    lines = (main.new_text or "").split("\n")
    assert lines[7:11] == [
        "Graph networks learn from structure.",
        "We propose a simpler method.",
        "A new line.",
        "",
    ]
    assert lines[11] == "Prior work passes messages \\cite{kipf2017}."
    assert lines[14] == "We conclude with Section~\\ref{sec:intro}."
    method = next(c for c in proposal.files if c.path == "sections/method.tex")
    assert (method.new_text or "").split("\n")[1:3] == ["We aggregate features.", ""]


@pytest.mark.anyio
async def test_compile_fix_waits_for_the_baseline_and_rewrites_around_the_error(
    tmp_path: Path,
) -> None:
    lines = [
        "\\documentclass{article}",
        "\\begin{document}",
        "\\section{Intro}",
        *(f"Line {n} of text." for n in range(4, 9)),
        "The \\badmacro{key} idea.",  # line 9
        *(f"Line {n} of text." for n in range(10, 18)),
        "\\end{document}",
    ]
    rule = FakeRule(
        r"\\badmacro", "undefined_control_sequence", "Undefined control sequence {match}"
    )
    compiles_at_call: list[list[str]] = []
    holder: list[testing.TestEnv] = []

    def fix(call: ModelCall) -> Step:
        compiles_at_call.append([purpose for _, purpose in holder[0].compiler.calls])
        text = text_of(call)
        head = '<region file="main.tex" lines="3-15">\n'
        region = text[text.index(head) + len(head) : text.index("\n</region>")]
        fixed = region.replace("badmacro", "textbf")
        return step(say(f"<<<REPLACEMENT\n{fixed}\nREPLACEMENT>>>"))

    model = FakeModel([fix], spec=QWEN)
    agent, env = testing.make_test_agent(
        tmp_path,
        model=model,
        fixture={"main.tex": "\n".join(lines) + "\n"},
        profile="guided",
        compile_rules=[rule],
    )
    holder.append(env)
    async with agent:
        handle = await agent.submit(TurnRequest(env.pid, "Fix the compile errors"))
        events = [e async for e in handle.events()]
        outcome = await handle.outcome()
    assert compiles_at_call == [["baseline"]]  # the Baseline compiled before the Step
    [region] = [e.data for e in events if e.type == "region"]
    assert (region["kind"], region["start_line"], region["end_line"]) == ("diagnostic", 3, 15)
    assert "<diagnostics>" in text_of(model.calls[0])
    [change] = proposal_of(outcome).files
    [hunk] = change.hunks
    assert (hunk.old_lines, hunk.new_lines) == (
        ("The \\badmacro{key} idea.",),
        ("The \\textbf{key} idea.",),
    )
    assert outcome.verdict == "clean"


@pytest.mark.anyio
async def test_follow_up_anaphor_rewrites_the_text_the_last_turn_added(tmp_path: Path) -> None:
    first = "<<<REPLACEMENT\nWe propose a simpler method.\nREPLACEMENT>>>"
    second = "<<<REPLACEMENT\nWe propose it.\nREPLACEMENT>>>"
    model = FakeModel([step(say(first)), step(say(second))], spec=QWEN)
    agent, env = testing.make_test_agent(tmp_path, model=model, fixture="paper", profile="guided")
    async with agent:
        editor = line_editor(env, "main.tex", 9, 9)
        turn1 = await (
            await agent.submit(TurnRequest(env.pid, "Make this more concise", editor=editor))
        ).outcome()
        handle = await agent.submit(
            TurnRequest(env.pid, "Make it even shorter", thread_id=turn1.thread_id)
        )
        events = [e async for e in handle.events()]
        turn2 = await handle.outcome()
    [region] = [e.data for e in events if e.type == "region"]
    assert (region["kind"], region["start_line"], region["end_line"]) == ("previous", 9, 9)
    assert '<region file="main.tex" lines="9-9">\nWe propose a simpler method.\n' in text_of(
        model.calls[1]
    )
    assert "<memory>" in text_of(model.calls[1])
    [change] = proposal_of(turn2).files
    [hunk] = change.hunks
    assert (hunk.old_lines, hunk.new_lines) == ((LINE,), ("We propose it.",))


@pytest.mark.anyio
async def test_regions_beyond_the_step_budget_are_left_for_later(tmp_path: Path) -> None:
    limits: dict[ProfileName, Limits] = {
        **DEFAULT_LIMITS,
        "guided": replace(DEFAULT_LIMITS["guided"], max_steps=3),
    }
    config = AgentConfig(data_dir=tmp_path / "data", limits=limits)
    unclosed = "<<<REPLACEMENT\nnever closed\n"
    script = [
        step(say(unclosed)),  # not re-asked: the other Regions still need their Steps
        step(say("<<<REPLACEMENT\nPrior work passes messages \\cite{kipf2017}.\nREPLACEMENT>>>")),
        step(say("<<<REPLACEMENT\nWe aggregate features.\nREPLACEMENT>>>")),
    ]
    model = FakeModel(script, spec=QWEN)
    agent, env = testing.make_test_agent(
        tmp_path, model=model, fixture="paper", profile="guided", config=config
    )
    async with agent:
        handle = await agent.submit(TurnRequest(env.pid, "Proofread the whole document"))
        events = [e async for e in handle.events()]
        outcome = await handle.outcome()
    assert len(model.calls) == 3
    notices = [e.data["code"] for e in events if e.type == "notice"]
    assert "malformed_reply" in notices and "continued_later" in notices
    paths = sorted(c.path for c in proposal_of(outcome).files)
    assert paths == ["main.tex", "sections/method.tex"]
    assert outcome.status == "completed"


@pytest.mark.anyio
async def test_a_refused_step_fails_the_turn_with_provider_refused(tmp_path: Path) -> None:
    outcome, _, model, _ = await run_turn(tmp_path, [refuse("policy")], "Make this concise")
    assert len(model.calls) == 1
    assert (outcome.status, outcome.outcome) == ("failed", "no_change")
    assert outcome.error is not None and outcome.error.code == "provider_refused"
