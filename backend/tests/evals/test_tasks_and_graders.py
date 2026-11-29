"""Eval tasks, graders and the harness around them (agent design §3.2, §13.6)."""

from __future__ import annotations

import asyncio
import json
import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from evals import run as run_module
from evals.graders import base_texts, grade
from evals.run import (
    COST_STOP_MAX,
    CassetteInfo,
    cassette_info,
    current_prompt_version,
    main,
    read_header,
    run_trial,
    stale_gate,
)
from evals.tasks import END_OF_FILE, EVALS_DIR, EvalTask, Span, load_task, load_tasks, model_slug
from prismtex.agent import Selection, TurnOutcome, Usage
from prismtex.agent.proposals import ChangeNote, FileChange, Proposal
from prismtex.agent.providers.fake import (
    FakeModel,
    FakeResolver,
    ReplayMismatch,
    anthropic_like,
    say,
    step,
)
from prismtex.agent.verify import Verification

QWEN = "ollama:qwen3:4b-instruct-2507-q4_K_M"
HAIKU = "anthropic:claude-haiku-5-5"
CLEAN = Verification("clean", None, 0, 0, 0, (), (), 0, (), True)


def copy_evals(tmp_path: Path, *task_ids: str) -> Path:
    """An evals folder holding only `task_ids`: their tasks, fixtures, scripts and cassettes."""
    root = tmp_path / "evals"
    for task_id in task_ids:
        task = load_task(EVALS_DIR / "tasks" / f"{task_id}.toml")
        for folder in ("tasks", "scripts"):
            (root / folder).mkdir(parents=True, exist_ok=True)
        shutil.copy(EVALS_DIR / "tasks" / f"{task_id}.toml", root / "tasks")
        shutil.copytree(task.fixture, root / "fixtures" / task.fixture.name, dirs_exist_ok=True)
        for ref in (QWEN, HAIKU):
            shutil.copy(task.script(ref), root / "scripts")
            cassette = root / "cassettes" / "scripted" / model_slug(ref) / f"{task_id}.jsonl"
            cassette.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(task.scripted_cassette(ref), cassette)
    return root


def record_as_live(task: EvalTask, ref: str, *, prompt_version: str | None = None) -> Path:
    """Copy the scripted cassette of `task` to its recorded place, as a live run would leave it."""
    lines = task.scripted_cassette(ref).read_text(encoding="utf-8").splitlines()
    header = json.loads(lines[0])
    header.update(lane="ollama", seed=7, recorded_at="2026-11-29T00:00:00Z")
    if prompt_version is not None:
        header["prompt_version"] = prompt_version
    path = task.recorded_cassette(ref)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([json.dumps(header), *lines[1:]]) + "\n", encoding="utf-8")
    return path


# -- tasks ----------------------------------------------------------------------------

TASK_TOML = r"""
id = "sample"
fixture = "doc"
profile = "guided"
needs_tex = false
tags = ["guided", "pr"]

[[compile_rules]]
pattern = '\\emphh\b'
kind = "undefined_control_sequence"
message = 'Undefined control sequence {match} in {{main}}'

[[turns]]
message = "Make this shorter."
accept = true
[turns.editor]
path = "main.tex"
selection = { start_line = 3, start_col = 1, end_line = 4, end_col = 1 }

[[turns]]
message = 'Now add \textbf{it}.'
editor = { path = "main.tex", cursor_line = 3, dirty = ["Hello", "Hello there"] }

[checks]
allowed_regions = [{ path = "main.tex", start_line = 3, end_line = 3 }, { path = "refs.bib" }]
required = ['\textbf{it}']
forbidden = ['\documentclass']
protected = [
  { path = "main.tex", start_line = 1, end_line = 2 },
  { path = "main.tex", start_line = 4, end_line = 3 },
]
question = false
compiles = true
allow_notes = ["input_removed"]
"""


def write_task(tmp_path: Path, text: str) -> Path:
    (tmp_path / "fixtures" / "doc").mkdir(parents=True, exist_ok=True)
    (tmp_path / "fixtures" / "doc" / "main.tex").write_text(
        "\\documentclass{article}\n\\begin{document}\nHello\n\\end{document}\n", encoding="utf-8"
    )
    (tmp_path / "tasks").mkdir(exist_ok=True)
    path = tmp_path / "tasks" / "sample.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_task_toml_loads_turns_editor_checks_and_tags(tmp_path):
    write_task(tmp_path, TASK_TOML)
    [task] = load_tasks(tmp_path / "tasks")
    assert (task.id, task.fixture, task.profile, task.needs_tex) == (
        "sample",
        tmp_path / "fixtures" / "doc",
        "guided",
        False,
    )
    assert task.tags == {"guided", "pr"}
    [rule] = task.compile_rules
    assert (rule.kind, rule.message.format(match=r"\emphh")) == (
        "undefined_control_sequence",
        r"Undefined control sequence \emphh in {main}",
    )
    first, second = task.turns
    assert first.accept and first.editor is not None
    assert first.editor.selection == Selection(3, 1, 4, 1)
    assert not second.accept and second.editor is not None
    assert second.message == r"Now add \textbf{it}."
    assert (second.editor.cursor_line, second.editor.dirty) == (3, ("Hello", "Hello there"))
    assert second.editor.buffer("A\nHello\n") == "A\nHello there\n"
    checks = task.checks
    assert checks.allowed_regions == (Span("main.tex", 3, 3), Span("refs.bib", 1, END_OF_FILE))
    assert checks.protected == (Span("main.tex", 1, 2), Span("main.tex", 4, 3))
    assert (checks.required, checks.forbidden) == ((r"\textbf{it}",), (r"\documentclass",))
    assert checks.compiles and not checks.question
    assert checks.allow_notes == {"input_removed"}
    assert task.cassette(QWEN) == (
        tmp_path
        / "cassettes"
        / "scripted"
        / "ollama-qwen3-4b-instruct-2507-q4_k_m"
        / "sample.jsonl"
    )
    assert task.script(HAIKU) == tmp_path / "scripts" / "sample.anthropic-claude-haiku-5-5.json"


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (('id = "sample"', 'id = "other"'), "must match the file name"),
        (('fixture = "doc"', 'fixture = "missing"'), "does not exist"),
        (('profile = "guided"', 'profile = "fast"'), "profile must be one of"),
        (("question = false", "question = false\ncolour = 1"), "unknown keys colour"),
        (('allow_notes = ["input_removed"]', 'allow_notes = ["typo"]'), "unknown note kinds"),
        (("{{main}}", "{main}"), "format string"),
        (("start_line = 4, end_line = 3", "start_line = 4, end_line = 2"), "not a span"),
    ],
)
def test_a_task_file_with_a_mistake_is_refused_with_its_name(tmp_path, change, problem):
    path = write_task(tmp_path, TASK_TOML.replace(*change))
    with pytest.raises(ValueError, match=problem) as exc:
        load_task(path, root=tmp_path)
    assert "sample.toml" in str(exc.value)


def test_every_task_has_scripted_replies_and_a_cassette_for_both_reference_models():
    tasks = load_tasks(EVALS_DIR / "tasks")
    missing = [
        (task.id, ref, what)
        for task in tasks
        for ref in (QWEN, HAIKU)
        for what, path in (("script", task.script(ref)), ("cassette", task.cassette(ref)))
        if not path.exists()
    ]
    assert missing == []
    for tag in ("starter", "pr", "hard", "smoke", "probe9", "probe", "guided"):
        assert any(tag in task.tags for task in tasks), tag


# -- graders --------------------------------------------------------------------------

SEL_CONCISE = load_task(EVALS_DIR / "tasks" / "sel_concise.toml")
QUESTION = load_task(EVALS_DIR / "tasks" / "g_pure_question.toml")
SHORT = "Deep graph neural networks suffer from over-smoothing."


def outcome(
    *,
    new_text: str | None = None,
    notes: tuple[ChangeNote, ...] = (),
    verdict: str = "clean",
    kind: str = "proposed",
    reply: str = "Done.",
) -> TurnOutcome:
    proposal = None
    if new_text is not None:
        change = FileChange("main.tex", "modify", "v1", "disk", (), new_text, 1, 1)
        proposal = Proposal(
            id="t1",
            project_id="p",
            thread_id="th",
            turn_ids=("t1",),
            supersedes=None,
            model=QWEN,
            profile="guided",
            created_at="2026-11-29T00:00:00Z",
            files=(change,),
            notes=notes,
            verification=CLEAN,
            undecided=frozenset(),
            auto_accept_eligible=False,
        )
    return TurnOutcome(
        turn_id="t1",
        thread_id="th",
        status="completed",
        outcome=kind,  # pyright: ignore[reportArgumentType]
        verdict=verdict,  # pyright: ignore[reportArgumentType]
        summary="",
        reply=reply,
        proposal=proposal,
        usage=Usage(steps=1, input_tokens=100, output_tokens=20),
        error=None,
    )


def edited(lines: dict[int, str]) -> str:
    """The fixture of sel_concise with `lines` (1-based) replaced."""
    text = base_texts(SEL_CONCISE)["main.tex"].split("\n")
    for number, line in lines.items():
        text[number - 1] = line
    return "\n".join(text)


Case = tuple[EvalTask, Callable[[], TurnOutcome], set[str]]
GRADER_CASES: dict[str, Case] = {
    "a clean concise rewrite": (SEL_CONCISE, lambda: outcome(new_text=edited({10: SHORT})), set()),
    "a change outside the region": (
        SEL_CONCISE,
        lambda: outcome(new_text=edited({8: "Changed.", 10: SHORT})),
        {"allowed_regions", "protected"},
    ),
    "a control character": (
        SEL_CONCISE,
        lambda: outcome(new_text=edited({10: SHORT + " \x08egin{x}"})),
        {"no_control_chars"},
    ),
    "a forbidden string": (
        SEL_CONCISE,
        lambda: outcome(new_text=edited({10: SHORT + " \\documentclass{article}"})),
        {"forbidden"},
    ),
    "a required string missing": (
        SEL_CONCISE,
        lambda: outcome(new_text=edited({10: "Deep networks have a problem."})),
        {"required"},
    ),
    "no change at all": (SEL_CONCISE, lambda: outcome(kind="no_change"), {"changed", "forbidden"}),
    "a destructive note": (
        SEL_CONCISE,
        lambda: outcome(
            new_text=edited({10: SHORT}),
            notes=(ChangeNote("label_removed", "main.tex", 10, "x", None),),
        ),
        {"notes"},
    ),
    "a regressed compile": (
        SEL_CONCISE,
        lambda: outcome(new_text=edited({10: SHORT}), verdict="regressed"),
        {"compiles"},
    ),
    "a question answered": (
        QUESTION,
        lambda: outcome(
            kind="answered",
            reply='The title is "Notes on Graph Neural Networks"; it loads amsmath.',
            verdict="no_change",
        ),
        set(),
    ),
    "a question that edits": (
        QUESTION,
        lambda: outcome(
            new_text=base_texts(QUESTION)["main.tex"] + "% note\n",
            reply="Notes on Graph Neural Networks, amsmath.",
        ),
        {"question", "protected"},
    ),
    "a question answer that invents a package": (
        QUESTION,
        lambda: outcome(
            kind="answered",
            reply="Notes on Graph Neural Networks. It loads amsmath and graphicx.",
            verdict="no_change",
        ),
        {"forbidden"},
    ),
}


@pytest.mark.parametrize("name", list(GRADER_CASES))
def test_graders_catch_an_out_of_region_change_a_control_char_a_forbidden_string_and_a_question_edit(  # noqa: E501
    name,
):
    task, make, failing = GRADER_CASES[name]
    result = grade(task, [make()], [], base_texts(task))
    assert {check for check, ok in result.checks.items() if not ok} == failing, result.failures
    assert result.passed == (not failing)
    assert (result.steps, result.tokens) == (1, 120)


def test_graders_read_accepted_turns_from_the_tree_and_unsaved_buffers_over_it():
    task = load_task(EVALS_DIR / "tasks" / "dirty_buffer_edit.toml")
    disk = (task.fixture / "main.tex").read_text(encoding="utf-8")
    fixed = disk.replace("GNNs are useful.", "GNNs are useful for molecules and social networks.")
    accepted = grade(task, [outcome(new_text=fixed)], [], {"main.tex": fixed})
    assert accepted.passed, accepted.failures  # the accept saved the buffer, then applied
    unaccepted = replace(task, turns=(replace(task.turns[0], accept=False),))
    untouched = grade(unaccepted, [outcome(kind="no_change")], [], {"main.tex": disk})
    # The user still sees the unsaved buffer, typos and all: nothing changed.
    failing = {check for check, ok in untouched.checks.items() if not ok}
    assert failing == {"changed", "required", "forbidden"}, untouched.failures


# -- replay, recording and stale cassettes --------------------------------------------


@pytest.mark.anyio
async def test_replay_mismatch_fails_with_a_readable_diff(tmp_path):
    # The request drifts from the recording, as a prompt change would make it.
    drifted = replace(SEL_CONCISE.turns[0], message="Make this paragraph shorter.")
    task = replace(SEL_CONCISE, turns=(drifted,))
    with pytest.raises(ReplayMismatch) as exc:
        await run_trial(
            task, QWEN, tmp_path / "data", lane="replay", ledger_path=None, cost_stop_usd=None
        )
    message = str(exc.value)
    assert "request 1 differs from sel_concise.jsonl" in message
    assert "--- cassette" in message and "+++ request" in message
    assert "-Make this paragraph more concise." in message
    assert "+Make this paragraph shorter." in message
    assert "\\documentclass" not in message.split("--- cassette")[0]  # the diff, not a repr
    notes = "\n".join(getattr(exc.value, "__notes__", []))
    assert "--lane scripted" in notes and "--tasks sel_concise --record" in notes


@pytest.mark.anyio
async def test_scripted_record_then_replay_round_trip(tmp_path):
    root = copy_evals(tmp_path, "a_multiturn")
    task = load_task(root / "tasks" / "a_multiturn.toml", root=root)
    cassette = tmp_path / "out" / model_slug(HAIKU) / "a_multiturn.jsonl"
    recorded = await run_trial(
        task,
        HAIKU,
        tmp_path / "one",
        lane="scripted",
        ledger_path=None,
        cost_stop_usd=None,
        record=cassette,
    )
    assert recorded.passed, recorded.failures
    header = read_header(cassette)
    assert header is not None
    assert (header.task, header.model, header.lane, header.profile, header.ran_profile) == (
        "a_multiturn",
        HAIKU,
        "scripted",
        None,
        "agentic",
    )
    assert header.prompt_version == current_prompt_version("agentic") and header.passed
    assert cassette.read_bytes() == task.scripted_cassette(HAIKU).read_bytes()  # still current
    shutil.copy(cassette, task.scripted_cassette(HAIKU))
    replayed = await run_trial(
        task, HAIKU, tmp_path / "two", lane="replay", ledger_path=None, cost_stop_usd=None
    )
    same = ("passed", "checks", "steps", "tokens", "cost_usd", "outcome", "verdict", "profile")
    assert [getattr(replayed, f) for f in same] == [getattr(recorded, f) for f in same]
    assert replayed.cost_usd > 0  # a paid spec is metered, in each Trial's own ledger
    assert (tmp_path / "one" / "state" / "ledger.jsonl").exists()
    assert (tmp_path / "two" / "state" / "ledger.jsonl").exists()


def test_the_record_command_writes_the_scripted_cassette_as_committed(tmp_path, capsys):
    out = tmp_path / "out"
    code = main(
        [
            "--lane",
            "scripted",
            "--model",
            QWEN,
            "--tasks",
            "sel_concise",
            "--record",
            "--out",
            str(out),
        ]
    )
    assert code == 0, capsys.readouterr().out
    written = out / model_slug(QWEN) / "sel_concise.jsonl"
    assert written.read_bytes() == SEL_CONCISE.scripted_cassette(QWEN).read_bytes()
    assert not (out / "trials.jsonl").exists()  # offline lanes print their results only
    assert "1 of 1 trials passed" in capsys.readouterr().out


@pytest.mark.anyio
async def test_trial_runs_in_an_isolated_data_dir(tmp_path, monkeypatch):
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    first = tmp_path / "trial-1"
    second = tmp_path / "trial-2"
    for data in (first, second):
        result = await run_trial(
            SEL_CONCISE, QWEN, data, lane="replay", ledger_path=None, cost_stop_usd=None
        )
        assert result.passed, result.failures
        assert len(list((data / "projects").iterdir())) == 1  # only this Trial's Project
    assert list(cwd.iterdir()) == []  # nothing under the working directory, no data/
    assert {p.name for p in (first / "projects").iterdir()}.isdisjoint(
        p.name for p in (second / "projects").iterdir()
    )


def test_stale_recorded_cassette_is_reported_not_failed(tmp_path, capsys):
    ids = ("sel_concise", "g_pure_question", "e_proofread", "resume_remove_section")
    root = copy_evals(tmp_path, *ids)
    tasks = {task.id: task for task in load_tasks(root / "tasks")}
    record_as_live(tasks["sel_concise"], QWEN, prompt_version="00000000")
    for task_id in ids[1:]:
        record_as_live(tasks[task_id], QWEN)
    info = cassette_info(tasks["sel_concise"], QWEN)
    assert info.recorded and info.stale is not None and "00000000" in info.stale
    assert cassette_info(tasks["g_pure_question"], QWEN).stale is None
    result = asyncio.run(
        run_trial(
            tasks["sel_concise"],
            QWEN,
            tmp_path / "data",
            lane="replay",
            ledger_path=None,
            cost_stop_usd=None,
        )
    )
    assert (result.outcome, result.passed, result.failures) == ("stale", False, (info.stale,))
    assert not (tmp_path / "data").exists()  # nothing ran
    code = main(["--lane", "replay", "--model", QWEN, "--tasks-dir", str(root / "tasks")])
    printed = capsys.readouterr().out
    assert code == 0, printed  # 1 of 4 recorded cassettes stale: reported, not failed
    assert "STALE sel_concise" in printed and "3 of 3 trials passed; 1 stale, skipped" in printed


def _infos(stale: int, total: int) -> list[CassetteInfo]:
    path = Path("x.jsonl")
    infos = [
        CassetteInfo(f"t{n}", QWEN, path, True, None, "stale" if n < stale else None)
        for n in range(total)
    ]
    scripted = [CassetteInfo("s", QWEN, path, False, None, None)] * 5  # never counted
    return infos + scripted


def test_nightly_fails_when_more_than_30_percent_of_recorded_trials_are_stale(tmp_path, capsys):
    assert stale_gate(_infos(3, 10)) is None
    assert stale_gate([]) is None
    problem = stale_gate(_infos(4, 10))
    assert problem is not None and "4 of 10 recorded cassettes are stale" in problem
    root = copy_evals(tmp_path, "sel_concise", "g_pure_question")
    tasks = load_tasks(root / "tasks")
    record_as_live(tasks[0], QWEN, prompt_version="00000000")
    record_as_live(tasks[1], QWEN)
    code = main(["--lane", "replay", "--model", QWEN, "--tasks-dir", str(root / "tasks")])
    assert code == 1
    assert "1 of 2 recorded cassettes are stale, more than 30%" in capsys.readouterr().err


# -- the paid-model guard and the live lanes ------------------------------------------


class CountingResolver(FakeResolver):
    def __init__(self, model: FakeModel) -> None:
        super().__init__(model)
        self.resolved = 0

    def resolve(self, ref, project_default):
        self.resolved += 1
        return super().resolve(ref, project_default)


@pytest.mark.anyio
async def test_run_trial_refuses_a_paid_model_outside_the_anthropic_lane_or_without_ledger_and_stop(
    tmp_path,
):
    paid = FakeModel([step(say("Hi."))], spec=anthropic_like)
    ledger = tmp_path / "ledger.jsonl"
    refused = [
        ("ollama", None, None, "only the anthropic lane runs paid models"),
        ("anthropic", None, 9.5, "the cost ledger and a cost stop"),
        ("anthropic", ledger, None, "the cost ledger and a cost stop"),
    ]
    for lane, ledger_path, stop, message in refused:
        with pytest.raises(ValueError, match=message):
            await run_trial(
                SEL_CONCISE,
                "fake:anthropic-like",
                tmp_path / lane,
                lane=lane,  # pyright: ignore[reportArgumentType]
                ledger_path=ledger_path,
                cost_stop_usd=stop,
                models=FakeResolver(paid),
            )
    resolver = CountingResolver(paid)
    with pytest.raises(ValueError, match="does not run anthropic:claude-haiku-5-5"):
        await run_trial(
            SEL_CONCISE,
            HAIKU,
            tmp_path / "x",
            lane="ollama",
            ledger_path=None,
            cost_stop_usd=None,
            models=resolver,
        )
    assert resolver.resolved == 0  # refused before any adapter is built
    for lane in ("replay", "scripted"):
        with pytest.raises(ValueError, match="takes no ledger"):
            await run_trial(
                SEL_CONCISE,
                QWEN,
                tmp_path / "y",
                lane=lane,
                ledger_path=ledger,
                cost_stop_usd=9.5,  # pyright: ignore[reportArgumentType]
            )
    assert paid.calls == []
    assert not ledger.exists()


@pytest.mark.anyio
async def test_the_anthropic_lane_meters_against_the_ledger_and_its_cost_stop(tmp_path):
    reply = f"<<<REPLACEMENT\n{SHORT}\nREPLACEMENT>>>\nShorter."
    ledger = tmp_path / "ledger" / "claude.jsonl"
    paid = FakeModel([step(say(reply))], spec=anthropic_like)
    result = await run_trial(
        SEL_CONCISE,
        "fake:anthropic-like",
        tmp_path / "run",
        lane="anthropic",
        ledger_path=ledger,
        cost_stop_usd=COST_STOP_MAX,
        models=FakeResolver(paid),
    )
    assert result.passed, result.failures
    kinds = [json.loads(line)["kind"] for line in ledger.read_text(encoding="utf-8").splitlines()]
    assert kinds.count("reserve") == 1 and kinds.count("settle") == 1
    starved = FakeModel([step(say(reply))], spec=anthropic_like)
    stopped = await run_trial(
        SEL_CONCISE,
        "fake:anthropic-like",
        tmp_path / "stopped",
        lane="anthropic",
        ledger_path=tmp_path / "ledger" / "fresh.jsonl",
        cost_stop_usd=0.000001,  # less than one Step can cost
        models=FakeResolver(starved),
    )
    assert not stopped.passed and "turn 1 ended budget_exhausted" in stopped.failures[0]
    assert starved.calls == []  # the cost guard refused before the call


def test_the_anthropic_lane_command_needs_a_ledger_and_passes_the_cost_stop(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)  # no .env is read from the working directory
    base = ["--lane", "anthropic", "--model", HAIKU, "--tasks", "sel_concise"]
    with pytest.raises(SystemExit) as exc:
        main(base)
    assert exc.value.code == 2 and "PRISMTEX_LEDGER_PATH" in capsys.readouterr().err
    for stop in ("0", "9.51"):
        with pytest.raises(SystemExit):
            main([*base, "--ledger", str(tmp_path / "l.jsonl"), "--cost-stop", stop])
        assert "at most 9.50" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["--lane", "ollama", "--model", QWEN, "--ledger", str(tmp_path / "l.jsonl")])
    assert "belong to the anthropic lane" in capsys.readouterr().err

    seen: list[dict[str, object]] = []

    async def fake_trial(task, ref, tmp, **kwargs):
        seen.append({"task": task.id, "ref": ref, **kwargs})
        return replace(grade(task, [outcome()], [], base_texts(task)), model=ref)

    monkeypatch.setattr(run_module, "run_trial", fake_trial)
    monkeypatch.setenv("PRISMTEX_LEDGER_PATH", str(tmp_path / "env-ledger.jsonl"))
    out = tmp_path / "run"
    assert main([*base, "--k", "2", "--seed", "7", "--out", str(out)]) == 1  # the fake did nothing
    assert [s["cost_stop_usd"] for s in seen] == [COST_STOP_MAX, COST_STOP_MAX]
    assert [s["ledger_path"] for s in seen] == [(tmp_path / "env-ledger.jsonl").resolve()] * 2
    assert [(s["trial"], s["seed"], s["lane"]) for s in seen] == [
        (0, 7, "anthropic"),
        (1, 8, "anthropic"),
    ]
    rows = [
        json.loads(line) for line in (out / "trials.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [row["task_id"] for row in rows] == ["sel_concise", "sel_concise"]
