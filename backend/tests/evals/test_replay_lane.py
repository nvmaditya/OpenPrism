"""The replay lane: every starter Eval task, replayed from its cassette (agent design §13.6).

`PRISMTEX_EVAL_SUBSET` names a tag ("pr" on pull requests); unset, every
starter task runs (nightly). A recorded cassette whose prompt version is not
the current one is skipped as stale; the scripted ones are always current.
Tasks outside the starter set replay in a test of their own.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from evals.run import cassette_info, run_trial, stale_gate
from evals.tasks import load_tasks

EVALS = Path(__file__).resolve().parents[2] / "evals"
TASKS = load_tasks(EVALS / "tasks")
REFS = ("ollama:qwen3:4b-instruct-2507-q4_K_M", "anthropic:claude-haiku-5-5")
STARTER_IDS = {
    "resume_add_bullet",
    "resume_remove_section",
    "rename_section_keep_label",
    "paper_write_equation",
    "b_fix_broken",
    "c_citation",
    "d_booktabs",
    "e_proofread",
    "sel_concise",
    "f_long_file_edit",
    "large_context_request",
    "a_multiturn",
    "accents_and_percent",
    "new_section_via_input",
    "g_pure_question",
    "paper_question",
    "should_not_edit_negative",
}  # revamp §7.2, 17 ids
SUBSET = os.environ.get("PRISMTEX_EVAL_SUBSET")  # "pr" on pull requests; unset nightly


def _marks(task, ref):
    marks = [pytest.mark.tex] if task.needs_tex else []
    info = cassette_info(task, ref)
    if info.stale is not None:
        marks.append(pytest.mark.skip(reason=info.stale))
    return marks


def _cases(starter):
    return [
        pytest.param(t, ref, id=f"{t.id}-{ref}", marks=_marks(t, ref))
        for t in TASKS
        if ("starter" in t.tags) == starter and (SUBSET is None or SUBSET in t.tags)
        for ref in REFS
        if t.cassette(ref).exists()
    ]


CASES = _cases(starter=True)
OTHER_CASES = _cases(starter=False)  # h_this_paragraph and the guided additions


def test_the_starter_set_is_complete_and_the_lane_is_not_empty():
    assert {t.id for t in TASKS if "starter" in t.tags} >= STARTER_IDS
    assert CASES, "no replay case was collected"


def test_every_starter_task_has_a_scripted_cassette_for_both_reference_models():
    missing = [
        (t.id, ref)
        for t in TASKS
        if "starter" in t.tags
        for ref in REFS
        if not t.cassette(ref).exists()
    ]
    assert missing == []


def test_at_most_30_percent_of_the_recorded_cassettes_are_stale():
    infos = [cassette_info(t, ref) for t in TASKS for ref in REFS]
    assert stale_gate(infos) is None


@pytest.mark.anyio
@pytest.mark.parametrize("task,model_ref", CASES)
async def test_replay_trials_of_the_starter_tasks_pass_their_graders(task, model_ref, tmp_path):
    result = await run_trial(
        task, model_ref, tmp_path, lane="replay", ledger_path=None, cost_stop_usd=None
    )
    assert result.passed, result.failures


@pytest.mark.anyio
@pytest.mark.parametrize("task,model_ref", OTHER_CASES)
async def test_replay_trials_of_the_other_tasks_pass_their_graders(task, model_ref, tmp_path):
    result = await run_trial(
        task, model_ref, tmp_path, lane="replay", ledger_path=None, cost_stop_usd=None
    )
    assert result.passed, result.failures
