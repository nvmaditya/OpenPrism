"""Run Eval tasks against the agent facade, one Trial at a time (agent design §3.2, §13.6).

Lanes:

- `replay`: models served from a task's cassette (`EvalTask.cassette`); free,
  offline and deterministic. CI runs it.
- `scripted`: `FakeModel`s playing `scripts/<task>.<model-slug>.json` under the
  model's catalog spec. With `--record` it writes the scripted cassettes again,
  which an intended prompt change needs; from `backend/`, for every task:
  `python -m evals.run --lane scripted --model <ref> --record --out
  evals/cassettes/scripted`.
- `ollama`: a local model through `ProviderRegistry`; it refuses any paid model.
- `anthropic`: Claude through `ProviderRegistry`, only with the persistent cost
  ledger and a cumulative cost stop, which the agent's cost guard enforces.

Each Trial runs in its own temporary data directory, so it never touches the
app's `data/`. A paid model runs only in the `anthropic` lane with both a
ledger path and a cost stop; `run_trial` refuses anything else before a
request is sent. The `replay` and `scripted` lanes never build a real adapter.

A cassette that `--record` writes starts with a header line (no "hash", so
replay ignores it) holding the prompt version. A recorded cassette whose
prompt version is not the current one is *stale*: it is reported and skipped,
not run, and more than 30% stale recorded cassettes fail the replay lane.
Scripted cassettes are re-recorded offline, so they are always current.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
import tempfile
from collections.abc import AsyncIterator, Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal, cast, get_args

from evals.graders import TrialResult, grade
from evals.tasks import EVALS_DIR, EditorSpec, EvalTask, load_tasks, model_slug, select_tasks
from prismtex.agent import (
    AgentConfig,
    ProfileName,
    ResolveRequest,
    TurnOutcome,
    TurnRequest,
    build_agent,
    testing,
)
from prismtex.agent.budget import LEDGER_ENV_VAR
from prismtex.agent.context import PromptSet
from prismtex.agent.events import Envelope
from prismtex.agent.providers import (
    HealthReport,
    ModelCall,
    ModelEvent,
    ModelInfo,
    ModelPort,
    ModelResolver,
    ModelSpec,
    ModelUnavailable,
    catalog,
)
from prismtex.agent.providers.catalog import ProviderRegistry
from prismtex.agent.providers.fake import (
    FakeModel,
    FakeResolver,
    RecordingModels,
    ReplayMismatch,
    ReplayModels,
    ScriptExhausted,
    scripted_model,
)
from prismtex.agent.tools import AGENTIC_TOOLS
from prismtex.compile.fake import FakeTreeCompiler
from prismtex.settings import Settings
from prismtex.workspace import ProjectStore

__all__ = [
    "COST_STOP_MAX",
    "LANES",
    "STALE_LIMIT",
    "CassetteHeader",
    "CassetteInfo",
    "Lane",
    "cassette_info",
    "current_prompt_version",
    "effective_profile",
    "load_script",
    "main",
    "read_header",
    "run_trial",
    "stale_gate",
]

Lane = Literal["replay", "scripted", "ollama", "anthropic"]
LANES: Final[tuple[Lane, ...]] = get_args(Lane)
COST_STOP_MAX: Final = 9.50  # the cumulative stop of the Claude budget, of a $10 cap
STALE_LIMIT: Final = 0.30  # more stale recorded cassettes than this fails the replay lane
HEADER_FORMAT: Final = "prismtex-eval-cassette"
_PROFILES: Final = frozenset(get_args(ProfileName))


# -- cassettes ----------------------------------------------------------------------


@dataclass(frozen=True)
class CassetteHeader:
    """The first line of a cassette `--record` wrote.

    `profile` is the Profile the Turns requested (None: the model's default),
    `ran_profile` the one they ran, and `prompt_version` that Profile's
    prompt version when it was recorded.
    """

    task: str
    model: str
    lane: str
    profile: ProfileName | None
    ran_profile: ProfileName
    prompt_version: str
    passed: bool | None

    def to_json(self, **extra: Any) -> str:
        body: dict[str, Any] = {"format": HEADER_FORMAT, "v": 1}
        body.update(
            task=self.task,
            model=self.model,
            lane=self.lane,
            profile=self.profile,
            ran_profile=self.ran_profile,
            prompt_version=self.prompt_version,
            passed=self.passed,
        )
        body.update(extra)
        return json.dumps(body, ensure_ascii=False, sort_keys=True)


def read_header(path: Path) -> CassetteHeader | None:
    """The header of the cassette at `path`, or None when its first line is not one."""
    try:
        with path.open(encoding="utf-8") as file:
            first = file.readline()
        data = json.loads(first)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or "hash" in data:
        return None
    body = cast(dict[str, Any], data)
    if body.get("format") != HEADER_FORMAT:
        return None
    profile, ran = body.get("profile"), body.get("ran_profile")
    passed = body.get("passed")
    fields = (body.get("task"), body.get("model"), body.get("lane"), body.get("prompt_version"))
    if not all(isinstance(value, str) for value in fields):
        return None
    if (profile is not None and profile not in _PROFILES) or ran not in _PROFILES:
        return None
    task, model, lane, version = cast(tuple[str, str, str, str], fields)
    return CassetteHeader(
        task=task,
        model=model,
        lane=lane,
        profile=cast(ProfileName | None, profile),
        ran_profile=cast(ProfileName, ran),
        prompt_version=version,
        passed=passed if isinstance(passed, bool) else None,
    )


def current_prompt_version(profile: ProfileName) -> str:
    """The prompt version of a Profile today: its prompts and, for agentic, the tool array."""
    return PromptSet.load().version(profile, AGENTIC_TOOLS if profile == "agentic" else ())


def effective_profile(task: EvalTask, model_ref: str) -> ProfileName:
    """The Profile a Trial runs: the task's, else the model's catalog default."""
    return task.profile or catalog.spec(model_ref).default_profile


@dataclass(frozen=True)
class CassetteInfo:
    """Which cassette a replay of `task_id` on `model` uses, and whether it is stale.

    `stale` is the reason a recorded cassette is skipped, or None.
    """

    task_id: str
    model: str
    path: Path
    recorded: bool
    header: CassetteHeader | None
    stale: str | None


def cassette_info(task: EvalTask, model_ref: str) -> CassetteInfo:
    path = task.cassette(model_ref)
    recorded = path == task.recorded_cassette(model_ref) and path.exists()
    header = read_header(path) if path.exists() else None
    stale = None
    if recorded:
        if header is None:
            stale = f"recorded cassette {path.name} of {model_ref} has no header"
        else:
            current = current_prompt_version(header.ran_profile)
            if header.prompt_version != current:
                stale = (
                    f"recorded cassette {path.name} of {model_ref} is stale: prompt version "
                    f"{header.prompt_version}, now {current}; a live run must record it again"
                )
    return CassetteInfo(task.id, model_ref, path, recorded, header, stale)


def stale_gate(infos: Iterable[CassetteInfo], *, limit: float = STALE_LIMIT) -> str | None:
    """Why the replay lane fails for stale recorded cassettes, or None when it does not.

    It fails when more than `limit` of the recorded cassettes are stale, so
    stale cassettes cannot hide the lane for long.
    """
    recorded = [info for info in infos if info.recorded]
    stale = [info for info in recorded if info.stale is not None]
    if recorded and len(stale) / len(recorded) > limit:
        return (
            f"{len(stale)} of {len(recorded)} recorded cassettes are stale, more than "
            f"{limit:.0%}: record them again with a live run"
        )
    return None


def load_script(path: Path, spec: ModelSpec) -> FakeModel:
    """The scripted model of a task: the `fake:scripted` JSON format, under `spec`."""
    if not path.is_file():
        raise FileNotFoundError(f"no scripted replies at {path}")
    model = scripted_model(path)
    model.spec = spec
    return model


# -- resolvers the harness wraps around the models ----------------------------------


class _WatchedModel:
    """Passes a model through and keeps the harness errors a Turn would swallow."""

    def __init__(self, inner: ModelPort, faults: list[Exception]) -> None:
        self.spec = inner.spec
        self._inner = inner
        self._faults = faults

    async def stream(self, call: ModelCall) -> AsyncIterator[ModelEvent]:
        inner = self._inner.stream(call)
        try:
            async for event in inner:
                yield event
        except (ReplayMismatch, ScriptExhausted) as exc:
            self._faults.append(exc)
            raise
        finally:
            close = getattr(inner, "aclose", None)
            if close is not None:
                await close()

    async def count_tokens(self, call: ModelCall) -> int | None:
        return await self._inner.count_tokens(call)


class _SeededModel:
    """Sends every call of a Trial with that Trial's sampling seed."""

    def __init__(self, inner: ModelPort, seed: int) -> None:
        self.spec = inner.spec
        self._inner = inner
        self._seed = seed

    def stream(self, call: ModelCall) -> AsyncIterator[ModelEvent]:
        return self._inner.stream(replace(call, seed=self._seed))

    async def count_tokens(self, call: ModelCall) -> int | None:
        return await self._inner.count_tokens(call)


class _Models:
    """A resolver over `inner` that adjusts each model it serves."""

    def __init__(
        self,
        inner: ModelResolver,
        *,
        faults: list[Exception] | None = None,
        seed: int | None = None,
        strict_history: bool = False,
    ) -> None:
        self._inner = inner
        self._faults = faults
        self._seed = seed
        self._strict = strict_history

    def resolve(self, ref: str | None, project_default: str | None) -> ModelPort:
        model = self._inner.resolve(ref, project_default)
        if self._strict and getattr(model, "strict_history", None) is False:
            # Set on the adapter itself, which a recording wrapper would hide from the engine.
            setattr(model, "strict_history", True)  # noqa: B010
        if self._seed is not None:
            model = _SeededModel(model, self._seed)
        if self._faults is not None:
            model = _WatchedModel(model, self._faults)
        return model

    def catalog(self) -> Sequence[ModelInfo]:
        return self._inner.catalog()

    async def health(self, *, probe: bool = False) -> HealthReport:
        return await self._inner.health(probe=probe)


# -- one Trial ----------------------------------------------------------------------


async def run_trial(
    task: EvalTask,
    model_ref: str,
    tmp: Path,
    *,
    lane: Lane,
    ledger_path: Path | None,
    cost_stop_usd: float | None,
    models: ModelResolver | None = None,
    trial: int = 0,
    seed: int | None = None,
    record: Path | None = None,
) -> TrialResult:
    """Run every Turn of `task` on `model_ref` over the data directory `tmp`, then grade it.

    - `ledger_path` and `cost_stop_usd`: the persistent cost ledger and the
      cumulative stop, both required by the `anthropic` lane and refused by the
      offline lanes.
    - `models` replaces the `ProviderRegistry` of the `ollama` and `anthropic`
      lanes (tests); `seed` is sent with every call of those lanes.
    - `record` writes the Trial's requests and events to that cassette, with
      its header first (`scripted`, `ollama` and `anthropic` lanes).

    Raises ValueError before any request when the lane may not run the model,
    `ReplayMismatch` when a replayed request differs from its cassette, and
    AssertionError when a scripted model is called more or less often than its
    script says. A stale recorded cassette is not run: its result has the
    outcome "stale".
    """
    if lane not in LANES:
        raise ValueError(f"unknown lane {lane!r}; the lanes are {', '.join(LANES)}")
    offline = lane in ("replay", "scripted")
    if offline and (ledger_path is not None or cost_stop_usd is not None):
        raise ValueError(f"the {lane} lane makes no paid call, so it takes no ledger or cost stop")
    if offline and models is not None:
        raise ValueError("models replaces the registry of the ollama and anthropic lanes only")
    if lane == "replay" and record is not None:
        raise ValueError("the replay lane does not record")

    faults: list[Exception] = []
    profile = task.profile
    script: FakeModel | None = None
    registry: ProviderRegistry | None = None
    inner: ModelResolver
    if lane == "replay":
        info = cassette_info(task, model_ref)
        if not info.path.exists():
            raise FileNotFoundError(f"{task.id} has no cassette for {model_ref}: {info.path}")
        if info.stale is not None:
            return _unrun(task, model_ref, trial, seed, info.stale, outcome="stale")
        if info.header is not None:
            profile = info.header.profile
        inner = ReplayModels(info.path, strict=True)
    elif lane == "scripted":
        script = load_script(task.script(model_ref), catalog.spec(model_ref))
        inner = FakeResolver(script)
    else:
        inner, registry = await _live(model_ref, lane, models, ledger_path, cost_stop_usd)
    if record is not None:
        inner = RecordingModels(inner, record)
    resolver = _Models(inner, faults=faults, seed=seed if not offline else None)

    deps = testing.make_deps(tmp, models=resolver, compiler="tex" if task.needs_tex else "fake")
    if not task.needs_tex and task.compile_rules:
        deps = replace(deps, compiler=FakeTreeCompiler(deps.projects, *task.compile_rules))
    config = AgentConfig(
        data_dir=tmp,
        ledger_path=ledger_path,
        cost_stop_usd=cost_stop_usd,
        strict_history=lane == "anthropic",
    )
    try:
        async with build_agent(config, deps) as agent:
            pid = testing.seed(deps.projects, task.fixture)
            outcomes: list[TurnOutcome] = []
            events: list[Envelope] = []
            thread_id: str | None = None
            for turn in task.turns:
                handle = await agent.submit(
                    TurnRequest(
                        pid,
                        turn.message,
                        thread_id=thread_id,
                        editor=turn.editor_for(deps.projects, pid),
                        model=model_ref,
                        profile=profile,
                    )
                )
                events += [event async for event in handle.events()]
                outcome = await handle.outcome()
                thread_id = outcome.thread_id
                if turn.accept and outcome.proposal is not None:
                    _save_buffer(deps.projects, pid, turn.editor)
                    await agent.resolve(ResolveRequest(pid, outcome.proposal.id, accept="all"))
                outcomes.append(outcome)
            tree = testing.read_tree(deps.projects, pid)
    finally:
        if registry is not None:
            await registry.aclose()

    if faults:
        fault = faults[0]
        if isinstance(fault, ReplayMismatch) and lane == "replay":
            fault.add_note(_rerecord_hint(task, model_ref))
        raise fault
    if script is not None:
        try:
            script.assert_consumed()
        except AssertionError as exc:
            raise AssertionError(f"{task.script(model_ref).name}: {exc}") from None
    result = replace(grade(task, outcomes, events, tree), trial=trial, seed=seed)
    if record is not None:
        _write_header(record, task, model_ref, lane, profile, result, live=not offline)
    return result


async def _live(
    model_ref: str,
    lane: Lane,
    models: ModelResolver | None,
    ledger_path: Path | None,
    cost_stop_usd: float | None,
) -> tuple[ModelResolver, ProviderRegistry | None]:
    """The resolver of a live lane, after the paid-model guard; sends nothing."""
    if lane == "ollama" and model_ref.startswith("anthropic:"):
        raise ValueError(f"the ollama lane does not run {model_ref}; use the anthropic lane")
    if lane == "anthropic" and (ledger_path is None or cost_stop_usd is None):
        raise ValueError(
            "the anthropic lane runs only with the cost ledger and a cost stop: "
            f"pass both (the ledger is {LEDGER_ENV_VAR})"
        )
    registry = None
    if models is None:
        registry = ProviderRegistry.from_env(Settings(), ledger_path=ledger_path)
        models = registry
    try:
        spec = models.resolve(model_ref, None).spec  # builds an adapter; no request
        if spec.paid and lane != "anthropic":
            raise ValueError(
                f"{model_ref} is a paid model; only the anthropic lane runs paid models, "
                "with the cost ledger and a cost stop"
            )
    except BaseException:
        if registry is not None:
            await registry.aclose()
        raise
    return _Models(models, strict_history=lane == "anthropic"), registry


def _save_buffer(projects: ProjectStore, pid: str, editor: EditorSpec | None) -> None:
    """Save a Turn's dirty buffer before its accept, as the UI does."""
    if editor is None or editor.dirty is None:
        return
    current = projects.read(pid, editor.path)
    buffer = editor.buffer(current.text)
    if buffer is not None:
        projects.write(pid, editor.path, buffer, base_version=current.version)


def _unrun(
    task: EvalTask, model_ref: str, trial: int, seed: int | None, reason: str, *, outcome: str
) -> TrialResult:
    """The result of a Trial that did not run: "stale" (skipped) or "error"."""
    return TrialResult(
        task_id=task.id,
        model=model_ref,
        profile=effective_profile(task, model_ref),
        trial=trial,
        seed=seed,
        passed=False,
        failures=(reason,),
        checks={},
        steps=0,
        wall_s=0.0,
        tokens=0,
        cost_usd=0.0,
        outcome=outcome,
        verdict="no_change",
    )


def _write_header(
    path: Path,
    task: EvalTask,
    model_ref: str,
    lane: Lane,
    profile: ProfileName | None,
    result: TrialResult,
    *,
    live: bool,
) -> None:
    ran = (
        cast(ProfileName, result.profile)
        if result.profile in _PROFILES
        else effective_profile(task, model_ref)
    )
    header = CassetteHeader(
        task=task.id,
        model=model_ref,
        lane=lane,
        profile=profile,
        ran_profile=ran,
        prompt_version=current_prompt_version(ran),
        passed=result.passed,
    )
    extra: dict[str, Any] = {}
    if live:  # scripted cassettes stay byte-identical when nothing changed
        extra = {
            "seed": result.seed,
            "recorded_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    path.write_text(
        "\n".join([header.to_json(**extra), *lines]) + "\n", encoding="utf-8", newline="\n"
    )


def _rerecord_hint(task: EvalTask, model_ref: str) -> str:
    return (
        "If the prompt change is intended, record the scripted cassette again, from backend/: "
        f"python -m evals.run --lane scripted --model {model_ref} --tasks {task.id} "
        "--record --out evals/cassettes/scripted"
    )


# -- the command line ---------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """Run the selected tasks, print one line per Trial, and return 0 when every Trial passed."""
    parser = argparse.ArgumentParser(
        prog="python -m evals.run",
        description="Run PrismTeX Eval tasks against the agent, one Trial at a time.",
    )
    parser.add_argument("--lane", required=True, choices=LANES)
    parser.add_argument(
        "--model", required=True, action="append", metavar="REF", help="a model ref; repeatable"
    )
    parser.add_argument(
        "--profile", choices=sorted(_PROFILES), help="override every task's Profile"
    )
    parser.add_argument(
        "--tasks", nargs="+", metavar="TAG_OR_ID", help="task ids or tags; all by default"
    )
    parser.add_argument("--k", type=int, default=1, help="Trials per task and model (default 1)")
    parser.add_argument("--seed", type=int, help="base sampling seed: Trial i sends seed + i")
    parser.add_argument(
        "--record", action="store_true", help="write a cassette per Trial under --out"
    )
    parser.add_argument("--out", type=Path, help="where cassettes and trials.jsonl go")
    parser.add_argument("--ledger", type=Path, help=f"the cost ledger (default {LEDGER_ENV_VAR})")
    parser.add_argument(
        "--cost-stop",
        type=float,
        dest="cost_stop",
        help=f"the cumulative cost stop in USD, at most {COST_STOP_MAX:.2f} (anthropic lane)",
    )
    parser.add_argument(
        "--tasks-dir", type=Path, default=EVALS_DIR / "tasks", help=argparse.SUPPRESS
    )
    args = parser.parse_args(argv)
    lane = cast(Lane, args.lane)

    if args.k < 1:
        parser.error("--k must be at least 1")
    if args.record and args.out is None:
        parser.error("--record needs --out")
    if args.record and lane == "replay":
        parser.error("the replay lane does not record")
    ledger: Path | None = None
    stop: float | None = None
    if lane == "anthropic":
        ledger = args.ledger or Settings().ledger_path
        if ledger is None:
            parser.error(
                f"the anthropic lane needs the cost ledger: pass --ledger or set {LEDGER_ENV_VAR}"
            )
        chosen: float = COST_STOP_MAX if args.cost_stop is None else args.cost_stop
        if not 0 < chosen <= COST_STOP_MAX:
            parser.error(f"--cost-stop must be above 0 and at most {COST_STOP_MAX:.2f}")
        stop = chosen
        ledger = ledger.resolve()
    elif args.ledger is not None or args.cost_stop is not None:
        parser.error("--ledger and --cost-stop belong to the anthropic lane")
    try:
        tasks = select_tasks(load_tasks(args.tasks_dir), args.tasks)
        for ref in args.model:
            catalog.spec(ref)
    except (ValueError, ModelUnavailable) as exc:
        parser.error(str(exc))
    if args.profile is not None:
        tasks = [replace(task, profile=cast(ProfileName, args.profile)) for task in tasks]

    if lane == "replay":
        problem = stale_gate(cassette_info(t, ref) for t in tasks for ref in args.model)
        if problem is not None:
            print(problem, file=sys.stderr)
            return 1
    sink = None
    if args.out is not None and lane in ("ollama", "anthropic"):
        args.out.mkdir(parents=True, exist_ok=True)
        sink = args.out / "trials.jsonl"
        sink.write_text("", encoding="utf-8")
    results = asyncio.run(_run_all(tasks, args.model, lane, args, ledger, stop, sink))
    ran = [r for r in results if r.outcome != "stale"]
    passed = sum(r.passed for r in ran)
    stale = len(results) - len(ran)
    print(f"{passed} of {len(ran)} trials passed" + (f"; {stale} stale, skipped" if stale else ""))
    return 0 if passed == len(ran) else 1


async def _run_all(
    tasks: Sequence[EvalTask],
    refs: Sequence[str],
    lane: Lane,
    args: argparse.Namespace,
    ledger: Path | None,
    stop: float | None,
    sink: Path | None,
) -> list[TrialResult]:
    """Every Trial, one after another, each in its own temporary data directory.

    Each result is appended to `sink` (trials.jsonl) as soon as it is known.
    With `--record` and k > 1, Trial i records `<task>.trial<i>.jsonl`, and the
    first passing one is copied to `<task>.jsonl`, the name a replay reads.
    """
    results: list[TrialResult] = []
    for ref in refs:
        for task in tasks:
            if lane == "replay" and not task.cassette(ref).exists():
                print(f"SKIP  {task.id}  {ref}  no cassette")
                continue
            folder = args.out / model_slug(ref) if args.record else None
            kept: list[tuple[TrialResult, Path]] = []
            for number in range(args.k):
                record = None
                if folder is not None:
                    name = f"{task.id}.jsonl" if args.k == 1 else f"{task.id}.trial{number}.jsonl"
                    record = folder / name
                seed = None if args.seed is None else args.seed + number
                result = await _one(task, ref, lane, number, seed, record, ledger, stop)
                results.append(result)
                _print(result)
                if sink is not None:
                    with sink.open("a", encoding="utf-8", newline="\n") as out:
                        out.write(json.dumps(result.to_dict(), ensure_ascii=False, sort_keys=True))
                        out.write("\n")
                if record is not None and record.exists():
                    kept.append((result, record))
            if folder is not None and args.k > 1:
                passing = next((path for r, path in kept if r.passed), None)
                if passing is not None:
                    shutil.copyfile(passing, folder / f"{task.id}.jsonl")
    return results


async def _one(
    task: EvalTask,
    ref: str,
    lane: Lane,
    number: int,
    seed: int | None,
    record: Path | None,
    ledger: Path | None,
    stop: float | None,
) -> TrialResult:
    """One Trial in a temporary data directory; an error becomes a failed result."""
    with tempfile.TemporaryDirectory(prefix="prismtex-eval-", ignore_cleanup_errors=True) as tmp:
        try:
            return await run_trial(
                task,
                ref,
                Path(tmp) / "data",
                lane=lane,
                ledger_path=ledger,
                cost_stop_usd=stop,
                trial=number,
                seed=seed,
                record=record,
            )
        except Exception as exc:
            text = "\n".join([str(exc), *getattr(exc, "__notes__", [])])
            print(f"{task.id} on {ref}: {type(exc).__name__}: {text}", file=sys.stderr)
            first = text.splitlines()[0] if text else ""
            reason = f"error: {type(exc).__name__}: {first}"
            return _unrun(task, ref, number, seed, reason, outcome="error")


def _print(result: TrialResult) -> None:
    mark = {"stale": "STALE", "error": "ERROR"}.get(
        result.outcome, "PASS" if result.passed else "FAIL"
    )
    print(
        f"{mark:<5} {result.task_id}  {result.model}  {result.profile}  trial {result.trial}  "
        f"{result.outcome}/{result.verdict}  steps {result.steps}  {result.wall_s:.2f} s  "
        f"{result.tokens:,} tokens  ${result.cost_usd:.4f}"
    )
    for failure in result.failures:
        print(f"      - {failure}")


if __name__ == "__main__":
    raise SystemExit(main())
