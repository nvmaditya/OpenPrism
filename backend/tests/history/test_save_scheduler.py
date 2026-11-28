"""SaveScheduler: the debounced `save` Checkpoint of each project (agent design §10.2, §15)."""

from __future__ import annotations

import asyncio
import builtins
import logging
from collections.abc import Mapping, Sequence

import anyio
import pytest

from prismtex.errors import ProjectNotFound
from prismtex.history import (
    Checkpoint,
    CheckpointReason,
    GitShadowHistory,
    HistoryError,
    NullHistory,
    RestoreResult,
    SaveScheduler,
)
from prismtex.workspace import ProjectStore

Project = tuple[ProjectStore, str]
WAIT_S = 10.0


class RecordingHistory(NullHistory):
    """A History that records each Checkpoint asked for; `fail` makes the next ones raise."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str]] = []
        self.fail: list[BaseException] = []

    async def checkpoint(
        self,
        project_id: str,
        *,
        reason: CheckpointReason,
        message: str,
        trailers: Mapping[str, str] | None = None,
    ) -> Checkpoint | None:
        self.calls.append((project_id, reason, message))
        if self.fail:
            raise self.fail.pop(0)
        return Checkpoint(
            id=f"{len(self.calls):040x}",
            created_at="2026-11-28T00:00:00+00:00",
            reason=reason,
            message=message,
            files_changed=1,
        )

    async def list(
        self, project_id: str, *, limit: int = 50, before: str | None = None
    ) -> builtins.list[Checkpoint]:
        return []

    async def restore(
        self, project_id: str, checkpoint_id: str, *, paths: Sequence[str] | None = None
    ) -> RestoreResult:
        raise AssertionError("not used")


async def wait_for_calls(history: RecordingHistory, count: int) -> None:
    with anyio.fail_after(WAIT_S):
        while len(history.calls) < count:
            await asyncio.sleep(0.01)


@pytest.mark.anyio
async def test_save_checkpoint_is_debounced_to_one_per_quiet_period(
    blank_project: Project,
) -> None:
    store, pid = blank_project
    history = GitShadowHistory.detect(store.layout.history_root, store)
    assert history is not None
    saves = SaveScheduler(history, delay_s=0.05)
    for text in ("one\n", "two\n", "three\n"):
        store.write(pid, "main.tex", text, base_version=None)
        saves.touch(pid)
    with anyio.fail_after(WAIT_S):
        while not await history.list(pid):
            await asyncio.sleep(0.01)
    await asyncio.sleep(0.2)  # three quiet periods more: no second Checkpoint
    [checkpoint] = await history.list(pid)
    assert (checkpoint.reason, checkpoint.message) == ("save", "Saved edits")
    assert await history.diff(pid, checkpoint.id, path="main.tex") != ""
    await saves.aclose()


@pytest.mark.anyio
async def test_a_touch_restarts_the_quiet_timer() -> None:
    history = RecordingHistory()
    saves = SaveScheduler(history, delay_s=1.0)
    saves.touch("p1")
    await asyncio.sleep(0.5)
    saves.touch("p1")
    await asyncio.sleep(0.7)  # 1.2 s after the first touch, 0.7 s after the second
    assert history.calls == []
    await wait_for_calls(history, 1)
    assert history.calls == [("p1", "save", "Saved edits")]
    await saves.aclose()


@pytest.mark.anyio
async def test_each_project_has_its_own_timer() -> None:
    history = RecordingHistory()
    saves = SaveScheduler(history, delay_s=0.05)
    saves.touch("p1")
    saves.touch("p2")
    saves.touch("p1")
    await wait_for_calls(history, 2)
    await asyncio.sleep(0.15)
    assert sorted(history.calls) == [("p1", "save", "Saved edits"), ("p2", "save", "Saved edits")]
    await saves.aclose()


@pytest.mark.anyio
async def test_flush_takes_the_checkpoint_now_and_cancels_the_timer() -> None:
    history = RecordingHistory()
    saves = SaveScheduler(history, delay_s=0.05)
    saves.touch("p1")
    checkpoint = await saves.flush("p1")
    assert checkpoint is not None and checkpoint.reason == "save"
    await asyncio.sleep(0.2)
    assert history.calls == [("p1", "save", "Saved edits")]
    # A flush with nothing pending still takes the Checkpoint; NullHistory gives None.
    assert await SaveScheduler(NullHistory()).flush("p1") is None
    history.fail.append(HistoryError("git commit-tree failed"))
    with pytest.raises(HistoryError):
        await saves.flush("p1")
    await saves.aclose()


@pytest.mark.anyio
async def test_a_failed_checkpoint_is_logged_and_the_next_touch_still_works(
    caplog: pytest.LogCaptureFixture,
) -> None:
    history = RecordingHistory()
    history.fail += [HistoryError("git write-tree failed"), ProjectNotFound("gone")]
    saves = SaveScheduler(history, delay_s=0.02)
    with caplog.at_level(logging.DEBUG, logger="prismtex.history"):
        saves.touch("p1")
        await wait_for_calls(history, 1)
        saves.touch("gone")  # deleted meanwhile: logged quietly
        await wait_for_calls(history, 2)
        saves.touch("p1")
        await wait_for_calls(history, 3)
        await saves.aclose()
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "p1" in warnings[0].getMessage()
    assert warnings[0].exc_info is not None
    assert [c[0] for c in history.calls] == ["p1", "gone", "p1"]


@pytest.mark.anyio
async def test_aclose_flushes_every_pending_project_and_later_touches_do_nothing() -> None:
    history = RecordingHistory()
    history.fail.append(HistoryError("git failed"))  # one failure does not stop the others
    saves = SaveScheduler(history, delay_s=30.0)
    saves.touch("p1")
    saves.touch("p2")
    saves.touch("p3")
    await saves.aclose()
    assert sorted(c[0] for c in history.calls) == ["p1", "p2", "p3"]
    saves.touch("p1")
    await asyncio.sleep(0.05)
    assert len(history.calls) == 3
    await saves.aclose()  # idempotent
    assert len(history.calls) == 3


@pytest.mark.anyio
async def test_aclose_waits_for_a_checkpoint_that_is_already_running() -> None:
    release = asyncio.Event()
    finished: list[str] = []

    class SlowHistory(RecordingHistory):
        async def checkpoint(
            self,
            project_id: str,
            *,
            reason: CheckpointReason,
            message: str,
            trailers: Mapping[str, str] | None = None,
        ) -> Checkpoint | None:
            self.calls.append((project_id, reason, message))
            await release.wait()
            finished.append(project_id)
            return None

    history = SlowHistory()
    saves = SaveScheduler(history, delay_s=0.01)
    saves.touch("p1")
    await wait_for_calls(history, 1)
    closing = asyncio.create_task(saves.aclose())
    await asyncio.sleep(0.05)
    assert not closing.done()
    release.set()
    with anyio.fail_after(WAIT_S):
        await closing
    assert finished == ["p1"]


@pytest.mark.anyio
async def test_touch_from_a_worker_thread_runs_on_the_loop() -> None:
    history = RecordingHistory()
    async with SaveScheduler(history, delay_s=0.02) as saves:
        await asyncio.to_thread(saves.touch, "p1")
        await wait_for_calls(history, 1)
        await asyncio.to_thread(saves.touch, "p2")
        await asyncio.to_thread(saves.touch, "p3")
    # Leaving the context flushed p2 and p3 if their timers had not fired yet.
    assert sorted(c[0] for c in history.calls) == ["p1", "p2", "p3"]


def test_touch_with_no_event_loop_is_dropped_without_raising() -> None:
    history = RecordingHistory()
    saves = SaveScheduler(history, delay_s=0.01)
    saves.touch("p1")  # nothing to run a timer on
    assert history.calls == []
