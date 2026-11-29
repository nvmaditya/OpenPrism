"""The agent API over a real uvicorn server: a client that disconnects ends only its stream.

TestClient buffers a whole response, so a stream cannot be left half-read
there; this test serves the app on a free loopback port instead. Every read
has an httpx timeout and every wait a deadline, so a failure cannot hang.
"""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterator
from contextlib import contextmanager
from typing import Any

import httpx
import pytest
import uvicorn
from fastapi import FastAPI
from tests.api.agent_http import parse_sse

from prismtex.agent import testing
from prismtex.agent.events import Envelope
from prismtex.agent.providers.fake import FakeModel, FakeResolver, say, step
from prismtex.api import sse
from prismtex.compile.fake import FakeTreeCompiler
from prismtex.layout import DataLayout
from prismtex.main import create_app
from prismtex.settings import Settings
from prismtex.workspace import ProjectStore

DEADLINE_S = 20.0


@contextmanager
def serve(app: FastAPI) -> Iterator[str]:
    """Run `app` under uvicorn in a thread; yields its base URL."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    config = uvicorn.Config(
        app, host="127.0.0.1", port=port, log_level="warning", timeout_graceful_shutdown=5
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        _until(lambda: server.started, "the server did not start")
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=DEADLINE_S)
        sock.close()
    assert not thread.is_alive(), "the server did not stop"


def _until(check: Callable[[], Any], message: str) -> Any:
    deadline = time.monotonic() + DEADLINE_S
    while time.monotonic() < deadline:
        value = check()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError(message)


def _frames(lines: Iterator[str], count: int) -> list[dict[str, str]]:
    """The first `count` event frames of a stream; keepalive comments are skipped."""
    block: list[str] = []
    found: list[dict[str, str]] = []
    for line in lines:
        if line:
            block.append(line)
            continue
        found.extend(parse_sse("\n".join(block)))
        block = []
        if len(found) >= count:
            break
    return found


def test_client_disconnect_does_not_cancel_the_turn(
    make_settings: Callable[..., Settings], monkeypatch: pytest.MonkeyPatch
) -> None:
    ended: list[str] = []
    real_frames = sse.frames

    async def tracked(
        events: AsyncIterator[Envelope], *, keepalive_s: float
    ) -> AsyncGenerator[str]:
        try:
            async for frame in real_frames(events, keepalive_s=keepalive_s):
                yield frame
        finally:
            ended.append("ended")

    monkeypatch.setattr(sse, "frames", tracked)
    settings = make_settings()
    model = FakeModel([step(say("It says Hello."), delay_ms=2000)])
    app = create_app(
        settings,
        models=FakeResolver(model),
        tree_compiler=FakeTreeCompiler(ProjectStore(DataLayout(settings.data_dir))),
    )
    with serve(app) as base_url, httpx.Client(base_url=base_url, timeout=10.0) as client:
        pid = testing.seed(app.state.store, "blank")
        started = client.post(f"/api/projects/{pid}/turns", json={"message": "What does it say?"})
        assert started.status_code == 202, started.text
        turn_id = started.json()["turn_id"]
        events_url = started.json()["events_url"]

        with client.stream("GET", events_url) as other:
            with client.stream("GET", events_url) as first:
                assert first.status_code == 200
                assert first.headers["content-type"].startswith("text/event-stream")
                read = _frames(first.iter_lines(), 2)
                assert [f["id"] for f in read] == ["1", "2"]
            # The first stream is closed while the model is still writing: its
            # generator stops at once, and the Turn runs on.
            _until(lambda: ended, "the closed stream's generator did not stop")
            assert client.get(f"/api/projects/{pid}/turns/{turn_id}").json()["status"] is None
            rest = _frames(other.iter_lines(), 10_000)
        assert rest[-1]["event"] == "done"

        def finished() -> dict[str, Any] | None:
            view = client.get(f"/api/projects/{pid}/turns/{turn_id}").json()
            return view if view["finished_at"] is not None else None

        view = _until(finished, "the turn did not finish")
        assert (view["status"], view["outcome"], view["reply"]) == (
            "completed",
            "answered",
            "It says Hello.",
        )
        with client.stream("GET", events_url) as replay:
            frames = parse_sse(replay.read().decode("utf-8"))
        assert [int(f["id"]) for f in frames] == list(range(1, len(frames) + 1))
        assert frames[-1]["event"] == "done"
