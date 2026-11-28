"""Helpers for the agent API tests: SSE parsing and bounded waits on Turns."""

from __future__ import annotations

import json
from typing import Any

import anyio
from fastapi import FastAPI
from fastapi.testclient import TestClient

from prismtex.agent import Agent, TurnOutcome
from prismtex.workspace import ProjectStore

# The Host check rejects TestClient's default "testserver".
BASE_URL = "http://127.0.0.1:8000"
WAIT_S = 20.0


def parse_sse(text: str) -> list[dict[str, str]]:
    """The frames of an SSE body, each as {field: value}; comment lines are dropped."""
    frames: list[dict[str, str]] = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        frame: dict[str, str] = {}
        for line in block.split("\n"):
            if not line or line.startswith(":"):
                continue
            key, _, value = line.partition(":")
            frame[key] = value.removeprefix(" ")
        if frame:
            frames.append(frame)
    return frames


def event_data(frame: dict[str, str]) -> dict[str, Any]:
    data = json.loads(frame["data"])
    assert isinstance(data, dict)
    return data


def app_of(client: TestClient) -> FastAPI:
    app = client.app
    assert isinstance(app, FastAPI)
    return app


def store_of(client: TestClient) -> ProjectStore:
    return app_of(client).state.store


def agent_of(client: TestClient) -> Agent:
    return app_of(client).state.agent


def wait_outcome(client: TestClient, project_id: str, turn_id: str) -> TurnOutcome:
    """The Turn's outcome, waited for on the app's event loop for at most WAIT_S."""
    agent = agent_of(client)

    async def wait() -> TurnOutcome:
        with anyio.fail_after(WAIT_S):
            return await agent.attach(project_id, turn_id).outcome()

    portal = client.portal
    assert portal is not None, "enter the TestClient with 'with' first"
    return portal.call(wait)


def read_events(
    client: TestClient, url: str, headers: dict[str, str] | None = None
) -> list[dict[str, str]]:
    """The SSE frames of a finished Turn's events URL.

    TestClient buffers a response until the app finishes it, so call this
    only after `wait_outcome`: the stream of a finished Turn ends at once.
    """
    with client.stream("GET", url, headers=headers) as response:
        assert response.status_code == 200, response.read()
        assert response.headers["content-type"].startswith("text/event-stream")
        return parse_sse(response.read().decode("utf-8"))


def start_turn(client: TestClient, project_id: str, message: str, **body: Any) -> dict[str, Any]:
    """POST a Turn and return its 202 body."""
    response = client.post(f"/api/projects/{project_id}/turns", json={"message": message, **body})
    assert response.status_code == 202, response.json()
    started = response.json()
    assert isinstance(started, dict)
    return started
