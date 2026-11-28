"""The agent HTTP API: Turns, SSE replay, Threads, Proposals, settings, health and models.

Agent design §9.5 (replay), §10.1 (conventions), §10.2 (endpoints), §10.3 (shapes), §12.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import anyio
import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from tests.api.agent_http import (
    BASE_URL,
    app_of,
    event_data,
    read_events,
    start_turn,
    store_of,
    wait_outcome,
)
from tests.api.conftest import AgentClient

from prismtex import cli
from prismtex.agent import AgentError, ProjectBusy, ProposalClosed, TurnRejected, testing
from prismtex.agent.errors import ProposalNotFound, ThreadNotFound, TurnNotFound
from prismtex.agent.events import Envelope
from prismtex.agent.providers.catalog import ProviderRegistry
from prismtex.agent.providers.fake import FakeModel, FakeResolver, say, step, tool
from prismtex.api.agent import resume_point
from prismtex.api.sse import KEEPALIVE_FRAME, frames
from prismtex.compile.fake import FakeTreeCompiler
from prismtex.errors import AGENT_STATUS, agent_error_response
from prismtex.history import GitShadowHistory
from prismtex.layout import DataLayout
from prismtex.workspace import ProjectStore

MAIN = "main.tex"


def replace_call(path: str, old: str, new: str) -> str:
    return json.dumps({"path": path, "old_str": old, "new_str": new})


def edit_model(*edits: tuple[str, str]) -> FakeModel:
    """One Turn per edit: a str_replace on main.tex, then a one-line reply."""
    script = []
    for old, new in edits:
        script.append(step(tool("str_replace", replace_call(MAIN, old, new))))
        script.append(step(say(f"Changed {old} to {new}.")))
    return FakeModel(script)


def slow_model(delay_ms: int = 1500) -> FakeModel:
    return FakeModel([step(say("Done."), delay_ms=delay_ms)], loop=True)


def detail_of(response: httpx.Response) -> dict[str, Any]:
    body = response.json()
    assert set(body) == {"detail"}, body
    detail = body["detail"]
    assert isinstance(detail, dict) and isinstance(detail.get("message"), str), body
    return detail


# -- Turns and SSE ---------------------------------------------------------------------


def test_post_turn_202_then_sse_resumes_with_last_event_id(agent_client: AgentClient) -> None:
    with agent_client(FakeModel([step(say("It says Hello."))])) as client:
        pid = testing.seed(store_of(client), "blank")
        body = start_turn(
            client,
            pid,
            "What does it say?",
            thread_id=None,
            editor=None,
            model=None,
            profile=None,
        )
        assert set(body) == {"turn_id", "thread_id", "events_url"}
        assert body["events_url"] == f"/api/projects/{pid}/turns/{body['turn_id']}/events"
        wait_outcome(client, pid, body["turn_id"])
        full = read_events(client, body["events_url"])
        assert full[0]["event"] == "turn_started" and full[-1]["event"] == "done"
        assert [int(f["id"]) for f in full] == list(range(1, len(full) + 1))
        assert all(event_data(f)["seq"] == int(f["id"]) for f in full)
        assert event_data(full[-1])["reply"] == "It says Hello."
        resumed = read_events(client, body["events_url"], headers={"Last-Event-ID": "3"})
        assert [int(f["id"]) for f in resumed] == list(range(4, len(full) + 1))
        header_wins = read_events(
            client, body["events_url"] + "?after=1", headers={"Last-Event-ID": "5"}
        )
        assert int(header_wins[0]["id"]) == 6
        by_query = read_events(client, body["events_url"] + "?after=2")
        assert int(by_query[0]["id"]) == 3
        not_a_number = read_events(
            client, body["events_url"] + "?after=2", headers={"Last-Event-ID": "x7"}
        )
        assert int(not_a_number[0]["id"]) == 3
        assert read_events(client, body["events_url"] + f"?after={len(full)}") == []


def test_resume_point_reads_only_ascii_digits() -> None:
    assert resume_point("12", 3) == 12
    assert resume_point(" 12 ", 3) == 12
    assert resume_point("", 3) == 3
    assert resume_point(None, 3) == 3
    assert resume_point("-1", 3) == 3
    assert resume_point("²", 3) == 3  # a Unicode digit int() refuses


def test_busy_maps_to_409_with_active_turn_id(agent_client: AgentClient) -> None:
    with agent_client(slow_model()) as client:
        pid = testing.seed(store_of(client), "blank")
        first = start_turn(client, pid, "What does it say?")
        response = client.post(f"/api/projects/{pid}/turns", json={"message": "And now?"})
        assert response.status_code == 409
        detail = detail_of(response)
        assert detail["code"] == "busy"
        assert detail["active_turn_id"] == first["turn_id"]
        state = client.get(f"/api/projects/{pid}/agent").json()
        assert state["active_turn"]["turn_id"] == first["turn_id"]
        assert state["active_turn"]["thread_id"] == first["thread_id"]
        wait_outcome(client, pid, first["turn_id"])
        assert client.get(f"/api/projects/{pid}/agent").json()["active_turn"] is None


def test_cancel_stops_a_running_turn_once(agent_client: AgentClient) -> None:
    with agent_client(slow_model(delay_ms=30_000)) as client:
        pid = testing.seed(store_of(client), "blank")
        started = start_turn(client, pid, "What does it say?")
        url = f"/api/projects/{pid}/turns/{started['turn_id']}/cancel"
        response = client.post(url)
        assert (response.status_code, response.json()) == (202, {"cancelled": True})
        outcome = wait_outcome(client, pid, started["turn_id"])
        assert outcome.status == "cancelled"
        assert client.post(url).json() == {"cancelled": False}
        missing = client.post(f"/api/projects/{pid}/turns/t_20990101T000000_abcd/cancel")
        assert (missing.status_code, detail_of(missing)["code"]) == (404, "turn_not_found")


def test_turn_routes_reject_a_foreign_origin(agent_client: AgentClient) -> None:
    with agent_client(FakeModel([step(say("It says Hello."))])) as client:
        pid = testing.seed(store_of(client), "blank")
        refused = client.post(
            f"/api/projects/{pid}/turns",
            json={"message": "What does it say?"},
            headers={"Origin": "https://evil.example"},
        )
        assert (refused.status_code, detail_of(refused)["code"]) == (403, "origin_not_allowed")
        assert client.get(f"/api/projects/{pid}/agent").json()["active_turn"] is None
        started = start_turn(client, pid, "What does it say?")
        wait_outcome(client, pid, started["turn_id"])
        foreign_host = client.get(started["events_url"], headers={"Host": "evil.example"})
        assert (foreign_host.status_code, detail_of(foreign_host)["code"]) == (
            400,
            "host_not_allowed",
        )
        cancel = client.post(
            f"/api/projects/{pid}/turns/{started['turn_id']}/cancel",
            headers={"Origin": "http://evil.example"},
        )
        assert cancel.status_code == 403


def test_oversized_buffer_is_rejected_422(agent_client: AgentClient) -> None:
    model = FakeModel([step(say("Never called."))])
    with agent_client(model) as client:
        pid = testing.seed(store_of(client), "blank")
        version = store_of(client).read(pid, MAIN).version
        editor = {"path": MAIN, "version": version, "buffer": "x" * (2 * 2**20 + 1)}
        response = client.post(
            f"/api/projects/{pid}/turns", json={"message": "Fix it", "editor": editor}
        )
        assert response.status_code == 422
        body = response.json()
        assert set(body["detail"]) == {"code", "message", "field"}
        assert (body["detail"]["code"], body["detail"]["field"]) == (
            "invalid_request",
            "editor.buffer",
        )
        long = client.post(f"/api/projects/{pid}/turns", json={"message": "x" * 65_537})
        assert (long.status_code, detail_of(long)["field"]) == (422, "message")
        empty = client.post(f"/api/projects/{pid}/turns", json={"message": ""})
        assert (empty.status_code, detail_of(empty)["field"]) == (422, "message")
    assert model.calls == []


def test_agent_errors_use_the_phase_0_envelope(agent_client: AgentClient) -> None:
    with agent_client(FakeModel([step(say("Never called."))])) as client:
        pid = testing.seed(store_of(client), "blank")
        unknown_thread = client.post(
            f"/api/projects/{pid}/turns", json={"message": "Hi", "thread_id": "th_missing"}
        )
        assert unknown_thread.status_code == 404
        assert unknown_thread.json() == {
            "detail": {
                "code": "thread_not_found",
                "message": "This thread does not exist.",
                "thread_id": "th_missing",
            }
        }
        view = client.get(f"/api/projects/{pid}/threads/th_missing")
        assert (view.status_code, detail_of(view)["code"]) == (404, "thread_not_found")

        missing = "0" * 32
        project = client.get(f"/api/projects/{missing}")
        assert project.status_code == 404
        turn = client.post(f"/api/projects/{missing}/turns", json={"message": "Hi"})
        assert (turn.status_code, turn.json()) == (404, project.json())
        for path in (
            f"/api/projects/{missing}/agent",
            f"/api/projects/{missing}/threads",
            f"/api/projects/{missing}/turns/t_20990101T000000_abcd",
            f"/api/projects/{missing}/turns/t_20990101T000000_abcd/events",
            f"/api/projects/{missing}/proposals/t_20990101T000000_abcd",
        ):
            answer = client.get(path)
            assert (answer.status_code, answer.json()) == (404, project.json()), path

        unknown_turn = client.get(f"/api/projects/{pid}/turns/t_20990101T000000_abcd/events")
        assert (unknown_turn.status_code, detail_of(unknown_turn)["code"]) == (
            404,
            "turn_not_found",
        )
        assert unknown_turn.headers["content-type"].startswith("application/json")


def test_editor_out_of_date_is_409_with_the_current_version(agent_client: AgentClient) -> None:
    with agent_client(FakeModel([step(say("Never called."))])) as client:
        pid = testing.seed(store_of(client), "blank")
        current = store_of(client).read(pid, MAIN).version
        response = client.post(
            f"/api/projects/{pid}/turns",
            json={"message": "Fix it", "editor": {"path": MAIN, "version": "0" * 64}},
        )
        assert response.status_code == 409
        assert detail_of(response) == {
            "code": "editor_out_of_date",
            "message": detail_of(response)["message"],
            "path": MAIN,
            "current_version": current,
        }


def test_an_unconfigured_server_refuses_a_turn_503_naming_the_setting(
    agent_client: AgentClient, make_settings: Any
) -> None:
    settings = make_settings()
    registry = ProviderRegistry(
        settings, ledger_path=None, http_client=httpx.AsyncClient(transport=_refusing())
    )
    with agent_client(models=registry, settings=settings) as client:
        pid = testing.seed(store_of(client), "blank")
        response = client.post(f"/api/projects/{pid}/turns", json={"message": "Hi"})
        assert response.status_code == 503
        detail = detail_of(response)
        assert (detail["code"], detail["env_var"]) == (
            "model_unavailable",
            "PRISMTEX_DEFAULT_MODEL",
        )
        assert "ollama pull" in detail["message"]


# -- Proposals ---------------------------------------------------------------------------


def test_resolve_on_superseded_proposal_is_410_with_open_proposal_id(
    agent_client: AgentClient,
) -> None:
    with agent_client(edit_model(("Hello", "Hi"), ("Hi", "Hey"))) as client:
        pid = testing.seed(store_of(client), "blank")
        first = start_turn(client, pid, "Change Hello to Hi")
        assert wait_outcome(client, pid, first["turn_id"]).outcome == "proposed"
        second = start_turn(client, pid, "Now make it Hey", thread_id=first["thread_id"])
        assert wait_outcome(client, pid, second["turn_id"]).outcome == "proposed"

        response = client.post(
            f"/api/projects/{pid}/proposals/{first['turn_id']}/resolve", json={"accept": "all"}
        )
        assert response.status_code == 410
        assert detail_of(response) == {
            "code": "proposal_closed",
            "message": detail_of(response)["message"],
            "proposal_id": first["turn_id"],
            "open_proposal_id": second["turn_id"],
        }
        closed = client.get(f"/api/projects/{pid}/proposals/{first['turn_id']}")
        assert (closed.status_code, detail_of(closed)["code"]) == (410, "proposal_closed")
        unknown = client.get(f"/api/projects/{pid}/proposals/t_20990101T000000_abcd")
        assert (unknown.status_code, detail_of(unknown)["code"]) == (404, "proposal_not_found")


def test_accept_all_writes_the_file_and_closes_the_proposal(agent_client: AgentClient) -> None:
    with agent_client(edit_model(("Hello", "Hi"))) as client:
        pid = testing.seed(store_of(client), "blank")
        started = start_turn(client, pid, "Change Hello to Hi")
        wait_outcome(client, pid, started["turn_id"])
        proposal_id = started["turn_id"]
        whole = client.get(f"/api/projects/{pid}/proposals/{proposal_id}").json()
        [change] = whole["files"]
        assert change["new_text"] is not None and "Hi" in change["new_text"]
        assert whole["truncated"] is False
        hunk_ids = [h["id"] for h in change["hunks"]]
        assert whole["undecided"] == hunk_ids

        bad = client.post(
            f"/api/projects/{pid}/proposals/{proposal_id}/resolve", json={"accept": ["h_nope"]}
        )
        assert (bad.status_code, detail_of(bad)["code"], detail_of(bad)["field"]) == (
            422,
            "invalid_request",
            "accept",
        )
        malformed = client.post(
            f"/api/projects/{pid}/proposals/{proposal_id}/resolve", json={"accept": "some"}
        )
        assert (malformed.status_code, detail_of(malformed)["code"]) == (422, "invalid_request")

        version = store_of(client).read(pid, MAIN).version
        response = client.post(
            f"/api/projects/{pid}/proposals/{proposal_id}/resolve",
            json={"accept": "all", "base_versions": {MAIN: version}},
        )
        assert response.status_code == 200
        result = response.json()
        assert set(result) == {
            "proposal_id",
            "applied",
            "rejected",
            "undecided",
            "stale",
            "files",
            "checkpoint_id",
            "closed",
        }
        assert (result["applied"], result["undecided"], result["closed"]) == (hunk_ids, [], True)
        [written] = result["files"]
        assert written["path"] == MAIN and "Hi" in written["text"]
        assert written["version"] == store_of(client).read(pid, MAIN).version
        assert "Hi" in store_of(client).read(pid, MAIN).text
        assert client.get(f"/api/projects/{pid}/agent").json()["open_proposal"] is None
        again = client.post(
            f"/api/projects/{pid}/proposals/{proposal_id}/resolve", json={"reject": "all"}
        )
        assert again.status_code == 410


def test_resolve_during_a_turn_is_409_project_busy(agent_client: AgentClient) -> None:
    model = FakeModel(
        [
            step(tool("str_replace", replace_call(MAIN, "Hello", "Hi"))),
            step(say("Changed it.")),
            step(say("Still thinking."), delay_ms=1500),
        ]
    )
    with agent_client(model) as client:
        pid = testing.seed(store_of(client), "blank")
        first = start_turn(client, pid, "Change Hello to Hi")
        wait_outcome(client, pid, first["turn_id"])
        second = start_turn(client, pid, "What does it say now?")
        response = client.post(
            f"/api/projects/{pid}/proposals/{first['turn_id']}/resolve", json={"accept": "all"}
        )
        assert response.status_code == 409
        detail = detail_of(response)
        assert (detail["code"], detail["active_turn_id"]) == ("project_busy", second["turn_id"])
        wait_outcome(client, pid, second["turn_id"])


def test_proposal_event_is_capped_at_256_kib_and_get_returns_it_whole(
    agent_client: AgentClient,
) -> None:
    big = "".join(
        f"Line {n:05d} of a long appendix that nobody reads any more.\n" for n in range(6000)
    )
    assert len(big.encode()) > 300 * 1024
    model = FakeModel(
        [step(tool("delete_file", json.dumps({"path": "appendix.tex"}))), step(say("Deleted."))]
    )
    with agent_client(model) as client:
        main = "\\documentclass{article}\n\\begin{document}\nHello\n\\end{document}\n"
        pid = testing.seed(store_of(client), {MAIN: main, "appendix.tex": big})
        started = start_turn(client, pid, "Delete appendix.tex")
        assert wait_outcome(client, pid, started["turn_id"]).outcome == "proposed"
        frames_ = read_events(client, started["events_url"])
        [event] = [f for f in frames_ if f["event"] == "proposal"]
        assert len(event["data"].encode()) <= 256 * 1024 + 1024
        shown = event_data(event)["proposal"]
        assert shown["truncated"] is True
        assert all("new_text" not in change for change in shown["files"])

        state = client.get(f"/api/projects/{pid}/agent").json()
        assert state["open_proposal"]["truncated"] is True
        assert len(json.dumps(state["open_proposal"]).encode()) <= 256 * 1024 + 1024

        whole = client.get(f"/api/projects/{pid}/proposals/{started['turn_id']}").json()
        assert whole["truncated"] is False
        [change] = whole["files"]
        assert (change["path"], change["op"], change["new_text"]) == (
            "appendix.tex",
            "delete",
            None,
        )
        removed = [line for hunk in change["hunks"] for line in hunk["old_lines"]]
        assert "\n".join(removed) + "\n" == big


# -- the Project's agent state, settings, Threads and Turn views ---------------------------


def test_agent_state_settings_threads_and_turn_view_round_trip(
    agent_client: AgentClient,
) -> None:
    model = FakeModel(
        [step(tool("str_replace", replace_call(MAIN, "Hello", "Hi"))), step(say("Done."))]
    )
    with agent_client(models=FakeResolver({"fake:m": model})) as client:
        pid = testing.seed(store_of(client), "blank")
        state = client.get(f"/api/projects/{pid}/agent").json()
        assert state == {
            "active_turn": None,
            "open_proposal": None,
            "settings": {"model": None, "profile": None, "auto_accept": False},
        }

        settings_url = f"/api/projects/{pid}/agent/settings"
        saved = client.patch(settings_url, json={"model": "fake:m", "auto_accept": True})
        assert saved.json() == {"model": "fake:m", "profile": None, "auto_accept": True}
        kept = client.patch(settings_url, json={"profile": "agentic"})
        assert kept.json() == {"model": "fake:m", "profile": "agentic", "auto_accept": True}
        unknown = client.patch(settings_url, json={"model": "fake:nope"})
        assert unknown.status_code == 422
        assert (detail_of(unknown)["code"], detail_of(unknown)["field"]) == (
            "unknown_model",
            "model",
        )
        bad_profile = client.patch(settings_url, json={"profile": "clever"})
        assert (bad_profile.status_code, detail_of(bad_profile)["field"]) == (422, "profile")
        reset = client.patch(settings_url, json={"model": None, "auto_accept": False})
        assert reset.json() == {"model": None, "profile": "agentic", "auto_accept": False}
        assert client.get(f"/api/projects/{pid}/agent").json()["settings"] == reset.json()

        threads_url = f"/api/projects/{pid}/threads"
        assert client.get(threads_url).json() == {"threads": []}
        created = client.post(threads_url, json={"title": "Introduction edits"})
        assert created.status_code == 201
        thread = created.json()
        assert (thread["title"], thread["turns"], thread["last_summary"]) == (
            "Introduction edits",
            0,
            None,
        )
        untitled = client.post(threads_url)
        assert untitled.status_code == 201 and untitled.json()["title"] == "New thread"
        renamed = client.patch(f"{threads_url}/{thread['thread_id']}", json={"title": "Intro"})
        assert renamed.json()["title"] == "Intro"
        blank = client.patch(f"{threads_url}/{thread['thread_id']}", json={"title": "   "})
        assert (blank.status_code, detail_of(blank)["field"]) == (422, "title")
        too_long = client.patch(f"{threads_url}/{thread['thread_id']}", json={"title": "x" * 121})
        assert (too_long.status_code, detail_of(too_long)["field"]) == (422, "title")

        started = start_turn(client, pid, "Change Hello to Hi", thread_id=thread["thread_id"])
        assert started["thread_id"] == thread["thread_id"]
        wait_outcome(client, pid, started["turn_id"])

        view = client.get(f"{threads_url}/{thread['thread_id']}").json()
        assert view["thread_id"] == thread["thread_id"] and view["title"] == "Intro"
        [entry] = view["turns"]
        assert (entry["turn_id"], entry["outcome"], entry["proposal_id"], entry["reply"]) == (
            started["turn_id"],
            "proposed",
            started["turn_id"],
            "Done.",
        )
        listed = client.get(threads_url).json()["threads"]
        assert [t["thread_id"] for t in listed][0] == thread["thread_id"]
        assert listed[0]["turns"] == 1

        turn_url = f"/api/projects/{pid}/turns/{started['turn_id']}"
        turn = client.get(turn_url).json()
        assert "events" not in turn
        assert (turn["state"], turn["status"], turn["outcome"], turn["model"]) == (
            "done",
            "completed",
            "proposed",
            "fake:m",
        )
        assert turn["proposal_id"] == started["turn_id"] and turn["reply"] == "Done."
        assert turn["usage"]["steps"] == 2 and turn["error"] is None
        traced = client.get(turn_url, params={"trace": "true"}).json()
        types = [event["type"] for event in traced["events"]]
        assert types[0] == "turn_started" and types[-1] == "done"
        assert any(event.get("internal") for event in traced["events"])

        state = client.get(f"/api/projects/{pid}/agent").json()
        assert state["open_proposal"]["id"] == started["turn_id"]
        assert state["open_proposal"]["thread_id"] == thread["thread_id"]

        deleted = client.delete(f"{threads_url}/{thread['thread_id']}")
        assert deleted.status_code == 204 and deleted.content == b""
        gone = client.delete(f"{threads_url}/{thread['thread_id']}")
        assert (gone.status_code, detail_of(gone)["code"]) == (404, "thread_not_found")


def test_profile_unfit_setting_is_422(agent_client: AgentClient) -> None:
    from dataclasses import replace

    from prismtex.agent.providers.fake import fake_spec

    no_tools = FakeModel([], spec=replace(fake_spec, ref="fake:plain", native_tools=False))
    with agent_client(models=FakeResolver({"fake:plain": no_tools})) as client:
        pid = testing.seed(store_of(client), "blank")
        response = client.patch(
            f"/api/projects/{pid}/agent/settings",
            json={"model": "fake:plain", "profile": "agentic"},
        )
        assert response.status_code == 422
        assert (detail_of(response)["code"], detail_of(response)["field"]) == (
            "profile_unfit",
            "profile",
        )
        guided = client.patch(
            f"/api/projects/{pid}/agent/settings", json={"model": "fake:plain", "profile": "guided"}
        )
        assert guided.status_code == 200


def test_deleting_the_thread_of_an_active_turn_is_409_project_busy(
    agent_client: AgentClient,
) -> None:
    with agent_client(slow_model()) as client:
        pid = testing.seed(store_of(client), "blank")
        started = start_turn(client, pid, "What does it say?")
        response = client.delete(f"/api/projects/{pid}/threads/{started['thread_id']}")
        assert response.status_code == 409
        detail = detail_of(response)
        assert (detail["code"], detail["active_turn_id"]) == ("project_busy", started["turn_id"])
        wait_outcome(client, pid, started["turn_id"])
        assert (
            client.delete(f"/api/projects/{pid}/threads/{started['thread_id']}").status_code == 204
        )


# -- health and models --------------------------------------------------------------------


def _refusing() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    return httpx.MockTransport(handler)


def test_health_without_probe_and_models_make_no_network_request(
    agent_client: AgentClient, make_settings: Any
) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:4b-instruct-2507-q4_K_M"}]})
        return httpx.Response(404, json={"error": "not found"})

    settings = make_settings()
    registry = ProviderRegistry(
        settings,
        ledger_path=None,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    with agent_client(models=registry, settings=settings) as client:
        at_startup = len(seen)
        assert at_startup >= 1  # the lifespan probes Ollama once
        assert {(r.url.host, r.url.port) for r in seen} == {("127.0.0.1", 11434)}

        health = client.get("/api/agent/health")
        models = client.get("/api/agent/models")
        assert len(seen) == at_startup
        assert health.status_code == 200 and models.status_code == 200
        report = health.json()
        assert set(report) == {"ok", "default_model", "providers", "issues"}
        assert report["ok"] is True
        assert report["default_model"] == "ollama:qwen3:4b-instruct-2507-q4_K_M"
        listed = models.json()
        assert listed["default_model"] == report["default_model"]
        by_ref = {m["ref"]: m for m in listed["models"]}
        assert by_ref["ollama:qwen3:4b-instruct-2507-q4_K_M"]["available"] is True
        assert by_ref["anthropic:claude-opus-5-5"]["available"] is False
        assert by_ref["anthropic:claude-opus-5-5"]["price"]["output"] > 0
        assert set(by_ref["anthropic:claude-opus-5-5"]) == {
            "ref",
            "provider",
            "model",
            "label",
            "default_profile",
            "context_window",
            "input_cap",
            "max_output",
            "native_tools",
            "paid",
            "price",
            "available",
        }

        probed = client.get("/api/agent/health", params={"probe": "true"})
        assert probed.status_code == 200
        assert len(seen) > at_startup
        assert {(r.url.host, r.url.port) for r in seen} == {("127.0.0.1", 11434)}


def test_health_reports_missing_git_and_tex_as_warnings(
    agent_client: AgentClient, make_settings: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = make_settings()
    compiler = FakeTreeCompiler(ProjectStore(DataLayout(settings.data_dir)), unavailable=True)
    with monkeypatch.context() as patch:
        patch.setattr(GitShadowHistory, "detect", classmethod(lambda cls, *a, **k: None))
        client = agent_client(slow_model(), settings=settings, tree_compiler=compiler)
    with client:
        report = client.get("/api/agent/health").json()
        assert report["ok"] is True
        codes = [issue["code"] for issue in report["issues"]]
        assert codes == ["git_missing", "tex_missing"]
        assert all(issue["message"] for issue in report["issues"])
    with agent_client(slow_model()) as client:
        assert client.get("/api/agent/health").json()["issues"] == []


def test_the_served_app_has_the_agent_routes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRISMTEX_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("PRISMTEX_OLLAMA_URL", "not a url")  # nothing to contact, ever
    served: list[Any] = []
    monkeypatch.setattr(cli.uvicorn, "run", lambda app, **kwargs: served.append((app, kwargs)))
    assert cli.main(["serve"]) == 0
    [(app, kwargs)] = served
    assert isinstance(app, FastAPI)
    assert kwargs["timeout_graceful_shutdown"] == cli.SHUTDOWN_GRACE_S
    with TestClient(app, base_url=BASE_URL) as client:
        response = client.get("/api/agent/health")
        assert response.status_code == 200
        assert response.json()["ok"] is False  # no model is configured
        assert client.get("/api/agent/models").status_code == 200
        assert client.get("/api/health").status_code == 200


def test_traces_and_threads_never_contain_api_keys(
    agent_client: AgentClient, make_settings: Any, data_dir: Path
) -> None:
    secret = "sk-ant-test-secret"
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.host == "api.anthropic.com":
            body = {
                "type": "error",
                "error": {"type": "authentication_error", "message": "invalid x-api-key"},
            }
            return httpx.Response(401, json=body)
        raise httpx.ConnectError("connection refused", request=request)

    settings = make_settings(anthropic_api_key=secret)
    registry = ProviderRegistry.from_env(
        settings, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    with agent_client(models=registry, settings=settings) as client:
        pid = testing.seed(store_of(client), "blank")
        started = start_turn(client, pid, "What does it say?")
        outcome = wait_outcome(client, pid, started["turn_id"])
        assert outcome.status == "failed"
        assert outcome.error is not None and outcome.error.code == "provider_auth"
        streamed = read_events(client, started["events_url"])
        assert any(f["event"] == "error" for f in streamed)
        traced = client.get(f"/api/projects/{pid}/turns/{started['turn_id']}?trace=true")
        bodies = [
            json.dumps([f["data"] for f in streamed]),
            traced.text,
            client.get(f"/api/projects/{pid}/threads").text,
            client.get("/api/agent/health").text,
            client.get("/api/agent/models").text,
        ]
    assert any(r.headers.get("x-api-key") == secret for r in seen)  # the key was used
    assert not any(secret in body for body in bodies)
    files = [path for path in data_dir.rglob("*") if path.is_file()]
    assert any("turns" in path.parts for path in files)
    assert any("threads" in path.parts for path in files)
    assert not [path for path in files if secret.encode() in path.read_bytes()]


# -- the error table ------------------------------------------------------------------------

AGENT_ERRORS: list[tuple[AgentError, int]] = [
    (TurnRejected("busy", "m", active_turn_id="t_1"), 409),
    (TurnRejected("project_not_found", "m", project_id="p"), 404),
    (TurnRejected("thread_not_found", "m", thread_id="th"), 404),
    (TurnRejected("invalid_request", "m", field="message"), 422),
    (TurnRejected("editor_out_of_date", "m", path="a.tex", current_version="v"), 409),
    (TurnRejected("model_unavailable", "m", env_var="ANTHROPIC_API_KEY"), 503),
    (TurnRejected("budget_exhausted", "m", spent_usd=9.5, stop_usd=9.5), 503),
    (TurnNotFound("t_1"), 404),
    (ThreadNotFound("th_1"), 404),
    (ProposalNotFound("t_1"), 404),
    (ProposalClosed("t_1", "t_2"), 410),
    (ProjectBusy("t_1"), 409),
    (AgentError("unknown_model", "m", field="model"), 422),
    (AgentError("profile_unfit", "m", field="profile"), 422),
]


@pytest.mark.parametrize(("error", "status"), AGENT_ERRORS)
def test_agent_error_statuses(error: AgentError, status: int) -> None:
    response = agent_error_response(error)
    assert response.status_code == status
    assert json.loads(bytes(response.body)) == {
        "detail": {"code": error.code, "message": error.message, **error.detail}
    }


def test_every_agent_error_code_has_a_status() -> None:
    from typing import get_args

    from prismtex.agent.errors import RejectCode

    codes = {error.code for error, _ in AGENT_ERRORS} | set(get_args(RejectCode))
    assert codes == set(AGENT_STATUS)


def test_an_unmapped_agent_code_still_answers_with_the_envelope() -> None:
    response = agent_error_response(AgentError("something_new", "Plain words.", hint=1))
    assert response.status_code == 400
    assert json.loads(bytes(response.body)) == {
        "detail": {"code": "something_new", "message": "Plain words.", "hint": 1}
    }


# -- SSE framing ----------------------------------------------------------------------------


def _envelope(seq: int, type_: str = "status") -> Envelope:
    return Envelope(1, seq, "t_1", "2026-11-25T00:00:00.000Z", type_, {"state": "working"})


@pytest.mark.anyio
async def test_sse_sends_keepalives_while_waiting_and_ends_after_the_events() -> None:
    async def events() -> AsyncIterator[Envelope]:
        yield _envelope(1)
        await asyncio.sleep(0.25)
        yield _envelope(2, "done")

    with anyio.fail_after(10):
        out = [frame async for frame in frames(events(), keepalive_s=0.05)]
    assert out[0] == _envelope(1).to_sse() and out[-1] == _envelope(2, "done").to_sse()
    assert KEEPALIVE_FRAME in out[1:-1]
    assert set(out[1:-1]) == {KEEPALIVE_FRAME}


@pytest.mark.anyio
async def test_sse_closing_the_response_stops_reading_the_events() -> None:
    closed = asyncio.Event()
    waiting = asyncio.Event()

    async def events() -> AsyncIterator[Envelope]:
        try:
            yield _envelope(1)
            waiting.set()
            await asyncio.sleep(3600)
            yield _envelope(2)
        finally:
            closed.set()

    stream = frames(events(), keepalive_s=0.05)
    with anyio.fail_after(10):
        assert await anext(stream) == _envelope(1).to_sse()
        assert await anext(stream) == KEEPALIVE_FRAME
        await waiting.wait()
        await stream.aclose()  # what a client disconnect does to the response body
        await closed.wait()


@pytest.mark.anyio
async def test_sse_cancelling_the_response_stops_reading_the_events() -> None:
    closed = asyncio.Event()

    async def events() -> AsyncIterator[Envelope]:
        try:
            yield _envelope(1)
            await asyncio.sleep(3600)
        finally:
            closed.set()

    async def consume() -> None:
        async for _ in frames(events(), keepalive_s=3600):
            pass

    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(consume)
            await asyncio.sleep(0.05)
            group.cancel_scope.cancel()
        await closed.wait()


def test_sse_route_headers(agent_client: AgentClient) -> None:
    with agent_client(FakeModel([step(say("It says Hello."))])) as client:
        pid = testing.seed(store_of(client), "blank")
        started = start_turn(client, pid, "What does it say?")
        wait_outcome(client, pid, started["turn_id"])
        response = client.get(started["events_url"])
        assert response.headers["content-type"] == "text/event-stream; charset=utf-8"
        assert response.headers["cache-control"] == "no-cache, no-transform"
        assert response.headers["x-accel-buffering"] == "no"
        assert response.text.startswith("id: 1\nevent: turn_started\ndata: {")


def test_app_state_names(agent_client: AgentClient) -> None:
    with agent_client(slow_model()) as client:
        state = app_of(client).state
        for name in ("settings", "layout", "store", "compiler", "tree_compiler", "history"):
            assert getattr(state, name) is not None
        assert state.agent.deps.projects is state.store
        assert state.agent.deps.compiler is state.tree_compiler
        assert state.agent.deps.history is state.history
        assert state.agent.deps.models is state.models


def test_openapi_lists_every_agent_route(agent_client: AgentClient) -> None:
    with agent_client(slow_model()) as client:
        schema = client.get("/api/openapi.json").json()
    routes = {
        (method.upper(), path)
        for path, operations in schema["paths"].items()
        for method in operations
    }
    project = "/api/projects/{project_id}"
    assert {
        ("GET", "/api/agent/health"),
        ("GET", "/api/agent/models"),
        ("GET", f"{project}/agent"),
        ("PATCH", f"{project}/agent/settings"),
        ("POST", f"{project}/turns"),
        ("GET", f"{project}/turns/{{turn_id}}/events"),
        ("POST", f"{project}/turns/{{turn_id}}/cancel"),
        ("GET", f"{project}/turns/{{turn_id}}"),
        ("GET", f"{project}/threads"),
        ("POST", f"{project}/threads"),
        ("GET", f"{project}/threads/{{thread_id}}"),
        ("PATCH", f"{project}/threads/{{thread_id}}"),
        ("DELETE", f"{project}/threads/{{thread_id}}"),
        ("GET", f"{project}/proposals/{{proposal_id}}"),
        ("POST", f"{project}/proposals/{{proposal_id}}/resolve"),
    } <= routes
    for name in ("TurnBody", "ResolveBody", "ProposalView", "TurnView", "HealthReport"):
        assert name in schema["components"]["schemas"]
