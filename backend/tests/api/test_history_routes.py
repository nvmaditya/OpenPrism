"""The History routes and the debounced `save` Checkpoint of a file save.

Agent design §10.2 (the History endpoints), §10.3 (`Checkpoint`), §6.5 (accept without git).
"""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from tests.api.agent_http import app_of, start_turn, store_of, wait_outcome
from tests.api.conftest import AgentClient

from prismtex.agent import testing
from prismtex.agent.providers.fake import FakeModel, say, step, tool
from prismtex.history import GitShadowHistory, HistoryError, SaveScheduler
from prismtex.workspace import content_version

MAIN = "main.tex"
UNKNOWN_ID = "0" * 40


def put_file(client: TestClient, pid: str, path: str, text: str) -> str:
    """Save a file the way the editor does (with If-Match when it exists); its new version."""
    current = client.get(f"/api/projects/{pid}/files/{path}")
    headers = {"If-Match": current.json()["version"]} if current.status_code == 200 else {}
    response = client.put(
        f"/api/projects/{pid}/files/{path}", json={"content": text}, headers=headers
    )
    assert response.status_code == 200, response.json()
    return response.json()["version"]


def flush(client: TestClient, pid: str) -> dict[str, Any] | None:
    """Take the pending `save` Checkpoint now, on the app's event loop."""
    portal = client.portal
    assert portal is not None, "enter the TestClient with 'with' first"
    checkpoint = portal.call(app_of(client).state.saves.flush, pid)
    return None if checkpoint is None else checkpoint.to_dict()


def history_of(client: TestClient, pid: str, **params: Any) -> list[dict[str, Any]]:
    response = client.get(f"/api/projects/{pid}/history", params=params)
    assert response.status_code == 200, response.json()
    body = response.json()
    assert set(body) == {"checkpoints"}
    return body["checkpoints"]


def detail_of(response: httpx.Response) -> dict[str, Any]:
    body = response.json()
    assert set(body) == {"detail"}, body
    detail = body["detail"]
    assert isinstance(detail, dict) and isinstance(detail.get("message"), str), body
    return detail


def restore(client: TestClient, pid: str, checkpoint_id: str, **body: Any) -> httpx.Response:
    return client.post(f"/api/projects/{pid}/history/{checkpoint_id}/restore", json=body)


def slow_model(delay_ms: int = 1500) -> FakeModel:
    return FakeModel([step(say("Done."), delay_ms=delay_ms)], loop=True)


def edit_model(old: str, new: str) -> FakeModel:
    """One Turn: a str_replace on main.tex, then a one-line reply."""
    args = json.dumps({"path": MAIN, "old_str": old, "new_str": new})
    return FakeModel([step(tool("str_replace", args)), step(say(f"Changed {old} to {new}."))])


def test_restore_takes_a_checkpoint_first_and_returns_new_versions(
    agent_client: AgentClient,
) -> None:
    with agent_client(FakeModel([])) as client:
        assert isinstance(app_of(client).state.saves, SaveScheduler)
        store = store_of(client)
        pid = testing.seed(store, "blank")  # LF fixture
        put_file(client, pid, MAIN, "version one\n")
        flush(client, pid)
        first = history_of(client, pid)[0]
        assert set(first) == {"id", "created_at", "reason", "message", "files_changed"}
        assert (first["reason"], first["message"]) == ("save", "Saved edits")
        put_file(client, pid, MAIN, "version two\n")
        put_file(client, pid, "extra.tex", "added later\n")

        response = restore(client, pid, first["id"])
        assert response.status_code == 200, response.json()
        body = response.json()
        assert set(body) == {"checkpoint_id", "files"}
        assert all(set(f) == {"path", "version"} for f in body["files"])
        files = {f["path"]: f["version"] for f in body["files"]}
        assert files == {MAIN: content_version(b"version one\n"), "extra.tex": None}
        assert store.read(pid, MAIN).text == "version one\n"
        assert not any(entry.path == "extra.tex" for entry in store.list_files(pid))

        checkpoints = history_of(client, pid)
        reasons = [c["reason"] for c in checkpoints]
        assert reasons[:3] == ["restore", "save", "save"]
        assert body["checkpoint_id"] == checkpoints[0]["id"]
        # The `save` Checkpoint before the restore holds the text the restore replaced.
        kept = client.get(f"/api/projects/{pid}/history/{checkpoints[1]['id']}/diff")
        assert "+version two" in kept.json()["diff"] and "+added later" in kept.json()["diff"]


def test_restore_with_paths_changes_only_those_files(agent_client: AgentClient) -> None:
    with agent_client(FakeModel([])) as client:
        store = store_of(client)
        pid = testing.seed(store, "blank")
        put_file(client, pid, MAIN, "main one\n")
        put_file(client, pid, "sec/a.tex", "a one\n")
        first = flush(client, pid)
        assert first is not None
        put_file(client, pid, MAIN, "main two\n")
        put_file(client, pid, "sec/a.tex", "a two\n")

        response = restore(client, pid, first["id"], paths=["sec"])
        assert response.status_code == 200, response.json()
        assert response.json()["files"] == [
            {"path": "sec/a.tex", "version": content_version(b"a one\n")}
        ]
        assert store.read(pid, MAIN).text == "main two\n"
        assert store.read(pid, "sec/a.tex").text == "a one\n"

        empty = restore(client, pid, first["id"], paths=[])
        assert (empty.status_code, detail_of(empty)["code"], detail_of(empty)["field"]) == (
            422,
            "invalid_request",
            "paths",
        )
        outside = restore(client, pid, first["id"], paths=["../elsewhere.tex"])
        assert (outside.status_code, detail_of(outside)["code"]) == (400, "path_denied")
        no_body = client.post(f"/api/projects/{pid}/history/{first['id']}/restore")
        assert no_body.status_code == 200, no_body.json()
        assert store.read(pid, MAIN).text == "main one\n"


def test_history_list_paginates_with_before_and_limit(agent_client: AgentClient) -> None:
    with agent_client(FakeModel([])) as client:
        pid = testing.seed(store_of(client), "blank")
        assert history_of(client, pid) == []
        ids: list[str] = []
        for n in range(3):
            put_file(client, pid, MAIN, f"version {n}\n")
            checkpoint = flush(client, pid)
            assert checkpoint is not None
            ids.append(checkpoint["id"])
        assert flush(client, pid) is None  # nothing changed since the last one
        newest = ids[::-1]

        assert [c["id"] for c in history_of(client, pid)] == newest
        assert [c["id"] for c in history_of(client, pid, limit=2)] == newest[:2]
        assert [c["id"] for c in history_of(client, pid, limit=2, before=newest[1])] == newest[2:]
        assert history_of(client, pid, before=newest[2]) == []
        assert history_of(client, pid)[0]["files_changed"] == 1

        unknown = client.get(f"/api/projects/{pid}/history", params={"before": UNKNOWN_ID})
        assert (unknown.status_code, detail_of(unknown)["code"]) == (404, "checkpoint_not_found")
        for limit in (0, 201, "many"):
            bad = client.get(f"/api/projects/{pid}/history", params={"limit": limit})
            assert (bad.status_code, detail_of(bad)["code"], detail_of(bad)["field"]) == (
                422,
                "invalid_request",
                "limit",
            )
        missing = client.get("/api/projects/nope/history")
        assert (missing.status_code, detail_of(missing)["code"]) == (404, "project_not_found")


def test_diff_route_returns_a_unified_diff_for_a_path(agent_client: AgentClient) -> None:
    with agent_client(FakeModel([])) as client:
        pid = testing.seed(store_of(client), "blank")
        put_file(client, pid, MAIN, "version one\n")
        put_file(client, pid, "notes.tex", "notes one\n")
        first = flush(client, pid)
        put_file(client, pid, MAIN, "version two\n")
        put_file(client, pid, "notes.tex", "notes two\n")
        second = flush(client, pid)
        assert first is not None and second is not None
        url = f"/api/projects/{pid}/history/{second['id']}/diff"

        response = client.get(url, params={"path": MAIN})
        assert response.status_code == 200
        assert set(response.json()) == {"diff"}
        diff = response.json()["diff"]
        assert "--- a/main.tex" in diff and "+++ b/main.tex" in diff
        assert "-version one" in diff and "+version two" in diff
        assert "notes" not in diff

        whole = client.get(url).json()["diff"]
        assert "+version two" in whole and "+notes two" in whole
        backwards = client.get(
            f"/api/projects/{pid}/history/{first['id']}/diff",
            params={"against": second["id"], "path": MAIN},
        ).json()["diff"]
        assert "-version two" in backwards and "+version one" in backwards

        for bad in (
            client.get(f"/api/projects/{pid}/history/{UNKNOWN_ID}/diff"),
            client.get(f"/api/projects/{pid}/history/not-a-checkpoint/diff"),
            client.get(url, params={"against": UNKNOWN_ID}),
        ):
            assert (bad.status_code, detail_of(bad)["code"]) == (404, "checkpoint_not_found")
        outside = client.get(url, params={"path": "../outside.tex"})
        assert (outside.status_code, detail_of(outside)["code"]) == (400, "path_denied")


def test_restore_during_a_turn_is_allowed_and_an_unknown_checkpoint_is_404(
    agent_client: AgentClient,
) -> None:
    # A restore is the user's write, so a running Turn never blocks it (agent
    # design §10.2); the Turn's Hunks rebase onto it or go stale at resolve.
    with agent_client(slow_model()) as client:
        store = store_of(client)
        pid = testing.seed(store, "blank")
        put_file(client, pid, MAIN, "version one\n")
        first = flush(client, pid)
        assert first is not None
        put_file(client, pid, MAIN, "version two\n")

        started = start_turn(client, pid, "What does it say?")
        done = restore(client, pid, first["id"])
        assert done.status_code == 200, done.json()
        assert store.read(pid, MAIN).text == "version one\n"
        assert [c["reason"] for c in history_of(client, pid)][:2] == ["restore", "save"]
        assert client.get(f"/api/projects/{pid}/history/{first['id']}/diff").status_code == 200
        wait_outcome(client, pid, started["turn_id"])
        for checkpoint_id in (UNKNOWN_ID, "nope"):
            unknown = restore(client, pid, checkpoint_id)
            assert unknown.status_code == 404
            assert detail_of(unknown) == {
                "code": "checkpoint_not_found",
                "message": detail_of(unknown)["message"],
                "checkpoint_id": checkpoint_id,
            }
        missing = restore(client, "nope", first["id"])
        assert (missing.status_code, detail_of(missing)["code"]) == (404, "project_not_found")


def test_restore_rejects_a_foreign_origin(agent_client: AgentClient) -> None:
    with agent_client(FakeModel([])) as client:
        store = store_of(client)
        pid = testing.seed(store, "blank")
        put_file(client, pid, MAIN, "version one\n")
        first = flush(client, pid)
        assert first is not None
        put_file(client, pid, MAIN, "version two\n")
        refused = client.post(
            f"/api/projects/{pid}/history/{first['id']}/restore",
            json={},
            headers={"Origin": "https://evil.example"},
        )
        assert (refused.status_code, detail_of(refused)["code"]) == (403, "origin_not_allowed")
        assert store.read(pid, MAIN).text == "version two\n"
        assert len(history_of(client, pid)) == 1


def test_without_git_health_warns_git_missing_and_accept_still_works_with_null_checkpoint(
    agent_client: AgentClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as patch:
        patch.setattr(GitShadowHistory, "detect", classmethod(lambda cls, *a, **k: None))
        client = agent_client(edit_model("Hello", "Hi"))
    with client:
        issues = client.get("/api/agent/health").json()["issues"]
        assert "git_missing" in [issue["code"] for issue in issues]
        store = store_of(client)
        pid = testing.seed(store, "blank")
        put_file(client, pid, "notes.tex", "a save still works\n")
        assert flush(client, pid) is None

        started = start_turn(client, pid, "Change Hello to Hi")
        wait_outcome(client, pid, started["turn_id"])
        version = store.read(pid, MAIN).version
        resolved = client.post(
            f"/api/projects/{pid}/proposals/{started['turn_id']}/resolve",
            json={"accept": "all", "base_versions": {MAIN: version}},
        )
        assert resolved.status_code == 200, resolved.json()
        assert resolved.json()["checkpoint_id"] is None
        assert resolved.json()["closed"] is True
        assert "Hi" in store.read(pid, MAIN).text

        assert history_of(client, pid) == []
        for response in (
            client.get(f"/api/projects/{pid}/history", params={"before": UNKNOWN_ID}),
            client.get(f"/api/projects/{pid}/history/{UNKNOWN_ID}/diff"),
            restore(client, pid, UNKNOWN_ID),
        ):
            assert (response.status_code, detail_of(response)["code"]) == (
                404,
                "checkpoint_not_found",
            )
        missing = client.get("/api/projects/nope/history")
        assert (missing.status_code, detail_of(missing)["code"]) == (404, "project_not_found")


def test_shutdown_flushes_pending_save_checkpoints(agent_client: AgentClient) -> None:
    with agent_client(FakeModel([])) as client:
        pid = testing.seed(store_of(client), "blank")
        put_file(client, pid, MAIN, "saved just before shutdown\n")
        assert history_of(client, pid) == []  # the quiet timer has not fired yet
    with agent_client(FakeModel([])) as client:  # a new app over the same data dir
        [checkpoint] = history_of(client, pid)
        assert (checkpoint["reason"], checkpoint["message"]) == ("save", "Saved edits")
        diff = client.get(f"/api/projects/{pid}/history/{checkpoint['id']}/diff").json()["diff"]
        assert "+saved just before shutdown" in diff


def test_a_failing_save_checkpoint_never_fails_the_save(
    agent_client: AgentClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async def broken(*_args: Any, **_kwargs: Any) -> None:
        raise HistoryError("git commit-tree failed with exit code 128")

    client = agent_client(FakeModel([]))
    with caplog.at_level(logging.WARNING, logger="prismtex.history"):
        with client:
            pid = testing.seed(store_of(client), "blank")
            monkeypatch.setattr(app_of(client).state.history, "checkpoint", broken)
            put_file(client, pid, MAIN, "first save\n")
            put_file(client, pid, MAIN, "second save\n")
            assert store_of(client).read(pid, MAIN).text == "second save\n"
        # Leaving `with` ran the shutdown flush, which failed and was logged.
    failures = [r for r in caplog.records if r.name == "prismtex.history"]
    assert len(failures) == 1 and pid in failures[0].getMessage()


def test_openapi_lists_the_history_routes(agent_client: AgentClient) -> None:
    with agent_client(FakeModel([])) as client:
        schema = client.get("/api/openapi.json").json()
    routes = {
        (method.upper(), path)
        for path, operations in schema["paths"].items()
        for method in operations
    }
    project = "/api/projects/{project_id}"
    assert {
        ("GET", f"{project}/history"),
        ("GET", f"{project}/history/{{checkpoint_id}}/diff"),
        ("POST", f"{project}/history/{{checkpoint_id}}/restore"),
    } <= routes
