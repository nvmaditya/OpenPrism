"""Read models of Project state for the GET routes (agent design §2.2 `reader`, §10.3).

`AgentReader` has no behaviour of its own: it deserializes the versioned JSON
the engine writes under `state/<project_id>/` (the `active_turn` marker, Turn
manifests and Traces, Proposals, Threads) and lists the models. The records
here carry the fields of their JSON shapes in §10.3; `proposal_view` is the
Proposal as the `proposal` event and `GET .../agent` show it, without
`new_text` and cut at 256 KiB.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from prismtex.agent.errors import TurnNotFound
from prismtex.agent.events import Envelope
from prismtex.agent.proposals import Proposal, ProposalDesk
from prismtex.agent.providers import ModelInfo, ModelResolver
from prismtex.agent.threads import ThreadInfo, ThreadStore, ThreadView
from prismtex.agent.trace import Manifest, TraceReader, open_trace
from prismtex.agent.types import (
    ErrorInfo,
    Outcome,
    ProfileName,
    TurnOutcome,
    TurnState,
    TurnStatus,
    Usage,
    Verdict,
)
from prismtex.layout import DataLayout
from prismtex.workspace import AgentSettings, ProjectStore

__all__ = [
    "MARKER_FILE",
    "MARKER_VERSION",
    "PROPOSAL_VIEW_BYTES",
    "ActiveTurn",
    "AgentReader",
    "AgentState",
    "TurnView",
    "outcome_from_trace",
    "proposal_view",
    "read_marker",
]

MARKER_FILE: Final = "active_turn"
MARKER_VERSION: Final = 1
PROPOSAL_VIEW_BYTES: Final = 256 * 1024


@dataclass(frozen=True)
class ActiveTurn:
    """The Project's running Turn: `{"turn_id", "thread_id", "state"}`."""

    turn_id: str
    thread_id: str
    state: TurnState

    def to_dict(self) -> dict[str, Any]:
        return {"turn_id": self.turn_id, "thread_id": self.thread_id, "state": self.state}


@dataclass(frozen=True)
class AgentState:
    """`GET /api/projects/{id}/agent`: the active Turn, the open Proposal, the settings."""

    active_turn: ActiveTurn | None
    open_proposal: Proposal | None
    settings: AgentSettings

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_turn": self.active_turn.to_dict() if self.active_turn is not None else None,
            "open_proposal": (
                proposal_view(self.open_proposal) if self.open_proposal is not None else None
            ),
            "settings": self.settings.to_dict(),
        }


@dataclass(frozen=True)
class TurnView:
    """`GET .../turns/{turn_id}`; `events` (public and internal) only when asked for."""

    turn_id: str
    thread_id: str
    state: TurnState
    status: TurnStatus | None
    outcome: Outcome | None
    verdict: Verdict | None
    summary: str | None
    reply: str
    model: str
    profile: ProfileName
    started_at: str
    finished_at: str | None
    usage: Usage
    proposal_id: str | None
    error: ErrorInfo | None
    events: tuple[Mapping[str, Any], ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "turn_id": self.turn_id,
            "thread_id": self.thread_id,
            "state": self.state,
            "status": self.status,
            "outcome": self.outcome,
            "verdict": self.verdict,
            "summary": self.summary,
            "reply": self.reply,
            "model": self.model,
            "profile": self.profile,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "usage": _usage_json(self.usage),
            "proposal_id": self.proposal_id,
            "error": (
                None
                if self.error is None
                else {
                    "code": self.error.code,
                    "message": self.error.message,
                    "retryable": self.error.retryable,
                }
            ),
        }
        if self.events is not None:
            body["events"] = [dict(event) for event in self.events]
        return body


class AgentReader:
    """Reads what the engine wrote; deliberately shallow (agent design §2.2 `reader`)."""

    def __init__(
        self,
        data_dir: Path,
        projects: ProjectStore,
        threads: ThreadStore,
        desk: ProposalDesk,
        models: ModelResolver,
    ) -> None:
        self._data_dir = Path(data_dir)
        self._layout = DataLayout(data_dir)
        self._projects = projects
        self._threads = threads
        self._desk = desk
        self._models = models

    def state(self, project_id: str) -> AgentState:
        """The active Turn, the open Proposal and the agent settings; ProjectNotFound."""
        settings = self._projects.settings(project_id)
        return AgentState(
            active_turn=self._active(project_id),
            open_proposal=self._desk.open_proposal(project_id),
            settings=settings.agent,
        )

    def proposal(self, project_id: str, proposal_id: str) -> Proposal:
        """The open Proposal with this id; ProposalNotFound or ProposalClosed."""
        return self._desk.get(project_id, proposal_id)

    def threads(self, project_id: str) -> list[ThreadInfo]:
        """The Project's Threads, most recently updated first; ProjectNotFound."""
        self._projects.get(project_id)
        return self._threads.list(project_id)

    def thread(self, project_id: str, thread_id: str) -> ThreadView:
        """One Thread with its Turns; ProjectNotFound, ThreadNotFound."""
        self._projects.get(project_id)
        return self._threads.view(project_id, thread_id)

    def turn(self, project_id: str, turn_id: str, *, trace: bool = False) -> TurnView:
        """A Turn from its manifest; with `trace`, every envelope of its Trace. TurnNotFound."""
        reader = open_trace(self._data_dir, project_id, turn_id)
        manifest = _manifest(reader, turn_id)
        envelopes = reader.envelopes(internal=trace)
        return TurnView(
            turn_id=manifest.turn_id,
            thread_id=manifest.thread_id,
            state=manifest.state,
            status=manifest.status,
            outcome=manifest.outcome,
            verdict=manifest.verdict,
            summary=manifest.summary,
            reply=_reply(envelopes),
            model=manifest.model,
            profile=manifest.profile,
            started_at=manifest.started_at,
            finished_at=manifest.finished_at,
            usage=manifest.usage,
            proposal_id=manifest.proposal_id,
            error=manifest.error,
            events=tuple(_envelope_json(env) for env in envelopes) if trace else None,
        )

    def models(self) -> list[ModelInfo]:
        """Every model the resolver can serve; makes no network request."""
        return list(self._models.catalog())

    def _active(self, project_id: str) -> ActiveTurn | None:
        marker = read_marker(self._layout.state(project_id) / MARKER_FILE)
        if marker is None:
            return None
        turn_id, thread_id = marker["turn_id"], marker["thread_id"]
        state: TurnState = "accepted"
        try:
            state = open_trace(self._data_dir, project_id, turn_id).manifest().state
        except (TurnNotFound, OSError, ValueError):
            pass
        return ActiveTurn(turn_id, thread_id, state)


def read_marker(path: Path) -> dict[str, str] | None:
    """The `active_turn` marker's string fields, or None when there is no valid marker."""
    try:
        data = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("v") != MARKER_VERSION:
        return None
    fields: dict[str, str] = {}
    for key, value in data.items():
        if isinstance(key, str) and isinstance(value, str):
            fields[key] = value
    if "turn_id" not in fields or "thread_id" not in fields:
        return None
    return fields


def outcome_from_trace(reader: TraceReader, desk: ProposalDesk, project_id: str) -> TurnOutcome:
    """The TurnOutcome of a finished Turn, rebuilt from its manifest and its `done` event.

    `proposal` is the Proposal only while it is still the open one; a
    Proposal that was resolved or superseded since is None.
    """
    manifest = _manifest(reader, None)
    envelopes = reader.envelopes()
    proposal: Proposal | None = None
    if manifest.proposal_id is not None:
        current = desk.open_proposal(project_id)
        if current is not None and current.id == manifest.proposal_id:
            proposal = current
    return TurnOutcome(
        turn_id=manifest.turn_id,
        thread_id=manifest.thread_id,
        status=manifest.status or "interrupted",
        outcome=manifest.outcome or "nothing",
        verdict=manifest.verdict or "no_change",
        summary=manifest.summary or "",
        reply=_reply(envelopes),
        proposal=proposal,
        usage=manifest.usage,
        error=manifest.error,
    )


def proposal_view(proposal: Proposal, *, cap_bytes: int = PROPOSAL_VIEW_BYTES) -> dict[str, Any]:
    """The Proposal view of agent design §10.3: no `new_text`, at most `cap_bytes` of JSON.

    When the view is too large, the lines of the last Hunks are emptied, then
    the last Hunks are left out, until it fits; `truncated` says so.
    """
    full = proposal.to_dict()
    files: list[dict[str, Any]] = []
    for change in full["files"]:
        files.append(
            {
                "path": change["path"],
                "op": change["op"],
                "base_version": change["base_version"],
                "base_source": change["base_source"],
                "added": change["added"],
                "removed": change["removed"],
                "hunks": [
                    {
                        "id": hunk["id"],
                        "old_start": hunk["old_start"],
                        "old_lines": hunk["old_lines"],
                        "new_lines": hunk["new_lines"],
                        "origin": hunk["origin"],
                    }
                    for hunk in change["hunks"]
                ],
            }
        )
    view: dict[str, Any] = {
        "id": full["id"],
        "thread_id": full["thread_id"],
        "turn_ids": full["turn_ids"],
        "supersedes": full["supersedes"],
        "model": full["model"],
        "profile": full["profile"],
        "created_at": full["created_at"],
        "files": files,
        "notes": full["notes"],
        "verification": full["verification"],
        "undecided": full["undecided"],
        "auto_accept_eligible": full["auto_accept_eligible"],
        "truncated": False,
    }
    size = _size(view)
    if size <= cap_bytes:
        return view
    view["truncated"] = True
    hunks = [hunk for change in files for hunk in change["hunks"]]
    for hunk in reversed(hunks):
        if size <= cap_bytes:
            return view
        before = _size(hunk)
        hunk["old_lines"], hunk["new_lines"] = [], []
        size -= before - _size(hunk)
    for change in reversed(files):
        while change["hunks"] and size > cap_bytes:
            size -= _size(change["hunks"].pop()) + 1
    return view


def _size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _manifest(reader: TraceReader, turn_id: str | None) -> Manifest:
    try:
        return reader.manifest()
    except (OSError, ValueError):
        raise TurnNotFound(turn_id or "") from None


def _reply(envelopes: Sequence[Envelope]) -> str:
    for env in reversed(envelopes):
        if env.type == "done" and not env.internal:
            reply = env.data.get("reply")
            return reply if isinstance(reply, str) else ""
    return ""


def _envelope_json(env: Envelope) -> dict[str, Any]:
    data = json.loads(env.to_json())
    assert isinstance(data, dict)
    return data


def _usage_json(usage: Usage) -> dict[str, Any]:
    return {
        "steps": usage.steps,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cache_read_tokens": usage.cache_read_tokens,
        "cache_write_tokens": usage.cache_write_tokens,
        "cost_usd": usage.cost_usd,
        "estimated": usage.estimated,
    }
