"""History: list a project's Checkpoints, diff them and restore one (agent design §10.2).

A restore takes a `save` Checkpoint of the current files first, writes the
files back through ProjectStore, then takes a `restore` Checkpoint, so
nothing on disk is lost. It is the user's write, so it is allowed while an
agent Turn runs; that Turn's Hunks rebase onto the restored text or go stale
at resolve (agent design §10.2). Without git (NullHistory) the list is empty and
every Checkpoint id is unknown (404 `checkpoint_not_found`).
"""

from __future__ import annotations

from typing import Annotated, Final

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from prismtex.api.deps import AgentDep, HistoryDep, StoreDep

router = APIRouter(prefix="/api/projects/{project_id}/history", tags=["history"])

MAX_LIST: Final = 200


class CheckpointOut(BaseModel):
    """`Checkpoint` of agent design §10.3; the Provenance fields only on an accept."""

    id: str
    created_at: str
    reason: str
    message: str
    files_changed: int
    proposal_id: str | None = None
    turn_ids: list[str] | None = None
    model: str | None = None


class CheckpointList(BaseModel):
    checkpoints: list[CheckpointOut]


class DiffOut(BaseModel):
    diff: str


class RestoreBody(BaseModel):
    """Without `paths`, every file the Checkpoint holds; with it, only these files and folders."""

    paths: list[str] | None = Field(default=None, min_length=1, max_length=1000)


class RestoredFile(BaseModel):
    """A file the restore changed; `version` is null for a file it deleted."""

    path: str
    version: str | None


class Restored(BaseModel):
    checkpoint_id: str
    files: list[RestoredFile]


@router.get("", response_model_exclude_none=True)
async def list_checkpoints(
    project_id: str,
    store: StoreDep,
    history: HistoryDep,
    limit: Annotated[int, Query(ge=1, le=MAX_LIST)] = 50,
    before: str | None = None,
) -> CheckpointList:
    """Checkpoints newest first; `before` lists the ones older than that Checkpoint."""
    await run_in_threadpool(store.get, project_id)
    checkpoints = await history.list(project_id, limit=limit, before=before)
    return CheckpointList(
        checkpoints=[CheckpointOut.model_validate(c.to_dict()) for c in checkpoints]
    )


@router.get("/{checkpoint_id}/diff")
async def diff_checkpoint(
    project_id: str,
    checkpoint_id: str,
    store: StoreDep,
    history: HistoryDep,
    against: str | None = None,
    path: str | None = None,
) -> DiffOut:
    """A unified diff from `against` (default: the Checkpoint before) to this one.

    `path` limits it to one file.
    """
    await run_in_threadpool(store.get, project_id)
    diff = await history.diff(project_id, checkpoint_id, against=against, path=path)
    return DiffOut(diff=diff)


@router.post("/{checkpoint_id}/restore")
async def restore_checkpoint(
    project_id: str,
    checkpoint_id: str,
    store: StoreDep,
    history: HistoryDep,
    agent: AgentDep,
    body: RestoreBody | None = None,
) -> Restored:
    """Bring files back to how they were at a Checkpoint, also while a Turn runs."""
    await run_in_threadpool(store.get, project_id)
    paths = body.paths if body is not None else None
    async with agent.user_write(project_id):
        result = await history.restore(project_id, checkpoint_id, paths=paths)
    return Restored(
        checkpoint_id=result.checkpoint_id,
        files=[RestoredFile(path=f.path, version=f.version) for f in result.files],
    )
