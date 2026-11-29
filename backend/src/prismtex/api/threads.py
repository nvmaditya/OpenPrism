"""Threads: list, create, view, rename and delete (agent design §10.2).

A Thread is the conversation its Turns belong to. A Turn started with
`thread_id` null opens a new one, so creating a Thread first is optional.
"""

from __future__ import annotations

from fastapi import APIRouter, Response
from starlette.concurrency import run_in_threadpool

from prismtex.agent.threads import ThreadInfo
from prismtex.api import agent_shapes as shapes
from prismtex.api.deps import AgentDep
from prismtex.errors import InvalidRequest

router = APIRouter(prefix="/api/projects/{project_id}/threads", tags=["agent"])


def _info(info: ThreadInfo) -> shapes.ThreadInfo:
    return shapes.ThreadInfo.model_validate(info.to_dict())


@router.get("")
async def list_threads(project_id: str, agent: AgentDep) -> shapes.ThreadList:
    """The Project's Threads, most recently updated first."""
    infos = await run_in_threadpool(agent.reader.threads, project_id)
    return shapes.ThreadList(threads=[_info(info) for info in infos])


@router.post("", status_code=201)
async def create_thread(
    project_id: str, agent: AgentDep, body: shapes.ThreadCreate | None = None
) -> shapes.ThreadInfo:
    """A new, empty Thread; without a title it shows its first request."""
    title = body.title if body is not None else None
    try:
        info = await run_in_threadpool(agent.threads.create, project_id, title)
    except ValueError as exc:
        raise InvalidRequest(str(exc), field="title") from exc
    return _info(info)


@router.get("/{thread_id}")
async def get_thread(project_id: str, thread_id: str, agent: AgentDep) -> shapes.ThreadView:
    """One Thread with its Turns, oldest first."""
    view = await run_in_threadpool(agent.reader.thread, project_id, thread_id)
    return shapes.ThreadView.model_validate(view.to_dict())


@router.patch("/{thread_id}")
async def rename_thread(
    project_id: str, thread_id: str, body: shapes.ThreadRename, agent: AgentDep
) -> shapes.ThreadInfo:
    try:
        info = await run_in_threadpool(agent.threads.rename, project_id, thread_id, body.title)
    except ValueError as exc:
        raise InvalidRequest(str(exc), field="title") from exc
    return _info(info)


@router.delete("/{thread_id}", status_code=204)
async def delete_thread(project_id: str, thread_id: str, agent: AgentDep) -> Response:
    """Delete a Thread; 409 `project_busy` while one of its Turns is active.

    This runs on the event loop, where Turns start, so no Turn of the Thread
    can start between the busy check and the delete.
    """
    agent.threads.delete(project_id, thread_id)
    return Response(status_code=204)
