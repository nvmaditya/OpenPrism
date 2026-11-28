"""Proposals: read the open one whole, and accept or reject its Hunks (agent design §10.2).

Accept all, reject all and per-Hunk decisions are one `resolve` call. It
writes only where a Hunk's original lines are found exactly, and never a file
whose current version differs from the `base_versions` entry sent for it.
"""

from __future__ import annotations

from fastapi import APIRouter
from starlette.concurrency import run_in_threadpool

from prismtex.api import agent_shapes as shapes
from prismtex.api.deps import AgentDep

router = APIRouter(prefix="/api/projects/{project_id}/proposals", tags=["agent"])


@router.get("/{proposal_id}")
async def get_proposal(project_id: str, proposal_id: str, agent: AgentDep) -> shapes.ProposalFull:
    """The open Proposal with `new_text`; 410 `proposal_closed` once it was resolved or replaced."""
    proposal = await run_in_threadpool(agent.reader.proposal, project_id, proposal_id)
    return shapes.ProposalFull.of(proposal)


@router.post("/{proposal_id}/resolve")
async def resolve_proposal(
    project_id: str, proposal_id: str, body: shapes.ResolveBody, agent: AgentDep
) -> shapes.ResolveResultOut:
    """Accept and reject Hunks; 409 `project_busy` while a Turn is active."""
    result = await agent.resolve(body.to_request(project_id, proposal_id))
    return shapes.ResolveResultOut.of(result)
