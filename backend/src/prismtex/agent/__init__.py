"""The writing agent: Turns, Proposals and the Profiles that drive them.

The API layer and the eval harness import only these names, plus the modules
`prismtex.agent.testing` and `prismtex.agent.providers.fake` (agent design
§2.1). The engine's names load on first use, so a platform module that needs
only the value types (History needs `FileState`) does not import the engine.

See docs/design/2026-11-24-agent-design.md.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from prismtex.agent.errors import (
    AgentError,
    ProjectBusy,
    ProposalClosed,
    ProposalNotFound,
    TurnNotFound,
    TurnRejected,
)
from prismtex.agent.types import (
    EditorContext,
    ErrorInfo,
    FileState,
    Intent,
    Outcome,
    ProfileName,
    ResolveRequest,
    ResolveResult,
    Selection,
    StaleHunk,
    TurnOutcome,
    TurnRequest,
    TurnStatus,
    Usage,
    Verdict,
)

if TYPE_CHECKING:
    from prismtex.agent.engine import Agent, AgentConfig, AgentDeps, TurnHandle, build_agent

__all__ = [
    "ProfileName",
    "Intent",
    "TurnStatus",
    "Outcome",
    "Verdict",
    "Selection",
    "EditorContext",
    "TurnRequest",
    "ResolveRequest",
    "Usage",
    "ErrorInfo",
    "TurnOutcome",
    "StaleHunk",
    "FileState",
    "ResolveResult",
    "Agent",
    "TurnHandle",
    "build_agent",
    "AgentConfig",
    "AgentDeps",
    "AgentError",
    "TurnRejected",
    "TurnNotFound",
    "ProposalNotFound",
    "ProposalClosed",
    "ProjectBusy",
]

_ENGINE_NAMES = frozenset({"Agent", "TurnHandle", "build_agent", "AgentConfig", "AgentDeps"})


def __getattr__(name: str) -> Any:
    if name in _ENGINE_NAMES:
        value = getattr(importlib.import_module("prismtex.agent.engine"), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
