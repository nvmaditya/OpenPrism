"""The agent's public surface is exactly the design's list (agent design §2.1)."""

from __future__ import annotations

import os
import subprocess
import sys

import prismtex.agent as agent_package
from prismtex.agent import engine, errors, types

DESIGN_NAMES = (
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
)


def test_public_surface_reexports_exactly_the_design_names() -> None:
    assert sorted(agent_package.__all__) == sorted(DESIGN_NAMES)
    assert len(agent_package.__all__) == len(set(agent_package.__all__))
    for name in DESIGN_NAMES:
        exported = getattr(agent_package, name)
        home = next(m for m in (engine, errors, types) if hasattr(m, name))
        assert exported is getattr(home, name), name
    for subclass in ("TurnRejected", "TurnNotFound", "ProposalNotFound", "ProposalClosed"):
        assert issubclass(getattr(agent_package, subclass), errors.AgentError)


def test_platform_modules_import_the_value_types_without_the_engine() -> None:
    # History needs FileState from the agent; importing it first must not start an
    # import cycle through the engine, which imports History.
    code = (
        "import sys; import prismtex.history; "
        "assert 'prismtex.agent.engine' not in sys.modules; "
        "import prismtex.agent; prismtex.agent.Agent; from prismtex.agent import testing"
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr
