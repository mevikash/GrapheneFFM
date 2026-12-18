"""LLM-driven defect triage, structure building and MACE simulation with an integrity ledger."""

from .ledger import SimulationLedger, check_claims, derive_cutoff
from .loop import make_client, run_agent
from .perception import FrameGeometry
from .report import render_html
from .session import TOOL_SPECS, AgentSession
from .simulation import active_backend, describe_backend, mace_status, surrogate_description
from .structures import ParameterRejected

__all__ = [
    "AgentSession",
    "FrameGeometry",
    "ParameterRejected",
    "SimulationLedger",
    "TOOL_SPECS",
    "active_backend",
    "check_claims",
    "derive_cutoff",
    "describe_backend",
    "mace_status",
    "make_client",
    "render_html",
    "run_agent",
    "surrogate_description",
]
