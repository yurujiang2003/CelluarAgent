"""CWB baseline agents built on top of AgentLab."""

from cwb.agentlab.agents.minimal_agent import (
    CWBRawBidSmokeAgentArgs,
    CWBMinimalGroundedAgentArgs,
)
from cwb.agentlab.agents.iccl_agent import CWBContextualGroundedAgentArgs
from cwb.agentlab.agents.rag_agent import CWBRAGAgentArgs

__all__ = [
    "CWBRawBidSmokeAgentArgs",
    "CWBMinimalGroundedAgentArgs",
    "CWBContextualGroundedAgentArgs",
    "CWBRAGAgentArgs",
]
