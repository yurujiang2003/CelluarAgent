"""CWB baseline agents built on top of AgentLab."""

from cwb.agentlab.agents.minimal_agent import (
    CWBRawBidSmokeAgentArgs,
    CWBMinimalGroundedAgentArgs,
)
from cwb.agentlab.agents.iccl_agent import CWBContextualGroundedAgentArgs
from cwb.agentlab.agents.ovoskill_agent import CWBOvOSkillAgentArgs

__all__ = [
    "CWBRawBidSmokeAgentArgs",
    "CWBMinimalGroundedAgentArgs",
    "CWBContextualGroundedAgentArgs",
    "CWBOvOSkillAgentArgs",
]
