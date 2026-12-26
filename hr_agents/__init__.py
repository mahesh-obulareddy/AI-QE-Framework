"""Three testable HR assistants that share one interface.

    HRChatbot  multi-turn chat with memory; always searches the policies first
    RagAgent   the model decides when, what and how often to search
    HRAgent    takes actions with tools (leave, notice periods, HR tickets)

Every one exposes ``run(message, history) -> AgentResult``.
"""

from hr_agents.chatbot import HRChatbot
from hr_agents.core import AgentResult, Conversation
from hr_agents.hr_agent import HRAgent
from hr_agents.hr_store import HRStore
from hr_agents.rag_agent import RagAgent

__all__ = ["AgentResult", "Conversation", "HRAgent", "HRChatbot", "HRStore", "RagAgent"]
