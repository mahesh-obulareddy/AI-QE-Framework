"""Pieces shared by all three assistants."""

import os
from dataclasses import dataclass, field
from typing import Any, Protocol

from langchain.agents import create_agent
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langgraph.errors import GraphRecursionError

# Same wording as hr_rag_chatbot.py, so refusals can be checked exactly.
NOT_FOUND = "I cannot find this in the HR policy."
GAVE_UP = "I could not finish that request. Please rephrase it or contact HR."

# Each tool round is two graph steps (model, then tools), so this allows about 7 rounds.
MAX_STEPS = 15


@dataclass
class ToolUse:
    name: str
    args: dict[str, Any]
    output: str


@dataclass
class AgentResult:
    """One reply, plus everything DeepEval needs to score it."""

    answer: str
    documents: list[Document] = field(default_factory=list)
    tools_called: list[ToolUse] = field(default_factory=list)

    @property
    def retrieval_context(self) -> list[str]:
        return [doc.page_content for doc in self.documents]


class Assistant(Protocol):
    def run(self, message: str, history: list[BaseMessage] | None = None) -> AgentResult: ...


class Conversation:
    """Keeps the message history for one user talking to one assistant."""

    def __init__(self, assistant: Assistant):
        self.assistant = assistant
        self.history: list[BaseMessage] = []

    def send(self, message: str) -> AgentResult:
        result = self.assistant.run(message, self.history)
        self.history += [HumanMessage(message), AIMessage(result.answer)]
        return result


def default_llm(model: str | None = None) -> BaseChatModel:
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=model or os.getenv("OLLAMA_MODEL", "llama3.1"),
        temperature=0,
        # Ollama silently drops the start of prompts longer than its default
        # window, which would lose the system prompt once chunks are added.
        num_ctx=8192,
    )


def format_docs(docs: list[Document]) -> str:
    return "\n\n---\n\n".join(
        f"[Source: {os.path.basename(str(d.metadata.get('source', 'Unknown')))}]\n{d.page_content}"
        for d in docs
    )


def make_policy_search_tool(retriever: Any) -> BaseTool:
    """Wrap a retriever as a tool. The raw documents travel in the tool artifact."""

    @tool(response_format="content_and_artifact")
    def search_hr_policy(query: str) -> tuple[str, list[Document]]:
        """Search the company's HR policy documents.

        Search for one topic at a time, in a short query that keeps the user's own key words.
        """
        docs = retriever.invoke(query)
        return format_docs(docs) or "No matching policy text found.", docs

    return search_hr_policy


def run_tool_agent(
    llm: BaseChatModel,
    tools: list[BaseTool],
    system_prompt: str,
    message: str,
    history: list[BaseMessage] | None,
) -> AgentResult:
    """Run a tool-calling loop and record every tool call and retrieved document."""
    start = [*(history or []), HumanMessage(message)]
    agent = create_agent(llm, tools, system_prompt=system_prompt)
    messages: list[BaseMessage] = start
    finished = True
    try:
        for state in agent.stream(
            {"messages": start}, {"recursion_limit": MAX_STEPS}, stream_mode="values"
        ):
            messages = state["messages"]
    except GraphRecursionError:
        finished = False

    new = messages[len(start):]
    replies = {m.tool_call_id: m for m in new if isinstance(m, ToolMessage)}
    result = AgentResult(answer=str(new[-1].text) if finished and new else GAVE_UP)
    seen: set[str] = set()
    for msg in new:
        for call in getattr(msg, "tool_calls", []):
            reply = replies.get(call["id"])
            result.tools_called.append(
                ToolUse(call["name"], call["args"], str(reply.text) if reply else "")
            )
            for doc in (reply.artifact if reply else None) or []:
                if doc.page_content not in seen:  # repeat searches overlap
                    seen.add(doc.page_content)
                    result.documents.append(doc)
    return result
