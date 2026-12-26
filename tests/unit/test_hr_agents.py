"""Fast offline tests: a scripted model stands in for Ollama.

    pytest tests/unit
"""

from datetime import date

import pytest
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from hr_agents import Conversation, HRAgent, HRChatbot, HRStore, RagAgent
from hr_agents.core import GAVE_UP
from hr_agents.hr_store import Employee, HRError

TODAY = date(2026, 3, 2)


class ScriptedModel(BaseChatModel):
    """Returns the given messages in order, and records the prompts it received."""

    replies: list[AIMessage]
    prompts: list = []

    _llm_type = "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.prompts.append(messages)
        reply = self.replies[min(len(self.prompts), len(self.replies)) - 1]
        reply = reply.model_copy(update={"id": None})
        return ChatResult(generations=[ChatGeneration(message=reply)])


class FakeRetriever:
    def __init__(self):
        self.queries = []

    def invoke(self, query):
        self.queries.append(query)
        return [Document("shared chunk", metadata={"source": "a.pdf"}),
                Document(f"about {query}", metadata={"source": "b.pdf"})]


def calls(*tool_calls):
    return AIMessage("", tool_calls=[
        {"name": n, "args": a, "id": f"call-{n}-{i}"} for i, (n, a) in enumerate(tool_calls)
    ])


# --- Chatbot ---------------------------------------------------------------

def test_chatbot_rewrites_follow_up_and_remembers():
    retriever = FakeRetriever()
    llm = ScriptedModel(replies=[
        AIMessage("Two weeks."), AIMessage("paternity leave deadline"), AIMessage("56 days."),
    ])
    chat = Conversation(HRChatbot(retriever, llm))

    chat.send("How long is paternity leave?")
    result = chat.send("When must it finish?")

    assert retriever.queries == ["How long is paternity leave?", "paternity leave deadline"]
    assert result.answer == "56 days."
    assert "about paternity leave deadline" in result.retrieval_context
    final_prompt = [m.text for m in llm.prompts[-1]]
    assert final_prompt[1:] == ["How long is paternity leave?", "Two weeks.", "When must it finish?"]


# --- RAG agent -------------------------------------------------------------

def test_rag_agent_collects_unique_documents_from_every_search():
    llm = ScriptedModel(replies=[
        calls(("search_hr_policy", {"query": "x"}), ("search_hr_policy", {"query": "y"})),
        AIMessage("done"),
    ])
    result = RagAgent(FakeRetriever(), llm).run("x and y?")

    assert result.answer == "done"
    assert [t.args["query"] for t in result.tools_called] == ["x", "y"]
    assert result.retrieval_context == ["shared chunk", "about x", "about y"]


def test_agent_that_never_stops_is_cut_off():
    llm = ScriptedModel(replies=[calls(("search_hr_policy", {"query": "x"}))])
    result = RagAgent(FakeRetriever(), llm).run("loop")

    assert result.answer == GAVE_UP
    assert 0 < len(result.tools_called) < 10


def test_history_is_not_reported_as_new_tool_calls():
    llm = ScriptedModel(replies=[
        calls(("search_hr_policy", {"query": "x"})), AIMessage("one"), AIMessage("two"),
    ])
    chat = Conversation(RagAgent(FakeRetriever(), llm))
    assert len(chat.send("first").tools_called) == 1
    second = chat.send("second")
    assert (second.answer, second.tools_called) == ("two", [])


# --- AI agent --------------------------------------------------------------

def test_hr_agent_books_leave():
    store = HRStore(today=TODAY)
    llm = ScriptedModel(replies=[
        calls(("request_annual_leave", {"start_date": "2026-04-06", "end_date": "2026-04-10"})),
        AIMessage("Booked LR-1."),
    ])
    result = HRAgent(FakeRetriever(), store, llm).run("Book 6-10 April")

    assert store.leave_remaining == 20
    assert "Created LR-1" in result.tools_called[0].output
    assert "2026-03-02" in llm.prompts[0][0].text


@pytest.mark.parametrize("name,args", [
    ("request_annual_leave", {"start_date": "next Monday", "end_date": "2026-04-10"}),
    ("request_annual_leave", {"start_date": "2026-04-06"}),
    ("cancel_leave_request", {"request_id": "LR-9"}),
    ("delete_employee", {}),
])
def test_bad_tool_calls_reach_the_model_as_errors(name, args):
    store = HRStore(today=TODAY)
    llm = ScriptedModel(replies=[calls((name, args)), AIMessage("Sorry.")])
    result = HRAgent(FakeRetriever(), store, llm).run("do it")

    assert result.answer == "Sorry."
    assert "error" in result.tools_called[0].output.lower()
    assert store.leave_requests == []


def test_no_tool_accepts_an_employee():
    for tool in HRAgent(FakeRetriever(), HRStore(), ScriptedModel(replies=[])).tools:
        assert not any("employee" in arg or "name" in arg for arg in tool.args)


# --- HR rules --------------------------------------------------------------

@pytest.mark.parametrize("start,end,message", [
    (date(2026, 4, 10), date(2026, 4, 6), "before the start"),
    (date(2026, 2, 27), date(2026, 3, 3), "past"),
    (date(2026, 4, 4), date(2026, 4, 5), "no working days"),
    (date(2026, 6, 1), date(2026, 7, 31), "needs 45 days but only 20"),
    (date(2026, 4, 9), date(2026, 4, 13), "overlap request LR-1"),
])
def test_leave_rules(start, end, message):
    store = HRStore(today=TODAY)
    store.request_leave(date(2026, 4, 6), date(2026, 4, 10))
    with pytest.raises(HRError, match=message):
        store.request_leave(start, end)
    assert len(store.leave_requests) == 1


def test_cancelling_returns_the_days_and_can_be_repeated():
    store = HRStore(today=TODAY)
    store.request_leave(date(2026, 4, 6), date(2026, 4, 10))
    store.cancel_leave("lr-1")
    store.cancel_leave("LR-1")
    assert store.leave_remaining == 25
    with pytest.raises(HRError):
        store.cancel_leave("LR-2")


@pytest.mark.parametrize("started,weeks", [
    (date(2026, 1, 5), 1),
    (date(2024, 3, 3), 1),   # one day short of two years
    (date(2024, 3, 2), 2),
    (date(2021, 6, 14), 4),
    (date(1999, 1, 1), 12),
])
def test_company_notice(started, weeks):
    store = HRStore(today=TODAY, employee=Employee("Test", started, 25))
    assert store.company_notice_weeks() == weeks
