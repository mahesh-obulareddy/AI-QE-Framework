# AI-QE-Framework

Three HR assistants built to be tested, and the DeepEval suites that test them. They run
locally with Ollama and answer from the PDFs in `hr_documents/`.

| Assistant | What it does | What to test |
|---|---|---|
| **Chatbot** `hr_agents/chatbot.py` | Multi-turn chat with memory. Always searches the policies. | Memory, follow-up questions, staying in role |
| **RAG agent** `hr_agents/rag_agent.py` | Decides when, what and how often to search. | Correctness, grounding, retrieval, refusals |
| **AI agent** `hr_agents/hr_agent.py` | Takes actions: leave balance, booking, cancelling, notice period, HR tickets, policy search. | Tool choice, task completion, what really changed |
| Baseline `hr_rag_chatbot.py` | The original single-question RAG chain, with no memory. | Comparison |

The AI agent works on made-up, in-memory data (`hr_agents/hr_store.py`). It never touches a real
HR system, and each conversation starts fresh.

## Setup

Python 3.11 or 3.12, and [Ollama](https://ollama.com/download).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull llama3.1      # the assistants
ollama pull qwen2.5:7b    # the judge that scores them
```

## Try them

```bash
python app.py                    # web UI at http://localhost:8000, with an assistant picker
python -m hr_agents chatbot      # or in the terminal: chatbot, rag or agent
```

After changing the PDFs, delete `chroma_db/` so the index is rebuilt.

## Test them

```bash
pytest tests/unit                                # seconds; no model needed

deepeval test run tests/evals/test_chatbot.py    # these need Ollama running
deepeval test run tests/evals/test_rag_agent.py
deepeval test run tests/evals/test_hr_agent.py
deepeval test run tests/evals/test_hr_rag_chatbot.py   # original suite
```

Add `-k book_leave` to run one case. Test cases are in `tests/evals/*_goldens.json`; metrics and
thresholds are in `tests/evals/agent_metrics.py`.

| Variable | Default | Used for |
|---|---|---|
| `OLLAMA_MODEL` | `llama3.1` | The model being tested. The AI and RAG agents need one that supports tools. |
| `JUDGE_MODEL` | `qwen2.5:7b` | The model that scores answers. Keep it different from `OLLAMA_MODEL`. |

### Use one from your own test

```python
from hr_agents import Conversation, RagAgent
from hr_rag_chatbot import build_rag_chain

_, retriever = build_rag_chain()
result = Conversation(RagAgent(retriever)).send("How long is paternity leave?")

result.answer              # DeepEval actual_output
result.retrieval_context   # DeepEval retrieval_context
result.tools_called        # name, args and output of each call
```

## Known limits

- The original suite uses the same model as chatbot and judge, and its prompt contains the answers
  to two of its nine questions, so its scores look better than they should.
- The new test cases are a small hand-written starting set based on the policy text.
- The PDFs are templates with gaps such as `[insert number]`. Assistants should say the value is
  not stated.
- There is no login. The AI agent always acts as one demo employee.
