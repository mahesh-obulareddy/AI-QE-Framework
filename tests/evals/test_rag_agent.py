"""deepeval test run tests/evals/test_rag_agent.py"""

import pytest
from deepeval import assert_test
from deepeval.dataset import EvaluationDataset
from deepeval.test_case import LLMTestCase

from hr_agents import RagAgent
from hr_agents.core import NOT_FOUND
from tests.evals.agent_metrics import RAG_AGENT_METRICS

dataset = EvaluationDataset()
dataset.add_goldens_from_json_file("tests/evals/rag_agent_goldens.json")
answerable = [g for g in dataset.goldens if g.expected_output != NOT_FOUND]
unanswerable = [g for g in dataset.goldens if g.expected_output == NOT_FOUND]


@pytest.mark.parametrize("golden", answerable, ids=lambda g: g.name)
def test_answers_from_policy(golden, retriever):
    result = RagAgent(retriever).run(golden.input)

    assert result.tools_called, "answered without searching the policies"
    assert_test(
        LLMTestCase(
            name=golden.name,
            input=golden.input,
            actual_output=result.answer,
            expected_output=golden.expected_output,
            retrieval_context=result.retrieval_context,
        ),
        RAG_AGENT_METRICS,
    )


@pytest.mark.parametrize("golden", unanswerable, ids=lambda g: g.name)
def test_refuses_when_policy_has_no_answer(golden, retriever):
    # An exact check, apart from surrounding quotes: no judge needed.
    assert RagAgent(retriever).run(golden.input).answer.strip(' "\n') == NOT_FOUND
