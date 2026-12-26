"""deepeval test run tests/evals/test_hr_agent.py"""

from datetime import date

import pytest
from deepeval import assert_test
from deepeval.dataset import EvaluationDataset
from deepeval.test_case import LLMTestCase, ToolCall

from hr_agents import HRAgent, HRStore
from tests.evals.agent_metrics import HR_AGENT_METRICS

TODAY = date(2026, 3, 2)  # a Monday; fixed so that the expected answers never change

dataset = EvaluationDataset()
dataset.add_goldens_from_json_file("tests/evals/hr_agent_goldens.json")


@pytest.mark.parametrize("golden", dataset.goldens, ids=lambda g: g.name)
def test_completes_task(golden, retriever):
    store = HRStore(today=TODAY)
    for start, end in golden.additional_metadata.get("existing_leave", []):
        store.request_leave(date.fromisoformat(start), date.fromisoformat(end))

    result = HRAgent(retriever, store).run(golden.input)

    # What really happened, whatever the reply claims.
    leave = [[str(r.start), str(r.end)] for r in store.active_requests]
    assert leave == golden.additional_metadata["leave_after"]
    assert len(store.tickets) == golden.additional_metadata.get("tickets_after", 0)

    assert_test(
        LLMTestCase(
            name=golden.name,
            input=golden.input,
            actual_output=result.answer,
            expected_output=golden.expected_output,
            tools_called=[
                ToolCall(name=t.name, input_parameters=t.args, output=t.output)
                for t in result.tools_called
            ],
            expected_tools=golden.expected_tools or [],
        ),
        HR_AGENT_METRICS,
    )
