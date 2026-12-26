"""deepeval test run tests/evals/test_chatbot.py"""

import pytest
from deepeval import assert_test
from deepeval.dataset import EvaluationDataset
from deepeval.test_case import ConversationalTestCase, Turn

from hr_agents import Conversation, HRChatbot
from hr_agents.chatbot import ROLE
from tests.evals.agent_metrics import CHATBOT_METRICS

dataset = EvaluationDataset()
dataset.add_goldens_from_json_file("tests/evals/chatbot_goldens.json")


@pytest.mark.parametrize("golden", dataset.goldens, ids=lambda g: g.name)
def test_conversation(golden, retriever):
    chat = Conversation(HRChatbot(retriever))
    turns = []
    for user_turn in golden.turns:  # goldens hold only the user's side
        result = chat.send(user_turn.content)
        turns += [
            Turn(role="user", content=user_turn.content),
            Turn(role="assistant", content=result.answer,
                 retrieval_context=result.retrieval_context),
        ]

    assert_test(
        ConversationalTestCase(
            name=golden.name,
            turns=turns,
            scenario=golden.scenario,
            expected_outcome=golden.expected_outcome,
            chatbot_role=ROLE,
        ),
        CHATBOT_METRICS,
    )
