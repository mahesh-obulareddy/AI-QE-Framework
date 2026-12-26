"""DeepEval metrics for the chatbot, RAG agent and AI agent suites.

The judge should be a different model from the one being tested, because a model
is a poor judge of its own mistakes. Change it with the JUDGE_MODEL variable.
"""

import os

from dotenv import load_dotenv

load_dotenv()

from deepeval.metrics import (
    ConversationalGEval,
    ConversationCompletenessMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
    GEval,
    KnowledgeRetentionMetric,
    RoleAdherenceMetric,
    TaskCompletionMetric,
    ToolCorrectnessMetric,
    AnswerRelevancyMetric,
)
from deepeval.models import OllamaModel
from deepeval.test_case import MultiTurnParams, SingleTurnParams

judge = OllamaModel(
    model=os.getenv("JUDGE_MODEL", "qwen2.5:7b"),
    temperature=0,
    generation_kwargs={"num_ctx": 16384},
)

CORRECTNESS_CRITERIA = (
    "Decide whether the actual output states the same facts as the expected output. "
    "Numbers, durations and conditions must match. Contradicting or missing a fact in "
    "the expected output is a failure. Different wording and extra correct detail are fine."
)

# Unlike the original suite, this compares the answer with the expected answer.
RAG_AGENT_METRICS = [
    GEval(
        name="Correctness",
        criteria=CORRECTNESS_CRITERIA,
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        threshold=0.7,
        model=judge,
    ),
    FaithfulnessMetric(threshold=0.7, model=judge),
    AnswerRelevancyMetric(threshold=0.7, model=judge),
    ContextualRecallMetric(threshold=0.7, model=judge),
]

HR_AGENT_METRICS = [
    # Compares names in code; without available_tools it does not call the judge.
    ToolCorrectnessMetric(threshold=1.0, model=judge),
    TaskCompletionMetric(threshold=0.7, model=judge),
    GEval(
        name="Correctness",
        criteria=CORRECTNESS_CRITERIA,
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        threshold=0.7,
        model=judge,
    ),
]

CHATBOT_METRICS = [
    KnowledgeRetentionMetric(threshold=0.7, model=judge),
    RoleAdherenceMetric(threshold=0.7, model=judge),
    ConversationCompletenessMetric(threshold=0.7, model=judge),
    ConversationalGEval(
        name="Expected Outcome",
        criteria=(
            "Decide whether the assistant's replies achieve the expected outcome. Every fact "
            "in the expected outcome must be stated and none contradicted."
        ),
        evaluation_params=[
            MultiTurnParams.ROLE,
            MultiTurnParams.CONTENT,
            MultiTurnParams.EXPECTED_OUTCOME,
        ],
        threshold=0.7,
        model=judge,
    ),
]
