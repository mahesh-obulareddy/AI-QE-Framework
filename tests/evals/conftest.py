import pytest


@pytest.fixture(scope="session")
def retriever():
    from hr_rag_chatbot import build_rag_chain

    return build_rag_chain()[1]
