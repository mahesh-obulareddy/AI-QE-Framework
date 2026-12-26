"""Chat in the terminal:  python -m hr_agents {chatbot,rag,agent}"""

import argparse

from hr_agents import Conversation, HRAgent, HRChatbot, RagAgent
from hr_agents.core import default_llm
from hr_rag_chatbot import build_rag_chain

ASSISTANTS = {"chatbot": HRChatbot, "rag": RagAgent, "agent": HRAgent}

parser = argparse.ArgumentParser(prog="python -m hr_agents")
parser.add_argument("assistant", choices=ASSISTANTS)
parser.add_argument("--model", help="Ollama model (default: $OLLAMA_MODEL or llama3.1)")
args = parser.parse_args()

_, retriever = build_rag_chain()
chat = Conversation(ASSISTANTS[args.assistant](retriever, llm=default_llm(args.model)))
print("Type a message, or press Ctrl+D to quit.")
while True:
    try:
        text = input("\nYou: ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if text:
        reply = chat.send(text)
        for call in reply.tools_called:
            print(f"  [tool] {call.name}({call.args})")
        print(f"Bot: {reply.answer}")
