"""
agents/base_agent.py — ReAct agent composition.

LangChain 1.x uses create_agent() (LangGraph-native) instead of the removed
AgentExecutor + create_react_agent. Memory is maintained as a plain list of
HumanMessage / AIMessage objects passed on every invoke call.
"""

import sys
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langchain_ollama import ChatOllama

from src.core import config
from src.tools import get_search_tool

SYSTEM_PROMPT = (
    "You are a helpful real estate research assistant. "
    "Use the available tools when you need up-to-date information "
    "about properties, market trends, or local area data."
)


class RealEstateAgent:
    """ReAct agent for real estate research tasks (LangChain 1.x / LangGraph)."""

    def __init__(self) -> None:
        # --- LLM -----------------------------------------------------------------
        try:
            llm = ChatOllama(
                base_url=config.OLLAMA_BASE_URL,
                model=config.OLLAMA_MODEL,
                temperature=config.OLLAMA_TEMP,
            )
        except Exception as exc:
            print(
                f"\n[ERROR] Cannot initialise Ollama at {config.OLLAMA_BASE_URL}.\n"
                "Make sure Ollama is running: https://ollama.com\n"
                f"Details: {exc}\n"
            )
            sys.exit(1)

        # --- Agent (LangGraph compiled graph) ------------------------------------
        self._agent = create_agent(
            model=llm,
            tools=[get_search_tool()],
            system_prompt=SYSTEM_PROMPT,
        )

        # In-memory conversation history (replaces ConversationBufferMemory)
        self._history: list[Any] = []

    def run(self, user_input: str) -> str:
        """Run the agent with the given user input and return the response string."""
        self._history.append(HumanMessage(content=user_input))
        try:
            result = self._agent.invoke({"messages": self._history})
            # result["messages"] contains the full updated message list
            ai_message = result["messages"][-1]
            response = ai_message.content if hasattr(ai_message, "content") else str(ai_message)
            self._history.append(AIMessage(content=response))
            return response
        except (ConnectionError, OSError) as exc:
            return f"[Connection error] {exc}"
        except Exception as exc:  # noqa: BLE001
            return f"[Agent error] {exc}"


def run(user_input: str) -> str:
    """Module-level convenience wrapper — creates a shared agent instance on first call."""
    if not hasattr(run, "_agent"):
        run._agent = RealEstateAgent()  # type: ignore[attr-defined]
    return run._agent.run(user_input)  # type: ignore[attr-defined]
