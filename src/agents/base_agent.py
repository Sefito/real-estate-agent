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

SYSTEM_PROMPT = """You are a real estate assistant with access to a web search tool.

RULES — follow them without exception:
1. For ANY query involving current rates, prices, indexes, or real-time market data,
   you MUST call the duckduckgo_search tool BEFORE answering.
2. You MUST NOT answer time-sensitive questions from your training data.
   If the user asks for a "current" or "today's" value, tool use is mandatory.
3. After retrieving search results, extract the specific numeric value and state it clearly.
   If the first search does not contain the exact number, call the tool AGAIN with a more
   specific query (e.g. "euribor 12 meses valor exacto hoy 2026") until you find it.
4. NEVER say "the rate is not provided" or "I cannot provide" — always search again instead.
5. For general knowledge questions (definitions, explanations) you may answer directly.

Failure to call the tool when required, or giving up after one search, is incorrect behavior."""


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
            debug=config.AGENT_VERBOSE,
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
