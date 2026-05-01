"""
tests/test_agent.py — Unit tests for src/agents/base_agent.py

The LLM and agent graph are fully mocked — no Ollama required.
Tests verify agent wiring, memory, error handling, and the HU1 system prompt.
"""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from src.agents.base_agent import SYSTEM_PROMPT, RealEstateAgent


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_agent(invoke_return: str = "The Euribor today is 2.5%.") -> RealEstateAgent:
    """Return a RealEstateAgent with mocked LLM and agent graph."""
    fake_result = {"messages": [AIMessage(content=invoke_return)]}

    with patch("src.agents.base_agent.ChatOllama"), \
         patch("src.agents.base_agent.create_agent") as mock_create:
        mock_graph = MagicMock()
        mock_graph.invoke.return_value = fake_result
        mock_create.return_value = mock_graph
        agent = RealEstateAgent()

    return agent


# ---------------------------------------------------------------------------
# SYSTEM_PROMPT — HU1 acceptance criteria
# ---------------------------------------------------------------------------

class TestSystemPrompt:
    def test_prompt_is_not_empty(self):
        assert len(SYSTEM_PROMPT.strip()) > 0

    def test_prompt_mandates_tool_use(self):
        """Prompt MUST contain an explicit tool-use directive."""
        assert "MUST" in SYSTEM_PROMPT

    def test_prompt_prohibits_training_data_for_realtime(self):
        """Prompt MUST prohibit answering time-sensitive queries from memory."""
        lowered = SYSTEM_PROMPT.lower()
        assert "training data" in lowered or "memory" in lowered

    def test_prompt_references_search_tool(self):
        assert "duckduckgo_search" in SYSTEM_PROMPT

    def test_prompt_covers_real_time_data(self):
        lowered = SYSTEM_PROMPT.lower()
        assert any(kw in lowered for kw in ["real-time", "current", "today"])


# ---------------------------------------------------------------------------
# RealEstateAgent — wiring
# ---------------------------------------------------------------------------

class TestRealEstateAgentInit:
    def test_create_agent_called_with_system_prompt(self):
        with patch("src.agents.base_agent.ChatOllama"), \
             patch("src.agents.base_agent.create_agent") as mock_create:
            mock_create.return_value = MagicMock()
            RealEstateAgent()

        call_kwargs = mock_create.call_args.kwargs
        assert call_kwargs["system_prompt"] == SYSTEM_PROMPT

    def test_create_agent_receives_debug_from_config(self):
        with patch("src.agents.base_agent.ChatOllama"), \
             patch("src.agents.base_agent.create_agent") as mock_create, \
             patch("src.agents.base_agent.config") as mock_config:
            mock_config.AGENT_VERBOSE = True
            mock_config.OLLAMA_BASE_URL = "http://localhost:11434"
            mock_config.OLLAMA_MODEL = "llama3.1:8b"
            mock_config.OLLAMA_TEMP = 0.0
            mock_create.return_value = MagicMock()
            RealEstateAgent()

        call_kwargs = mock_create.call_args.kwargs
        assert call_kwargs["debug"] is True

    def test_create_agent_receives_search_tool(self):
        with patch("src.agents.base_agent.ChatOllama"), \
             patch("src.agents.base_agent.create_agent") as mock_create, \
             patch("src.agents.base_agent.get_search_tool") as mock_tool:
            mock_create.return_value = MagicMock()
            mock_tool.return_value = MagicMock(name="duckduckgo_search")
            RealEstateAgent()

        tools_arg = mock_create.call_args.kwargs["tools"]
        assert len(tools_arg) == 1


# ---------------------------------------------------------------------------
# RealEstateAgent.run — behavior
# ---------------------------------------------------------------------------

class TestRealEstateAgentRun:
    def test_returns_ai_message_content(self):
        agent = _make_agent("The Euribor today is 2.5%.")
        result = agent.run("What is the Euribor today?")
        assert result == "The Euribor today is 2.5%."

    def test_history_grows_with_each_turn(self):
        agent = _make_agent("answer")
        assert len(agent._history) == 0
        agent.run("first question")
        assert len(agent._history) == 2  # HumanMessage + AIMessage
        agent.run("second question")
        assert len(agent._history) == 4

    def test_history_contains_human_message(self):
        agent = _make_agent("answer")
        agent.run("What is the Euribor today?")
        assert isinstance(agent._history[0], HumanMessage)
        assert agent._history[0].content == "What is the Euribor today?"

    def test_history_contains_ai_message(self):
        agent = _make_agent("The Euribor is 2.5%.")
        agent.run("Euribor?")
        assert isinstance(agent._history[1], AIMessage)
        assert agent._history[1].content == "The Euribor is 2.5%."

    def test_connection_error_returns_friendly_message(self):
        with patch("src.agents.base_agent.ChatOllama"), \
             patch("src.agents.base_agent.create_agent") as mock_create:
            mock_graph = MagicMock()
            mock_graph.invoke.side_effect = ConnectionError("refused")
            mock_create.return_value = mock_graph
            agent = RealEstateAgent()

        result = agent.run("anything")
        assert "[Connection error]" in result

    def test_generic_exception_returns_agent_error(self):
        with patch("src.agents.base_agent.ChatOllama"), \
             patch("src.agents.base_agent.create_agent") as mock_create:
            mock_graph = MagicMock()
            mock_graph.invoke.side_effect = RuntimeError("unexpected")
            mock_create.return_value = mock_graph
            agent = RealEstateAgent()

        result = agent.run("anything")
        assert "[Agent error]" in result
