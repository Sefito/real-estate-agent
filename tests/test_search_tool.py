"""
tests/test_search_tool.py — Unit tests for src/tools/search.py

Tests tool structure, error handling, and search behavior.
Network calls are mocked — no real DuckDuckGo requests in CI.
"""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.tools import BaseTool

from src.tools import duckduckgo_search, get_search_tool


class TestGetSearchTool:
    def test_returns_base_tool_instance(self):
        tool = get_search_tool()
        assert isinstance(tool, BaseTool)

    def test_tool_name(self):
        tool = get_search_tool()
        assert tool.name == "duckduckgo_search"

    def test_tool_has_description(self):
        tool = get_search_tool()
        assert len(tool.description) > 0

    def test_get_search_tool_returns_same_object(self):
        """get_search_tool should return the same decorated function each time."""
        assert get_search_tool() is get_search_tool()


class TestDuckDuckGoSearch:
    def test_returns_string_result(self):
        with patch("src.tools.search._ddg") as mock_ddg:
            mock_ddg.run.return_value = "Euribor is at 2.5% as of today."
            result = duckduckgo_search.invoke({"query": "Euribor today"})
        assert isinstance(result, str)
        assert "Euribor" in result

    def test_passes_query_to_ddg(self):
        with patch("src.tools.search._ddg") as mock_ddg:
            mock_ddg.run.return_value = "some result"
            duckduckgo_search.invoke({"query": "apartment prices Madrid"})
        mock_ddg.run.assert_called_once_with("apartment prices Madrid")

    def test_graceful_on_network_error(self):
        with patch("src.tools.search._ddg") as mock_ddg:
            mock_ddg.run.side_effect = Exception("connection refused")
            result = duckduckgo_search.invoke({"query": "test query"})
        assert "Search unavailable" in result
        assert "connection refused" in result

    def test_graceful_on_rate_limit(self):
        with patch("src.tools.search._ddg") as mock_ddg:
            mock_ddg.run.side_effect = Exception("Ratelimit")
            result = duckduckgo_search.invoke({"query": "test query"})
        assert "Search unavailable" in result

    def test_empty_query_does_not_crash(self):
        with patch("src.tools.search._ddg") as mock_ddg:
            mock_ddg.run.return_value = ""
            result = duckduckgo_search.invoke({"query": ""})
        assert isinstance(result, str)
