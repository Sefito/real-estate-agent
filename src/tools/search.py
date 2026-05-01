"""
tools/search.py — DuckDuckGo search tool for the ReAct agent.

Uses the @tool decorator from langchain_core (LangChain 1.x).
Requires the `ddgs` package (formerly duckduckgo-search).
"""

from langchain_core.tools import BaseTool, tool

try:
    from langchain_community.tools import DuckDuckGoSearchRun as _DDGRun

    _ddg = _DDGRun()

except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "langchain-community and ddgs are required. "
        "Run: uv add langchain-community ddgs"
    ) from exc


@tool
def duckduckgo_search(query: str) -> str:
    """Search the web using DuckDuckGo.

    Use this to look up current real estate listings, market data,
    neighborhood information, or any factual question that requires
    up-to-date information. Input should be a plain-language search query.
    """
    try:
        return _ddg.run(query)
    except Exception as exc:
        return f"Search unavailable: {exc}"


def get_search_tool() -> BaseTool:
    """Return the configured DuckDuckGo search tool instance."""
    return duckduckgo_search
