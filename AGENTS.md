# AGENTS.md — Real Estate Agent Architecture

## Overview

This project implements a **ReAct** (Reasoning + Acting) agent for real estate research tasks.  
It uses a local LLM served by [Ollama](https://ollama.com) and a DuckDuckGo web search tool to answer queries, look up listings, and provide market information through a conversational CLI interface.

Built on [LangChain](https://github.com/langchain-ai/langchain).

---

## Architecture Overview

```
User input (CLI)
    └─► src/main.py  ─────────────────► REPL loop
            └─► agents.run(user_input)
                    └─► AgentExecutor.invoke({"input": ..., "chat_history": [...]})
                            ├─► ChatOllama (llama3.1:8b @ localhost:11434)
                            │       └─► ReAct reasoning: Thought → Action → Observation
                            ├─► [if action = duckduckgo_search]
                            │       └─► DuckDuckGoSearchRun(query)  →  search snippets
                            └─► Final Answer  →  printed to CLI
```

---

## Module Map

| Module | Path | Responsibility |
|--------|------|----------------|
| Config | `src/core/config.py` | Loads `.env`; exposes typed constants (`OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OLLAMA_TEMP`, `AGENT_VERBOSE`) |
| Search tool | `src/tools/search.py` | Wraps `DuckDuckGoSearchRun` in a LangChain `Tool`; handles search errors gracefully |
| Agent | `src/agents/base_agent.py` | Composes LLM + tools + memory into `AgentExecutor`; exposes `RealEstateAgent.run()` |
| CLI | `src/main.py` | Thin REPL adapter; calls `agents.run()`; handles exit and top-level errors |

---

## Agent Type

**ReAct via LangGraph** — implemented with LangChain 1.x `create_agent()`, which returns a compiled LangGraph state graph.  
Memory is maintained as a plain `list[HumanMessage | AIMessage]` passed on every invoke — no `ConversationBufferMemory` needed.

---

## LLM

| Property | Value |
|----------|-------|
| Provider | Ollama (local) |
| Model | `llama3.1:8b` (default) |
| Base URL | `http://localhost:11434` (default) |
| Temperature | `0.0` (default — deterministic) |

All values are configurable via environment variables (see `.env.example`).

---

## Tools

| Name | Class | Description |
|------|-------|-------------|
| `duckduckgo_search` | `DuckDuckGoSearchRun` | Web search for listings, market data, and factual queries. Errors return a graceful fallback string instead of crashing. |

---

## Memory

**`list[HumanMessage | AIMessage]`** (in-process, LangChain 1.x style)  
- History is a plain Python list appended on every turn.  
- Passed directly to `agent.invoke({"messages": history})` — no memory wrapper needed in LangChain 1.x.  
- Resets on process restart (no persistence to disk in this phase).

---

## Entry Point

```bash
# Prerequisites: Ollama running with llama3.1:8b loaded
ollama pull llama3.1:8b
ollama serve   # (or keep the Ollama desktop app running)

# Install dependencies
uv sync

# Copy and edit environment (optional)
cp .env.example .env

# Run the CLI
uv run python src/main.py
```

---

## Prerequisites

| Requirement | Notes |
|-------------|-------|
| Python ≥ 3.11 | Managed by `uv` |
| [Ollama](https://ollama.com) | Must be running at `OLLAMA_BASE_URL` before starting the agent |
| `llama3.1:8b` (or configured model) | Pull with `ollama pull llama3.1:8b` |
| Internet access | Required for DuckDuckGo search tool |

---

## How to Add a New Tool

1. Create `src/tools/<tool_name>.py` — expose a `get_<tool_name>_tool() -> Tool` function.
2. Add the tool to the list in `src/agents/base_agent.py`:
   ```python
   from src.tools.<tool_name> import get_<tool_name>_tool
   self._tools = [get_search_tool(), get_<tool_name>_tool()]
   ```
3. Export from `src/tools/__init__.py`.
4. Update this document's **Tools** table.

---

## Environment Variables Reference

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | URL where Ollama is listening |
| `OLLAMA_MODEL` | `llama3.1:8b` | Model name to load via Ollama |
| `OLLAMA_TEMPERATURE` | `0.0` | LLM sampling temperature (0 = deterministic) |
| `AGENT_VERBOSE` | `false` | Set to `true` to print ReAct chain-of-thought to stdout |

See `.env.example` for a ready-to-copy template.
