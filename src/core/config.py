"""
core/config.py — Environment configuration.

Single source of truth for all settings. Reads from .env file (if present)
and falls back to sensible defaults for local development.
"""

import os

from dotenv import load_dotenv

load_dotenv()

# Ollama LLM settings
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
OLLAMA_TEMP: float = float(os.getenv("OLLAMA_TEMPERATURE", "0.0"))

# Agent settings
AGENT_VERBOSE: bool = os.getenv("AGENT_VERBOSE", "false").lower() == "true"
