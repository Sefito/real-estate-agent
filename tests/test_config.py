"""
tests/test_config.py — Unit tests for src/core/config.py

Tests that config reads env vars correctly and falls back to defaults.
No external dependencies required.
"""

import importlib
import os
import sys


def _reload_config(env_overrides: dict) -> object:
    """Reload config module with patched environment variables."""
    # Remove cached module so it re-executes load_dotenv + os.getenv
    sys.modules.pop("src.core.config", None)

    old_env = {}
    for key, value in env_overrides.items():
        old_env[key] = os.environ.get(key)
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value

    config = importlib.import_module("src.core.config")

    # Restore original env
    for key, original in old_env.items():
        if original is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = original

    return config


class TestConfigDefaults:
    def test_ollama_base_url_default(self):
        config = _reload_config({"OLLAMA_BASE_URL": None})
        assert config.OLLAMA_BASE_URL == "http://localhost:11434"

    def test_ollama_model_default(self):
        config = _reload_config({"OLLAMA_MODEL": None})
        assert config.OLLAMA_MODEL == "llama3.1:8b"

    def test_ollama_temp_default(self):
        config = _reload_config({"OLLAMA_TEMPERATURE": None})
        assert config.OLLAMA_TEMP == 0.0

    def test_agent_verbose_default_is_false(self):
        config = _reload_config({"AGENT_VERBOSE": None})
        assert config.AGENT_VERBOSE is False


class TestConfigOverrides:
    def test_ollama_base_url_override(self):
        config = _reload_config({"OLLAMA_BASE_URL": "http://localhost:9999"})
        assert config.OLLAMA_BASE_URL == "http://localhost:9999"

    def test_ollama_model_override(self):
        config = _reload_config({"OLLAMA_MODEL": "mistral:7b"})
        assert config.OLLAMA_MODEL == "mistral:7b"

    def test_ollama_temp_override(self):
        config = _reload_config({"OLLAMA_TEMPERATURE": "0.7"})
        assert config.OLLAMA_TEMP == 0.7

    def test_agent_verbose_true(self):
        config = _reload_config({"AGENT_VERBOSE": "true"})
        assert config.AGENT_VERBOSE is True

    def test_agent_verbose_case_insensitive(self):
        config = _reload_config({"AGENT_VERBOSE": "TRUE"})
        assert config.AGENT_VERBOSE is True

    def test_agent_verbose_false_string(self):
        config = _reload_config({"AGENT_VERBOSE": "false"})
        assert config.AGENT_VERBOSE is False
