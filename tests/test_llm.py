"""Tests for the optional LLM answerer (no network; transport is injected)."""

from __future__ import annotations

from cairn.llm import LLMConfig, build_answerer, config_from_env, is_configured


class TestConfigFromEnv:
    def test_none_without_keys(self) -> None:
        assert config_from_env({}) is None
        assert not is_configured({})

    def test_prefers_gemini(self) -> None:
        config = config_from_env({"GEMINI_API_KEY": "k", "OPENAI_API_KEY": "o"})
        assert config is not None
        assert "generativelanguage" in config.base_url
        assert config.model == "gemini-2.5-flash"

    def test_openai_fallback(self) -> None:
        config = config_from_env({"OPENAI_API_KEY": "o"})
        assert config is not None
        assert config.base_url.endswith("openai.com/v1")
        assert config.model == "gpt-5"

    def test_model_override(self) -> None:
        config = config_from_env({"OPENAI_API_KEY": "o", "CAIRN_MODEL": "gpt-5-mini"})
        assert config is not None
        assert config.model == "gpt-5-mini"


class TestBuildAnswerer:
    def test_returns_none_when_unconfigured(self) -> None:
        # An unconfigured environment yields no answerer.
        assert build_answerer(config=config_from_env({})) is None

    def test_calls_transport_with_context(self) -> None:
        captured: dict[str, object] = {}

        def transport(config: LLMConfig, messages: list[dict[str, str]]) -> str:
            captured["model"] = config.model
            captured["messages"] = messages
            return "  the answer  "

        config = LLMConfig(base_url="http://x", api_key="k", model="test-model")
        answerer = build_answerer(config=config, transport=transport)
        assert answerer is not None

        result = answerer("Who designed it?", "Reasoning path: A -> B")
        assert result == "the answer"  # stripped
        assert captured["model"] == "test-model"
        messages = captured["messages"]
        assert messages[0]["role"] == "system"
        assert "Who designed it?" in messages[1]["content"]
        assert "Reasoning path" in messages[1]["content"]
