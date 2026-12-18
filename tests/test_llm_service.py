import os
import sys
import types
import unittest
from unittest.mock import Mock, patch

from llm_service import _generate_text, describe_provider, expand_search_queries, generate_rag_answer


def make_adapter(name: str, result: str) -> tuple[types.ModuleType, Mock]:
    module = types.ModuleType(name)
    generate_text_mock = Mock(return_value=result)
    module.generate_text = generate_text_mock
    return module, generate_text_mock


class LLMServiceTests(unittest.TestCase):
    def test_defaults_to_groq_provider(self) -> None:
        adapter, generate_text_mock = make_adapter("llm_groq", "Antwort")
        with patch.dict(os.environ, {}, clear=True), patch.dict(
            sys.modules, {"llm_groq": adapter}
        ):
            self.assertEqual(_generate_text("Prompt", 0.2), "Antwort")
        generate_text_mock.assert_called_once_with("Prompt", 0.2, "openai/gpt-oss-120b")

    def test_selects_ollama_provider_and_expands_queries(self) -> None:
        adapter, generate_text_mock = make_adapter(
            "llm_ollama", "Suchvariante 1\nSuchvariante 2\nSuchvariante 3\nZu viel"
        )
        with patch.dict(os.environ, {"LLM_PROVIDER": "ollama"}), patch.dict(
            sys.modules, {"llm_ollama": adapter}
        ):
            queries = expand_search_queries("Ausgangsfrage")

        self.assertEqual(
            queries,
            [
                "Ausgangsfrage",
                "Suchvariante 1",
                "Suchvariante 2",
                "Suchvariante 3",
            ],
        )
        generate_text_mock.assert_called_once()

    def test_answer_uses_selected_provider_once(self) -> None:
        adapter, generate_text_mock = make_adapter("llm_ollama", "Antworttext")
        with patch.dict(os.environ, {"LLM_PROVIDER": "ollama"}), patch.dict(
            sys.modules, {"llm_ollama": adapter}
        ):
            answer = generate_rag_answer("Frage", ["Fundstelle"])

        self.assertEqual(answer, "Antworttext")
        generate_text_mock.assert_called_once()
        prompt = generate_text_mock.call_args.args[0]
        self.assertIn("Fundstelle", prompt)
        self.assertIn("Frage", prompt)

    def test_selects_openai_provider(self) -> None:
        adapter, generate_text_mock = make_adapter("llm_openai", "OpenAI-Antwort")
        with patch.dict(os.environ, {"LLM_PROVIDER": "openai"}, clear=True), patch.dict(
            sys.modules, {"llm_openai": adapter}
        ):
            self.assertEqual(_generate_text("Prompt", 0.3), "OpenAI-Antwort")
        generate_text_mock.assert_called_once_with("Prompt", 0.3, "gpt-4o-mini")

    def test_describe_provider_uses_configured_or_default_model(self) -> None:
        with patch.dict(os.environ, {"LLM_PROVIDER": "openai"}, clear=True):
            self.assertEqual(describe_provider(), "OpenAI · gpt-4o-mini")
        with patch.dict(os.environ, {"LLM_PROVIDER": "ollama", "OLLAMA_MODEL": "qwen3"}, clear=True):
            self.assertEqual(describe_provider(), "Ollama · qwen3")

    def test_rejects_unknown_provider(self) -> None:
        with patch.dict(os.environ, {"LLM_PROVIDER": "unknown"}):
            with self.assertRaisesRegex(ValueError, "groq.*ollama.*openai"):
                _generate_text("Prompt", 0.2)


if __name__ == "__main__":
    unittest.main()
