import importlib.util
import os
import sys
import types
import unittest
from unittest.mock import Mock, patch

if importlib.util.find_spec("requests") is None:
    requests_stub = types.ModuleType("requests")

    class RequestException(Exception):
        pass

    requests_stub.RequestException = RequestException
    requests_stub.post = Mock()
    sys.modules["requests"] = requests_stub

if importlib.util.find_spec("langchain_groq") is None:
    groq_stub = types.ModuleType("langchain_groq")
    groq_stub.ChatGroq = Mock()
    sys.modules["langchain_groq"] = groq_stub

import llm_groq
import llm_ollama
import llm_openai


class FakeResponse:
    def __init__(self, payload: object, status_code: int = 200) -> None:
        self.payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        return None

    def json(self) -> object:
        return self.payload


class ProviderAdapterTests(unittest.TestCase):
    def test_groq_adapter_passes_model_and_returns_text(self) -> None:
        chat = Mock()
        chat.invoke.return_value.text = "Antwort"
        with patch("llm_groq.ChatGroq", return_value=chat) as chat_groq:
            answer = llm_groq.generate_text("Prompt", 0.4, "test-model")

        self.assertEqual(answer, "Antwort")
        chat_groq.assert_called_once_with(model="test-model", temperature=0.4)
        chat.invoke.assert_called_once_with("Prompt")

    def test_ollama_adapter_sends_local_chat_request(self) -> None:
        response = FakeResponse({"message": {"content": "Antwort"}})
        with patch.dict(os.environ, {"OLLAMA_BASE_URL": "http://localhost:11434/"}, clear=True), patch(
            "llm_ollama.requests.post", return_value=response
        ) as post:
            answer = llm_ollama.generate_text("Prompt", 0.3, "test-model")

        self.assertEqual(answer, "Antwort")
        post.assert_called_once_with(
            "http://localhost:11434/api/chat",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "Prompt"}],
                "stream": False,
                "options": {"temperature": 0.3},
            },
            timeout=(5, 120),
        )

    def test_ollama_adapter_surfaces_connection_errors(self) -> None:
        error_type = llm_ollama.requests.RequestException
        with patch.dict(os.environ, {}, clear=True), patch(
            "llm_ollama.requests.post", side_effect=error_type("offline")
        ):
            with self.assertRaisesRegex(RuntimeError, "localhost:11434"):
                llm_ollama.generate_text("Prompt", 0.2, "test-model")

    def test_openai_adapter_sends_configured_chat_request(self) -> None:
        response = FakeResponse({"choices": [{"message": {"content": "Antwort"}}]})
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}, clear=True), patch(
            "llm_openai.requests.post", return_value=response
        ) as post:
            answer = llm_openai.generate_text("Prompt", 0.3, "test-model")

        self.assertEqual(answer, "Antwort")
        post.assert_called_once_with(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": "Bearer test-key"},
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "Prompt"}],
                "temperature": 0.3,
            },
            timeout=(5, 120),
        )

    def test_openai_adapter_rejects_malformed_response(self) -> None:
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}, clear=True), patch(
            "llm_openai.requests.post", return_value=FakeResponse({"choices": []})
        ):
            with self.assertRaisesRegex(RuntimeError, "Nachrichtentext"):
                llm_openai.generate_text("Prompt", 0.2, "test-model")

    def test_openai_adapter_distinguishes_429_errors_without_retrying(self) -> None:
        for payload, expected in (
            ({"error": {"code": "insufficient_quota"}}, "Kontingent"),
            ({"error": {"code": "rate_limit_exceeded"}}, "Warte kurz"),
            ({"error": {}}, "nicht eindeutig"),
        ):
            with self.subTest(payload=payload), patch.dict(
                os.environ, {"OPENAI_API_KEY": "test-key"}, clear=True
            ), patch(
                "llm_openai.requests.post", return_value=FakeResponse(payload, 429)
            ) as post:
                with self.assertRaisesRegex(RuntimeError, expected):
                    llm_openai.generate_text("Prompt", 0.2, "test-model")
                post.assert_called_once()

    def test_openai_adapter_surfaces_connection_errors(self) -> None:
        error_type = llm_openai.requests.RequestException
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}, clear=True), patch(
            "llm_openai.requests.post", side_effect=error_type("offline")
        ):
            with self.assertRaisesRegex(RuntimeError, "OpenAI-Anfrage.*offline"):
                llm_openai.generate_text("Prompt", 0.2, "test-model")


if __name__ == "__main__":
    unittest.main()
