import unittest
from unittest.mock import patch
from urllib.error import URLError

from docker_startup import validate_config, wait_for_qdrant


class DockerStartupTests(unittest.TestCase):
    def test_requires_credentials_only_for_selected_provider(self):
        validate_config({"GROQ_API_KEY": "test-key"})
        validate_config({"LLM_PROVIDER": " OPENAI ", "OPENAI_API_KEY": "test-key"})
        validate_config({
            "LLM_PROVIDER": "ollama",
            "OLLAMA_BASE_URL": "http://host.docker.internal:11434",
        })

    def test_rejects_missing_or_placeholder_credentials(self):
        with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
            validate_config({"LLM_PROVIDER": "openai", "GROQ_API_KEY": "test-key"})
        with self.assertRaisesRegex(ValueError, "GROQ_API_KEY"):
            validate_config({"GROQ_API_KEY": "Hier_Dein_Schlüssel"})

    def test_rejects_unknown_provider_and_empty_model(self):
        with self.assertRaisesRegex(ValueError, "LLM_PROVIDER"):
            validate_config({"LLM_PROVIDER": "other"})
        with self.assertRaisesRegex(ValueError, "OPENAI_MODEL"):
            validate_config({
                "LLM_PROVIDER": "openai", "OPENAI_API_KEY": "test-key", "OPENAI_MODEL": " ",
            })

    def test_rejects_unusable_ollama_urls(self):
        for url in ("localhost:11434", "http://127.0.0.1:11434", "http://[::1]:11434",
                    "http://host.docker.internal:99999", "http://user:secret@example.com"):
            with self.subTest(url=url), self.assertRaisesRegex(ValueError, "OLLAMA_BASE_URL"):
                validate_config({"LLM_PROVIDER": "ollama", "OLLAMA_BASE_URL": url})

    @patch("docker_startup.sleep")
    @patch("docker_startup.urlopen")
    def test_waits_until_qdrant_accepts_requests(self, urlopen, sleep):
        ready = urlopen.return_value
        urlopen.side_effect = [URLError("not ready"), ready]

        wait_for_qdrant("http://qdrant:6333")

        self.assertEqual(urlopen.call_count, 2)
        urlopen.assert_called_with("http://qdrant:6333/readyz", timeout=2)
        sleep.assert_called_once()

    @patch("docker_startup.urlopen", side_effect=URLError("offline"))
    def test_reports_qdrant_readiness_timeout(self, _urlopen):
        with self.assertRaisesRegex(RuntimeError, "Qdrant ist nicht bereit"):
            wait_for_qdrant("http://qdrant:6333", timeout=0)
