"""Unterstützte LLM-Anbieter; nur Standardbibliothek, da auch der config-check sie importiert."""
import os
from collections.abc import Mapping
from typing import NamedTuple


class Provider(NamedTuple):
    label: str
    default_model: str
    needs_api_key: bool = True


PROVIDERS = {
    "groq": Provider("Groq", "openai/gpt-oss-120b"),
    "ollama": Provider("Ollama", "llama3.2", needs_api_key=False),
    "openai": Provider("OpenAI", "gpt-4o-mini"),
}
OLLAMA_DEFAULT_URL = "http://localhost:11434"


def active_provider(env: Mapping[str, str] = os.environ) -> str:
    return env.get("LLM_PROVIDER", "groq").strip().lower()


def model_for(provider: str, env: Mapping[str, str] = os.environ) -> str:
    return env.get(f"{provider.upper()}_MODEL", "").strip() or PROVIDERS[provider].default_model
