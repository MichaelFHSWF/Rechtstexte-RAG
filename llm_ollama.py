import os

import requests

from llm_providers import OLLAMA_DEFAULT_URL


def generate_text(prompt: str, temperature: float, model: str) -> str:
    """Sendet einen Prompt an die Ollama-Chat-API."""
    base_url = os.getenv("OLLAMA_BASE_URL", OLLAMA_DEFAULT_URL).strip().rstrip("/")
    try:
        response = requests.post(
            f"{base_url}/api/chat",
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": {"temperature": temperature},
            },
            timeout=(5, 120),
        )
        response.raise_for_status()
    except requests.RequestException as error:
        raise RuntimeError(f"Ollama-Anfrage an {base_url} fehlgeschlagen: {error}") from error

    try:
        return response.json()["message"]["content"]
    except (ValueError, KeyError, TypeError) as error:
        raise RuntimeError("Ollama-Antwort enthält keinen gültigen Nachrichtentext.") from error
