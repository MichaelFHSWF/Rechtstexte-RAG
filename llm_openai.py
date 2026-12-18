import os

import requests


def _rate_limit_message(response: requests.Response) -> str:
    try:
        error = response.json()["error"]
        codes = {error.get("code"), error.get("type")}
    except (ValueError, KeyError, TypeError, AttributeError):
        codes = set()

    if "insufficient_quota" in codes:
        return "OpenAI (429): API-Kontingent erschöpft. Prüfe Abrechnung und Nutzungslimits des API-Projekts."
    if "rate_limit_exceeded" in codes:
        return "OpenAI (429): Anfragelimit erreicht. Warte kurz und stelle die Frage erneut."
    return "OpenAI (429): Ursache nicht eindeutig. Prüfe das API-Kontingent und die Rate-Limits des API-Projekts."


def generate_text(prompt: str, temperature: float, model: str) -> str:
    """Sendet einen Prompt an die OpenAI-Chat-Completions-API."""
    try:
        response = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {os.getenv('OPENAI_API_KEY', '').strip()}"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
            },
            timeout=(5, 120),
        )
        if response.status_code == 429:
            raise RuntimeError(_rate_limit_message(response))
        response.raise_for_status()
    except requests.RequestException as error:
        raise RuntimeError(f"OpenAI-Anfrage fehlgeschlagen: {error}") from error

    try:
        return response.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise RuntimeError("OpenAI-Antwort enthält keinen gültigen Nachrichtentext.") from error
