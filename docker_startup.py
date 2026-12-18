import os
import sys
from collections.abc import Mapping
from ipaddress import ip_address
from time import monotonic, sleep
from urllib.parse import urlsplit
from urllib.request import urlopen

from llm_providers import OLLAMA_DEFAULT_URL, PROVIDERS, active_provider


def validate_config(env: Mapping[str, str]) -> None:
    provider = active_provider(env)
    if provider not in PROVIDERS:
        raise ValueError(f"LLM_PROVIDER muss einer der Werte {', '.join(PROVIDERS)} sein.")

    if PROVIDERS[provider].needs_api_key:
        name = f"{provider.upper()}_API_KEY"
        key = env.get(name, "")
        if not key or key.casefold() == "hier_dein_schlüssel" or any(c.isspace() for c in key):
            raise ValueError(f"{name} fehlt oder ist ungültig. Trage einen API-Schlüssel in .env ein.")

    model_name = f"{provider.upper()}_MODEL"
    if model_name in env and not env[model_name].strip():
        raise ValueError(f"{model_name} darf nicht leer sein. Entferne den Eintrag für das Standardmodell.")

    if provider == "ollama":
        try:
            url = urlsplit(env.get("OLLAMA_BASE_URL", OLLAMA_DEFAULT_URL).strip())
            host = url.hostname
            port = url.port
            if (
                url.scheme not in ("http", "https")
                or not host
                or any(c.isspace() for c in url.netloc)
                or url.username is not None
                or url.query
                or url.fragment
                or port == 0
            ):
                raise ValueError
        except ValueError:
            raise ValueError("OLLAMA_BASE_URL muss eine gültige HTTP(S)-Adresse ohne Zugangsdaten sein.") from None

        try:
            address = ip_address(host)
        except ValueError:
            address = None
        if host.rstrip(".") == "localhost" or (
            address is not None and (address.is_loopback or address.is_unspecified)
        ):
            raise ValueError(
                "OLLAMA_BASE_URL darf im Container nicht auf localhost zeigen. "
                "Verwende z. B. http://host.docker.internal:11434."
            )


def wait_for_qdrant(url: str, timeout: float = 60) -> None:
    deadline = monotonic() + timeout
    while True:
        try:
            with urlopen(f"{url}/readyz", timeout=2):
                return
        except OSError as error:
            if monotonic() >= deadline:
                raise RuntimeError(f"Qdrant ist nicht bereit ({url}): {error}") from error
            sleep(1)


if __name__ == "__main__":
    try:
        validate_config(os.environ)
        if sys.argv[1:] == ["--check-config"]:
            print("Konfiguration geprüft.")
            sys.exit(0)
        wait_for_qdrant(os.environ["QDRANT_URL"])
    except (ValueError, RuntimeError) as error:
        sys.exit(f"[FEHLER] {error}")

    os.execv(sys.executable, [
        sys.executable, "-m", "streamlit", "run", "app.py",
        "--server.address=0.0.0.0", "--server.headless=true",
    ])
