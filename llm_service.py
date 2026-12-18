from importlib import import_module

from llm_providers import PROVIDERS, active_provider, model_for


def describe_provider() -> str:
    """Aktiver Anbieter und Modell für die UI, z. B. 'OpenAI · gpt-4o-mini'."""
    provider = active_provider()
    if provider not in PROVIDERS:
        return f"unbekannt ({provider})"
    return f"{PROVIDERS[provider].label} · {model_for(provider)}"


def _generate_text(prompt: str, temperature: float) -> str:
    """Delegiert die Anfrage an den Adapter llm_<anbieter> des konfigurierten Anbieters."""
    provider = active_provider()
    if provider not in PROVIDERS:
        raise ValueError(f"Unbekannter LLM_PROVIDER '{provider}'. Erlaubt: {', '.join(PROVIDERS)}.")
    adapter = import_module(f"llm_{provider}")
    return adapter.generate_text(prompt, temperature, model_for(provider))


def expand_search_queries(original_question: str) -> list[str]:
    """Erweitert eine Nutzerfrage um bis zu drei juristische Suchvarianten."""
    prompt = f"""Du bist ein juristischer Recherche-Experte.
Formuliere aus der folgenden Nutzerfrage 3 verschiedene, präzise Suchanfragen mit juristischen Fachbegriffen,
um die passenden Paragraphen in deutschen Gesetzestexten oder Prüfungsordnungen zu finden.
Gib NUR die 3 Suchanfragen zurück, eine pro Zeile, ohne Nummerierung oder Einleitung.

Nutzerfrage: {original_question}"""

    content = _generate_text(prompt, temperature=0.3)
    queries = [line.strip() for line in content.splitlines() if line.strip()]
    return [original_question] + queries[:3]


def generate_rag_answer(question: str, contexts: list[str]) -> str:
    """Erstellt anhand der gefundenen Auszüge eine quellenbezogene Antwort."""
    joined_context = "\n\n".join(contexts)
    prompt = f"""Du bist ein hochpräziser juristischer Assistent.
Analysiere den folgenden KONTEXT, der aus verschiedenen Dokumentenauszügen besteht.
Beantworte die FRAGE des Nutzers detailliert und ausschließlich auf Basis dieser Auszüge.

WICHTIGE REGELN:
1. Nenne bei deinen Aussagen immer die genaue Quelle (Dateiname und Seitenzahl), aus der die Information stammt.
2. Wenn verschiedene Dokumente unterschiedliche Regelungen enthalten, liste diese getrennt nach Dokument auf.
3. Nur wenn wirklich keines der Textstücke eine Antwort enthält, schreibe: 'Dazu finde ich keine Informationen in den vorliegenden Dokumenten.'

KONTEXT:
{joined_context}

FRAGE:
{question}"""

    return _generate_text(prompt, temperature=0.2)
