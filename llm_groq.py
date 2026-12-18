from langchain_groq import ChatGroq


def generate_text(prompt: str, temperature: float, model: str) -> str:
    """Sendet einen Prompt an die Groq-API (Schlüssel aus GROQ_API_KEY)."""
    return ChatGroq(model=model, temperature=temperature).invoke(prompt).text
