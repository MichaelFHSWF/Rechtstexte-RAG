# llm_service.py
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq # ggf. anpassen an Blablador

'''Im ganzem Code Aufruf der Groq API und Modul ChatGroq anpassen, falls Blablador verwendet wird.'''

# Lädt GROQ_API_KEY automatisch aus der .env in das System
# in env. bei Bedarf anderen Schlüssel verwenden, blablador
load_dotenv()

def expand_search_queries(original_question: str) -> list[str]:
    """Übersetzt eine umgangssprachliche Frage in 3 juristische Suchanfragen."""
    llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.3) # Code anpassen für blablador
    
    prompt = f"""Du bist ein juristischer Recherche-Experte. 
    Formuliere aus der folgenden Nutzerfrage 3 verschiedene, präzise Suchanfragen mit juristischen Fachbegriffen, 
    um die passenden Paragraphen in deutschen Gesetzestexten oder Prüfungsordnungen zu finden.
    Gib NUR die 3 Suchanfragen zurück, eine pro Zeile, ohne Nummerierung oder Einleitung.
    
    Nutzerfrage: {original_question}"""
    
    response = llm.invoke(prompt)
    content = str(response.content) if hasattr(response, "content") else str(response)
    
    # Originalfrage + die 3 generierten Varianten als Liste zurückgeben
    queries = [line.strip() for line in content.split("\n") if line.strip()]
    return [original_question] + queries[:3]

def generate_rag_answer(question: str, contexts: list[str]) -> str:
    """Nimmt die Frage und die gefundenen Qdrant-Texte,
    und generiert über Groq eine schnelle Antwort ohne enge Tageslimits.
    """
    if not os.environ.get("GROQ_API_KEY"):
        raise ValueError(
            "GROQ_API_KEY fehlt! Bitte füge GROQ_API_KEY=gsk_... in deine .env-Datei ein."
        )

    # ChatGroq liest den GROQ_API_KEY automatisch aus der Umgebung -> Keine VSCode-Warnung!
    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0.2
    )
    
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

    
    response = llm.invoke(prompt)

    
    # 5. Modell aufrufen & Antwort sichern
    response = llm.invoke(prompt)
    
    # 1. Fall: Die Antwort kommt als Liste von Dictionaries (wie bei dir aktuell)
    if isinstance(response, list) and len(response) > 0:
        first_element = response[0]
        if isinstance(first_element, dict) and "text" in first_element:
            return str(first_element["text"])

    # 2. Fall: Standard-LangChain-Objekt mit .content Attribut
    if hasattr(response, "content"):
        # Falls der Content selbst noch eine Liste oder ein Dictionary ist
        if isinstance(response.content, list) and len(response.content) > 0:
            first_content = response.content[0]
            if isinstance(first_content, dict) and "text" in first_content:
                return str(first_content["text"])
        return str(response.content)
        
    # 3. Fall: Rückfallebene, falls es ein reiner String ist
    return str(response)
