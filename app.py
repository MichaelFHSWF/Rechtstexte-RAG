from contextlib import contextmanager

import streamlit as st

from database import (
    MODEL_LOADERS,
    count_indexed_chunks,
    initialize_vector_store,
    list_pdfs,
    rerank_passages,
    retrieve_candidates,
)
from llm_service import describe_provider, expand_search_queries, generate_rag_answer
from model_cache import (
    cache_host_path,
    cache_location,
    cache_size_bytes,
    cache_volume,
    format_size,
    missing_models,
)

DATA_DIR = "data"
EXAMPLE_QUESTIONS = (
    "Wie lange darf ein EFT-Projekt dauern?",
    "Wer ist beim EXIST-Gründungsstipendium antragsberechtigt?",
    "Welche Ausgaben sind im Förderzeitraum förderfähig?",
)
# Seitenleiste als Flex-Spalte, damit das Statusfeld am unteren Rand sitzt
SIDEBAR_CSS = """<style>
[data-testid="stSidebarUserContent"] { min-height: 100%; display: flex; flex-direction: column; }
[data-testid="stSidebarUserContent"] > div { flex: 1; display: flex; flex-direction: column; }
[data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] { flex: 1; }
[data-testid="stLayoutWrapper"]:has(> .st-key-statusfeld) { margin-top: auto; }
</style>"""

st.set_page_config(page_title="Rechtstext-Assistent (RAG)", page_icon="⚖️", layout="wide")
st.title("Juristischer Dokumenten-Assistent")
st.markdown("Stelle Fragen zu deinen hinterlegten Rechtstexten und Ordnungen.")
st.session_state.setdefault("chat_history", [])

# Seitenleiste: Dokumentliste und Statusfeld
with st.sidebar:
    st.header("📚 Aktive Wissensbasis")
    st.caption(
        "Standardmäßig sind Richtlinien und Handbücher zu den EXIST-Förderprogrammen "
        "hinterlegt. Eigene PDFs können im Ordner `data/` abgelegt werden."
    )
    pdf_files = list_pdfs(DATA_DIR)
    if pdf_files:
        st.markdown(f"**Gefundene Dokumente ({len(pdf_files)}):**")
        with st.container(height=280 if len(pdf_files) > 8 else "content", border=False):
            for pdf in pdf_files:
                st.markdown(f"- `{pdf}`")
    else:
        st.warning("Keine PDF-Dateien im Ordner `data/` gefunden.")

    st.html(SIDEBAR_CSS)
    with st.container(border=True, key="statusfeld"):
        cache_slot = st.empty()
        index_slot = st.empty()
        st.caption(f"🤖 **LLM:** {describe_provider()}")
        activity_slot = st.empty()


def show_ready() -> None:
    activity_slot.caption("✅ **Bereit**")


def show_cache() -> None:
    if volume := cache_volume():
        location = f"💾 **Volume:** `{volume}`"
        if host_path := cache_host_path():
            location += f"  \n📁 **Lokal:** `{host_path}`"
    else:
        location = f"📁 **Lokal:** `{cache_location()}`"
    cache_slot.caption(f"🧠 **Modell-Cache:** {format_size(cache_size_bytes())}  \n{location}")


def show_index() -> None:
    try:
        chunks = count_indexed_chunks()
        text = "keine (Index fehlt)" if chunks is None else str(chunks)
    except Exception:
        text = "Qdrant nicht erreichbar"
    index_slot.caption(f"🗂️ **Indexierte Textabschnitte:** {text}")


@contextmanager
def activity(text: str):
    """Zeigt eine laufende Backend-Aktivität mit Spinner im Statusfeld an."""
    try:
        with activity_slot.container(), st.spinner(f"{text} …"):
            yield
    except Exception:
        activity_slot.caption(f"❌ **Fehlgeschlagen:** {text}")
        raise
    show_ready()


def show_sources(title: str, queries: list[str], contexts: list[str]) -> None:
    if not contexts:
        st.warning("Qdrant hat zu dieser Anfrage keine passenden Textstellen gefunden.")
        return
    with st.expander(f"{title}: {len(contexts)} wichtigste Textstellen anzeigen"):
        st.caption(f"**Verwendete Suchvarianten:** {', '.join(queries)}")
        for rank, text in enumerate(contexts, start=1):
            st.markdown(f"**Platz {rank}:**")
            st.info(text)


show_ready()
show_cache()
show_index()

# Modelle: fehlende herunterladen und einmal pro Sitzung in den Speicher laden
if "models_ready" not in st.session_state:
    try:
        for model in missing_models():
            with activity(f"Download {model.label}: `{model.name}`"):
                MODEL_LOADERS[model.key]()
        with activity("Lade Modelle in den Speicher"):
            for load_model in MODEL_LOADERS.values():
                load_model()
    except Exception as error:
        st.error(f"Modelle konnten nicht geladen werden: {error}. Prüfe die Internetverbindung und lade die Seite neu.")
        st.stop()
    st.session_state.models_ready = True
    show_cache()

# Index beim ersten Aufruf der Sitzung prüfen und bei Bedarf aufbauen
if "db_ready" not in st.session_state:
    if count_indexed_chunks() is None:
        notice = st.info("Indexiere die PDF-Sammlung erstmalig, bitte warten …")
        with activity("Indexiere PDF-Sammlung"):
            initialize_vector_store(DATA_DIR)
        show_index()
        notice.success("Datenbank erfolgreich neu initialisiert!")
    else:
        st.info("Bestehende Vektordatenbank in Docker erfolgreich geladen!")
    st.session_state.db_ready = True

with st.expander("💡 Beispielfragen zum Ausprobieren (EXIST-Dokumente)", expanded=True):
    for column, question in zip(st.columns(len(EXAMPLE_QUESTIONS)), EXAMPLE_QUESTIONS):
        if column.button(question, width="stretch"):
            st.session_state.pending_query = question

user_query = st.chat_input("Deine juristische Frage eingeben...") or st.session_state.pop("pending_query", None)

for number, turn in enumerate(st.session_state.chat_history, start=1):
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        st.markdown(turn["answer"])
        show_sources(f"Frage {number}", turn["search_queries"], turn["contexts"])

if user_query:
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        step = st.empty()
        try:
            step.caption("1/3 Übersetze Frage in juristische Suchbegriffe …")
            with activity("LLM erzeugt Suchvarianten"):
                search_queries = expand_search_queries(user_query)

            step.caption("2/3 Durchsuche Qdrant und sortiere Treffer …")
            with activity("Embedding & Hybrid-Suche"):
                candidates = retrieve_candidates(search_queries)
            with activity("Reranking der Treffer"):
                contexts = rerank_passages(search_queries[0], candidates)

            step.caption("3/3 Formuliere juristische Antwort …")
            with activity("LLM formuliert Antwort"):
                answer = generate_rag_answer(user_query, contexts)
        except Exception as error:
            step.error(f"Anfrage fehlgeschlagen: {error}")
            st.stop()

        step.markdown(answer)
        show_sources("Neue Frage", search_queries, contexts)

    st.session_state.chat_history.append(
        {"question": user_query, "answer": answer, "search_queries": search_queries, "contexts": contexts}
    )
