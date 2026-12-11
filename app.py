import os
import streamlit as st
from qdrant_client import QdrantClient
from database import initialize_vector_store, search_documents
from llm_service import generate_rag_answer, expand_search_queries

# 1. Seiteneinstellungen: layout="wide" gibt Tabellen und Antworten mehr Platz
st.set_page_config(
    page_title="Rechtstext-Assistent (RAG)",
    page_icon="⚖️",
    layout="wide",
)
st.title("Juristischer Dokumenten-Assistent")
st.markdown("Stelle Fragen zu deinen hinterlegten Rechtstexten und Ordnungen.")

DOKUMENTEN_ORDNER = "data"
check_client = QdrantClient(url="http://localhost:6333")
st.session_state.setdefault("chat_history", [])
st.session_state.setdefault("pending_query", None)

# 1b. Sidebar: Übersicht der aktiven Wissensbasis anzeigen
with st.sidebar:
    st.header("📚 Aktive Wissensbasis")
    st.caption(
        "Standardmäßig sind Richtlinien und Handbücher zu den "
        "EXIST-Förderprogrammen hinterlegt. Eigene PDFs können im "
        "Ordner `data/` abgelegt werden."
    )
    if os.path.exists(DOKUMENTEN_ORDNER):
        pdf_dateien = sorted(
            [f for f in os.listdir(DOKUMENTEN_ORDNER) if f.lower().endswith(".pdf")]
        )
        if pdf_dateien:
            st.markdown(f"**Gefundene Dokumente ({len(pdf_dateien)}):**")
            for pdf in pdf_dateien:
                st.markdown(f"- `{pdf}`")
        else:
            st.warning("Keine PDF-Dateien im Ordner `data/` gefunden.")

# 2. Datenbank beim Start prüfen / einmalig initialisieren
if "db_initialized" not in st.session_state:
    if not check_client.collection_exists("rechtstexte_hybrid"):
        with st.spinner("Indexiere PDF-Sammlung das erste Mal (Bitte warten)..."):
            initialize_vector_store(DOKUMENTEN_ORDNER)
            st.session_state.db_initialized = True
        st.success("Datenbank erfolgreich neu initialisiert!")
    else:
        st.session_state.db_initialized = True
        st.info("Bestehende Vektordatenbank in Docker erfolgreich geladen!")

# 2b. Beispielfragen dauerhaft verfügbar halten (auch für Folgefragen)
with st.expander("💡 Beispielfragen zum Ausprobieren (EXIST-Dokumente)", expanded=True):
    beispiel_fragen = [
        "Wie lange darf ein EFT-Projekt dauern?",
        "Wer ist beim EXIST-Gründungsstipendium antragsberechtigt?",
        "Welche Ausgaben sind im Förderzeitraum förderfähig?",
    ]
    cols = st.columns(len(beispiel_fragen))
    for i, frage in enumerate(beispiel_fragen):
        if cols[i].button(frage, key=f"beispiel_btn_{i}", use_container_width=True):
            st.session_state.pending_query = frage

# 3. Chat-Eingabefeld (fixiert sich automatisch unten) ODER geklickte Beispielfrage übernehmen
chat_input_query = st.chat_input("Deine juristische Frage eingeben...")
user_query = chat_input_query or st.session_state.pop("pending_query", None)

# 4. Bisherigen Chatverlauf im normalen Seitenfluss anzeigen (kein leerer Scroll-Sprung)
for turn_index, turn in enumerate(st.session_state.chat_history, start=1):
    with st.chat_message("user"):
        st.markdown(turn["question"])

    with st.chat_message("assistant"):
        st.markdown(turn["answer"])
        if turn["contexts"]:
            with st.expander(
                f"Frage {turn_index}: "
                f"{len(turn['contexts'])} wichtigste Textstellen anzeigen"
            ):
                st.caption(
                    f"**Verwendete Suchvarianten:** "
                    f"{', '.join(turn['search_queries'])}"
                )
                for index, text_chunk in enumerate(turn["contexts"], start=1):
                    st.markdown(f"**Platz {index}:**")
                    st.info(text_chunk)
        else:
            st.warning(
                "Qdrant hat zu dieser Anfrage keine passenden Textstellen gefunden."
            )

# 5. Neue Anfrage verarbeiten
if user_query:
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("1/3 Übersetze Frage in juristische Suchbegriffe..."):
            search_queries = expand_search_queries(user_query)

        with st.spinner("2/3 Durchsuche Qdrant & sortiere Treffer..."):
            relevant_contexts = search_documents(search_queries)

        with st.spinner("3/3 Formuliere juristische Antwort..."):
            ai_answer = generate_rag_answer(user_query, relevant_contexts)

        st.markdown(ai_answer)

        if relevant_contexts:
            with st.expander(
                f"Neue Frage: {len(relevant_contexts)} wichtigste "
                "Textstellen anzeigen"
            ):
                st.caption(
                    f"**Verwendete Suchvarianten:** {', '.join(search_queries)}"
                )
                for index, text_chunk in enumerate(relevant_contexts, start=1):
                    st.markdown(f"**Platz {index}:**")
                    st.info(text_chunk)
        else:
            st.warning(
                "Qdrant hat zu dieser Anfrage keine passenden Textstellen gefunden."
            )

    st.session_state.chat_history.append(
        {
            "question": user_query,
            "answer": ai_answer,
            "search_queries": search_queries,
            "contexts": relevant_contexts,
        }
    )
