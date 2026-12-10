# app.py
import streamlit as st
from qdrant_client import QdrantClient
from database import initialize_vector_store, search_documents
from llm_service import generate_rag_answer, expand_search_queries

# 1. Seiteneinstellungen
st.set_page_config(page_title="Rechtstext-Assistent (RAG)", page_icon="⚖️")
st.title("Juristischer Dokumenten-Assistent")
st.markdown("Stelle Fragen zu deinen hinterlegten Rechtstexten und Ordnungen.")

DOKUMENTEN_ORDNER = "data"
check_client = QdrantClient(url="http://localhost:6333")
st.session_state.setdefault("chat_history", [])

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

# 3. WICHTIG: Das Chat-Eingabefeld definiert die Variable 'user_query'!
user_query = st.chat_input("Deine juristische Frage eingeben...")

# 4. Chatverlauf anzeigen und neue Eingaben mit Multi-Query, Re-Ranking und
# Quellen-Anzeige verarbeiten. Der Container erhält eine eigene Scrollleiste,
# damit auch lange Gespräche und frühere Fragen erreichbar bleiben.
with st.container(height=600, border=False):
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

    if user_query:
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            # Schritt 1: Frage in juristische Suchbegriffe übersetzen
            with st.spinner("1/3 Übersetze Frage in juristische Suchbegriffe..."):
                search_queries = expand_search_queries(user_query)

            # Schritt 2: Hybride Suche + Re-Ranking ausführen
            with st.spinner("2/3 Durchsuche Qdrant & sortiere Treffer..."):
                relevant_contexts = search_documents(search_queries)

            # Schritt 3: Antwort formulieren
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
