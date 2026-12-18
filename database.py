import os
import re

import streamlit as st
from flashrank import Ranker, RerankRequest
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient

from model_cache import DENSE_MODEL, RERANK_MODEL, SPARSE_MODEL, flashrank_dir

COLLECTION_NAME = "rechtstexte_hybrid"
URL_QDRANT = os.getenv("QDRANT_URL", "http://localhost:6333")


# Ressourcen werden pro Prozess einmal erzeugt und von allen Sitzungen geteilt.
@st.cache_resource(show_spinner=False)
def get_client() -> QdrantClient:
    return QdrantClient(url=URL_QDRANT)


@st.cache_resource(show_spinner=False)
def get_dense_embeddings() -> FastEmbedEmbeddings:
    """Deutsches Jina-Modell für die semantische Suche."""
    return FastEmbedEmbeddings(model_name=DENSE_MODEL)


@st.cache_resource(show_spinner=False)
def get_sparse_embeddings() -> FastEmbedSparse:
    """BM25 mit deutschem Stemming und deutschen Stoppwörtern."""
    return FastEmbedSparse(model_name=SPARSE_MODEL, language="german")


@st.cache_resource(show_spinner=False)
def get_reranker() -> Ranker:
    """Mehrsprachiges FlashRank-Modell."""
    return Ranker(model_name=RERANK_MODEL, cache_dir=flashrank_dir())


MODEL_LOADERS = {
    "dense": get_dense_embeddings,
    "sparse": get_sparse_embeddings,
    "rerank": get_reranker,
}


@st.cache_resource(show_spinner=False)
def get_vector_store() -> QdrantVectorStore:
    return QdrantVectorStore(
        client=get_client(),
        collection_name=COLLECTION_NAME,
        embedding=get_dense_embeddings(),
        sparse_embedding=get_sparse_embeddings(),
        retrieval_mode=RetrievalMode.HYBRID,
    )


def list_pdfs(folder: str) -> list[str]:
    if not os.path.isdir(folder):
        return []
    return sorted(name for name in os.listdir(folder) if name.lower().endswith(".pdf"))


def count_indexed_chunks() -> int | None:
    """Anzahl der Textabschnitte im Index oder None, wenn die Collection fehlt."""
    client = get_client()
    if not client.collection_exists(COLLECTION_NAME):
        return None
    return client.count(COLLECTION_NAME, exact=True).count


def clean_pdf_text(text: str) -> str:
    """Repariert zerrissene Wörter und überflüssige Zeilenumbrüche aus mehrspaltigen Rechtstexten."""
    # Silbentrennung am Zeilenende zusammenfügen: "Verord-\nnung" -> "Verordnung"
    text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)
    # Einzelne Zeilenumbrüche mitten im Satz durch Leerzeichen ersetzen, Absätze erhalten
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r" +", " ", text)
    return text.strip()


def initialize_vector_store(folder: str) -> None:
    """Liest alle PDFs ein, bereinigt den Text und baut den Qdrant-Index neu auf."""
    client = get_client()
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=250)
    chunks = []
    for file_name in list_pdfs(folder):
        # PyMuPDF erkennt mehrspaltige Layouts, z. B. in EU-Verordnungen
        documents = PyMuPDFLoader(os.path.join(folder, file_name)).load()
        for document in documents:
            document.page_content = clean_pdf_text(document.page_content)
        for chunk in splitter.split_documents(documents):
            page = chunk.metadata.get("page", 0) + 1
            chunk.page_content = f"[Quelle: {file_name}, Seite {page}]\n{chunk.page_content}"
            chunks.append(chunk)

    if chunks:
        QdrantVectorStore.from_documents(
            documents=chunks,
            embedding=get_dense_embeddings(),
            sparse_embedding=get_sparse_embeddings(),
            url=URL_QDRANT,
            collection_name=COLLECTION_NAME,
            retrieval_mode=RetrievalMode.HYBRID,
        )


def retrieve_candidates(queries: list[str], k_per_query: int = 10) -> list[str]:
    """Hybrid-Suche für alle Suchvarianten; liefert die Treffer ohne Duplikate."""
    if not get_client().collection_exists(COLLECTION_NAME):
        return []
    store = get_vector_store()
    unique_texts = dict.fromkeys(
        doc.page_content for query in queries for doc in store.similarity_search(query, k=k_per_query)
    )
    return list(unique_texts)


def rerank_passages(query: str, texts: list[str], top_k: int = 10) -> list[str]:
    """Bewertet die Kandidaten mit FlashRank anhand der Originalfrage und liefert die besten."""
    if not texts:
        return []
    passages = [{"id": i, "text": text} for i, text in enumerate(texts)]
    ranked = get_reranker().rerank(RerankRequest(query=query, passages=passages))
    return [item["text"] for item in ranked[:top_k]]
