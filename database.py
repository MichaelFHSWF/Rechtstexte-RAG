# database.py
import os
import re
import streamlit as st
from qdrant_client import QdrantClient

from langchain_qdrant import QdrantVectorStore, FastEmbedSparse, RetrievalMode
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from flashrank import Ranker, RerankRequest

COLLECTION_NAME = "rechtstexte_hybrid"
URL_QDRANT = "http://localhost:6333"

@st.cache_resource
def get_vector_store():
    """Initialisiert das deutsche Jina-Modell, BM25 und den Vector Store (Cached)."""
    dense_embeddings = FastEmbedEmbeddings(model_name="jinaai/jina-embeddings-v2-base-de")
    # Option B: Höhere juristische Präzision (etwas langsamer auf CPU)
    # dense_embeddings = FastEmbedEmbeddings(model_name="intfloat/multilingual-e5-large")
    # Option C: Höchste Präzision, DSGVO-konform, aber sehr langsam auf CPU: "qwen3-embedding:4b" (Achtung: nicht in FastEmbed verfügbar)
    
    # Sparse-Modell mit deutschem Stemming & Stoppwörtern
    sparse_embeddings = FastEmbedSparse(
    model_name="Qdrant/bm25",
    kwargs={"language": "german"}
    )
    #Alternative: sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm42-all-minilm-l6-v2-attentions")
    
    client = QdrantClient(url=URL_QDRANT)
    
    store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=dense_embeddings,
        sparse_embedding=sparse_embeddings,
        retrieval_mode=RetrievalMode.HYBRID
    )
    return store

@st.cache_resource
def get_reranker():
    """Lädt das mehrsprachige FlashRank-Modell einmalig in den Cache."""
    return Ranker(model_name="ms-marco-MultiBERT-L-12", cache_dir="./opt")

def clean_pdf_text(text: str) -> str:
    """Repariert zerrissene Wörter und überflüssige Zeilenumbrüche aus mehrspaltigen Rechtstexten."""
    # 1. Silbentrennungen am Zeilenende wieder zusammenfügen ("Verord-\nnung" -> "Verordnung")
    text = re.sub(r'(\w+)-\n(\w+)', r'\1\2', text)
    # 2. Harte Zeilenumbrüche mitten im Satz durch ein Leerzeichen ersetzen
    text = re.sub(r'(?<!\n)\n(?!\n)', ' ', text)
    # 3. Mehrfache Leerzeichen reduzieren
    text = re.sub(r' +', ' ', text)
    return text.strip()

def initialize_vector_store(folder_path: str = "data"):
    """Liest alle PDFs spaltenrichtig aus, bereinigt den Text und speichert sie in Qdrant."""
    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"Ordner '{folder_path}' wurde nicht gefunden.")
        
    client = QdrantClient(url=URL_QDRANT)
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)
        
    all_chunks = []
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200, 
        chunk_overlap=250
    )
    
    pdf_files = [f for f in os.listdir(folder_path) if f.lower().endswith('.pdf')]
    if not pdf_files:
        return

    for file_name in pdf_files:
        full_path = os.path.join(folder_path, file_name)
        # NEU: PyMuPDFLoader erkennt Spalten in EU-Verordnungen korrekt
        loader = PyMuPDFLoader(full_path)
        documents = loader.load()
        
        # Text jeder Seite vor dem Splitten bereinigen
        for doc in documents:
            doc.page_content = clean_pdf_text(doc.page_content)
            
        file_chunks = text_splitter.split_documents(documents)
        
        for chunk in file_chunks:
            seite = chunk.metadata.get("page", 0) + 1
            chunk.page_content = f"[Quelle: {file_name}, Seite {seite}]\n{chunk.page_content}"
            
        all_chunks.extend(file_chunks)
        
    if not all_chunks:
        return

    dense_embeddings = FastEmbedEmbeddings(model_name="jinaai/jina-embeddings-v2-base-de")
    sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25", kwargs={"language": "german"})
    
    QdrantVectorStore.from_documents(
        documents=all_chunks,
        embedding=dense_embeddings,
        sparse_embedding=sparse_embeddings,
        url=URL_QDRANT,
        collection_name=COLLECTION_NAME,
        retrieval_mode=RetrievalMode.HYBRID
    )

def search_documents(queries: list[str], initial_k_per_query: int = 10, final_top_k: int = 10) -> list[str]:
    """Sucht nach allen generierten Suchvarianten, entfernt Duplikate und sortiert per Re-Ranker."""
    try:
        client = QdrantClient(url=URL_QDRANT)
        if not client.collection_exists(COLLECTION_NAME):
            return []
            
        store = get_vector_store()
        unique_texts = set()
        
        # 1. Für jede Suchvariante Kandidaten aus Qdrant holen
        for q in queries:
            results = store.similarity_search(q, k=initial_k_per_query)
            for doc in results:
                unique_texts.add(doc.page_content)
                
        if not unique_texts:
            return []

        passages = [{"id": i, "text": text} for i, text in enumerate(unique_texts)]

        # 2. FlashRank bewertet alle gesammelten Kandidaten anhand der Hauptfrage (queries[0])
        ranker = get_reranker()
        rerank_request = RerankRequest(query=queries[0], passages=passages)
        reranked_results = ranker.rerank(rerank_request)
        
        # Die besten 10 Abschnitte zurückgeben
        return [item["text"] for item in reranked_results[:final_top_k]]
        
    except Exception as e:
        print(f"Fehler bei Multi-Query-Suche: {e}")
        return []
