# Juristischer Dokumenten-Assistent mit Qdrant & Advanced RAG

---

## Architektur & Technologie-Stack

Um eine hohe Treffsicherheit bei komplexen juristischen Texten zu erreichen, setzt das System auf eine mehrstufige **Advanced-RAG-Pipeline**:

1. **Vektordatenbank (Qdrant via Docker):** Persistente Speicherung der Dokumenten-Vektoren in einem lokalen Docker-Container.
2. **Hybride Suche (Dense + Sparse):**
   * **Semantische Suche (Dense):** Nutzt das speziell für die deutsche Sprache trainierte Modell `jinaai/jina-embeddings-v2-base-de` (768 Dimensionen, bis zu 8.192 Tokens Kontextlänge).
   * **Schlüsselwortsuche (Sparse):** Nutzt `Qdrant/bm25` für exakte Paragraphen- und Begriffstreffer ohne englisches Stemming.
3. **Metadaten-Injektion:** Jeder Text-Chunk wird vor der Vektorisierung mit Dateiname und Seitenzahl (`[Quelle: Datei.pdf, Seite X]`) angereichert, um Kontextverlust bei mehreren Dokumenten zu verhindern.
4. **Multi-Query Expansion:** Umgangssprachliche Nutzerfragen werden vor der Datenbanksuche durch das LLM in juristische Fachbegriffe und Suchvarianten übersetzt.
5. **Re-Ranking (FlashRank):** Ein mehrsprachiger Cross-Encoder (`ms-marco-MultiBERT-L-12`) bewertet die Top-Kandidaten aus Qdrant neu und sortiert die relevantesten Absätze nach oben.
6. **LLM & Frontend:** Schnelle Antwortgenerierung über die **Groq API** (`openai/gpt-oss-120b`) mit einer interaktiven **Streamlit**-Weboberfläche inklusive Quellen-Inspektor und scrollbarem Chatverlauf.

---

## Projektstruktur

```text
qdrant_Tutorial/
├── data/                   # Ordner für die zu indexierenden PDF-Rechtstexte
├── qdrant_storage/         # Lokaler Speicherort der Qdrant-Datenbank (wird durch Docker erzeugt)
├── app.py                  # Streamlit-Frontend & Chat-Logik
├── database.py             # Qdrant-Anbindung, Hybrid-Search & FlashRank Re-Ranking
├── llm_service.py          # Groq-Schnittstelle, Multi-Query & Prompt-Engineering
├── docker-compose.yml      # Konfiguration für den Qdrant-Container
├── requirements.txt        # Alle benötigten Python-Abhängigkeiten
├── .env                    # API-Schlüssel (nicht im Git-Repository enthalten!)
└── Readme.md               # Projektdokumentation
```

---

## Schritt-für-Schritt-Anleitung (Setup)

### 1. Voraussetzungen
* **Python 3.11+** installiert
* **Docker Desktop** installiert und im Hintergrund gestartet (Statusanzeige muss grün leuchten)
* Ein kostenloser API-Key von **[Groq Cloud](https://groq.com)**

### 2. Repository klonen & Virtuelle Umgebung einrichten
Öffne ein Terminal (z. B. in VS Code) im Projektordner und führe folgende Befehle aus:

```powershell
# 1. Isolierte virtuelle Umgebung erstellen
python -m venv .venv

# 2. (Nur unter Windows) Skriptausführung für diese Sitzung erlauben
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process

# 3. Virtuelle Umgebung aktivieren
.\.venv\Scripts\Activate.ps1

# 4. Abhängigkeiten installieren
pip install -r requirements.txt
```

### 3. API-Key hinterlegen
Erstelle im Hauptverzeichnis eine Datei namens **`.env`** und trage deinen Groq-Schlüssel ein:
```env
GROQ_API_KEY=gsk_dein_persoenlicher_api_key_hier
```
Achtung: Qdrant-Datenbank muss zunächst entzippt werden!

### 4. Qdrant-Datenbank via Docker starten
Starte den Vektordatenbank-Container im Hintergrund:
```powershell
docker compose up -d
```
*Überprüfung:* Unter `http://localhost:6333/dashboard` ist nun die Weboberfläche von Qdrant erreichbar.

### 5. PDF-Dokumente ablegen & App starten
1. Lege 2 bis 3 PDF-Dokumente (z. B. Prüfungsordnungen oder Gesetzestexte) in den Ordner **`data/`**.
2. Starte die Streamlit-Anwendung:
```powershell
python -m streamlit run app.py
```
Beim ersten Start werden die Embedding-Modelle heruntergeladen und die PDFs indexiert. Alle weiteren Starts überspringen diesen Schritt und laden die bestehende Datenbank aus Docker in wenigen Sekunden.

---

## Chat-Oberfläche

Die Anwendung verhält sich wie ein moderner Chat mit mehreren Nachrichten:

* Jede Frage und die zugehörige Antwort bleiben während der laufenden Browser-Sitzung sichtbar.
* Der Chatverlauf wird in einem eigenen, 600 Pixel hohen Bereich mit vertikaler Scrollleiste dargestellt. Dadurch bleiben auch ältere Fragen erreichbar, ohne die Eingabe aus dem Blick zu verlieren.
* Die Quellen einer Antwort können weiterhin über den jeweiligen Expander geöffnet werden.
* Der Verlauf wird über Streamlits `st.session_state` gespeichert. Er gilt pro Browser-Tab und wird beim Schließen des Tabs oder beim Neustart des Streamlit-Servers zurückgesetzt; eine dauerhafte Chat-Historie ist nicht Bestandteil der Anwendung.

Für diese Erweiterung werden keine zusätzlichen Python-Pakete benötigt. Die benötigten Chat-Komponenten (`st.chat_input`, `st.chat_message`, `st.container` und `st.session_state`) sind Bestandteil der in `requirements.txt` festgelegten Streamlit-Version.

---

## Evaluation: RAG vs. Long-Context-LLM

Im Rahmen der Evaluation wurde das aufgebaute RAG-System mit großen, kommerziellen Browser-LLMs (z. B. Google Gemini im direkten PDF-Upload) verglichen:

* **Grenzen des RAG-Ansatzes:** Bei kleinen Dokumentmengen (1–3 PDFs) sind reine Long-Context-Modelle oft überlegen, da sie das gesamte Dokument ohne vorheriges Zerschneiden (*Chunking*) im Arbeitsspeicher halten und Querverweise über Dutzende Seiten hinweg sofort erkennen.
* **Stärken der Qdrant-Architektur:** 
  * **Skalierbarkeit:** Während Browser-LLMs bei Hunderten von Gesetzbüchern an ihre Kontextgrenzen und Kostenlimits stoßen, durchsucht Qdrant Tausende Dokumente in Millisekunden.
  * **Nachvollziehbarkeit (Explainable AI):** Durch die Metadaten-Injektion und den integrierten Quellen-Expander lässt sich jede Aussage exakt auf PDF und Seitenzahl zurückführen.
  * **Datenschutz & Kontrolle:** Die Datenhaltung erfolgt lokal in Docker, und alle Embedding- sowie Re-Ranking-Schritte laufen ohne Cloud-Abhängigkeit auf der eigenen Hardware.

---

## Fehlerbehebung (Troubleshooting)

* **Datenbank neu aufbauen (z. B. nach Austausch der PDFs):**
  Öffne `http://localhost:6333/dashboard`, lösche die Collection `rechtstexte_hybrid` über das Mülleimer-Symbol und lade die Streamlit-Seite im Browser mit `F5` neu.
* **Docker belegt unter Windows zu viel Speicherplatz:**
  WSL2 gibt gelöschten Speicherplatz nicht automatisch frei. Zum Bereinigen alter Container-Reste hilft im Terminal:
  ```powershell
  docker system prune -a --volumes --force
  ```
* **Änderungen in Unterdateien (`database.py` / `llm_service.py`) greifen nicht:**
  Beende Streamlit im Terminal mit `Strg + C` und starte es mit `python -m streamlit run app.py` neu.


## Informationsfluss & Systemarchitektur

```mermaid
flowchart TD
    %% Farb-Definitionen
    classDef storage fill:#e1f5fe,stroke:#0288d1,stroke-width:2px,color:#000
    classDef ai fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px,color:#000
    classDef ui fill:#e8f5e9,stroke:#388e3c,stroke-width:2px,color:#000
    classDef config fill:#fff3e0,stroke:#f57c00,stroke-width:2px,color:#000

    %% Konfigurations- und Infrastrukturebene
    subgraph Infrastruktur & Konfiguration
        ENV[".env Datei\n(GROQ_API_KEY)"]
        Docker[("Docker Container: Qdrant\nPort 6333 (REST) / 6334 (gRPC)\nVolume: ./qdrant_storage")]
    end

    %% Phase 1: Indexierung
    subgraph Phase 1: Einmalige Indexierung [database.py]
        PDF[("PDF-Dokumente\n(Ordner: data/)")] --> Check{"Collection\nvorhanden?"}
        Check -- "Nein (Erststart)" --> Split["RecursiveCharacterTextSplitter\n(1.200 Zeichen + Quellen-Injektion)"]
        Split --> Emb1["Lokale Embeddings (CPU)\nJina-Deutsch (Dense) + BM42 (Sparse)"]
        Emb1 -- "HTTP localhost:6333" --> Docker
        Check -- "Ja" --> Skip["Überspringe Indexierung"]
    end

    %% Phase 2: Abfrage & Antwort
    subgraph Phase 2: Nutzeranfrage & Antwort [app.py & llm_service.py]
        User(["Nutzerfrage\n(Streamlit UI - app.py)"]) --> MQ["Multi-Query Expansion\n(llm_service.py -> Groq API)"]
        ENV -. "Authentifizierung" .-> MQ
        MQ -- "Originalfrage + 3 juristische Varianten" --> Search["Hybride Suche\n(database.py)"]
        Docker <-- "RRF-Fusion (Dense + Sparse)" --> Search
        Search --> Candidates["Top-Kandidaten sammeln\n(Duplikate entfernen)"]
        Candidates --> Rerank["Cross-Encoder Re-Ranking\n(FlashRank: ms-marco-MultiBERT)"]
        Rerank -- "Top 5–10 relevante Absätze" --> Context["Prompt-Konstruktion\n(Frage + sortierte Quellen-Chunks)"]
        Context --> LLM["Antwort-Generierung\n(Groq API: openai/gpt-oss-120b)"]
        ENV -. "Authentifizierung" .-> LLM
        LLM --> Output(["Antwort + Aufklappbare Quellen\n(Streamlit UI - st.expander)"])
    end

    %% Styling zuweisen
    class PDF,Docker storage
    class Emb1,MQ,Rerank,LLM ai
    class User,Output ui
    class ENV,Check,Skip config
```

## Hinweis zur KI-Unterstützung (Transparenz)

Dieses Tutorial und die zugrunde liegende Software-Architektur wurden im Rahmen der Veranstaltung *Datenbanksysteme* in einem iterativen Dialog mit **Google Gemini** (einem Large Language Model von Google) entwickelt. 

Die KI diente dabei als Sparringspartner und Entwicklungsassistent für folgende Aufgaben:
* **Architektur-Design:** Konzeption der modularen Trennung (`app.py`, `database.py`, `llm_service.py`) sowie der Advanced-RAG-Pipeline (Hybrid-Search, Multi-Query Expansion und Re-Ranking).
* **Code-Generierung & Debugging:** Unterstützung bei der Implementierung der LangChain- und Qdrant-Schnittstellen sowie beim Lösen von Umgebungs- und Paketkonflikten unter Windows.
* **Dokumentation:** Strukturierung und Ausformulierung dieser `README.md`.

Alle architektonischen Entscheidungen, die Auswahl geeigneter Modelle für deutsche Rechtstexte sowie die empirische Evaluation (Vergleich zwischen lokalem RAG und Long-Context-LLMs) wurden eigenständig geprüft, getestet und validiert.
