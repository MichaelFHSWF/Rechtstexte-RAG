# Juristischer Dokumenten-Assistent (RAG)

Dieses Projekt ist ein praxisnahes Tutorial für die Modulveranstaltung **Datenbanksysteme (DBS)** unter Leitung von Dr. Walter Freyn im Studiengang Angewandte Künstliche Intelligenz (HS-SWF). Es demonstriert den Aufbau eines modernen **Retrieval-Augmented-Generation-Systems (RAG)** unter Verwendung der Vektordatenbank Qdrant zur präzisen Abfrage deutscher Rechtstexte.

Die Streamlit-Anwendung beantwortet Fragen zu den PDF-Dokumenten im Ordner `data/`. Sie sucht passende Textstellen in einer lokalen Qdrant-Vektordatenbank und lässt daraus eine Antwort mit Quellenangaben erstellen.

> **Hinweis:** Die Anwendung unterstützt die Recherche, ersetzt aber keine Rechtsberatung. Nutzerfragen und gefundene Textauszüge werden zur Anfrageverarbeitung an die Groq-API übermittelt.

## Projektstruktur

```text
Rechtstexte-RAG/
├── data/                              # PDF-Dokumente, die indexiert werden
│   ├── 260818_Handbuch_EFT_barrierefrei.pdf
│   ├── 260818_Handbuch_EGT_barrierefrei.pdf
│   ├── Richtlinie-EFT-03-07-2024.pdf
│   └── Richtlinie-EGS-18-04-2023.pdf
├── app.py                             # Streamlit-Oberfläche und Chat-Ablauf
├── database.py                        # PDF-Verarbeitung, Qdrant-Suche und Re-Ranking
├── llm_service.py                     # Groq-Anbindung, Suchvarianten und Antwortprompt
├── docker-compose.yml                 # Qdrant mit lokalen Ports und Datenspeicher
├── requirements.txt                   # Python-Abhängigkeiten
├── Beispiel.env                       # Vorlage für API-Schlüssel
├── start.bat                          # Windows-Startskript
├── qdrant_storage.zip                 # Optionaler Snapshot des vorindexierten Qdrant-Speichers
├── qdrant_storage/                    # Lokaler Qdrant-Speicher (wird erstellt oder entpackt)
└── Readme.md
```

`.env`, `.venv/` und `qdrant_storage/` sind lokale Dateien bzw. Daten und werden nicht ins Git-Repository eingecheckt.

## Voraussetzungen

- Windows
- Python 3.11 oder neuer
- Docker Desktop, gestartet
- Ein Groq-API-Schlüssel

## Schnellstart unter Windows

1. Starte `start.bat`.
2. Beim ersten Start wird aus `Beispiel.env` eine `.env`-Datei angelegt und im Editor geöffnet. Trage dort deinen Groq-Schlüssel bei `GROQ_API_KEY` ein, speichere die Datei und schließe den Editor.
3. Bestätige anschließend das Konsolenfenster. Das Skript startet Qdrant, richtet beim ersten Lauf `.venv` samt Python-Abhängigkeiten ein und startet die Streamlit-Anwendung.
4. Öffne [http://localhost:8501](http://localhost:8501), falls sich der Browser nicht automatisch öffnet.

Beim ersten Start kann der Download der Embedding- und Re-Ranking-Modelle einige Zeit dauern.

## Manueller Start

Führe die folgenden Befehle in PowerShell im Projektordner aus:

```powershell
# Einmalig: Python-Umgebung einrichten und Abhängigkeiten installieren
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Einmalig: Konfiguration anlegen und bearbeiten
Copy-Item Beispiel.env .env
notepad .env

# Bei jedem Start: Qdrant starten
docker compose up -d

# Bei jedem Start: Streamlit starten
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Ersetze in `.env` den Platzhalter in `GROQ_API_KEY` durch deinen persönlichen Schlüssel. `GEMINI_API_KEY` in der Vorlage wird von der aktuellen Anwendung nicht verwendet. Beende Streamlit mit `Strg+C`; Qdrant kann bei Bedarf mit `docker compose down` gestoppt werden.

## Qdrant-Datenbank und PDF-Index

Qdrant ist unter [http://localhost:6333/dashboard](http://localhost:6333/dashboard) erreichbar. Docker Compose veröffentlicht außerdem Port `6334` für gRPC und speichert die Daten im Ordner `qdrant_storage/`.

Die Datei `qdrant_storage.zip` enthält einen vorhandenen Datenbank-Snapshot. Sie ist optional:

- **Vorhandenen Index laden:** Entpacke das Archiv im Projektordner, sodass `qdrant_storage/` direkt neben `docker-compose.yml` liegt. Das muss vor dem Start von Qdrant geschehen. Wenn die Collection `rechtstexte_hybrid` vorhanden ist, verwendet die Anwendung sie und überspringt die PDF-Indexierung.
- **Index neu erstellen:** Lass das Archiv unangetastet und starte die Anwendung mit leerem Qdrant-Speicher. Beim ersten Start werden alle PDFs aus `data/` indexiert.

Die PDF-Dateien werden beim Indexieren seitenweise ausgelesen, bereinigt, in Textabschnitte von 1.200 Zeichen mit 250 Zeichen Überlappung geteilt und mit Dateiname sowie Seitenzahl versehen. Für neue oder geänderte PDFs muss die Collection `rechtstexte_hybrid` im Qdrant-Dashboard gelöscht und anschließend die Streamlit-Anwendung neu gestartet werden. Beim nächsten Start wird der Index aus den aktuellen Dateien in `data/` aufgebaut.

## Eigene Dokumente als Datenbasis verwenden

Du kannst die mitgelieferten PDFs durch eigene Dokumente ersetzen. Die Anwendung erstellt dafür lokal in Qdrant die Collection `rechtstexte_hybrid`; eine separate oder externe Vektordatenbank musst du nicht anlegen. Unterstützt werden derzeit PDF-Dateien, die direkt im Ordner `data/` liegen. Unterordner und andere Dateiformate werden nicht eingelesen.

1. Beende die laufende Streamlit-Anwendung mit `Strg+C`.
2. Verschiebe die vorhandenen PDFs aus `data/` an einen anderen Ort, wenn sie nicht Teil deiner Wissensbasis sein sollen. Lege anschließend deine eigenen PDFs direkt in `data/`.
3. Verwende nicht den mitgelieferten Snapshot `qdrant_storage.zip`, wenn du mit einem frischen Index beginnen möchtest. Falls du ihn bereits entpackt oder Qdrant zuvor mit einer bestehenden Datenbank verwendet hast, starte Qdrant bei Bedarf mit `docker compose up -d` und lösche im [Qdrant-Dashboard](http://localhost:6333/dashboard) die Collection `rechtstexte_hybrid`.
4. Starte die Anwendung wieder mit `start.bat` oder mit dem manuellen Streamlit-Befehl aus dem vorherigen Abschnitt. Beim Start ohne vorhandene Collection werden die PDFs aus `data/` indexiert. Warte, bis die Meldung über die erfolgreiche Initialisierung erscheint, und stelle dann deine Fragen im Chat.

Es muss mindestens eine PDF-Datei in `data/` liegen. Solange die Collection bereits existiert, überspringt die Anwendung die Indexierung. Wenn du später Dokumente hinzufügst, entfernst oder austauschst, lösche daher die Collection im Dashboard und starte Streamlit neu, damit der Index neu aufgebaut wird.

## So funktioniert die Suche

1. `database.py` erzeugt lokale deutsche Dense-Embeddings mit `jinaai/jina-embeddings-v2-base-de` sowie Sparse-Embeddings mit `Qdrant/bm25`.
2. `llm_service.py` erweitert die Frage über Groq (Modell: openai/gpt-oss-120b) um bis zu drei juristische Suchvarianten.
3. `database.py` führt eine hybride Suche in Qdrant aus, entfernt doppelte Textstellen und sortiert die Treffer mit FlashRank (`ms-marco-MultiBERT-L-12`) neu.
4. Groq formuliert anhand der gefundenen Auszüge eine Antwort. Die Oberfläche zeigt die verwendeten Suchvarianten und Quellen aufklappbar an.

Die Antwortgenerierung und Suchvariantenerstellung benötigen einen gültigen `GROQ_API_KEY`. Die Dokumente und der Qdrant-Speicher liegen lokal; Fragen und für die Antwort verwendete Textauszüge werden an Groq gesendet. Der Chatverlauf wird nur in der Streamlit-Sitzung gehalten und beim Neustart der Anwendung zurückgesetzt.

## Fehlerbehebung

- **Docker oder Qdrant ist nicht erreichbar:** Prüfe, ob Docker Desktop läuft und Qdrant gestartet ist. Das Dashboard sollte unter `http://localhost:6333/dashboard` erreichbar sein.
- **Groq-Authentifizierungsfehler:** Prüfe, ob in `.env` ein gültiger Schlüssel unter `GROQ_API_KEY` eingetragen ist.
- **PDF-Änderungen werden nicht berücksichtigt:** Lösche die Collection `rechtstexte_hybrid` im Qdrant-Dashboard und starte Streamlit neu, damit die PDFs erneut indexiert werden.
- **Änderungen an Python-Dateien greifen nicht:** Beende Streamlit mit `Strg+C` und starte es erneut.


## Hinweis zur KI-Unterstützung (Transparenz)

Dieses Tutorial und die zugrunde liegende Software-Architektur wurden im Rahmen der Veranstaltung *Datenbanksysteme* in einem iterativen Dialog mit **Google Gemini** (einem Large Language Model von Google) entwickelt. 

Die KI diente dabei als Sparringspartner und Entwicklungsassistent für folgende Aufgaben:
* **Architektur-Design:** Konzeption der modularen Trennung (`app.py`, `database.py`, `llm_service.py`) sowie der Advanced-RAG-Pipeline (Hybrid-Search, Multi-Query Expansion und Re-Ranking).
* **Code-Generierung & Debugging:** Unterstützung bei der Implementierung der LangChain- und Qdrant-Schnittstellen sowie beim Lösen von Umgebungs- und Paketkonflikten unter Windows.
* **Dokumentation:** Strukturierung und Ausformulierung dieser `README.md`.

Alle architektonischen Entscheidungen, die Auswahl geeigneter Modelle für deutsche Rechtstexte sowie die empirische Evaluation (Vergleich zwischen lokalem RAG und Long-Context-LLMs) wurden eigenständig geprüft, getestet und validiert.
