# Juristischer Dokumenten-Assistent (RAG)

Dieses Projekt ist ein praxisnahes Tutorial für die Modulveranstaltung **Datenbanksysteme (DBS)** unter Leitung von Dr. Walter Freyn im Studiengang Angewandte Künstliche Intelligenz (HS-SWF). Es demonstriert den Aufbau eines modernen **Retrieval-Augmented-Generation-Systems (RAG)** unter Verwendung der Vektordatenbank Qdrant zur präzisen Abfrage deutscher Rechtstexte.

Die Streamlit-Anwendung beantwortet Fragen zu den PDF-Dokumenten im Ordner `data/`. Sie sucht passende Textstellen in einer lokalen Qdrant-Vektordatenbank und lässt daraus eine Antwort mit Quellenangaben erstellen.

> **Hinweis:** Die Anwendung unterstützt die Recherche, ersetzt aber keine Rechtsberatung. Je nach `LLM_PROVIDER` werden Nutzerfragen und gefundene Textauszüge an Groq oder OpenAI übermittelt oder lokal durch Ollama verarbeitet.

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
├── model_cache.py                     # Modellnamen, Cache-Erkennung und -Größe
├── llm_providers.py                   # Anbieterliste und Standardmodelle
├── llm_service.py                     # Anbieterwahl, Suchvarianten und Antwortprompt
├── llm_groq.py                        # Spezifische Groq-Anbindung
├── llm_openai.py                      # Spezifische OpenAI-Anbindung
├── llm_ollama.py                      # Spezifische lokale Ollama-Anbindung
├── docker_startup.py                  # Konfigurationsprüfung und Start im Container
├── tests/                             # Unit-Tests (laufen im Container)
├── Dockerfile                         # Streamlit-Image mit Python und Abhängigkeiten
├── docker-compose.yml                 # Streamlit und Qdrant
├── requirements.txt                   # Python-Abhängigkeiten im Image
├── Beispiel.env                       # Vorlage für Anbieter und API-Schlüssel
├── start.bat                          # Windows-Startskript
├── start.sh                           # macOS-/Linux-Startskript
├── qdrant_storage.zip                 # Optionaler Snapshot des vorindexierten Qdrant-Speichers
├── qdrant_storage/                    # Lokaler Qdrant-Speicher (wird erstellt oder entpackt)
└── Readme.md
```

`.env`, `.venv/` und `qdrant_storage/` sind lokale Dateien bzw. Daten und werden nicht ins Git-Repository eingecheckt.

## Voraussetzungen

- Laufendes Docker Desktop (macOS/Windows) oder Docker Engine (Linux) mit aktuellem Compose-Plugin; unter Windows Linux-Container verwenden.
- Ein API-Schlüssel für Groq oder OpenAI oder eine lokal installierte Ollama-Instanz mit geladenem Modell

## Schnellstart

1. **Einmalig:** Kopiere [Beispiel.env](./Beispiel.env) nach `.env` und konfiguriere den Anbieter.
2. **Starten:** Im Projektordner auf macOS/Linux `./start.sh` (oder `sh start.sh`), unter Windows `.\start.bat` ausführen.
3. **Öffnen:** Nach erfolgreichem Start ist die Oberfläche unter [http://localhost:8501](http://localhost:8501) erreichbar.

Die Skripte prüfen Docker und die `.env`-Konfiguration, bevor sie das App-Image bauen und die Dienste starten. Die Prüfung läuft in einem kurzlebigen Python-Container; auf dem Host ist kein Python nötig. Geprüft wird, ob erforderliche Werte vorhanden und plausibel sind. Die Gültigkeit von API-Schlüsseln und der Zugriff auf LLM-Modelle zeigen sich erst beim Anbieteraufruf. Beim ersten Öffnen der Oberfläche kann die Indexierung samt Modell-Downloads länger dauern. Das Docker-Volume `model_cache` hält die Modell-Caches über Neustarts hinweg.

Nach dem Start geben die Skripte die Befehle zum Beenden und Deinstallieren sowie die Adressen von Qdrant-Dashboard und Oberfläche aus.

In der Oberfläche zeigt ein Statusfeld am unteren Rand der Seitenleiste die Größe des Modell-Caches samt Name und lokalem Pfad des Docker-Volumes (wie `docker volume inspect`; unter macOS und Windows liegt dieser Pfad in der VM von Docker Desktop), die Anzahl indexierter Textabschnitte, den aktiven LLM-Anbieter und die laufende Aktivität (Modell-Download, Indexierung, Embedding und Hybrid-Suche, Reranking, LLM-Anfragen). Ab neun PDFs erhält die Dokumentliste eine eigene Scrollleiste.

- **Beenden:** `docker compose down`. Qdrant-Daten und Modell-Caches bleiben erhalten.
- **Deinstallieren:** `docker compose --profile tools down --rmi all --volumes --remove-orphans` entfernt Container, Images und den Modell-Cache. Optional löscht `rm -rf qdrant_storage` (Windows: `rmdir /s /q qdrant_storage`) den Qdrant-Index unwiderruflich. `data/` und `.env` bleiben erhalten.

### LLM-Anbieter konfigurieren

Die Anwendung unterstützt drei Anbieter. `llm_providers.py` definiert Anbieter und Standardmodelle, `llm_service.py` enthält die gemeinsame Prompt- und Anfrageverarbeitung; `llm_groq.py`, `llm_openai.py` und `llm_ollama.py` kapseln die jeweiligen Schnittstellen.

- **Groq (Standard):** Setze `LLM_PROVIDER=groq` und trage einen gültigen Schlüssel in `GROQ_API_KEY` ein. Das Modell lässt sich über `GROQ_MODEL` festlegen (Standard: `openai/gpt-oss-120b`).
- **OpenAI:** Setze `LLM_PROVIDER=openai` und trage einen gültigen Schlüssel in `OPENAI_API_KEY` ein. `OPENAI_MODEL` legt das Chat-Completions-Modell fest (Standard: `gpt-4o-mini`); es muss den Parameter `temperature` unterstützen.
- **Ollama (lokal):** Starte dein vorhandenes Ollama auf dem Host, lade das Modell, z. B. mit `ollama pull llama3.2`, und setze `LLM_PROVIDER=ollama` sowie `OLLAMA_BASE_URL=http://host.docker.internal:11434`. `OLLAMA_MODEL` ist standardmäßig `llama3.2`. Ollama ist kein Compose-Dienst. Unter Linux muss Ollama auf einer für die Docker-Bridge erreichbaren Host-Adresse lauschen (siehe `OLLAMA_HOST`); beschränke den Zugriff auf vertrauenswürdige Schnittstellen. `localhost` und `127.0.0.1` im Container zeigen nicht auf den Host.

Bei Ollama werden Nutzerfragen und gefundene Textauszüge an den lokalen Ollama-Dienst gesendet statt an Groq oder OpenAI. Das ausgewählte Modell muss in Ollama verfügbar sein. Die Beispielkonfiguration enthält leere API-Schlüssel; trage den Schlüssel nur für den gewählten Cloud-Anbieter ein.

## Qdrant-Datenbank und PDF-Index

Qdrant ist unter [http://localhost:6333/dashboard](http://localhost:6333/dashboard) erreichbar. Docker Compose veröffentlicht außerdem Port `6334` für gRPC und speichert die Daten im Ordner `qdrant_storage/`.

Die Datei `qdrant_storage.zip` enthält einen vorhandenen Datenbank-Snapshot. Sie ist optional:

- **Vorhandenen Index laden:** Entpacke das Archiv im Projektordner, sodass `qdrant_storage/` direkt neben `docker-compose.yml` liegt. Das muss vor dem Start von Qdrant geschehen. Wenn die Collection `rechtstexte_hybrid` vorhanden ist, verwendet die Anwendung sie und überspringt die PDF-Indexierung.
- **Index neu erstellen:** Lass das Archiv unangetastet und starte die Anwendung mit leerem Qdrant-Speicher. Beim ersten Öffnen der Oberfläche werden alle PDFs aus `data/` indexiert.

Die PDF-Dateien werden beim Indexieren seitenweise ausgelesen, bereinigt, in Textabschnitte von 1.200 Zeichen mit 250 Zeichen Überlappung geteilt und mit Dateiname sowie Seitenzahl versehen. Für neue oder geänderte PDFs muss die Collection `rechtstexte_hybrid` im Qdrant-Dashboard gelöscht und die Streamlit-Anwendung neu gestartet werden. Beim nächsten Öffnen der Oberfläche wird der Index aus den aktuellen Dateien in `data/` aufgebaut.

## Eigene Dokumente als Datenbasis verwenden

Du kannst die mitgelieferten PDFs durch eigene Dokumente ersetzen. Die Anwendung erstellt dafür lokal in Qdrant die Collection `rechtstexte_hybrid`; eine separate oder externe Vektordatenbank musst du nicht anlegen. Unterstützt werden derzeit PDF-Dateien, die direkt im Ordner `data/` liegen. Unterordner und andere Dateiformate werden nicht eingelesen.

1. Halte die Anwendung mit `docker compose stop app` an.
2. Verschiebe die vorhandenen PDFs aus `data/` an einen anderen Ort, wenn sie nicht Teil deiner Wissensbasis sein sollen. Lege anschließend deine eigenen PDFs direkt in `data/`.
3. Verwende nicht den mitgelieferten Snapshot `qdrant_storage.zip`, wenn du mit einem frischen Index beginnen möchtest. Falls bereits ein Index vorhanden ist, starte bei Bedarf nur Qdrant mit `docker compose up -d qdrant` und lösche im [Qdrant-Dashboard](http://localhost:6333/dashboard) die Collection `rechtstexte_hybrid`.
4. Starte die Anwendung erneut mit `./start.sh` bzw. `.\start.bat`. Beim ersten Öffnen der Oberfläche ohne vorhandene Collection werden die PDFs aus `data/` indexiert.

Es muss mindestens eine PDF-Datei in `data/` liegen. Solange die Collection bereits existiert, überspringt die Anwendung die Indexierung. Wenn du später Dokumente hinzufügst, entfernst oder austauschst, lösche daher die Collection im Dashboard und starte Streamlit neu, damit der Index neu aufgebaut wird.

## So funktioniert die Suche

1. `database.py` erzeugt lokale deutsche Dense-Embeddings mit `jinaai/jina-embeddings-v2-base-de` sowie Sparse-Embeddings mit `Qdrant/bm25`.
2. `llm_service.py` erweitert die Frage über den ausgewählten LLM-Anbieter um bis zu drei juristische Suchvarianten.
3. `database.py` führt eine hybride Suche in Qdrant aus, entfernt doppelte Textstellen und sortiert die Treffer mit FlashRank (`ms-marco-MultiBERT-L-12`) neu.
4. Der ausgewählte LLM-Anbieter formuliert anhand der gefundenen Auszüge eine Antwort. Die Oberfläche zeigt die verwendeten Suchvarianten und Quellen aufklappbar an.

Bei `LLM_PROVIDER=groq` oder `openai` benötigen Suchvariantenerstellung und Antwortgenerierung den jeweiligen API-Schlüssel; Fragen und relevante Textauszüge werden an den gewählten Anbieter gesendet. Bei `LLM_PROVIDER=ollama` wird das konfigurierte Modell lokal über Ollama angesprochen. Dokumente und Qdrant-Speicher liegen lokal; der Chatverlauf bleibt in der Streamlit-Sitzung und wird beim Neustart zurückgesetzt.

## Fehlerbehebung

- **Docker oder Qdrant ist nicht erreichbar:** Prüfe, ob Docker Desktop läuft und Qdrant gestartet ist. Das Dashboard sollte unter `http://localhost:6333/dashboard` erreichbar sein.
- **Groq-Authentifizierungsfehler:** Prüfe, ob in `.env` ein gültiger Schlüssel unter `GROQ_API_KEY` eingetragen ist.
- **OpenAI-Fehler:** Prüfe `OPENAI_API_KEY`, Modellzugriff, Kontingent und ob das gewählte `OPENAI_MODEL` Chat Completions mit `temperature` unterstützt.
- **OpenAI meldet HTTP 429:** Bei fehlendem Kontingent prüfe die API-Abrechnung und Nutzungslimits des Projekts. Ein ChatGPT-Abo enthält kein API-Kontingent. Bei einem vorübergehenden Rate-Limit warte kurz und stelle die Frage erneut.
- **Ollama ist nicht erreichbar:** Prüfe, ob Ollama läuft, `OLLAMA_BASE_URL` stimmt und das unter `OLLAMA_MODEL` konfigurierte Modell geladen wurde.
- **PDF-Änderungen werden nicht berücksichtigt:** Lösche die Collection `rechtstexte_hybrid` im Qdrant-Dashboard und starte Streamlit neu, damit die PDFs erneut indexiert werden.
- **Start bricht ab:** Lies die Meldung des Startskripts und prüfe bei Dienstfehlern `docker compose logs app qdrant`. Bei Änderungen an Konfiguration oder Python-Dateien führe das Startskript erneut aus.


## Hinweis zur KI-Unterstützung (Transparenz)

Dieses Tutorial und die zugrunde liegende Software-Architektur wurden im Rahmen der Veranstaltung *Datenbanksysteme* in einem iterativen Dialog mit **Google Gemini** (einem Large Language Model von Google) entwickelt. 

Die KI diente dabei als Sparringspartner und Entwicklungsassistent für folgende Aufgaben:
* **Architektur-Design:** Konzeption der modularen Trennung (`app.py`, `database.py`, `llm_service.py`) sowie der Advanced-RAG-Pipeline (Hybrid-Search, Multi-Query Expansion und Re-Ranking).
* **Code-Generierung & Debugging:** Unterstützung bei der Implementierung der LangChain- und Qdrant-Schnittstellen sowie beim Lösen von Umgebungs- und Paketkonflikten unter Windows.
* **Dokumentation:** Strukturierung und Ausformulierung dieser `README.md`.

Alle architektonischen Entscheidungen, die Auswahl geeigneter Modelle für deutsche Rechtstexte sowie die empirische Evaluation (Vergleich zwischen lokalem RAG und Long-Context-LLMs) wurden eigenständig geprüft, getestet und validiert.
