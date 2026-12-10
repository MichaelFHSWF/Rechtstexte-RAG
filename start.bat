@echo off
cd /d "%~dp0"
echo ===================================================
echo   Juristischer Dokumenten-Assistent - Qdrant RAG
echo ===================================================
echo.

:: 1. Pruefen, ob Docker laeuft
docker info >nul 2>&1
if %errorlevel% neq 0 (
    echo [FEHLER] Docker laeuft nicht! Bitte starte zuerst Docker Desktop.
    pause
    exit /b 1
)

:: 2. Pruefen, ob .env existiert
if not exist ".env" (
    if exist "Beispiel.env" (
        copy "Beispiel.env" ".env" >nul
        echo [HINWEIS] Datei .env wurde aus Beispiel.env erstellt.
        echo Bitte trage jetzt deinen GROQ_API_KEY in die .env ein und speichere sie!
        notepad .env
        pause
    ) else (
        echo [FEHLER] Weder .env noch Beispiel.env gefunden!
        pause
        exit /b 1
    )
)

:: 3. Qdrant-Container starten
echo [1/3] Pruefe und starte Qdrant-Datenbank...
powershell -Command "if (Get-NetTCPConnection -LocalPort 6333 -State Listen -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }"
if %errorlevel% equ 0 (
    echo [OK] Qdrant laeuft bereits auf Port 6333.
) else (
    docker compose up -d
    if %errorlevel% neq 0 (
        echo [FEHLER] Docker Compose konnte nicht gestartet werden.
        pause
        exit /b 1
    )
)

:: 4. Virtuelle Umgebung einrichten (mit automatischer Python-Erkennung)
if not exist ".venv\Scripts\python.exe" (
    echo [2/3] Erstelle virtuelle Python-Umgebung und installiere Pakete...
    
    :: Zuerst offiziellen Windows Python Launcher (py) testen, dann python
    py -3 --version >nul 2>&1
    if %errorlevel% equ 0 (
        py -3 -m venv .venv
    ) else (
        python -c "import sys" >nul 2>&1
        if %errorlevel% equ 0 (
            python -m venv .venv
        ) else (
            echo [FEHLER] Keine gueltige Python-Installation gefunden!
            echo Bitte installiere Python 3.11+ von python.org und setze den Haken bei "Add python.exe to PATH".
            pause
            exit /b 1
        )
    )

    .\.venv\Scripts\python.exe -m pip install --upgrade pip
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
) else (
    echo [2/3] Vorhandene virtuelle Umgebung gefunden.
)

:: 5. Streamlit-App starten
echo [3/3] Starte Streamlit-Weboberflaeche...
echo Hinweis: Falls sich der Browser nicht automatisch oeffnet, rufe http://localhost:8501 auf.
.\.venv\Scripts\python.exe -m streamlit run app.py

echo.
echo [INFO] Anwendung wurde beendet.
pause
