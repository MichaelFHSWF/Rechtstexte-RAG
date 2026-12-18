@echo off
setlocal
cd /d "%~dp0" || exit /b 1

if not exist ".env" (
    echo [FEHLER] .env fehlt. Kopiere Beispiel.env nach .env und konfiguriere den Anbieter. 1>&2
    exit /b 1
)
where docker >nul 2>&1 || (
    echo [FEHLER] Docker wurde nicht gefunden. Installiere Docker Desktop. 1>&2
    exit /b 1
)
docker compose version >nul 2>&1 || (
    echo [FEHLER] Docker Compose fehlt. Aktualisiere Docker Desktop. 1>&2
    exit /b 1
)
docker info >nul 2>&1 || (
    echo [FEHLER] Docker ist nicht erreichbar. Starte Docker Desktop. 1>&2
    exit /b 1
)
docker compose run --rm --no-deps -T config-check || (
    echo [FEHLER] Konfigurationspruefung fehlgeschlagen. Siehe Meldung oben. 1>&2
    exit /b 1
)
set "DOCKER_ROOT_DIR="
for /f "delims=" %%d in ('docker info -f "{{.DockerRootDir}}" 2^>nul') do set "DOCKER_ROOT_DIR=%%d"
docker compose up --build -d --wait --wait-timeout 120 || (
    echo [FEHLER] Start fehlgeschlagen. Details: docker compose logs app qdrant 1>&2
    exit /b 1
)

echo.
echo Rechtstexte-RAG laeuft (Projektordner: %CD%)
echo.
echo Beenden (Index und Dokumente bleiben erhalten):
echo   docker compose down
echo.
echo Deinstallieren (Container, Images und Modell-Cache entfernen):
echo   docker compose --profile tools down --rmi all --volumes --remove-orphans
echo   Optional, loescht den Qdrant-Index unwiderruflich:
echo   rmdir /s /q qdrant_storage
echo.
echo Qdrant Dashboard:
echo   http://localhost:6333/dashboard#/collections
echo.
echo Oberflaeche Rechtstexte-RAG:
echo   http://localhost:8501
