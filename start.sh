#!/bin/sh
set -eu
cd "$(dirname "$0")"

fail() {
    printf '[FEHLER] %s\n' "$1" >&2
    exit 1
}

[ -f .env ] || fail '.env fehlt. Kopiere Beispiel.env nach .env und konfiguriere den Anbieter.'
if ! command -v docker >/dev/null 2>&1 && [ -x /Applications/Docker.app/Contents/Resources/bin/docker ]; then
    PATH="/Applications/Docker.app/Contents/Resources/bin:$PATH"
    export PATH
fi
command -v docker >/dev/null 2>&1 || fail 'Docker wurde nicht gefunden. Installiere Docker.'
docker compose version >/dev/null 2>&1 || fail 'Docker Compose fehlt. Installiere das Compose-Plugin.'
docker info >/dev/null 2>&1 || fail 'Docker ist nicht erreichbar. Starte Docker Desktop oder den Docker-Dienst.'
docker compose run --rm --no-deps -T config-check ||
    fail 'Konfigurationsprüfung fehlgeschlagen. Siehe Meldung oben.'
DOCKER_ROOT_DIR=$(docker info -f '{{.DockerRootDir}}' 2>/dev/null) || DOCKER_ROOT_DIR=''
export DOCKER_ROOT_DIR
docker compose up --build -d --wait --wait-timeout 120 ||
    fail 'Start fehlgeschlagen. Details: docker compose logs app qdrant'

cat <<EOF

Rechtstexte-RAG läuft (Projektordner: $(pwd))

Beenden (Index und Dokumente bleiben erhalten):
  docker compose down

Deinstallieren (Container, Images und Modell-Cache entfernen):
  docker compose --profile tools down --rmi all --volumes --remove-orphans
  Optional, löscht den Qdrant-Index unwiderruflich:
  rm -rf qdrant_storage

Qdrant Dashboard:
  http://localhost:6333/dashboard#/collections

Oberfläche Rechtstexte-RAG:
  http://localhost:8501
EOF
