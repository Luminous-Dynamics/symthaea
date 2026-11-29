#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMPOSE_FILE="$ROOT/compose/compose.yaml"
ENV_FILE="$ROOT/.env"
DC=(docker compose --env-file "$ENV_FILE" -f "$COMPOSE_FILE" --project-directory "$ROOT/compose")
MAJOR="${1:-18}"
case "$MAJOR" in 18|19) ;; *) echo "usage: $0 18|19" >&2; exit 64 ;; esac
[ -f "$ENV_FILE" ] || { echo ".env is required" >&2; exit 66; }
# shellcheck disable=SC1090
set -a; . "$ENV_FILE"; set +a
: "${MON025_DB_PASSWORD:?Set MON025_DB_PASSWORD in .env}"
: "${MON025_CONNECTOR_DB_USER:?Set MON025_CONNECTOR_DB_USER in .env}"
export COMPOSE_PROFILES="pg$MAJOR"
"${DC[@]}" exec -T -e PGPASSWORD="$MON025_DB_PASSWORD" "postgres$MAJOR" \
  psql -X -h 127.0.0.1 -U "${MON025_DB_USER:-mon025}" -d "${MON025_DB_NAME:-mon025}" \
  -v ON_ERROR_STOP=1 -v connector_user="$MON025_CONNECTOR_DB_USER" \
  -f /lab/postgres/prepare-mon058.sql
echo "MON-058 source schema/publication prepared."
