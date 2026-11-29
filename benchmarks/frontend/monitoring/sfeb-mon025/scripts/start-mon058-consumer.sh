#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMPOSE_FILE="$ROOT/compose/compose.yaml"
ENV_FILE="$ROOT/.env"
DC=(docker compose --env-file "$ENV_FILE" -f "$COMPOSE_FILE" --project-directory "$ROOT/compose")
[ -f "$ENV_FILE" ] || { echo ".env is required" >&2; exit 66; }
# shellcheck disable=SC1090
set -a; . "$ENV_FILE"; set +a
: "${MON058_CONSUMER_DB_PASSWORD:?Set MON058_CONSUMER_DB_PASSWORD in .env}"
case "$MON058_CONSUMER_DB_PASSWORD" in change-this-*|disabled-*)
  echo "replace the MON-058 local-only consumer password placeholder in .env" >&2; exit 64 ;;
esac
export COMPOSE_PROFILES="mon058"
"${DC[@]}" up -d consumer-postgres
for attempt in $(seq 1 30); do
  if "${DC[@]}" exec -T consumer-postgres pg_isready \
      -U "${MON058_CONSUMER_DB_USER:-mon058_consumer}" \
      -d "${MON058_CONSUMER_DB:-mon058_consumer}" >/dev/null 2>&1; then
    echo "MON-058 consumer database ready."
    exit 0
  fi
  sleep 2
done
echo "MON-058 consumer database did not become ready." >&2
exit 1
