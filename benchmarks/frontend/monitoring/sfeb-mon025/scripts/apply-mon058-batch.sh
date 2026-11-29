#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMPOSE_FILE="$ROOT/compose/compose.yaml"
ENV_FILE="$ROOT/.env"
DC=(docker compose --env-file "$ENV_FILE" -f "$COMPOSE_FILE" --project-directory "$ROOT/compose")
BATCH_ID="${1:-}" RAW="${2:-}"
case "$BATCH_ID" in *[!A-Za-z0-9_-]*|'') echo "usage: $0 BATCH_ID OUTBOX-EVENTS.jsonl" >&2; exit 64 ;; esac
[ -s "$RAW" ] || { echo "raw CDC JSONL file required" >&2; exit 66; }
[ -f "$ENV_FILE" ] || { echo ".env is required" >&2; exit 66; }
REPORT="$(dirname "$RAW")/outbox-cdc-report.json"
SUMS="$(dirname "$RAW")/MON058-CDC-SHA256SUMS"
[ -s "$REPORT" ] && [ -s "$SUMS" ] || {
  echo "source/CDC report and checksum receipt must accompany the raw capture" >&2; exit 66;
}
(
  cd "$(dirname "$RAW")"
  sha256sum --check "$(basename "$SUMS")"
  jq -e --arg batch "$BATCH_ID" '.equal == true and .batch_id == $batch
    and .source_ledger_count == .source_outbox_count and .expected_count > 0' \
    "$(basename "$REPORT")" >/dev/null
)
# shellcheck disable=SC1090
set -a; . "$ENV_FILE"; set +a
: "${MON058_CONSUMER_DB_PASSWORD:?Set MON058_CONSUMER_DB_PASSWORD in .env}"
case "$MON058_CONSUMER_DB_PASSWORD" in change-this-*|disabled-*)
  echo "replace the MON-058 local-only consumer password placeholder in .env" >&2; exit 64 ;;
esac
export COMPOSE_PROFILES="mon058"
USER="${MON058_CONSUMER_DB_USER:-mon058_consumer}"
DB="${MON058_CONSUMER_DB:-mon058_consumer}"
psql_event() {
  local event="$1" failpoint="$2"
  "${DC[@]}" exec -T -e PGPASSWORD="$MON058_CONSUMER_DB_PASSWORD" consumer-postgres \
    psql -X -q -A -t -h 127.0.0.1 -U "$USER" -d "$DB" \
    -v ON_ERROR_STOP=1 -v event_json="$event" -v failpoint="$failpoint" \
    -c "SELECT public.mon058_apply_outbox_event(:'event_json'::jsonb, :'failpoint'::boolean);"
}
first="$(jq -c --arg batch "$BATCH_ID" \
  'select(.payload.after? != null) | .payload.after | select(.batch_id == $batch)' "$RAW" | head -n 1 || true)"
[ -n "$first" ] || { echo "no events for batch $BATCH_ID" >&2; exit 65; }
first_id="$(printf '%s' "$first" | jq -r '.event_id')"
if psql_event "$first" true >/dev/null 2>&1; then
  echo "failpoint unexpectedly succeeded; rollback control failed" >&2; exit 1
fi
remaining="$("${DC[@]}" exec -T -e PGPASSWORD="$MON058_CONSUMER_DB_PASSWORD" consumer-postgres \
  psql -X -q -A -t -h 127.0.0.1 -U "$USER" -d "$DB" \
  -c "SELECT count(*) FROM public.consumer_inbox WHERE event_id = '$first_id';")"
[ "$remaining" = "0" ] || { echo "failed statement left an inbox row; aborting" >&2; exit 1; }
apply_all() {
  local label="$1" event
  while IFS= read -r event; do
    [ -n "$event" ] || continue
    psql_event "$event" false
  done < <(jq -c --arg batch "$BATCH_ID" \
    'select(.payload.after? != null) | .payload.after | select(.batch_id == $batch)
     | {event_id,batch_id,source_xid,event_type,payload}' "$RAW")
  echo "Completed consumer replay: $label"
}
apply_all first-pass
apply_all exact-redelivery-control
echo "Inspect final state using verify-mon058-projection.sh."
