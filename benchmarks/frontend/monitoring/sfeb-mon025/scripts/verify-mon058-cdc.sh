#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMPOSE_FILE="$ROOT/compose/compose.yaml"
ENV_FILE="$ROOT/.env"
DC=(docker compose --env-file "$ENV_FILE" -f "$COMPOSE_FILE" --project-directory "$ROOT/compose")
MAJOR="${1:-18}" BATCH_ID="${2:-}" RUN_ID="${3:-}"
case "$MAJOR" in 18|19) ;; *) echo "usage: $0 18|19 BATCH_ID RUN_ID" >&2; exit 64 ;; esac
case "$BATCH_ID" in *[!A-Za-z0-9_-]*|'') echo "invalid batch ID" >&2; exit 64 ;; esac
case "$RUN_ID" in *[!A-Za-z0-9_-]*|'') echo "invalid run ID" >&2; exit 64 ;; esac
[ -f "$ENV_FILE" ] || { echo ".env is required" >&2; exit 66; }
# shellcheck disable=SC1090
set -a; . "$ENV_FILE"; set +a
: "${MON025_DB_PASSWORD:?Set MON025_DB_PASSWORD in .env}"
CONNECT_URL="${MON025_CONNECT_URL:-http://127.0.0.1:8083}"
TOPIC="mon058_pg$MAJOR.public.outbox_events"
export COMPOSE_PROFILES="pg$MAJOR"
OUT="$ROOT/out/$RUN_ID"
mkdir -p "$OUT"
for name in expected-outbox.json outbox-events.jsonl outbox-cdc-report.json MON058-CDC-SHA256SUMS; do
  [ ! -e "$OUT/$name" ] || { echo "refusing to overwrite $OUT/$name" >&2; exit 73; }
done
curl -fsS "$CONNECT_URL/connectors/mon058-pg-source/status" |
  jq -e '.connector.state == "RUNNING" and ([.tasks[]?.state] | all(. == "RUNNING"))' >/dev/null
"${DC[@]}" exec -T -e PGPASSWORD="$MON025_DB_PASSWORD" "postgres$MAJOR" \
  psql -X -q -A -t -h 127.0.0.1 -U "${MON025_DB_USER:-mon025}" -d "${MON025_DB_NAME:-mon025}" \
  -v ON_ERROR_STOP=1 -v batch_id="$BATCH_ID" -f /lab/postgres/expected-outbox-batch.sql \
  >"$OUT/expected-outbox.json"
jq -e '.ledger_count > 0 and .ledger_count == .outbox_count and
  .ledger_without_outbox_count == 0 and .ledger_without_source_xid_count == 0 and
  .ledger_outbox_xid_mismatch_count == 0 and .ledger_outbox_batch_mismatch_count == 0 and
  .outbox_payload_mismatch_count == 0 and .outbox_without_ledger_count == 0 and
  (.events | length) == .outbox_count' \
  "$OUT/expected-outbox.json" >/dev/null || {
    echo "Source ledger/outbox event closure is incomplete." >&2; exit 1;
  }
set +e
"${DC[@]}" exec -T kafka /opt/kafka/bin/kafka-console-consumer.sh \
  --bootstrap-server kafka:9092 --topic "$TOPIC" --from-beginning --timeout-ms 15000 \
  >"$OUT/outbox-events.jsonl"
consumer_status=$?
set -e
if [ "$consumer_status" -gt 1 ]; then echo "Kafka consumer failed: $consumer_status" >&2; exit "$consumer_status"; fi
jq -n --arg batch "$BATCH_ID" --slurpfile expected "$OUT/expected-outbox.json" \
  --slurpfile observed "$OUT/outbox-events.jsonl" \
  -f "$ROOT/../sfeb-mon058/evaluate-cdc.jq" >"$OUT/outbox-cdc-report.json"
jq . "$OUT/outbox-cdc-report.json"
(
  cd "$OUT"
  sha256sum expected-outbox.json outbox-events.jsonl outbox-cdc-report.json >MON058-CDC-SHA256SUMS
)
jq -e '.equal == true' "$OUT/outbox-cdc-report.json" >/dev/null || {
  echo "CDC does not reconcile to source outbox; do not apply consumer effects." >&2; exit 1;
}
echo "Outbox event set, source ledger closure and source transaction IDs reconcile."
