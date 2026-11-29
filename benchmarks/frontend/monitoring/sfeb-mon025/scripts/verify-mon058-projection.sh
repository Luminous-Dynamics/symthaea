#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMPOSE_FILE="$ROOT/compose/compose.yaml"
ENV_FILE="$ROOT/.env"
DC=(docker compose --env-file "$ENV_FILE" -f "$COMPOSE_FILE" --project-directory "$ROOT/compose")
MAJOR="${1:-18}" BATCH_ID="${2:-}"
case "$MAJOR" in 18|19) ;; *) echo "usage: $0 18|19 BATCH_ID" >&2; exit 64 ;; esac
case "$BATCH_ID" in *[!A-Za-z0-9_-]*|'') echo "invalid batch ID" >&2; exit 64 ;; esac
[ -f "$ENV_FILE" ] || { echo ".env is required" >&2; exit 66; }
# shellcheck disable=SC1090
set -a; . "$ENV_FILE"; set +a
: "${MON025_DB_PASSWORD:?Set MON025_DB_PASSWORD in .env}"
: "${MON058_CONSUMER_DB_PASSWORD:?Set MON058_CONSUMER_DB_PASSWORD in .env}"
case "$MON058_CONSUMER_DB_PASSWORD" in change-this-*|disabled-*)
  echo "replace the MON-058 local-only consumer password placeholder in .env" >&2; exit 64 ;;
esac
USER="${MON058_CONSUMER_DB_USER:-mon058_consumer}"
DB="${MON058_CONSUMER_DB:-mon058_consumer}"
export COMPOSE_PROFILES="pg$MAJOR,mon058"
expected="$("${DC[@]}" exec -T -e PGPASSWORD="$MON025_DB_PASSWORD" "postgres$MAJOR" \
  psql -X -q -A -t -h 127.0.0.1 -U "${MON025_DB_USER:-mon025}" -d "${MON025_DB_NAME:-mon025}" \
  -v ON_ERROR_STOP=1 -v batch_id="$BATCH_ID" -c "
    SELECT jsonb_build_object(
      'projection',(SELECT coalesce(jsonb_object_agg(account_id,balance_cents),'{}'::jsonb)
        FROM (SELECT account_id,sum(amount_cents)::bigint AS balance_cents
          FROM public.ledger WHERE batch_id=:'batch_id' GROUP BY account_id) s),
      'outbox_count',(SELECT count(*) FROM public.outbox_events WHERE batch_id=:'batch_id')
    )::text")"
actual="$("${DC[@]}" exec -T -e PGPASSWORD="$MON058_CONSUMER_DB_PASSWORD" consumer-postgres \
  psql -X -q -A -t -h 127.0.0.1 -U "$USER" -d "$DB" -v ON_ERROR_STOP=1 -v batch_id="$BATCH_ID" -c "
    SELECT jsonb_build_object(
      'projection',(SELECT coalesce(jsonb_object_agg(account_id,balance_cents),'{}'::jsonb)
        FROM public.account_projection WHERE batch_id=:'batch_id'),
      'inbox_count',(SELECT count(*) FROM public.consumer_inbox WHERE batch_id=:'batch_id'),
      'effect_count',(SELECT count(*) FROM public.effect_journal WHERE batch_id=:'batch_id')
    )::text")"
mkdir -p "$ROOT/out"
jq -n --argjson expected "$expected" --argjson actual "$actual" '
  {expected:$expected,actual:$actual,
   equal:($expected.projection==$actual.projection and
          $expected.outbox_count==$actual.inbox_count and
          $expected.outbox_count==$actual.effect_count)}' |
  tee "$ROOT/out/mon058-projection-$BATCH_ID.json"
jq -e '.equal == true' "$ROOT/out/mon058-projection-$BATCH_ID.json" >/dev/null || {
  echo "Source projection and consumer readback diverge." >&2; exit 1;
}
echo "Consumer projection and one-effect/inbox cardinality match the source batch."
