\set ON_ERROR_STOP on
BEGIN;
-- Historical rows retain NULL: their original creating transactions cannot
-- be reconstructed by assigning the migration transaction's XID.
ALTER TABLE public.ledger
    ADD COLUMN IF NOT EXISTS source_xid text;
ALTER TABLE public.ledger
    ALTER COLUMN source_xid SET DEFAULT pg_current_xact_id()::text;
COMMENT ON COLUMN public.ledger.source_xid IS
    'Top-level PostgreSQL xid8 assigned to newly inserted rows. NULL means historical lineage is unknown; do not backfill by inference.';

CREATE TABLE IF NOT EXISTS public.outbox_events (
    event_id text PRIMARY KEY REFERENCES public.ledger(event_id) ON DELETE RESTRICT,
    batch_id text NOT NULL,
    source_xid text NOT NULL,
    event_type text NOT NULL,
    payload jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE INDEX IF NOT EXISTS outbox_events_batch_idx
    ON public.outbox_events (batch_id, event_id);

CREATE OR REPLACE FUNCTION public.mon058_validate_outbox_insert()
RETURNS trigger
LANGUAGE plpgsql
AS $$
DECLARE
    source_row record;
    current_xid text;
    expected_payload jsonb;
BEGIN
    SELECT event_id, batch_id, source_xid, account_id, amount_cents
      INTO source_row
      FROM public.ledger
     WHERE event_id = NEW.event_id
     FOR KEY SHARE;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'MON058 outbox event has no source ledger row: %', NEW.event_id;
    END IF;
    current_xid := pg_current_xact_id()::text;
    IF source_row.source_xid IS NULL
       OR source_row.source_xid IS DISTINCT FROM current_xid
       OR NEW.source_xid IS DISTINCT FROM source_row.source_xid THEN
        RAISE EXCEPTION 'MON058 outbox row must be inserted in the same top-level transaction as its source ledger row';
    END IF;
    IF NEW.batch_id IS DISTINCT FROM source_row.batch_id THEN
        RAISE EXCEPTION 'MON058 outbox batch does not match source ledger row';
    END IF;
    expected_payload := jsonb_build_object(
        'event_id', source_row.event_id,
        'batch_id', source_row.batch_id,
        'account_id', source_row.account_id,
        'delta_cents', source_row.amount_cents,
        'effect_key', 'mon058:' || source_row.event_id
    );
    IF NEW.event_type IS DISTINCT FROM 'ledger.entry.created'
       OR NEW.payload IS DISTINCT FROM expected_payload THEN
        RAISE EXCEPTION 'MON058 outbox payload does not match authoritative source ledger row';
    END IF;
    RETURN NEW;
END;
$$;
DROP TRIGGER IF EXISTS mon058_validate_outbox_insert ON public.outbox_events;
CREATE TRIGGER mon058_validate_outbox_insert
BEFORE INSERT OR UPDATE ON public.outbox_events
FOR EACH ROW EXECUTE FUNCTION public.mon058_validate_outbox_insert();

SELECT 'CREATE PUBLICATION mon058_pub FOR TABLE public.ledger, public.outbox_events'
WHERE NOT EXISTS (SELECT 1 FROM pg_publication WHERE pubname = 'mon058_pub')
\gexec
ALTER PUBLICATION mon058_pub SET TABLE public.ledger, public.outbox_events;
GRANT SELECT ON public.ledger, public.outbox_events TO :"connector_user";
COMMIT;
