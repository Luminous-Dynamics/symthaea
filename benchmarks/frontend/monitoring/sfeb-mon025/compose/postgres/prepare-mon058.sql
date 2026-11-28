\set ON_ERROR_STOP on
BEGIN;
ALTER TABLE public.ledger ADD COLUMN IF NOT EXISTS source_xid text;
UPDATE public.ledger SET source_xid = pg_current_xact_id()::text WHERE source_xid IS NULL;
ALTER TABLE public.ledger ALTER COLUMN source_xid SET DEFAULT pg_current_xact_id()::text;
ALTER TABLE public.ledger ALTER COLUMN source_xid SET NOT NULL;
COMMENT ON COLUMN public.ledger.source_xid IS 'PostgreSQL xid8 transaction identity persisted as text to preserve the non-wrapping 64-bit transaction ID.';
CREATE TABLE IF NOT EXISTS public.outbox_events (
    event_id text PRIMARY KEY REFERENCES public.ledger(event_id) ON DELETE RESTRICT,
    batch_id text NOT NULL,
    source_xid text NOT NULL,
    event_type text NOT NULL,
    payload jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE INDEX IF NOT EXISTS outbox_events_batch_idx ON public.outbox_events (batch_id, event_id);
SELECT 'CREATE PUBLICATION mon058_pub FOR TABLE public.ledger, public.outbox_events'
WHERE NOT EXISTS (SELECT 1 FROM pg_publication WHERE pubname = 'mon058_pub')
\gexec
ALTER PUBLICATION mon058_pub SET TABLE public.ledger, public.outbox_events;
GRANT SELECT ON public.ledger, public.outbox_events TO :"connector_user";
COMMIT;
