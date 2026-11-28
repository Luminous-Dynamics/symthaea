\set ON_ERROR_STOP on
BEGIN;
WITH inserted AS (
    INSERT INTO public.ledger (event_id, batch_id, account_id, amount)
    SELECT
        'mon058:' || :'batch_id' || ':' || lpad(n::text, 6, '0'),
        :'batch_id',
        'account-' || ((n % 7) + 1)::text,
        ((n % 10000)::numeric / 100) - 20
    FROM generate_series(1, :batch_size::integer) AS g(n)
    RETURNING event_id, batch_id, source_xid, account_id, amount_cents
)
INSERT INTO public.outbox_events (event_id, batch_id, source_xid, event_type, payload)
SELECT event_id, batch_id, source_xid, 'ledger.entry.created',
       jsonb_build_object(
           'event_id', event_id,
           'batch_id', batch_id,
           'account_id', account_id,
           'delta_cents', amount_cents,
           'effect_key', 'mon058:' || event_id
       )
FROM inserted;
COMMIT;
