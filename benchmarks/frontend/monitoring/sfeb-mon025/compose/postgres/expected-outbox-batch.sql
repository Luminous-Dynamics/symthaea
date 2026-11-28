\set ON_ERROR_STOP on
WITH scoped_ledger AS (
    SELECT event_id, batch_id, source_xid, account_id, amount_cents
    FROM public.ledger WHERE batch_id = :'batch_id'
),
scoped_outbox AS (
    SELECT event_id, batch_id, source_xid, event_type, payload
    FROM public.outbox_events WHERE batch_id = :'batch_id'
)
SELECT jsonb_build_object(
    'ledger_count', (SELECT count(*) FROM scoped_ledger),
    'outbox_count', (SELECT count(*) FROM scoped_outbox),
    'ledger_without_outbox_count', (
        SELECT count(*) FROM scoped_ledger l
        WHERE NOT EXISTS (SELECT 1 FROM scoped_outbox o WHERE o.event_id = l.event_id)
    ),
    'ledger_source_xids', (
        SELECT coalesce(jsonb_agg(DISTINCT source_xid ORDER BY source_xid), '[]'::jsonb)
        FROM scoped_ledger
    ),
    'outbox_source_xids', (
        SELECT coalesce(jsonb_agg(DISTINCT source_xid ORDER BY source_xid), '[]'::jsonb)
        FROM scoped_outbox
    ),
    'events', (
        SELECT coalesce(jsonb_agg(jsonb_build_object(
            'event_id', event_id, 'batch_id', batch_id, 'source_xid', source_xid,
            'event_type', event_type, 'payload', payload
        ) ORDER BY event_id), '[]'::jsonb)
        FROM scoped_outbox
    )
)::text;
