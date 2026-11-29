\set ON_ERROR_STOP on
WITH scoped_ledger AS (
    SELECT event_id, batch_id, source_xid, account_id, amount_cents
    FROM public.ledger WHERE batch_id = :'batch_id'
),
scoped_outbox AS (
    SELECT event_id, batch_id, source_xid, event_type, payload
    FROM public.outbox_events WHERE batch_id = :'batch_id'
),
ledger_outbox AS (
    SELECT
        l.event_id AS ledger_event_id,
        l.batch_id AS ledger_batch_id,
        l.source_xid AS ledger_source_xid,
        l.account_id,
        l.amount_cents,
        o.event_id AS outbox_event_id,
        o.batch_id AS outbox_batch_id,
        o.source_xid AS outbox_source_xid,
        o.event_type,
        o.payload
    FROM scoped_ledger l
    LEFT JOIN scoped_outbox o ON o.event_id = l.event_id
)
SELECT jsonb_build_object(
    'ledger_count', (SELECT count(*) FROM scoped_ledger),
    'outbox_count', (SELECT count(*) FROM scoped_outbox),
    'ledger_without_outbox_count', (
        SELECT count(*) FROM ledger_outbox WHERE outbox_event_id IS NULL
    ),
    'ledger_without_source_xid_count', (
        SELECT count(*) FROM scoped_ledger WHERE source_xid IS NULL
    ),
    'ledger_outbox_xid_mismatch_count', (
        SELECT count(*) FROM ledger_outbox
        WHERE outbox_event_id IS NOT NULL
          AND ledger_source_xid IS DISTINCT FROM outbox_source_xid
    ),
    'ledger_outbox_batch_mismatch_count', (
        SELECT count(*) FROM ledger_outbox
        WHERE outbox_event_id IS NOT NULL
          AND ledger_batch_id IS DISTINCT FROM outbox_batch_id
    ),
    'outbox_payload_mismatch_count', (
        SELECT count(*) FROM ledger_outbox
        WHERE outbox_event_id IS NOT NULL
          AND (
              event_type IS DISTINCT FROM 'ledger.entry.created'
              OR payload IS DISTINCT FROM jsonb_build_object(
                  'event_id', ledger_event_id,
                  'batch_id', ledger_batch_id,
                  'account_id', account_id,
                  'delta_cents', amount_cents,
                  'effect_key', 'mon058:' || ledger_event_id
              )
          )
    ),
    'outbox_without_ledger_count', (
        SELECT count(*) FROM scoped_outbox o
        WHERE NOT EXISTS (
            SELECT 1 FROM scoped_ledger l WHERE l.event_id = o.event_id
        )
    ),
    'ledger_source_xids', (
        SELECT coalesce(jsonb_agg(DISTINCT source_xid ORDER BY source_xid)
                        FILTER (WHERE source_xid IS NOT NULL), '[]'::jsonb)
        FROM scoped_ledger
    ),
    'outbox_source_xids', (
        SELECT coalesce(jsonb_agg(DISTINCT source_xid ORDER BY source_xid)
                        FILTER (WHERE source_xid IS NOT NULL), '[]'::jsonb)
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
