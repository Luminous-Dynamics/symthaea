\set ON_ERROR_STOP on
SELECT COALESCE(
    jsonb_agg(jsonb_build_object(
        'event_id', event_id, 'batch_id', batch_id, 'source_xid', source_xid,
        'event_type', event_type, 'payload', payload
    ) ORDER BY event_id),
    '[]'::jsonb
)::text
FROM public.outbox_events
WHERE batch_id = :'batch_id';
