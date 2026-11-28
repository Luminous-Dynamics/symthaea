\set ON_ERROR_STOP on
CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE TABLE IF NOT EXISTS public.consumer_inbox (
    event_id text PRIMARY KEY,
    batch_id text NOT NULL,
    source_xid text NOT NULL,
    payload_sha256 text NOT NULL,
    received_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE TABLE IF NOT EXISTS public.account_projection (
    batch_id text NOT NULL,
    account_id text NOT NULL,
    balance_cents bigint NOT NULL,
    PRIMARY KEY (batch_id, account_id)
);
CREATE TABLE IF NOT EXISTS public.effect_journal (
    effect_key text PRIMARY KEY,
    event_id text NOT NULL UNIQUE REFERENCES public.consumer_inbox(event_id),
    batch_id text NOT NULL,
    applied_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE OR REPLACE FUNCTION public.mon058_apply_outbox_event(
    p_event jsonb, p_fail_after_inbox boolean DEFAULT false
) RETURNS text LANGUAGE plpgsql AS $$
DECLARE
    v_event_id text;
    v_batch_id text;
    v_source_xid text;
    v_event_type text;
    v_payload jsonb;
    v_account_id text;
    v_delta_cents bigint;
    v_effect_key text;
    v_digest text;
    v_existing_digest text;
BEGIN
    IF jsonb_typeof(p_event) <> 'object' THEN
        RAISE EXCEPTION 'MON058 event must be a JSON object';
    END IF;
    v_event_id := p_event->>'event_id';
    v_batch_id := p_event->>'batch_id';
    v_source_xid := p_event->>'source_xid';
    v_event_type := p_event->>'event_type';
    IF jsonb_typeof(p_event->'payload') = 'string' THEN
        v_payload := (p_event->>'payload')::jsonb;
    ELSE
        v_payload := p_event->'payload';
    END IF;
    v_account_id := v_payload->>'account_id';
    v_effect_key := v_payload->>'effect_key';
    IF v_event_id IS DISTINCT FROM v_payload->>'event_id'
       OR v_batch_id IS DISTINCT FROM v_payload->>'batch_id'
       OR v_event_type IS DISTINCT FROM 'ledger.entry.created'
       OR v_event_id IS NULL OR v_batch_id IS NULL OR v_source_xid IS NULL
       OR v_account_id IS NULL OR v_effect_key IS NULL
       OR v_payload->>'delta_cents' IS NULL THEN
        RAISE EXCEPTION 'MON058 event envelope/payload binding is incomplete or inconsistent';
    END IF;
    v_delta_cents := (v_payload->>'delta_cents')::bigint;
    v_digest := encode(digest(convert_to(p_event::text, 'UTF8'), 'sha256'), 'hex');
    INSERT INTO public.consumer_inbox(event_id, batch_id, source_xid, payload_sha256)
    VALUES (v_event_id, v_batch_id, v_source_xid, v_digest)
    ON CONFLICT (event_id) DO NOTHING;
    IF NOT FOUND THEN
        SELECT payload_sha256 INTO v_existing_digest
          FROM public.consumer_inbox WHERE event_id = v_event_id FOR UPDATE;
        IF v_existing_digest IS DISTINCT FROM v_digest THEN
            RAISE EXCEPTION 'MON058 conflicting replay for event_id %', v_event_id;
        END IF;
        RETURN 'duplicate';
    END IF;
    IF p_fail_after_inbox THEN
        RAISE EXCEPTION 'MON058 injected failure after inbox insert';
    END IF;
    INSERT INTO public.account_projection(batch_id, account_id, balance_cents)
    VALUES (v_batch_id, v_account_id, v_delta_cents)
    ON CONFLICT (batch_id, account_id)
    DO UPDATE SET balance_cents = public.account_projection.balance_cents + EXCLUDED.balance_cents;
    INSERT INTO public.effect_journal(effect_key, event_id, batch_id)
    VALUES (v_effect_key, v_event_id, v_batch_id);
    RETURN 'applied';
END;
$$;
