($expected[0]) as $source
| ($source.events // []) as $want
| [ ($observed // [])[]
    | select(.payload.after? != null)
    | .payload.after
    | select(.batch_id == $batch)
    | {event_id,batch_id,source_xid,event_type,payload}
  ] as $rows
| ($rows | group_by(.event_id)) as $groups
| [ $groups[] | select((map(tojson) | unique | length) > 1) | .[0].event_id ] as $conflicts
| [ $groups[] | .[0] ] as $unique
| ($want | map({key:.event_id,value:.}) | from_entries) as $expected_map
| ($unique | map({key:.event_id,value:.}) | from_entries) as $actual_map
| [ $want[] | select(($actual_map[.event_id] // null) == null) | .event_id ] as $missing
| [ $want[] | select(($actual_map[.event_id] // null) != .) | .event_id ] as $mismatched
| [ $unique[] | select(($expected_map[.event_id] // null) == null) | .event_id ] as $extra
| ([ $unique[].source_xid ] | unique) as $observed_xids
| ($source.ledger_source_xids // []) as $ledger_xids
| ($source.outbox_source_xids // []) as $outbox_xids
| {
    batch_id:$batch,
    source_ledger_count:($source.ledger_count // 0),
    source_outbox_count:($source.outbox_count // 0),
    source_ledger_without_outbox_count:($source.ledger_without_outbox_count // 0),
    expected_count:($want|length),
    observed_messages:($rows|length),
    unique_observed_count:($unique|length),
    exact_duplicate_deliveries:(($rows|length)-($unique|length)),
    missing_event_ids:$missing,
    extra_event_ids:$extra,
    conflicting_event_ids:$conflicts,
    mismatched_event_ids:$mismatched,
    ledger_source_transaction_ids:$ledger_xids,
    outbox_source_transaction_ids:$outbox_xids,
    observed_source_transaction_ids:$observed_xids,
    equal:(
      ($source.ledger_count == $source.outbox_count) and
      ($source.ledger_without_outbox_count == 0) and
      ($source.ledger_without_source_xid_count == 0) and
      ($source.ledger_outbox_xid_mismatch_count == 0) and
      ($source.ledger_outbox_batch_mismatch_count == 0) and
      ($source.outbox_payload_mismatch_count == 0) and
      ($source.outbox_without_ledger_count == 0) and
      (($want|length) == $source.outbox_count) and
      (($ledger_xids|length) == 1) and ($ledger_xids == $outbox_xids) and
      ($observed_xids == $outbox_xids) and
      (($missing|length)==0) and (($extra|length)==0) and
      (($conflicts|length)==0) and (($mismatched|length)==0) and
      (($unique|length)==($want|length))
    )
  }
