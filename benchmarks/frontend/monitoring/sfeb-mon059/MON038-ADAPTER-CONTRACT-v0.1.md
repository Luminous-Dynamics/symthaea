# MON-059 adapter contract — MON-038 partition capture + MON-032 transaction closure

This contract maps upstream proof outputs into the MON-059 reference input. It does not authenticate them or implement the live adapter.

## MON-038 mapping

For the selected topic inventory entry, copy exact cluster_id, topic name, immutable topic_id, partition_count, cleanup policy and topic configuration digest. Copy partition_ranges_sha256 to capture_vector_sha256. Require one partition capture for every index from 0 through partition_count-1.

For each partition preserve, without offset normalization: start-inclusive and end-exclusive offsets; log-start offsets at start/end; LSO before/after and observed LSO; high watermark before/after; leader epoch before/after; capture-complete flag; cleanup policy; exact range manifest_sha256.

Missing fields remain unknown; do not supply zero or a default to obtain qualification.

## MON-032 mapping

Run MON-032 over every configured data topic and corresponding transaction metadata/logical-message topic. Include BEGIN/END, unique transaction groups, END.event_count, data_collections, total_order, data_collection_order, replay/conflict checks.

Set closure disposition to qualified only when the entire declared scope has been verified. A contradiction is blocked; missing or historical unavailable metadata is indeterminate. Bind the exact report bytes with SHA-256.

Do not assume operation-scoped Debezium txID:LSN is the same for BEGIN, row events and END. Preserve full operation IDs and use MON-032's numeric-XID correlation inside that component. Do not equate that string with PostgreSQL xid8; link them through qualified WAL/LSN/event lineage.

## Consumer evidence mapping

- records is the independently declared source event set, not merely delivered messages.
- processing is the consumer delivery + DB transaction start + durable resolution receipt.
- ownership is observed group-generation member assignment/revoke history.
- offset_commits are broker/group-coordinator-confirmed commits, not local requested or stored offsets.
- Source event transaction visibility is from authoritative source/transaction evidence; unknown stays unknown.

## Multi-topic composition

Produce one MON-059 input per topic. Bind them to the same MON-038 range vector and recovery claim. Do not collapse partition vectors into a scalar or infer cross-topic ordering. MON-056 composes typed positions and transaction groups; MON-057 composes proof roles.

## Authority

MON-038 offline and unattested runtime-candidate evidence remains campaign-indeterminate. Offline MON-032 reports and MON-059 JSON are reproducibility inputs, not authenticated live evidence. A runtime campaign needs signed/custodied observations, authority, freshness and failure-domain independence. No MON-059 disposition authorizes promotion.
