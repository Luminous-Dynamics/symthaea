//! SQLite persistence for evidence-linked cognitive memory.
//!
//! This store is additive and uses its own namespaced tables. It does not alter
//! the existing conversation-memory schema. Records are immutable; lifecycle
//! changes are appended and replayed in insertion order. Explicit erasure
//! deletes a record and cascades its lifecycle events for privacy compliance.

use std::path::Path;

use chrono::{DateTime, SecondsFormat, Utc};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Serialize, de::DeserializeOwned};
use thiserror::Error;

use crate::cognitive_record::{
    EvidenceLinkedMemoryRecord, MemoryContractError, MemoryLifecycleEvent, MemoryLifecycleState,
    replay_lifecycle, replay_lifecycle_as_of,
};

const STORE_SCHEMA_VERSION: i64 = 2;

const CREATE_SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS cognitive_memory_store_meta (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    schema_version INTEGER NOT NULL
);

INSERT OR IGNORE INTO cognitive_memory_store_meta (singleton, schema_version)
VALUES (1, 2);

CREATE TABLE IF NOT EXISTS cognitive_memory_records (
    record_id TEXT PRIMARY KEY NOT NULL,
    schema_version INTEGER NOT NULL,
    recorded_at TEXT NOT NULL,
    valid_from TEXT,
    valid_until TEXT,
    initial_state INTEGER NOT NULL,
    record_blob BLOB NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_cognitive_memory_valid_time
    ON cognitive_memory_records(recorded_at, valid_from, valid_until);

CREATE TABLE IF NOT EXISTS cognitive_memory_lifecycle_events (
    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE,
    target_record_id TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    event_blob BLOB NOT NULL,
    FOREIGN KEY(target_record_id)
        REFERENCES cognitive_memory_records(record_id)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_cognitive_memory_lifecycle_target
    ON cognitive_memory_lifecycle_events(target_record_id, sequence);

CREATE TABLE IF NOT EXISTS cognitive_memory_record_links (
    dependent_record_id TEXT NOT NULL,
    referenced_record_id TEXT NOT NULL,
    link_kind TEXT NOT NULL,
    PRIMARY KEY (dependent_record_id, referenced_record_id, link_kind),
    FOREIGN KEY(dependent_record_id)
        REFERENCES cognitive_memory_records(record_id)
        ON DELETE CASCADE,
    FOREIGN KEY(referenced_record_id)
        REFERENCES cognitive_memory_records(record_id)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_cognitive_memory_record_links_reference
    ON cognitive_memory_record_links(referenced_record_id);

CREATE TABLE IF NOT EXISTS cognitive_memory_lifecycle_links (
    event_id TEXT NOT NULL,
    target_record_id TEXT NOT NULL,
    referenced_record_id TEXT NOT NULL,
    link_kind TEXT NOT NULL,
    PRIMARY KEY (event_id, referenced_record_id, link_kind),
    FOREIGN KEY(event_id)
        REFERENCES cognitive_memory_lifecycle_events(event_id)
        ON DELETE CASCADE,
    FOREIGN KEY(target_record_id)
        REFERENCES cognitive_memory_records(record_id)
        ON DELETE CASCADE,
    FOREIGN KEY(referenced_record_id)
        REFERENCES cognitive_memory_records(record_id)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_cognitive_memory_lifecycle_links_reference
    ON cognitive_memory_lifecycle_links(referenced_record_id);
"#;

/// Errors returned by the evidence-memory SQLite store.
#[derive(Debug, Error)]
pub enum CognitiveMemoryStoreError {
    #[error(transparent)]
    Sqlite(#[from] rusqlite::Error),
    #[error(transparent)]
    Contract(#[from] MemoryContractError),
    #[error("memory serialization failed: {0}")]
    Serialization(String),
    #[error("memory record {0} was not found")]
    RecordNotFound(String),
    #[error("referenced memory/evidence record {0} does not exist")]
    LinkedRecordNotFound(String),
    #[error("record {referenced_id} was recorded after its dependent {dependent_id}")]
    ReferenceRecordedInFuture {
        dependent_id: String,
        referenced_id: String,
    },
    #[error("unsupported cognitive memory store schema {actual}; expected {expected}")]
    UnsupportedStoreSchema { expected: i64, actual: i64 },
}

/// A record plus its lifecycle state reconstructed at a requested knowledge time.
#[derive(Debug, Clone, PartialEq)]
pub struct TemporalMemoryView {
    pub record: EvidenceLinkedMemoryRecord,
    pub lifecycle_state: MemoryLifecycleState,
}

/// A small persistent store for typed cognitive records and append-only lifecycle events.
///
/// SQLite is used for durable identity, ordering, and transactions. Bincode is
/// used for the versioned Rust payload; callers must retain schema-versioned
/// migration fixtures when these types evolve.
pub struct CognitiveMemoryStore {
    connection: Connection,
}

impl CognitiveMemoryStore {
    /// Open or create a persistent evidence-memory database.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, CognitiveMemoryStoreError> {
        let connection = Connection::open(path)?;
        Self::from_connection(connection)
    }

    /// Create an isolated in-memory store, primarily for deterministic tests.
    pub fn in_memory() -> Result<Self, CognitiveMemoryStoreError> {
        Self::from_connection(Connection::open_in_memory()?)
    }

    fn from_connection(mut connection: Connection) -> Result<Self, CognitiveMemoryStoreError> {
        connection.pragma_update(None, "foreign_keys", "ON")?;
        connection.execute_batch(CREATE_SCHEMA)?;

        let actual: i64 = connection.query_row(
            "SELECT schema_version FROM cognitive_memory_store_meta WHERE singleton = 1",
            [],
            |row| row.get(0),
        )?;
        match actual {
            1 => migrate_store_v1_to_v2(&mut connection)?,
            STORE_SCHEMA_VERSION => {}
            _ => {
                return Err(CognitiveMemoryStoreError::UnsupportedStoreSchema {
                    expected: STORE_SCHEMA_VERSION,
                    actual,
                });
            }
        }

        Ok(Self { connection })
    }

    /// Insert an immutable record. Duplicate IDs fail rather than overwrite.
    ///
    /// Every source/evidence link must resolve to an already persisted record.
    /// This deliberately requires evidence records to be inserted before claims
    /// that cite them, keeping the reference graph explicit and deterministic.
    pub fn insert_record(
        &mut self,
        record: &EvidenceLinkedMemoryRecord,
    ) -> Result<(), CognitiveMemoryStoreError> {
        record.validate()?;
        let tx = self.connection.transaction()?;
        let linked_ids = record
            .source_record_ids
            .iter()
            .chain(record.evidence_ids.iter());
        ensure_records_precede(
            &tx,
            linked_ids,
            &record.record_id,
            &record.recorded_at,
        )?;
        let blob = encode(record)?;

        let valid_from = record
            .valid_time
            .as_ref()
            .and_then(|interval| interval.valid_from.as_ref())
            .map(|value| value.to_rfc3339_opts(SecondsFormat::Nanos, true));
        let valid_until = record
            .valid_time
            .as_ref()
            .and_then(|interval| interval.valid_until.as_ref())
            .map(|value| value.to_rfc3339_opts(SecondsFormat::Nanos, true));
        let initial_state = match record.initial_state {
            crate::cognitive_record::InitialMemoryState::Staged => 0_i64,
            crate::cognitive_record::InitialMemoryState::Retained => 1_i64,
        };

        tx.execute(
            r#"
            INSERT INTO cognitive_memory_records
                (record_id, schema_version, recorded_at, valid_from, valid_until,
                 initial_state, record_blob)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
            "#,
            params![
                record.record_id,
                i64::from(record.schema_version),
                record.recorded_at.to_rfc3339_opts(SecondsFormat::Nanos, true),
                valid_from,
                valid_until,
                initial_state,
                blob,
            ],
        )?;
        insert_record_links(&tx, record)?;
        tx.commit()?;

        Ok(())
    }

    /// Fetch and validate the immutable record payload.
    pub fn get_record(
        &self,
        record_id: &str,
    ) -> Result<EvidenceLinkedMemoryRecord, CognitiveMemoryStoreError> {
        let blob: Option<Vec<u8>> = self
            .connection
            .query_row(
                "SELECT record_blob FROM cognitive_memory_records WHERE record_id = ?1",
                [record_id],
                |row| row.get(0),
            )
            .optional()?;

        let blob = blob.ok_or_else(|| CognitiveMemoryStoreError::RecordNotFound(record_id.into()))?;
        let record: EvidenceLinkedMemoryRecord = decode(&blob)?;
        record.validate()?;
        Ok(record)
    }

    /// Append a lifecycle event only if the complete resulting log is valid.
    ///
    /// Validation and insertion occur in one SQLite transaction, so an invalid
    /// transition cannot leave a partially updated lifecycle projection.
    pub fn append_lifecycle_event(
        &mut self,
        event: &MemoryLifecycleEvent,
    ) -> Result<(), CognitiveMemoryStoreError> {
        event.validate()?;

        let tx = self.connection.transaction()?;
        let record = load_record(&tx, &event.target_record_id)?;
        let mut linked_ids: Vec<&str> = event.evidence_ids.iter().map(String::as_str).collect();
        match &event.transition {
            MemoryLifecycleTransition::Contest { conflicting_record_id } => {
                linked_ids.push(conflicting_record_id);
            }
            MemoryLifecycleTransition::ResolveConflict { resolution_evidence_id } => {
                linked_ids.push(resolution_evidence_id);
            }
            MemoryLifecycleTransition::Supersede { replacement_record_id } => {
                linked_ids.push(replacement_record_id);
            }
            MemoryLifecycleTransition::Retain
            | MemoryLifecycleTransition::Retract { .. }
            | MemoryLifecycleTransition::Expire { .. } => {}
        }
        ensure_records_precede(
            &tx,
            linked_ids.into_iter(),
            &event.event_id,
            &event.recorded_at,
        )?;
        let mut events = load_events(&tx, &event.target_record_id)?;
        events.push(event.clone());

        // Replay validates target identity, event uniqueness, append order,
        // transition legality, and the terminal-state rules before commit.
        replay_lifecycle(&record, &events)?;

        let blob = encode(event)?;
        tx.execute(
            r#"
            INSERT INTO cognitive_memory_lifecycle_events
                (event_id, target_record_id, recorded_at, event_blob)
            VALUES (?1, ?2, ?3, ?4)
            "#,
            params![
                event.event_id,
                event.target_record_id,
                event.recorded_at.to_rfc3339_opts(SecondsFormat::Nanos, true),
                blob,
            ],
        )?;
        insert_lifecycle_links(&tx, event)?;
        tx.commit()?;

        Ok(())
    }

    /// Return lifecycle events in their original append order.
    pub fn lifecycle_events(
        &self,
        record_id: &str,
    ) -> Result<Vec<MemoryLifecycleEvent>, CognitiveMemoryStoreError> {
        let record = self.get_record(record_id)?;
        load_events(&self.connection, &record.record_id)
    }

    /// Reconstruct the current lifecycle state from the immutable record and log.
    pub fn current_state(
        &self,
        record_id: &str,
    ) -> Result<MemoryLifecycleState, CognitiveMemoryStoreError> {
        let record = self.get_record(record_id)?;
        let events = load_events(&self.connection, &record.record_id)?;
        Ok(replay_lifecycle(&record, &events)?)
    }

    /// Retrieve records that were valid at a world time and known by a system time.
    ///
    /// Both times are explicit:
    /// - `valid_at` selects when the represented fact applied in the world.
    /// - `known_at` selects which records and lifecycle events Symthaea had
    ///   recorded by that point.
    ///
    /// The returned lifecycle state is reconstructed as of `known_at`.
    /// Contested and terminal states are returned explicitly; callers must not
    /// treat a contested or superseded record as settled current knowledge.
    pub fn records_valid_at(
        &self,
        valid_at: &DateTime<Utc>,
        known_at: &DateTime<Utc>,
    ) -> Result<Vec<TemporalMemoryView>, CognitiveMemoryStoreError> {
        let valid_at_text = valid_at.to_rfc3339_opts(SecondsFormat::Nanos, true);
        let known_at_text = known_at.to_rfc3339_opts(SecondsFormat::Nanos, true);

        let rows: Vec<(String, Vec<u8>)> = {
            let mut statement = self.connection.prepare(
                r#"
                SELECT record_id, record_blob
                FROM cognitive_memory_records
                WHERE recorded_at <= ?1
                  AND (valid_from IS NULL OR valid_from <= ?2)
                  AND (valid_until IS NULL OR valid_until > ?2)
                ORDER BY recorded_at ASC, record_id ASC
                "#,
            )?;
            let mapped = statement.query_map(
                params![known_at_text, valid_at_text],
                |row| Ok((row.get::<_, String>(0)?, row.get::<_, Vec<u8>>(1)?)),
            )?;
            mapped.collect::<Result<Vec<_>, _>>()?
        };

        let mut views = Vec::with_capacity(rows.len());
        for (record_id, blob) in rows {
            let record: EvidenceLinkedMemoryRecord = decode(&blob)?;
            record.validate()?;
            if record.record_id != record_id {
                return Err(CognitiveMemoryStoreError::Serialization(
                    "record key does not match its serialized record ID".into(),
                ));
            }

            let events = load_events(&self.connection, &record_id)?;
            let lifecycle_state = replay_lifecycle_as_of(&record, &events, known_at)?;
            views.push(TemporalMemoryView {
                record,
                lifecycle_state,
            });
        }

        Ok(views)
    }

    /// Erase a record and its lifecycle events for an explicit privacy/deletion request.
    ///
    /// Normal corrections should use lifecycle events; privacy erasure is a
    /// separate destructive operation and intentionally removes the audit row.
    pub fn erase_record(
        &mut self,
        record_id: &str,
    ) -> Result<bool, CognitiveMemoryStoreError> {
        let tx = self.connection.transaction()?;
        let existed: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM cognitive_memory_records WHERE record_id = ?1)",
            [record_id],
            |row| row.get(0),
        )?;
        tx.execute(
            r#"
            WITH RECURSIVE erase_ids(record_id) AS (
                SELECT ?1
                UNION
                SELECT record_links.dependent_record_id
                FROM cognitive_memory_record_links AS record_links
                JOIN erase_ids
                    ON record_links.referenced_record_id = erase_ids.record_id
                UNION
                SELECT lifecycle_links.target_record_id
                FROM cognitive_memory_lifecycle_links AS lifecycle_links
                JOIN erase_ids
                    ON lifecycle_links.referenced_record_id = erase_ids.record_id
            )
            DELETE FROM cognitive_memory_records
            WHERE record_id IN (SELECT record_id FROM erase_ids)
            "#,
            [record_id],
        )?;
        tx.commit()?;
        Ok(existed)
    }

    /// Number of retained record payloads in this store.
    pub fn record_count(&self) -> Result<u64, CognitiveMemoryStoreError> {
        let count: i64 = self.connection.query_row(
            "SELECT COUNT(*) FROM cognitive_memory_records",
            [],
            |row| row.get(0),
        )?;
        Ok(count as u64)
    }

    /// Number of lifecycle events in this store.
    pub fn lifecycle_event_count(&self) -> Result<u64, CognitiveMemoryStoreError> {
        let count: i64 = self.connection.query_row(
            "SELECT COUNT(*) FROM cognitive_memory_lifecycle_events",
            [],
            |row| row.get(0),
        )?;
        Ok(count as u64)
    }
}

fn insert_record_links(
    connection: &Connection,
    record: &EvidenceLinkedMemoryRecord,
) -> Result<(), CognitiveMemoryStoreError> {
    for source_id in &record.source_record_ids {
        connection.execute(
            r#"
            INSERT INTO cognitive_memory_record_links
                (dependent_record_id, referenced_record_id, link_kind)
            VALUES (?1, ?2, 'source')
            "#,
            params![record.record_id, source_id],
        )?;
    }
    for evidence_id in &record.evidence_ids {
        connection.execute(
            r#"
            INSERT INTO cognitive_memory_record_links
                (dependent_record_id, referenced_record_id, link_kind)
            VALUES (?1, ?2, 'evidence')
            "#,
            params![record.record_id, evidence_id],
        )?;
    }
    Ok(())
}

fn insert_lifecycle_links(
    connection: &Connection,
    event: &MemoryLifecycleEvent,
) -> Result<(), CognitiveMemoryStoreError> {
    for evidence_id in &event.evidence_ids {
        connection.execute(
            r#"
            INSERT INTO cognitive_memory_lifecycle_links
                (event_id, target_record_id, referenced_record_id, link_kind)
            VALUES (?1, ?2, ?3, 'evidence')
            "#,
            params![event.event_id, event.target_record_id, evidence_id],
        )?;
    }
    let transition_link = match &event.transition {
        MemoryLifecycleTransition::Contest { conflicting_record_id } => {
            Some(("conflicting", conflicting_record_id.as_str()))
        }
        MemoryLifecycleTransition::ResolveConflict { resolution_evidence_id } => {
            Some(("resolution", resolution_evidence_id.as_str()))
        }
        MemoryLifecycleTransition::Supersede { replacement_record_id } => {
            Some(("replacement", replacement_record_id.as_str()))
        }
        MemoryLifecycleTransition::Retain
        | MemoryLifecycleTransition::Retract { .. }
        | MemoryLifecycleTransition::Expire { .. } => None,
    };
    if let Some((kind, record_id)) = transition_link {
        connection.execute(
            r#"
            INSERT INTO cognitive_memory_lifecycle_links
                (event_id, target_record_id, referenced_record_id, link_kind)
            VALUES (?1, ?2, ?3, ?4)
            "#,
            params![event.event_id, event.target_record_id, record_id, kind],
        )?;
    }
    Ok(())
}

/// Upgrade the initial prototype schema by materializing reference edges.
///
/// Every persisted reference must resolve before the schema version is
/// advanced. An incomplete v1 store is rejected rather than silently migrated
/// into a database with dangling lineage.
fn migrate_store_v1_to_v2(
    connection: &mut Connection,
) -> Result<(), CognitiveMemoryStoreError> {
    let tx = connection.transaction()?;

    let records: Vec<(String, Vec<u8>)> = {
        let mut statement = tx.prepare(
            "SELECT record_id, record_blob FROM cognitive_memory_records ORDER BY record_id",
        )?;
        let rows = statement.query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, Vec<u8>>(1)?))
        })?;
        rows.collect::<Result<Vec<_>, _>>()?
    };

    for (record_id, blob) in records {
        let record: EvidenceLinkedMemoryRecord = decode(&blob)?;
        record.validate()?;
        if record.record_id != record_id {
            return Err(CognitiveMemoryStoreError::Serialization(
                "v1 record key does not match its serialized record ID".into(),
            ));
        }
        let linked_ids = record
            .source_record_ids
            .iter()
            .chain(record.evidence_ids.iter());
        ensure_records_precede(
            &tx,
            linked_ids,
            &record.record_id,
            &record.recorded_at,
        )?;
        insert_record_links(&tx, &record)?;
    }

    let events: Vec<(String, String, Vec<u8>)> = {
        let mut statement = tx.prepare(
            "SELECT event_id, target_record_id, event_blob \
             FROM cognitive_memory_lifecycle_events ORDER BY sequence ASC",
        )?;
        let rows = statement.query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, Vec<u8>>(2)?,
            ))
        })?;
        rows.collect::<Result<Vec<_>, _>>()?
    };

    for (event_id, target_id, blob) in events {
        let mut event: MemoryLifecycleEvent = decode(&blob)?;
        // v1 allowed a contest event to name the conflicting record without
        // redundantly listing it in evidence_ids. In v2, make that relation
        // explicit so all lifecycle references share one provenance path.
        if let MemoryLifecycleTransition::Contest { conflicting_record_id } =
            &event.transition
        {
            if !event
                .evidence_ids
                .iter()
                .any(|id| id == conflicting_record_id)
            {
                event.evidence_ids.push(conflicting_record_id.clone());
            }
        }
        event.validate()?;
        if event.event_id != event_id || event.target_record_id != target_id {
            return Err(CognitiveMemoryStoreError::Serialization(
                "v1 lifecycle row does not match its serialized event".into(),
            ));
        }

        let mut linked_ids: Vec<&str> = event.evidence_ids.iter().map(String::as_str).collect();
        match &event.transition {
            MemoryLifecycleTransition::Contest { conflicting_record_id } => {
                linked_ids.push(conflicting_record_id);
            }
            MemoryLifecycleTransition::ResolveConflict { resolution_evidence_id } => {
                linked_ids.push(resolution_evidence_id);
            }
            MemoryLifecycleTransition::Supersede { replacement_record_id } => {
                linked_ids.push(replacement_record_id);
            }
            MemoryLifecycleTransition::Retain
            | MemoryLifecycleTransition::Retract { .. }
            | MemoryLifecycleTransition::Expire { .. } => {}
        }
        ensure_records_precede(
            &tx,
            linked_ids.into_iter(),
            &event.event_id,
            &event.recorded_at,
        )?;
        let normalized_blob = encode(&event)?;
        tx.execute(
            "UPDATE cognitive_memory_lifecycle_events SET event_blob = ?1 WHERE event_id = ?2",
            params![normalized_blob, event.event_id],
        )?;
        insert_lifecycle_links(&tx, &event)?;
    }

    let lifecycle_targets: Vec<String> = {
        let mut statement = tx.prepare(
            "SELECT DISTINCT target_record_id \
             FROM cognitive_memory_lifecycle_events ORDER BY target_record_id",
        )?;
        let rows = statement.query_map([], |row| row.get::<_, String>(0))?;
        rows.collect::<Result<Vec<_>, _>>()?
    };
    for target_id in lifecycle_targets {
        let record = load_record(&tx, &target_id)?;
        let events = load_events(&tx, &target_id)?;
        replay_lifecycle(&record, &events)?;
    }

    tx.execute(
        "UPDATE cognitive_memory_store_meta SET schema_version = ?1 WHERE singleton = 1",
        [STORE_SCHEMA_VERSION],
    )?;
    tx.commit()?;
    Ok(())
}

fn ensure_records_precede<'a>(
    connection: &Connection,
    record_ids: impl IntoIterator<Item = &'a str>,
    dependent_id: &str,
    dependent_recorded_at: &DateTime<Utc>,
) -> Result<(), CognitiveMemoryStoreError> {
    let record_ids: Vec<&str> = record_ids.into_iter().collect();
    ensure_records_exist(connection, record_ids.iter().copied())?;

    for referenced_id in record_ids {
        let referenced = load_record(connection, referenced_id)?;
        if &referenced.recorded_at > dependent_recorded_at {
            return Err(CognitiveMemoryStoreError::ReferenceRecordedInFuture {
                dependent_id: dependent_id.to_string(),
                referenced_id: referenced_id.to_string(),
            });
        }
    }
    Ok(())
}

fn ensure_records_exist<'a>(
    connection: &Connection,
    record_ids: impl IntoIterator<Item = &'a str>,
) -> Result<(), CognitiveMemoryStoreError> {
    for record_id in record_ids {
        let exists: bool = connection.query_row(
            "SELECT EXISTS(SELECT 1 FROM cognitive_memory_records WHERE record_id = ?1)",
            [record_id],
            |row| row.get(0),
        )?;
        if !exists {
            return Err(CognitiveMemoryStoreError::LinkedRecordNotFound(
                record_id.to_string(),
            ));
        }
    }
    Ok(())
}

fn load_record(
    connection: &Connection,
    record_id: &str,
) -> Result<EvidenceLinkedMemoryRecord, CognitiveMemoryStoreError> {
    let blob: Option<Vec<u8>> = connection
        .query_row(
            "SELECT record_blob FROM cognitive_memory_records WHERE record_id = ?1",
            [record_id],
            |row| row.get(0),
        )
        .optional()?;

    let blob = blob.ok_or_else(|| CognitiveMemoryStoreError::RecordNotFound(record_id.into()))?;
    let record: EvidenceLinkedMemoryRecord = decode(&blob)?;
    record.validate()?;
    Ok(record)
}

fn load_events(
    connection: &Connection,
    record_id: &str,
) -> Result<Vec<MemoryLifecycleEvent>, CognitiveMemoryStoreError> {
    let mut statement = connection.prepare(
        r#"
        SELECT event_blob
        FROM cognitive_memory_lifecycle_events
        WHERE target_record_id = ?1
        ORDER BY sequence ASC
        "#,
    )?;
    let rows = statement.query_map([record_id], |row| row.get::<_, Vec<u8>>(0))?;

    let mut events = Vec::new();
    for row in rows {
        let blob = row?;
        let event: MemoryLifecycleEvent = decode(&blob)?;
        event.validate()?;
        events.push(event);
    }
    Ok(events)
}

fn encode<T: Serialize>(value: &T) -> Result<Vec<u8>, CognitiveMemoryStoreError> {
    bincode::serialize(value)
        .map_err(|error| CognitiveMemoryStoreError::Serialization(error.to_string()))
}

fn decode<T: DeserializeOwned>(blob: &[u8]) -> Result<T, CognitiveMemoryStoreError> {
    bincode::deserialize(blob)
        .map_err(|error| CognitiveMemoryStoreError::Serialization(error.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cognitive_record::{
        InitialMemoryState, MemoryLifecycleTransition, MemoryRecordPayload, ValidTimeInterval,
        MEMORY_RECORD_SCHEMA_VERSION,
    };
    use chrono::{DateTime, Utc};
    use std::collections::BTreeMap;
    use symthaea_communication::{Modality, SensorCalibration, SignalObservation, TimeSpan};

    fn utc(value: &str) -> DateTime<Utc> {
        DateTime::parse_from_rfc3339(value)
            .expect("fixture timestamp")
            .with_timezone(&Utc)
    }

    fn record() -> EvidenceLinkedMemoryRecord {
        let mut observation = SignalObservation {
            id: String::new(),
            modality: Modality::Text { language: Some("en".into()), script: None },
            samples: Vec::new(),
            features: BTreeMap::new(),
            original_text: Some("The service was unavailable at 09:00 UTC.".into()),
            normalized_text: None,
            uncertain_spans: Vec::new(),
            timing: TimeSpan { start_s: 0.0, end_s: 1.0 },
            location: None,
            calibration: SensorCalibration::default(),
            source_identity: Some("fixture:operator-report".into()),
            environment: BTreeMap::new(),
        };
        observation.refresh_id().expect("content-derived observation ID");

        EvidenceLinkedMemoryRecord {
            schema_version: MEMORY_RECORD_SCHEMA_VERSION,
            record_id: "memory:observation:001".into(),
            recorded_at: utc("2026-12-16T10:00:00Z"),
            valid_time: Some(ValidTimeInterval {
                valid_from: Some(utc("2026-12-16T09:00:00Z")),
                valid_until: Some(utc("2026-12-16T09:30:00Z")),
            }),
            session_id: Some("session:001".into()),
            episode_id: Some("episode:001".into()),
            source_record_ids: Vec::new(),
            evidence_ids: Vec::new(),
            provenance: None,
            initial_state: InitialMemoryState::Staged,
            payload: MemoryRecordPayload::Observation(observation),
        }
    }

    fn record_with_id(record_id: &str) -> EvidenceLinkedMemoryRecord {
        let mut value = record();
        value.record_id = record_id.into();
        value
    }

    fn lifecycle(event_id: &str, transition: MemoryLifecycleTransition) -> MemoryLifecycleEvent {
        MemoryLifecycleEvent {
            schema_version: crate::cognitive_record::MEMORY_LIFECYCLE_SCHEMA_VERSION,
            event_id: event_id.into(),
            target_record_id: "memory:observation:001".into(),
            recorded_at: utc("2026-12-16T10:05:00Z"),
            evidence_ids: Vec::new(),
            transition,
        }
    }

    fn insert_v1_record(connection: &Connection, value: &EvidenceLinkedMemoryRecord) {
        let valid_from = value
            .valid_time
            .as_ref()
            .and_then(|interval| interval.valid_from.as_ref())
            .map(|time| time.to_rfc3339_opts(SecondsFormat::Nanos, true));
        let valid_until = value
            .valid_time
            .as_ref()
            .and_then(|interval| interval.valid_until.as_ref())
            .map(|time| time.to_rfc3339_opts(SecondsFormat::Nanos, true));
        let initial_state = match value.initial_state {
            InitialMemoryState::Staged => 0_i64,
            InitialMemoryState::Retained => 1_i64,
        };
        connection
            .execute(
                r#"
                INSERT INTO cognitive_memory_records
                    (record_id, schema_version, recorded_at, valid_from, valid_until,
                     initial_state, record_blob)
                VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
                "#,
                params![
                    value.record_id,
                    i64::from(value.schema_version),
                    value.recorded_at.to_rfc3339_opts(SecondsFormat::Nanos, true),
                    valid_from,
                    valid_until,
                    initial_state,
                    encode(value).expect("encode v1 record"),
                ],
            )
            .expect("insert v1 record");
    }

    #[test]
    fn v1_migration_rejects_invalid_lifecycle_history() {
        let mut store = CognitiveMemoryStore::in_memory().expect("open initial store");
        let record = record();
        store.insert_record(&record).expect("insert v1 record");

        let retain = lifecycle("lifecycle:v1:retain", MemoryLifecycleTransition::Retain);
        store.append_lifecycle_event(&retain).expect("append valid retain");

        // Reconstruct the original v1 schema and inject a transition that
        // cannot legally follow Retain. Migration must replay the full log and
        // refuse to advance the schema version.
        let connection = store.connection;
        connection
            .execute_batch(
                r#"
                DROP TABLE cognitive_memory_lifecycle_links;
                DROP TABLE cognitive_memory_record_links;
                UPDATE cognitive_memory_store_meta SET schema_version = 1
                WHERE singleton = 1;
                "#,
            )
            .expect("downgrade schema fixture to v1");

        let mut invalid_retain =
            lifecycle("lifecycle:v1:invalid-retain", MemoryLifecycleTransition::Retain);
        invalid_retain.recorded_at = utc("2026-12-16T10:06:00Z");
        connection
            .execute(
                r#"
                INSERT INTO cognitive_memory_lifecycle_events
                    (event_id, target_record_id, recorded_at, event_blob)
                VALUES (?1, ?2, ?3, ?4)
                "#,
                params![
                    invalid_retain.event_id,
                    invalid_retain.target_record_id,
                    invalid_retain.recorded_at.to_rfc3339_opts(SecondsFormat::Nanos, true),
                    encode(&invalid_retain).expect("encode invalid legacy event"),
                ],
            )
            .expect("insert invalid legacy event");

        assert!(matches!(
            CognitiveMemoryStore::from_connection(connection),
            Err(CognitiveMemoryStoreError::Contract(
                MemoryContractError::InvalidLifecycleTransition { .. }
            ))
        ));
    }

    #[test]
    fn v1_store_migrates_reference_edges_and_preserves_cascade_erasure() {
        let connection = Connection::open_in_memory().expect("open v1 database");
        connection
            .pragma_update(None, "foreign_keys", "ON")
            .expect("enable foreign keys");
        connection
            .execute_batch(
                r#"
                CREATE TABLE cognitive_memory_store_meta (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    schema_version INTEGER NOT NULL
                );
                INSERT INTO cognitive_memory_store_meta(singleton, schema_version)
                VALUES (1, 1);

                CREATE TABLE cognitive_memory_records (
                    record_id TEXT PRIMARY KEY NOT NULL,
                    schema_version INTEGER NOT NULL,
                    recorded_at TEXT NOT NULL,
                    valid_from TEXT,
                    valid_until TEXT,
                    initial_state INTEGER NOT NULL,
                    record_blob BLOB NOT NULL
                );

                CREATE TABLE cognitive_memory_lifecycle_events (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL UNIQUE,
                    target_record_id TEXT NOT NULL,
                    recorded_at TEXT NOT NULL,
                    event_blob BLOB NOT NULL,
                    FOREIGN KEY(target_record_id)
                        REFERENCES cognitive_memory_records(record_id)
                        ON DELETE CASCADE
                );
                "#,
            )
            .expect("create v1 schema");

        let source = record();
        let mut dependent = record_with_id("memory:claim:migrated");
        dependent.source_record_ids.push(source.record_id.clone());
        dependent.evidence_ids.push(source.record_id.clone());
        let conflict = record_with_id("memory:conflict:migrated");
        insert_v1_record(&connection, &source);
        insert_v1_record(&connection, &dependent);
        insert_v1_record(&connection, &conflict);

        let mut retain = lifecycle("lifecycle:v1:retain", MemoryLifecycleTransition::Retain);
        retain.target_record_id = dependent.record_id.clone();
        retain.evidence_ids.push(source.record_id.clone());
        connection
            .execute(
                r#"
                INSERT INTO cognitive_memory_lifecycle_events
                    (event_id, target_record_id, recorded_at, event_blob)
                VALUES (?1, ?2, ?3, ?4)
                "#,
                params![
                    retain.event_id,
                    retain.target_record_id,
                    retain.recorded_at.to_rfc3339_opts(SecondsFormat::Nanos, true),
                    encode(&retain).expect("encode v1 lifecycle event"),
                ],
            )
            .expect("insert v1 retain event");

        // v1 recorded the conflicting record on the transition but did not
        // require it to be repeated in evidence_ids. The migration must add
        // that explicit provenance edge without changing the event sequence.
        let mut contest = lifecycle(
            "lifecycle:v1:contest",
            MemoryLifecycleTransition::Contest {
                conflicting_record_id: conflict.record_id.clone(),
            },
        );
        contest.target_record_id = dependent.record_id.clone();
        contest.recorded_at = utc("2026-12-16T10:06:00Z");
        connection
            .execute(
                r#"
                INSERT INTO cognitive_memory_lifecycle_events
                    (event_id, target_record_id, recorded_at, event_blob)
                VALUES (?1, ?2, ?3, ?4)
                "#,
                params![
                    contest.event_id,
                    contest.target_record_id,
                    contest.recorded_at.to_rfc3339_opts(SecondsFormat::Nanos, true),
                    encode(&contest).expect("encode v1 contest event"),
                ],
            )
            .expect("insert v1 contest event");

        let mut store =
            CognitiveMemoryStore::from_connection(connection).expect("migrate v1 store");
        assert_eq!(
            store
                .current_state(&dependent.record_id)
                .expect("replay migrated lifecycle"),
            MemoryLifecycleState::Contested
        );
        let migrated_events = store
            .lifecycle_events(&dependent.record_id)
            .expect("load migrated lifecycle events");
        assert!(migrated_events[1]
            .evidence_ids
            .contains(&conflict.record_id));

        assert!(store
            .erase_record(&source.record_id)
            .expect("erase migrated evidence root"));
        assert_eq!(store.record_count().expect("count migrated records"), 1);
        assert!(store.get_record(&conflict.record_id).is_ok());
        assert_eq!(
            store.lifecycle_event_count().expect("count migrated events"),
            0
        );
    }

    #[test]
    fn record_and_lifecycle_log_round_trip() {
        let mut store = CognitiveMemoryStore::in_memory().expect("open in-memory store");
        let record = record();
        store.insert_record(&record).expect("insert record");

        assert_eq!(store.record_count().expect("count records"), 1);
        assert_eq!(
            store.get_record(&record.record_id).expect("load record"),
            record
        );
        assert_eq!(
            store.current_state(&record.record_id).expect("initial state"),
            MemoryLifecycleState::Staged
        );

        let retain = lifecycle("lifecycle:001", MemoryLifecycleTransition::Retain);
        store.append_lifecycle_event(&retain).expect("append retain");
        assert_eq!(
            store.current_state(&record.record_id).expect("retained state"),
            MemoryLifecycleState::Retained
        );

        let conflict_record = record_with_id("memory:observation:002");
        store
            .insert_record(&conflict_record)
            .expect("insert conflicting evidence record");
        let mut contest = lifecycle(
            "lifecycle:002",
            MemoryLifecycleTransition::Contest {
                conflicting_record_id: conflict_record.record_id.clone(),
            },
        );
        contest.evidence_ids.push(conflict_record.record_id);
        contest.recorded_at = utc("2026-12-16T10:06:00Z");
        store.append_lifecycle_event(&contest).expect("append contest");

        assert_eq!(
            store.current_state(&record.record_id).expect("contested state"),
            MemoryLifecycleState::Contested
        );
        assert_eq!(
            store.lifecycle_event_count().expect("count events"),
            2
        );
    }

    #[test]
    fn evidence_and_source_references_must_resolve_before_record_insert() {
        let mut store = CognitiveMemoryStore::in_memory().expect("open in-memory store");
        let evidence = record();
        store.insert_record(&evidence).expect("insert evidence observation");

        let mut claim = record();
        claim.record_id = "memory:claim:001".into();
        claim.source_record_ids.push(evidence.record_id.clone());
        claim.evidence_ids.push(evidence.record_id.clone());
        store.insert_record(&claim).expect("insert claim linked to evidence");

        let mut orphan_claim = record();
        orphan_claim.record_id = "memory:claim:orphan".into();
        orphan_claim.evidence_ids.push("memory:missing:evidence".into());
        assert!(matches!(
            store.insert_record(&orphan_claim),
            Err(CognitiveMemoryStoreError::LinkedRecordNotFound(id))
                if id == "memory:missing:evidence"
        ));
        assert_eq!(store.record_count().expect("record count"), 2);
    }

    #[test]
    fn evidence_backed_conflict_resolution_reopens_a_contested_record() {
        let mut store = CognitiveMemoryStore::in_memory().expect("open in-memory store");
        let original = record();
        store.insert_record(&original).expect("insert original");

        let conflict = record_with_id("memory:conflict:001");
        store.insert_record(&conflict).expect("insert conflicting observation");

        let mut retain = lifecycle("lifecycle:retain:001", MemoryLifecycleTransition::Retain);
        retain.recorded_at = utc("2026-12-16T10:05:00Z");
        store.append_lifecycle_event(&retain).expect("retain original");

        let mut contest = lifecycle(
            "lifecycle:contest:001",
            MemoryLifecycleTransition::Contest {
                conflicting_record_id: conflict.record_id.clone(),
            },
        );
        contest.evidence_ids.push(conflict.record_id.clone());
        contest.recorded_at = utc("2026-12-16T10:06:00Z");
        store.append_lifecycle_event(&contest).expect("contest original");

        assert_eq!(
            store.current_state(&original.record_id).expect("contested state"),
            MemoryLifecycleState::Contested
        );

        let resolution = record_with_id("memory:resolution:001");
        store
            .insert_record(&resolution)
            .expect("insert adjudication evidence");
        let mut resolve = lifecycle(
            "lifecycle:resolve:001",
            MemoryLifecycleTransition::ResolveConflict {
                resolution_evidence_id: resolution.record_id.clone(),
            },
        );
        resolve.evidence_ids.push(resolution.record_id);
        resolve.recorded_at = utc("2026-12-16T10:07:00Z");
        store.append_lifecycle_event(&resolve).expect("resolve conflict");

        assert_eq!(
            store.current_state(&original.record_id).expect("resolved state"),
            MemoryLifecycleState::Retained
        );
    }

    #[test]
    fn references_cannot_point_to_records_from_the_future() {
        let mut store = CognitiveMemoryStore::in_memory().expect("open in-memory store");
        let evidence = record_with_id("memory:evidence:future");
        let mut evidence = evidence;
        evidence.recorded_at = utc("2026-12-16T11:00:00Z");
        store.insert_record(&evidence).expect("insert future evidence");

        let mut claim = record_with_id("memory:claim:before-evidence");
        claim.evidence_ids.push(evidence.record_id.clone());
        assert!(matches!(
            store.insert_record(&claim),
            Err(CognitiveMemoryStoreError::ReferenceRecordedInFuture {
                dependent_id,
                referenced_id,
            }) if dependent_id == claim.record_id && referenced_id == evidence.record_id
        ));

        let mut event = lifecycle("lifecycle:future-evidence", MemoryLifecycleTransition::Retain);
        event.evidence_ids.push(evidence.record_id.clone());
        assert!(matches!(
            store.append_lifecycle_event(&event),
            Err(CognitiveMemoryStoreError::ReferenceRecordedInFuture {
                dependent_id,
                referenced_id,
            }) if dependent_id == event.event_id && referenced_id == evidence.record_id
        ));
        assert_eq!(store.record_count().expect("record count"), 1);
        assert_eq!(store.lifecycle_event_count().expect("event count"), 0);
    }

    #[test]
    fn lifecycle_relationships_must_resolve_before_append() {
        let mut store = CognitiveMemoryStore::in_memory().expect("open in-memory store");
        let source = record();
        store.insert_record(&source).expect("insert source record");

        let mut unresolved_conflict = lifecycle(
            "lifecycle:contest:orphan",
            MemoryLifecycleTransition::Contest {
                conflicting_record_id: "memory:missing:conflict".into(),
            },
        );
        unresolved_conflict
            .evidence_ids
            .push("memory:missing:conflict".into());
        assert!(matches!(
            store.append_lifecycle_event(&unresolved_conflict),
            Err(CognitiveMemoryStoreError::LinkedRecordNotFound(id))
                if id == "memory:missing:conflict"
        ));
        assert_eq!(store.lifecycle_event_count().expect("event count"), 0);

        let replacement = record_with_id("memory:replacement:001");
        store.insert_record(&replacement).expect("insert replacement");
        let supersede = lifecycle(
            "lifecycle:supersede:001",
            MemoryLifecycleTransition::Supersede {
                replacement_record_id: replacement.record_id,
            },
        );
        store.append_lifecycle_event(&supersede).expect("append supersede");
        assert_eq!(
            store.current_state(&source.record_id).expect("current state"),
            MemoryLifecycleState::Superseded
        );
    }

    #[test]
    fn bitemporal_query_reconstructs_what_was_true_and_known() {
        let mut store = CognitiveMemoryStore::in_memory().expect("open in-memory store");
        let original = record();
        store.insert_record(&original).expect("insert original fact");

        let valid_at_old = utc("2026-12-16T09:15:00Z");
        let valid_at_new = utc("2026-12-16T09:45:00Z");
        let known_before_retain = utc("2026-12-16T10:04:00Z");
        let known_after_retain = utc("2026-12-16T10:05:00Z");
        let known_after_supersede = utc("2026-12-16T10:06:00Z");

        let before_learning = store
            .records_valid_at(&valid_at_old, &known_before_retain)
            .expect("query before retain event");
        assert_eq!(before_learning.len(), 1);
        assert_eq!(
            before_learning[0].lifecycle_state,
            MemoryLifecycleState::Staged
        );

        let mut retain = lifecycle("lifecycle:retain:001", MemoryLifecycleTransition::Retain);
        retain.recorded_at = known_after_retain.clone();
        store.append_lifecycle_event(&retain).expect("append retain");

        assert_eq!(
            store
                .records_valid_at(&valid_at_old, &known_before_retain)
                .expect("historical knowledge before retain")[0]
                .lifecycle_state,
            MemoryLifecycleState::Staged
        );
        assert_eq!(
            store
                .records_valid_at(&valid_at_old, &known_after_retain)
                .expect("knowledge after retain")[0]
                .lifecycle_state,
            MemoryLifecycleState::Retained
        );

        let mut replacement = record_with_id("memory:observation:replacement");
        replacement.recorded_at = known_after_supersede.clone();
        replacement.initial_state = InitialMemoryState::Retained;
        replacement.valid_time = Some(ValidTimeInterval {
            valid_from: Some(utc("2026-12-16T09:30:00Z")),
            valid_until: None,
        });
        store
            .insert_record(&replacement)
            .expect("insert replacement fact");

        let mut supersede = lifecycle(
            "lifecycle:supersede:001",
            MemoryLifecycleTransition::Supersede {
                replacement_record_id: replacement.record_id.clone(),
            },
        );
        supersede.recorded_at = known_after_supersede.clone();
        store
            .append_lifecycle_event(&supersede)
            .expect("append supersession");

        assert_eq!(
            store
                .records_valid_at(&valid_at_old, &known_after_retain)
                .expect("old fact before supersession")[0]
                .lifecycle_state,
            MemoryLifecycleState::Retained
        );
        assert_eq!(
            store
                .records_valid_at(&valid_at_old, &known_after_supersede)
                .expect("old fact after supersession")[0]
                .lifecycle_state,
            MemoryLifecycleState::Superseded
        );

        let current_fact = store
            .records_valid_at(&valid_at_new, &known_after_supersede)
            .expect("query new validity interval");
        assert_eq!(current_fact.len(), 1);
        assert_eq!(
            current_fact[0].record.record_id,
            replacement.record_id
        );
        assert_eq!(
            current_fact[0].lifecycle_state,
            MemoryLifecycleState::Retained
        );
    }

    #[test]
    fn erasure_cascades_through_evidence_and_lifecycle_dependencies() {
        let mut store = CognitiveMemoryStore::in_memory().expect("open in-memory store");
        let source = record();
        store.insert_record(&source).expect("insert source observation");

        let mut claim = record_with_id("memory:claim:derived");
        claim.source_record_ids.push(source.record_id.clone());
        claim.evidence_ids.push(source.record_id.clone());
        store.insert_record(&claim).expect("insert evidence-linked claim");

        let mut summary = record_with_id("memory:summary:derived-from-claim");
        summary.source_record_ids.push(claim.record_id.clone());
        summary.evidence_ids.push(claim.record_id.clone());
        store
            .insert_record(&summary)
            .expect("insert second-generation derived summary");

        let mut retain = lifecycle("lifecycle:claim:retained", MemoryLifecycleTransition::Retain);
        retain.target_record_id = claim.record_id.clone();
        retain.evidence_ids.push(source.record_id.clone());
        store
            .append_lifecycle_event(&retain)
            .expect("append lifecycle event with evidence link");

        assert_eq!(store.record_count().expect("count records"), 3);
        assert_eq!(store.lifecycle_event_count().expect("count events"), 1);

        assert!(store.erase_record(&source.record_id).expect("erase evidence root"));
        assert_eq!(store.record_count().expect("count records"), 0);
        assert_eq!(store.lifecycle_event_count().expect("count events"), 0);
    }

    #[test]
    fn invalid_transition_does_not_commit() {
        let mut store = CognitiveMemoryStore::in_memory().expect("open in-memory store");
        let record = record();
        store.insert_record(&record).expect("insert record");

        let retract = lifecycle(
            "lifecycle:001",
            MemoryLifecycleTransition::Retract {
                reason: "fixture retraction".into(),
            },
        );
        store.append_lifecycle_event(&retract).expect("append retraction");

        let retain = lifecycle("lifecycle:002", MemoryLifecycleTransition::Retain);
        assert!(matches!(
            store.append_lifecycle_event(&retain),
            Err(CognitiveMemoryStoreError::Contract(
                MemoryContractError::InvalidLifecycleTransition { .. }
            ))
        ));
        assert_eq!(
            store.lifecycle_event_count().expect("count events"),
            1
        );
        assert_eq!(
            store.current_state(&record.record_id).expect("retracted state"),
            MemoryLifecycleState::Retracted
        );
    }

    #[test]
    fn erasure_deletes_record_and_lifecycle_events() {
        let mut store = CognitiveMemoryStore::in_memory().expect("open in-memory store");
        let record = record();
        store.insert_record(&record).expect("insert record");
        let retain = lifecycle("lifecycle:001", MemoryLifecycleTransition::Retain);
        store.append_lifecycle_event(&retain).expect("append retain");

        assert!(store.erase_record(&record.record_id).expect("erase record"));
        assert_eq!(store.record_count().expect("count records"), 0);
        assert_eq!(store.lifecycle_event_count().expect("count events"), 0);
        assert!(!store.erase_record(&record.record_id).expect("erase missing"));
    }
}
