// Package oracle validates whether Kafka consumer-group offsets are safe with
// respect to independently observed, committed database business effects.
// It is a deterministic reference evaluator; it does not authenticate inputs.
package oracle

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"sort"
	"strings"
)

const ContractVersion = "MON-059-v0.1"

type Disposition string

const (
	Qualified     Disposition = "qualified"
	Blocked       Disposition = "blocked"
	Indeterminate Disposition = "indeterminate"
)

type TransactionState string

const (
	Committed   TransactionState = "committed"
	Aborted     TransactionState = "aborted"
	Uncommitted TransactionState = "uncommitted"
	Unknown     TransactionState = "unknown"
)

type ProcessingOutcome string

const (
	Applied    ProcessingOutcome = "applied"
	Duplicate  ProcessingOutcome = "duplicate"
	RolledBack ProcessingOutcome = "rolled_back"
	Rejected   ProcessingOutcome = "rejected"
)

type Partition struct {
	Partition              int    `json:"partition"`
	RequiredStartInclusive int64  `json:"required_start_inclusive"`
	RequiredEndExclusive   int64  `json:"required_end_exclusive"`
	LogStartOffsetAtStart  int64  `json:"log_start_offset_at_start"`
	LogStartOffsetAtEnd    int64  `json:"log_start_offset_at_end"`
	LastStableOffset       int64  `json:"last_stable_offset"`
	LastStableOffsetBefore int64  `json:"last_stable_offset_before"`
	LastStableOffsetAfter  int64  `json:"last_stable_offset_after"`
	HighWatermarkBefore    int64  `json:"high_watermark_before"`
	HighWatermarkAfter     int64  `json:"high_watermark_after"`
	LeaderEpochBefore      int32  `json:"leader_epoch_before"`
	LeaderEpochAfter       int32  `json:"leader_epoch_after"`
	CaptureComplete        bool   `json:"capture_complete"`
	CleanupPolicy          string `json:"cleanup_policy"`
	RangeManifestSHA256    string `json:"range_manifest_sha256"`
	LastStableOffsetKnown  bool   `json:"last_stable_offset_known"`
	GroupNextOffset        int64  `json:"group_next_offset"`
	GroupPositionKnown     bool   `json:"group_position_known"`
}

type Ownership struct {
	Partition  int    `json:"partition"`
	Generation int64  `json:"generation"`
	MemberID   string `json:"member_id"`
	StartSeq   uint64 `json:"start_seq"`
	EndSeq     uint64 `json:"end_seq_exclusive"`
}

type Record struct {
	EventID          string           `json:"event_id"`
	Partition        int              `json:"partition"`
	Offset           int64            `json:"offset"`
	PayloadSHA256    string           `json:"payload_sha256"`
	EffectKey        string           `json:"effect_key"`
	TransactionState TransactionState `json:"transaction_state"`
}

type Processing struct {
	EventID             string            `json:"event_id"`
	PayloadSHA256       string            `json:"payload_sha256"`
	EffectKey           string            `json:"effect_key"`
	Partition           int               `json:"partition"`
	Offset              int64             `json:"offset"`
	Generation          int64             `json:"generation"`
	MemberID            string            `json:"member_id"`
	DeliverySeq         uint64            `json:"delivery_seq"`
	TransactionStartSeq uint64            `json:"transaction_start_seq"`
	ResolutionSeq       uint64            `json:"resolution_seq"`
	Outcome             ProcessingOutcome `json:"outcome"`
}

type OffsetCommit struct {
	Partition  int    `json:"partition"`
	NextOffset int64  `json:"next_offset"`
	Generation int64  `json:"generation"`
	MemberID   string `json:"member_id"`
	Seq        uint64 `json:"seq"`
}

type Input struct {
	Version                          string         `json:"version"`
	ClusterID                        string         `json:"cluster_id"`
	TopicName                        string         `json:"topic_name"`
	TopicID                          string         `json:"topic_id"`
	TopicConfigSHA256                string         `json:"topic_config_sha256"`
	TopicPartitionCount              int            `json:"topic_partition_count"`
	CaptureVectorSHA256              string         `json:"capture_vector_sha256"`
	DebeziumTransactionClosure       Disposition    `json:"debezium_transaction_closure_disposition"`
	DebeziumTransactionClosureSHA256 string         `json:"debezium_transaction_closure_sha256"`
	GroupID                          string         `json:"group_id"`
	ReadMode                         string         `json:"read_mode"`
	InventoryComplete                bool           `json:"inventory_complete"`
	ObservationComplete              bool           `json:"observation_complete"`
	Partitions                       []Partition    `json:"partitions"`
	Ownership                        []Ownership    `json:"ownership"`
	Records                          []Record       `json:"records"`
	Processing                       []Processing   `json:"processing"`
	OffsetCommits                    []OffsetCommit `json:"offset_commits"`
}

type Counts struct {
	Partitions                     int `json:"partitions"`
	Records                        int `json:"records"`
	DuplicateSourceRecords         int `json:"duplicate_source_records"`
	CommittedRecords               int `json:"committed_records"`
	AbortedOrUncommittedRecords    int `json:"aborted_or_uncommitted_records"`
	Deliveries                     int `json:"deliveries"`
	AppliedEffects                 int `json:"applied_effects"`
	DuplicateNoops                 int `json:"duplicate_noops"`
	RolledBackAttempts             int `json:"rolled_back_attempts"`
	OffsetCommits                  int `json:"offset_commits"`
	ReplayDeliveries               int `json:"replay_deliveries"`
	InFlightCompletionsAfterRevoke int `json:"in_flight_completions_after_revoke"`
}

type Finding struct {
	Code    string `json:"code"`
	Subject string `json:"subject,omitempty"`
	Detail  string `json:"detail"`
}

type Result struct {
	Version                          string      `json:"version"`
	ClusterID                        string      `json:"cluster_id"`
	TopicName                        string      `json:"topic_name"`
	TopicID                          string      `json:"topic_id"`
	GroupID                          string      `json:"group_id"`
	CaptureVectorSHA256              string      `json:"capture_vector_sha256"`
	DebeziumTransactionClosure       Disposition `json:"debezium_transaction_closure_disposition"`
	DebeziumTransactionClosureSHA256 string      `json:"debezium_transaction_closure_sha256"`
	Disposition                      Disposition `json:"disposition"`
	Counts                           Counts      `json:"counts"`
	Findings                         []Finding   `json:"findings"`
	InputDigest                      string      `json:"input_sha256,omitempty"`
	ResultDigest                     string      `json:"result_sha256,omitempty"`
}

// Evaluate checks the ordering relation between delivery, DB effect commit,
// group ownership, and the cumulative Kafka offset commit. It computes a
// canonical input digest for callers that provide a decoded Go value.
func Evaluate(in Input) Result {
	canonical := canonicalInput(in)
	inputBytes, _ := json.Marshal(canonical)
	h := sha256.New()
	_, _ = h.Write([]byte("MON-059-INPUT-v0.1\x00"))
	_, _ = h.Write(inputBytes)
	return evaluate(canonical, hex.EncodeToString(h.Sum(nil)), false)
}

// RawInputDigest computes a domain-separated SHA-256 over the exact JSON bytes
// received by an adapter. It does not claim JSON canonicalization.
func RawInputDigest(data []byte) string {
	h := sha256.New()
	_, _ = h.Write([]byte("MON-059-RAW-INPUT-v0.1\x00"))
	_, _ = h.Write(data)
	return hex.EncodeToString(h.Sum(nil))
}

// EvaluateWithInputDigest avoids re-encoding large inputs when the caller has
// already hashed the exact source bytes. The digest must be a 64-hex SHA-256.
func EvaluateWithInputDigest(in Input, inputDigest string) Result {
	invalid := !isSHA256(inputDigest)
	if invalid {
		inputDigest = ""
	}
	return evaluate(in, inputDigest, invalid)
}

func evaluate(in Input, inputDigest string, invalidInputDigest bool) Result {
	r := Result{
		Version:                          ContractVersion,
		ClusterID:                        in.ClusterID,
		TopicName:                        in.TopicName,
		TopicID:                           in.TopicID,
		GroupID:                           in.GroupID,
		CaptureVectorSHA256:              in.CaptureVectorSHA256,
		DebeziumTransactionClosure:       in.DebeziumTransactionClosure,
		DebeziumTransactionClosureSHA256: in.DebeziumTransactionClosureSHA256,
		Disposition:                      Qualified,
		Findings:                         []Finding{},
	}
	blocked, unknown := false, false
	add := func(code, subject, detail string, isBlocked bool) {
		r.Findings = append(r.Findings, Finding{Code: code, Subject: subject, Detail: detail})
		if isBlocked {
			blocked = true
		} else {
			unknown = true
		}
	}
	if invalidInputDigest {
		add("invalid_input_digest", "input_sha256", "The supplied raw-input digest is not a valid SHA-256 value.", false)
	}

	if in.Version != ContractVersion {
		add("contract_version_mismatch", "version", "Input contract version is missing or unsupported.", false)
	}
	if strings.TrimSpace(in.ClusterID) == "" {
		add("missing_cluster_identity", "cluster_id", "A stable Kafka cluster identity is required.", false)
	}
	if strings.TrimSpace(in.TopicID) == "" {
		add("missing_topic_incarnation", "topic_id", "A stable Kafka topic ID is required; topic name and partition number alone do not identify a log incarnation.", false)
	}
	if strings.TrimSpace(in.TopicName) == "" {
		add("missing_topic_name", "topic_name", "The topic name must be bound alongside the immutable topic ID.", false)
	}
	if !isSHA256(in.TopicConfigSHA256) {
		add("invalid_topic_config_digest", "topic_config_sha256", "The MON-038 topic configuration digest is missing or invalid.", false)
	}
	if !isSHA256(in.CaptureVectorSHA256) {
		add("invalid_capture_vector_digest", "capture_vector_sha256", "The MON-038 partition-range vector digest is missing or invalid.", false)
	}
	if in.TopicPartitionCount <= 0 {
		add("unknown_topic_partition_count", "topic_partition_count", "The complete topic inventory must provide a positive partition count.", false)
	}
	switch in.DebeziumTransactionClosure {
	case Qualified:
		if !isSHA256(in.DebeziumTransactionClosureSHA256) {
			add("invalid_debezium_transaction_closure_digest", "debezium_transaction_closure_sha256", "A qualified Debezium transaction-closure claim must bind the exact MON-032 report bytes with SHA-256.", false)
		}
	case Blocked:
		add("debezium_transaction_closure_blocked", "debezium_transaction_closure_disposition", "MON-032 transaction metadata or BEGIN/END closure contains a known contradiction.", true)
	case Indeterminate, "":
		add("debezium_transaction_closure_indeterminate", "debezium_transaction_closure_disposition", "Debezium transaction closure is unavailable, incomplete, or unsupported; do not infer transaction atomicity.", false)
	default:
		add("unknown_debezium_transaction_closure_disposition", "debezium_transaction_closure_disposition", "MON-032 closure disposition is not recognized.", false)
	}
	if strings.TrimSpace(in.GroupID) == "" {
		add("missing_group_identity", "group_id", "A non-empty consumer group identity is required.", false)
	}
	if in.ReadMode != "read_committed" {
		add("unsafe_or_unknown_read_mode", "read_mode", "MON-059-v0.1 requires read_committed visibility for transactional topics.", true)
	}
	if !in.InventoryComplete {
		add("record_inventory_incomplete", "records", "The independent committed-record inventory is not declared complete.", false)
	}
	if !in.ObservationComplete {
		add("runtime_observation_incomplete", "observation", "Consumer, database, ownership, or offset observations are incomplete.", false)
	}
	if len(in.Partitions) == 0 {
		add("missing_partition_boundaries", "partitions", "At least one required partition boundary is required.", false)
	}
	if len(in.Records) == 0 {
		add("empty_record_inventory", "records", "A non-empty authoritative record inventory is required; an empty/no-op input cannot qualify recovery.", false)
	}
	if len(in.Ownership) == 0 {
		add("missing_group_ownership_history", "ownership", "No group-generation ownership intervals were supplied.", false)
	}

	partitions := make(map[int]Partition, len(in.Partitions))
	for _, p := range in.Partitions {
		subject := fmt.Sprint(p.Partition)
		if p.Partition < 0 || p.RequiredStartInclusive < 0 || p.RequiredEndExclusive < p.RequiredStartInclusive || p.GroupNextOffset < 0 {
			add("invalid_partition_boundary", subject, "Partition IDs and offsets must be non-negative.", false)
		}
		if _, exists := partitions[p.Partition]; exists {
			add("duplicate_partition_boundary", subject, "Partition boundary declarations must be unique.", false)
			continue
		}
		partitions[p.Partition] = p
		if !p.GroupPositionKnown {
			add("unknown_group_position", subject, "The committed consumer-group offset is unknown.", false)
		}
		if !p.CaptureComplete {
			add("partition_capture_incomplete", subject, "MON-038 partition capture is not marked complete.", false)
		}
		if p.CleanupPolicy != "delete" {
			add("unsupported_topic_cleanup_policy", subject, "Exact historical recovery capture requires a delete-only topic; compacted history is not complete evidence.", true)
		}
		if !isSHA256(p.RangeManifestSHA256) {
			add("invalid_partition_manifest_digest", subject, "The MON-038 per-partition manifest digest is missing or invalid.", false)
		}
		if p.LogStartOffsetAtStart < 0 || p.LogStartOffsetAtEnd < 0 || p.HighWatermarkBefore < 0 || p.HighWatermarkAfter < 0 || p.LastStableOffsetBefore < 0 || p.LastStableOffsetAfter < 0 || p.LeaderEpochBefore < 0 || p.LeaderEpochAfter < 0 {
			add("invalid_partition_observation", subject, "Log-start, LSO, high-watermark and leader-epoch observations must be non-negative.", false)
		}
		if p.LogStartOffsetAtEnd > p.RequiredStartInclusive {
			add("capture_start_truncated", subject, "Kafka log start advanced beyond the required range start; the beginning of the recovery interval is no longer available.", true)
		}
		if p.LogStartOffsetAtStart != p.LogStartOffsetAtEnd {
			add("unstable_log_start_offset", subject, "The log-start observation changed during capture; range closure cannot be established from this receipt.", false)
		}
		if p.LastStableOffsetBefore != p.LastStableOffsetAfter || p.HighWatermarkBefore != p.HighWatermarkAfter || p.LeaderEpochBefore != p.LeaderEpochAfter {
			add("unstable_partition_capture_boundary", subject, "LSO, high watermark, and leader epoch must remain stable across the bounded capture observation.", false)
		}
		if p.LastStableOffsetBefore > p.HighWatermarkBefore || p.LastStableOffsetAfter > p.HighWatermarkAfter {
			add("lso_beyond_high_watermark", subject, "Last Stable Offset cannot exceed the high watermark.", true)
		}
		if p.LastStableOffsetAfter < p.HighWatermarkAfter {
			add("open_transaction_visibility_boundary", subject, "LSO is below high watermark; an open transaction may still change read_committed visibility.", false)
		}
		if p.LastStableOffsetAfter != p.RequiredEndExclusive {
			add("capture_end_not_lso", subject, "The MON-038 capture range must end exactly at the stable Last Stable Offset.", false)
		}
		if !p.LastStableOffsetKnown {
			add("unknown_last_stable_offset", subject, "The read_committed visibility boundary (LSO) is unknown.", false)
		} else {
			if p.LastStableOffset != p.LastStableOffsetAfter {
				add("last_stable_offset_receipt_mismatch", subject, "The legacy LSO summary differs from the MON-038 after-capture LSO observation.", true)
			}
			if p.LastStableOffset < p.RequiredEndExclusive {
				add("required_cut_beyond_last_stable_offset", subject, "The required recovery cut extends beyond the observed last stable offset; read_committed visibility is incomplete.", false)
			}
			if p.LastStableOffset < 0 {
				add("invalid_last_stable_offset", subject, "Last stable offset must be non-negative.", false)
			}
		}
		if p.GroupPositionKnown && p.GroupNextOffset > p.LastStableOffset && p.LastStableOffsetKnown {
			add("group_offset_beyond_last_stable_offset", subject, "The committed group position is beyond the captured read_committed visibility boundary.", true)
		}
		if p.GroupPositionKnown && p.GroupNextOffset > p.RequiredEndExclusive {
			add("group_offset_beyond_required_cut", subject, "Observed group next offset is beyond the declared recovery cut.", true)
		}
	}
	r.Counts.Partitions = len(partitions)
	if in.TopicPartitionCount > 0 {
		for partition := 0; partition < in.TopicPartitionCount; partition++ {
			if _, ok := partitions[partition]; !ok {
				add("missing_topic_partition_boundary", fmt.Sprint(partition), "Every partition declared by the MON-038 topic inventory must have one capture and consumer-group boundary.", false)
			}
		}
		for partition := range partitions {
			if partition >= in.TopicPartitionCount {
				add("partition_outside_topic_inventory", fmt.Sprint(partition), "A partition index exceeds the declared topic partition count.", true)
			}
		}
	}

	type ownerIdentity struct {
		partition  int
		generation int64
	}
	ownersByPartition := make(map[int][]Ownership)
	ownerKey := make(map[ownerIdentity]struct{}, len(in.Ownership))
	for _, o := range in.Ownership {
		subject := fmt.Sprintf("partition=%d,generation=%d", o.Partition, o.Generation)
		if _, ok := partitions[o.Partition]; !ok {
			add("ownership_for_undeclared_partition", subject, "Ownership interval references an undeclared partition.", false)
		}
		if o.Generation <= 0 || strings.TrimSpace(o.MemberID) == "" || o.StartSeq == 0 || o.EndSeq <= o.StartSeq {
			add("invalid_ownership_interval", subject, "Ownership requires positive generation, member identity, and a non-empty sequence interval.", false)
			continue
		}
		key := ownerIdentity{partition: o.Partition, generation: o.Generation}
		if _, exists := ownerKey[key]; exists {
			add("duplicate_partition_generation", subject, "A partition generation must have one ownership interval.", false)
		}
		ownerKey[key] = struct{}{}
		ownersByPartition[o.Partition] = append(ownersByPartition[o.Partition], o)
	}
	for partition, owners := range ownersByPartition {
		sort.Slice(owners, func(i, j int) bool {
			if owners[i].StartSeq != owners[j].StartSeq {
				return owners[i].StartSeq < owners[j].StartSeq
			}
			return owners[i].Generation < owners[j].Generation
		})
		lastGeneration := int64(0)
		lastEnd := uint64(0)
		for i, owner := range owners {
			if owner.Generation <= lastGeneration {
				add("generation_not_increasing", fmt.Sprint(partition), "Partition generations must increase with ownership sequence.", false)
			}
			if i > 0 && owner.StartSeq < lastEnd {
				add("overlapping_ownership_intervals", fmt.Sprint(partition), "Two members claim the same partition sequence interval.", true)
			}
			lastGeneration, lastEnd = owner.Generation, owner.EndSeq
		}
		ownersByPartition[partition] = owners
	}
	ownerFor := func(partition int, generation int64, member string, seq uint64, subject string) bool {
		owners, ok := ownersByPartition[partition]
		if !ok || len(owners) == 0 {
			add("owner_not_observed", subject, "No ownership interval is known for this operation.", false)
			return false
		}
		if ownedAt(owners, generation, member, seq) {
			return true
		}
		add("stale_or_unassigned_consumer", subject, "Operation was issued by a member/generation that did not own the partition at that sequence.", true)
		return false
	}

	type recordProgress struct {
		attempts          int
		appliedCount      int
		appliedSeq        uint64
		firstDuplicateSeq uint64
	}
	// Keep per-record state in one contiguous array. The event-ID index stores
	// compact integer indices instead of allocating one pointer object per row.
	progressByIndex := make([]recordProgress, len(in.Records))
	states := make(map[string]int, len(in.Records))
	recordsByPartition := make(map[int][]int)
	effectKeys := make(map[string]struct{})
	for i := range in.Records {
		rec := &in.Records[i]
		subject := rec.EventID
		if strings.TrimSpace(rec.EventID) == "" || rec.Partition < 0 || rec.Offset < 0 || !isSHA256(rec.PayloadSHA256) || strings.TrimSpace(rec.EffectKey) == "" {
			add("invalid_source_record", subject, "Event ID, partition, offset, SHA-256 payload digest, and effect key must be complete.", false)
			continue
		}
		if _, ok := partitions[rec.Partition]; !ok {
			add("record_for_undeclared_partition", subject, "Source record references an undeclared partition.", false)
			continue
		}
		p := partitions[rec.Partition]
		if rec.Offset < p.RequiredStartInclusive || rec.Offset >= p.RequiredEndExclusive {
			add("source_record_outside_required_cut", subject, "Source record is outside the declared inclusive/exclusive recovery interval.", true)
		}
		if rec.TransactionState == Unknown || rec.TransactionState == "" {
			add("unknown_transaction_visibility", subject, "Record transaction visibility cannot be established.", false)
		} else if rec.TransactionState != Committed && rec.TransactionState != Aborted && rec.TransactionState != Uncommitted {
			add("unsupported_transaction_state", subject, "Record transaction state is not recognized.", false)
		}
		if existingIndex, exists := states[rec.EventID]; exists {
			add("duplicate_source_event_identity", subject, "Source event identities must be unique in the declared cut.", true)
			r.Counts.DuplicateSourceRecords++
			// Choose the same canonical representative independent of input order.
			if recordLess(*rec, in.Records[existingIndex]) {
				states[rec.EventID] = i
			}
			continue
		}
		states[rec.EventID] = i
	}
	// Build the per-partition index and effect-key set only after duplicate IDs
	// have a deterministic representative. This keeps fail-closed results
	// independent of the order in which an adapter serialized colliding rows.
	for _, stateIndex := range states {
		rec := &in.Records[stateIndex]
		if rec.TransactionState == Committed {
			r.Counts.CommittedRecords++
			if _, exists := effectKeys[rec.EffectKey]; exists {
				add("duplicate_source_effect_key", rec.EffectKey, "Distinct committed source events reuse one business-effect identity.", true)
			} else {
				effectKeys[rec.EffectKey] = struct{}{}
			}
		} else if rec.TransactionState == Aborted || rec.TransactionState == Uncommitted {
			r.Counts.AbortedOrUncommittedRecords++
		}
		recordsByPartition[rec.Partition] = append(recordsByPartition[rec.Partition], stateIndex)
	}
	for partition, byOffset := range recordsByPartition {
		sort.Slice(byOffset, func(i, j int) bool { return in.Records[byOffset[i]].Offset < in.Records[byOffset[j]].Offset })
		for i, index := range byOffset {
			if i > 0 && in.Records[byOffset[i-1]].Offset == in.Records[index].Offset {
				add("conflicting_partition_offset", fmt.Sprintf("%d:%d", partition, in.Records[index].Offset), "Two source events claim the same partition offset.", true)
			}
		}
	}

	// A compact sequence slice is much cheaper than a hash map of three
	// sequence claims per delivery. Sort once to detect collisions globally.
	timelineSeqs := make([]uint64, 0, len(in.Processing)*3+len(in.OffsetCommits))
	claimSeq := func(seq uint64, subject string) {
		if seq == 0 {
			add("invalid_timeline_sequence", subject, "Timeline sequence numbers must be positive.", false)
			return
		}
		timelineSeqs = append(timelineSeqs, seq)
	}
	for _, proc := range in.Processing {
		r.Counts.Deliveries++
		subject := proc.EventID
		stateIndex, ok := states[proc.EventID]
		if !ok {
			add("processing_for_unknown_event", subject, "Consumer processing references an event outside the authoritative source inventory.", true)
			continue
		}
		state := &progressByIndex[stateIndex]
		rec := &in.Records[stateIndex]
		if proc.Partition != rec.Partition || proc.Offset != rec.Offset || proc.PayloadSHA256 != rec.PayloadSHA256 || proc.EffectKey != rec.EffectKey {
			add("processing_payload_or_position_mismatch", subject, "Consumer processing does not match the source event identity, payload digest, partition, offset, or effect key.", true)
		}
		claimSeq(proc.DeliverySeq, subject)
		claimSeq(proc.TransactionStartSeq, subject)
		claimSeq(proc.ResolutionSeq, subject)
		if proc.TransactionStartSeq < proc.DeliverySeq || proc.ResolutionSeq <= proc.TransactionStartSeq {
			add("invalid_processing_timeline", subject, "The database transaction must start at or after delivery and resolve after it starts.", true)
		}
		deliveryOwned := ownerFor(proc.Partition, proc.Generation, proc.MemberID, proc.DeliverySeq, subject)
		transactionOwned := ownerFor(proc.Partition, proc.Generation, proc.MemberID, proc.TransactionStartSeq, subject)
		if deliveryOwned && transactionOwned && !ownedAt(ownersByPartition[proc.Partition], proc.Generation, proc.MemberID, proc.ResolutionSeq) {
			r.Counts.InFlightCompletionsAfterRevoke++
		}
		if rec.TransactionState == Aborted || rec.TransactionState == Uncommitted {
			add("non_committed_record_processed", subject, "Aborted or uncommitted Kafka records must not produce consumer business effects under read_committed.", true)
		}
		state.attempts++
		switch proc.Outcome {
		case Applied:
			r.Counts.AppliedEffects++
			state.appliedCount++
			if state.appliedSeq == 0 || proc.ResolutionSeq < state.appliedSeq {
				state.appliedSeq = proc.ResolutionSeq
			}
		case Duplicate:
			r.Counts.DuplicateNoops++
			r.Counts.ReplayDeliveries++
			if state.firstDuplicateSeq == 0 || proc.ResolutionSeq < state.firstDuplicateSeq {
				state.firstDuplicateSeq = proc.ResolutionSeq
			}
		case RolledBack:
			r.Counts.RolledBackAttempts++
		case Rejected:
			add("consumer_rejected_source_event", subject, "The consumer rejected a source event; the recovery claim cannot qualify until a valid effect is established.", true)
		default:
			add("unknown_processing_outcome", subject, "Processing outcome is missing or unsupported.", false)
		}
	}
	sort.Slice(timelineSeqs, func(i, j int) bool { return timelineSeqs[i] < timelineSeqs[j] })
	for i := 1; i < len(timelineSeqs); i++ {
		if timelineSeqs[i] == timelineSeqs[i-1] {
			add("duplicate_timeline_sequence", fmt.Sprint(timelineSeqs[i]), "Two observed operations share one timeline sequence.", true)
		}
	}

	for eventID, stateIndex := range states {
		state := &progressByIndex[stateIndex]
		rec := &in.Records[stateIndex]
		if rec.TransactionState != Committed {
			continue
		}
		if state.appliedCount == 0 {
			add("missing_committed_business_effect", eventID, "No committed database business effect was observed for this committed source event.", true)
			if state.attempts == 0 {
				add("no_delivery_or_effect_for_committed_record", eventID, "Committed source event has no consumer delivery or business-effect evidence.", true)
			}
			continue
		}
		if state.appliedCount > 1 {
			add("duplicate_business_effect", eventID, "More than one committed business effect exists for one source event.", true)
			continue
		}
		if state.firstDuplicateSeq != 0 && state.firstDuplicateSeq <= state.appliedSeq {
			add("duplicate_without_prior_durable_effect", eventID, "A duplicate no-op was recorded before the original business effect was durably committed.", true)
		}
	}

	offsetsByPartition := make(map[int][]OffsetCommit)
	for _, commit := range in.OffsetCommits {
		r.Counts.OffsetCommits++
		subject := fmt.Sprintf("partition=%d,next=%d", commit.Partition, commit.NextOffset)
		if _, ok := partitions[commit.Partition]; !ok {
			add("offset_commit_for_undeclared_partition", subject, "Offset commit references an undeclared partition.", false)
			continue
		}
		if commit.NextOffset < 0 {
			add("negative_offset_commit", subject, "Committed next offset must be non-negative.", false)
		}
		if commit.NextOffset > partitions[commit.Partition].RequiredEndExclusive {
			add("offset_commit_beyond_required_cut", subject, "Consumer group committed beyond the declared source recovery boundary.", true)
		}
		claimSeq(commit.Seq, subject)
		ownerFor(commit.Partition, commit.Generation, commit.MemberID, commit.Seq, subject)
		offsetsByPartition[commit.Partition] = append(offsetsByPartition[commit.Partition], commit)
	}
	for partition, p := range partitions {
		commits := offsetsByPartition[partition]
		if len(commits) == 0 {
			add("missing_offset_commit_history", fmt.Sprint(partition), "No committed consumer-group offset evidence exists for this partition.", false)
			continue
		}
		sort.Slice(commits, func(i, j int) bool { return commits[i].Seq < commits[j].Seq })
		previous := int64(-1)
		events := recordsByPartition[partition]
		eventIndex := 0
		for _, commit := range commits {
			if previous >= 0 && commit.NextOffset < previous {
				add("offset_commit_regression", fmt.Sprint(partition), "Committed next offsets must be monotonic within a partition.", true)
			}
			previous = commit.NextOffset
			for eventIndex < len(events) && in.Records[events[eventIndex]].Offset < commit.NextOffset {
				stateIndex := events[eventIndex]
				rec := &in.Records[stateIndex]
				state := &progressByIndex[stateIndex]
				if rec.TransactionState == Committed && (state.appliedCount != 1 || state.appliedSeq >= commit.Seq) {
					add("offset_advanced_before_business_commit", rec.EventID, "Kafka offset advanced past a committed source event before exactly one database business effect committed.", true)
				}
				eventIndex++
			}
		}
		last := commits[len(commits)-1]
		if p.GroupPositionKnown && last.NextOffset != p.GroupNextOffset {
			add("group_position_commit_history_mismatch", fmt.Sprint(partition), "Observed group position differs from the latest offset commit receipt.", true)
		}
		if p.GroupPositionKnown && p.GroupNextOffset < p.RequiredEndExclusive {
			add("group_not_caught_up_to_recovery_cut", fmt.Sprint(partition), "The group position has not yet reached the declared recovery boundary.", false)
		}
	}

	sort.Slice(r.Findings, func(i, j int) bool {
		if r.Findings[i].Code != r.Findings[j].Code {
			return r.Findings[i].Code < r.Findings[j].Code
		}
		if r.Findings[i].Subject != r.Findings[j].Subject {
			return r.Findings[i].Subject < r.Findings[j].Subject
		}
		return r.Findings[i].Detail < r.Findings[j].Detail
	})
	if blocked {
		r.Disposition = Blocked
	} else if unknown {
		r.Disposition = Indeterminate
	}
	r.Counts.Records = len(states)
	r.InputDigest = inputDigest
	resultBytes, _ := json.Marshal(r)
	resultHash := sha256.Sum256(append([]byte("MON-059-RESULT-v0.1\x00"), resultBytes...))
	r.ResultDigest = hex.EncodeToString(resultHash[:])
	return r
}
func recordLess(a, b Record) bool {
	if a.Partition != b.Partition {
		return a.Partition < b.Partition
	}
	if a.Offset != b.Offset {
		return a.Offset < b.Offset
	}
	if a.EventID != b.EventID {
		return a.EventID < b.EventID
	}
	if a.PayloadSHA256 != b.PayloadSHA256 {
		return a.PayloadSHA256 < b.PayloadSHA256
	}
	if a.EffectKey != b.EffectKey {
		return a.EffectKey < b.EffectKey
	}
	return a.TransactionState < b.TransactionState
}

func canonicalInput(in Input) Input {
	out := in
	out.Partitions = append([]Partition(nil), in.Partitions...)
	out.Ownership = append([]Ownership(nil), in.Ownership...)
	out.Records = append([]Record(nil), in.Records...)
	out.Processing = append([]Processing(nil), in.Processing...)
	out.OffsetCommits = append([]OffsetCommit(nil), in.OffsetCommits...)
	sort.Slice(out.Partitions, func(i, j int) bool {
		a, b := out.Partitions[i], out.Partitions[j]
		if a.Partition != b.Partition {
			return a.Partition < b.Partition
		}
		if a.RequiredStartInclusive != b.RequiredStartInclusive {
			return a.RequiredStartInclusive < b.RequiredStartInclusive
		}
		if a.RequiredEndExclusive != b.RequiredEndExclusive {
			return a.RequiredEndExclusive < b.RequiredEndExclusive
		}
		if a.LastStableOffsetAfter != b.LastStableOffsetAfter {
			return a.LastStableOffsetAfter < b.LastStableOffsetAfter
		}
		if a.LogStartOffsetAtStart != b.LogStartOffsetAtStart {
			return a.LogStartOffsetAtStart < b.LogStartOffsetAtStart
		}
		if a.LogStartOffsetAtEnd != b.LogStartOffsetAtEnd {
			return a.LogStartOffsetAtEnd < b.LogStartOffsetAtEnd
		}
		if a.LastStableOffsetBefore != b.LastStableOffsetBefore {
			return a.LastStableOffsetBefore < b.LastStableOffsetBefore
		}
		if a.LastStableOffsetAfter != b.LastStableOffsetAfter {
			return a.LastStableOffsetAfter < b.LastStableOffsetAfter
		}
		if a.HighWatermarkBefore != b.HighWatermarkBefore {
			return a.HighWatermarkBefore < b.HighWatermarkBefore
		}
		if a.HighWatermarkAfter != b.HighWatermarkAfter {
			return a.HighWatermarkAfter < b.HighWatermarkAfter
		}
		if a.LeaderEpochBefore != b.LeaderEpochBefore {
			return a.LeaderEpochBefore < b.LeaderEpochBefore
		}
		if a.LeaderEpochAfter != b.LeaderEpochAfter {
			return a.LeaderEpochAfter < b.LeaderEpochAfter
		}
		if a.CaptureComplete != b.CaptureComplete {
			return !a.CaptureComplete
		}
		if a.CleanupPolicy != b.CleanupPolicy {
			return a.CleanupPolicy < b.CleanupPolicy
		}
		if a.LastStableOffset != b.LastStableOffset {
			return a.LastStableOffset < b.LastStableOffset
		}
		if a.LastStableOffsetKnown != b.LastStableOffsetKnown {
			return !a.LastStableOffsetKnown
		}
		if a.GroupNextOffset != b.GroupNextOffset {
			return a.GroupNextOffset < b.GroupNextOffset
		}
		if a.GroupPositionKnown != b.GroupPositionKnown {
			return !a.GroupPositionKnown
		}
		return a.RangeManifestSHA256 < b.RangeManifestSHA256
	})
	sort.Slice(out.Ownership, func(i, j int) bool {
		a, b := out.Ownership[i], out.Ownership[j]
		if a.Partition != b.Partition {
			return a.Partition < b.Partition
		}
		if a.StartSeq != b.StartSeq {
			return a.StartSeq < b.StartSeq
		}
		if a.Generation != b.Generation {
			return a.Generation < b.Generation
		}
		if a.MemberID != b.MemberID {
			return a.MemberID < b.MemberID
		}
		return a.EndSeq < b.EndSeq
	})
	sort.Slice(out.Records, func(i, j int) bool { return recordLess(out.Records[i], out.Records[j]) })
	sort.Slice(out.Processing, func(i, j int) bool {
		a, b := out.Processing[i], out.Processing[j]
		if a.ResolutionSeq != b.ResolutionSeq {
			return a.ResolutionSeq < b.ResolutionSeq
		}
		if a.EventID != b.EventID {
			return a.EventID < b.EventID
		}
		if a.Generation != b.Generation {
			return a.Generation < b.Generation
		}
		if a.MemberID != b.MemberID {
			return a.MemberID < b.MemberID
		}
		if a.DeliverySeq != b.DeliverySeq {
			return a.DeliverySeq < b.DeliverySeq
		}
		if a.TransactionStartSeq != b.TransactionStartSeq {
			return a.TransactionStartSeq < b.TransactionStartSeq
		}
		if a.Partition != b.Partition {
			return a.Partition < b.Partition
		}
		if a.Offset != b.Offset {
			return a.Offset < b.Offset
		}
		if a.PayloadSHA256 != b.PayloadSHA256 {
			return a.PayloadSHA256 < b.PayloadSHA256
		}
		if a.EffectKey != b.EffectKey {
			return a.EffectKey < b.EffectKey
		}
		return a.Outcome < b.Outcome
	})
	sort.Slice(out.OffsetCommits, func(i, j int) bool {
		a, b := out.OffsetCommits[i], out.OffsetCommits[j]
		if a.Partition != b.Partition {
			return a.Partition < b.Partition
		}
		if a.Seq != b.Seq {
			return a.Seq < b.Seq
		}
		if a.Generation != b.Generation {
			return a.Generation < b.Generation
		}
		if a.MemberID != b.MemberID {
			return a.MemberID < b.MemberID
		}
		return a.NextOffset < b.NextOffset
	})
	return out
}

func ownedAt(owners []Ownership, generation int64, member string, seq uint64) bool {
	index := sort.Search(len(owners), func(i int) bool { return owners[i].StartSeq > seq }) - 1
	if index < 0 {
		return false
	}
	owner := owners[index]
	return owner.Generation == generation && owner.MemberID == member && seq < owner.EndSeq
}

func isSHA256(value string) bool {
	if len(value) != 64 {
		return false
	}
	_, err := hex.DecodeString(value)
	return err == nil
}

// DecodeStrict rejects unknown JSON fields and trailing JSON values.
func DecodeStrict(data []byte) (Input, error) {
	var in Input
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&in); err != nil {
		return Input{}, err
	}
	if dec.More() {
		return Input{}, fmt.Errorf("trailing JSON values are not allowed")
	}
	var extra any
	if err := dec.Decode(&extra); err != io.EOF {
		if err == nil {
			return Input{}, fmt.Errorf("trailing JSON values are not allowed")
		}
		return Input{}, fmt.Errorf("trailing data: %w", err)
	}
	return in, nil
}
