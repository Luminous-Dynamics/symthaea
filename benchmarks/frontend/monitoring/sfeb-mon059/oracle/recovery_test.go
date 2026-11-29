package oracle

import (
	"encoding/json"
	"os"
	"strings"
	"testing"
)

const digestA = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
const digestB = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"

func validInput() Input {
	return Input{
		Version: ContractVersion, ClusterID: "cluster-a", TopicName: "orders", TopicID: "topic-uuid-1", TopicConfigSHA256: digestA, TopicPartitionCount: 1, CaptureVectorSHA256: digestB, DebeziumTransactionClosure: Qualified, DebeziumTransactionClosureSHA256: digestA, GroupID: "orders-v1", ReadMode: "read_committed",
		InventoryComplete: true, ObservationComplete: true,
		Partitions: []Partition{{Partition: 0, RequiredStartInclusive: 10, RequiredEndExclusive: 12, LogStartOffsetAtStart: 0, LogStartOffsetAtEnd: 0, LastStableOffset: 12, LastStableOffsetBefore: 12, LastStableOffsetAfter: 12, HighWatermarkBefore: 12, HighWatermarkAfter: 12, LeaderEpochBefore: 1, LeaderEpochAfter: 1, CaptureComplete: true, CleanupPolicy: "delete", RangeManifestSHA256: digestA, LastStableOffsetKnown: true, GroupNextOffset: 12, GroupPositionKnown: true}},
		Ownership:  []Ownership{{Partition: 0, Generation: 1, MemberID: "consumer-a", StartSeq: 1, EndSeq: 100}},
		Records: []Record{
			{EventID: "evt-10", Partition: 0, Offset: 10, PayloadSHA256: digestA, EffectKey: "effect-10", TransactionState: Committed},
			{EventID: "evt-11", Partition: 0, Offset: 11, PayloadSHA256: digestB, EffectKey: "effect-11", TransactionState: Committed},
		},
		Processing: []Processing{
			{EventID: "evt-10", PayloadSHA256: digestA, EffectKey: "effect-10", Partition: 0, Offset: 10, Generation: 1, MemberID: "consumer-a", DeliverySeq: 2, TransactionStartSeq: 3, ResolutionSeq: 4, Outcome: Applied},
			{EventID: "evt-11", PayloadSHA256: digestB, EffectKey: "effect-11", Partition: 0, Offset: 11, Generation: 1, MemberID: "consumer-a", DeliverySeq: 5, TransactionStartSeq: 6, ResolutionSeq: 7, Outcome: Applied},
		},
		OffsetCommits: []OffsetCommit{{Partition: 0, NextOffset: 12, Generation: 1, MemberID: "consumer-a", Seq: 8}},
	}
}

func hasFinding(result Result, code string) bool {
	for _, finding := range result.Findings {
		if finding.Code == code {
			return true
		}
	}
	return false
}

func TestPositiveConsumerGroupCutQualifies(t *testing.T) {
	result := Evaluate(validInput())
	if result.Disposition != Qualified {
		t.Fatalf("expected qualified, got %s: %#v", result.Disposition, result.Findings)
	}
	if result.InputDigest == "" || result.ResultDigest == "" {
		t.Fatal("expected input and result digests")
	}
}

func TestDBCommitThenLostOffsetAckAndReplayQualifies(t *testing.T) {
	in := validInput()
	in.Ownership = []Ownership{
		{Partition: 0, Generation: 1, MemberID: "consumer-a", StartSeq: 1, EndSeq: 5},
		{Partition: 0, Generation: 2, MemberID: "consumer-b", StartSeq: 5, EndSeq: 100},
	}
	in.Processing = []Processing{
		{EventID: "evt-10", PayloadSHA256: digestA, EffectKey: "effect-10", Partition: 0, Offset: 10, Generation: 1, MemberID: "consumer-a", DeliverySeq: 2, TransactionStartSeq: 3, ResolutionSeq: 6, Outcome: Applied},
		{EventID: "evt-10", PayloadSHA256: digestA, EffectKey: "effect-10", Partition: 0, Offset: 10, Generation: 2, MemberID: "consumer-b", DeliverySeq: 7, TransactionStartSeq: 8, ResolutionSeq: 9, Outcome: Duplicate},
		{EventID: "evt-11", PayloadSHA256: digestB, EffectKey: "effect-11", Partition: 0, Offset: 11, Generation: 2, MemberID: "consumer-b", DeliverySeq: 10, TransactionStartSeq: 11, ResolutionSeq: 12, Outcome: Applied},
	}
	in.OffsetCommits = []OffsetCommit{{Partition: 0, NextOffset: 12, Generation: 2, MemberID: "consumer-b", Seq: 13}}
	result := Evaluate(in)
	if result.Disposition != Qualified {
		t.Fatalf("expected qualified lost-ack replay, got %s: %#v", result.Disposition, result.Findings)
	}
	if result.Counts.DuplicateNoops != 1 || result.Counts.ReplayDeliveries != 1 || result.Counts.InFlightCompletionsAfterRevoke != 1 || result.Counts.AppliedEffects != 2 {
		t.Fatalf("unexpected counts: %#v", result.Counts)
	}
}

func TestOffsetCannotAdvanceBeforeDatabaseEffect(t *testing.T) {
	in := validInput()
	in.Processing[1].DeliverySeq = 9
	in.Processing[1].TransactionStartSeq = 10
	in.Processing[1].ResolutionSeq = 12
	in.OffsetCommits[0].Seq = 11
	result := Evaluate(in)
	if result.Disposition != Blocked || !hasFinding(result, "offset_advanced_before_business_commit") {
		t.Fatalf("expected offset-before-effect block: %s %#v", result.Disposition, result.Findings)
	}
}

func TestDuplicateBusinessEffectsBlock(t *testing.T) {
	in := validInput()
	duplicate := in.Processing[0]
	duplicate.DeliverySeq, duplicate.TransactionStartSeq, duplicate.ResolutionSeq = 9, 10, 11
	in.Processing = append(in.Processing, duplicate)
	in.OffsetCommits[0].Seq = 12
	result := Evaluate(in)
	if result.Disposition != Blocked || !hasFinding(result, "duplicate_business_effect") {
		t.Fatalf("expected duplicate effect block: %s %#v", result.Disposition, result.Findings)
	}
}

func TestStaleConsumerGenerationBlocks(t *testing.T) {
	in := validInput()
	in.Ownership = []Ownership{{Partition: 0, Generation: 1, MemberID: "consumer-a", StartSeq: 1, EndSeq: 5}, {Partition: 0, Generation: 2, MemberID: "consumer-b", StartSeq: 5, EndSeq: 100}}
	in.Processing[1].Generation = 1
	in.Processing[1].MemberID = "consumer-a"
	in.Processing[1].DeliverySeq = 6
	in.Processing[1].TransactionStartSeq = 7
	in.Processing[1].ResolutionSeq = 8
	in.OffsetCommits[0].Generation = 2
	in.OffsetCommits[0].MemberID = "consumer-b"
	in.OffsetCommits[0].Seq = 12
	result := Evaluate(in)
	if result.Disposition != Blocked || !hasFinding(result, "stale_or_unassigned_consumer") {
		t.Fatalf("expected stale generation block: %s %#v", result.Disposition, result.Findings)
	}
}

func TestAbortedTransactionalRecordIsInvisibleUnderReadCommitted(t *testing.T) {
	in := validInput()
	in.Partitions[0].RequiredEndExclusive = 13
	in.Partitions[0].LastStableOffset = 13
	in.Partitions[0].LastStableOffsetBefore = 13
	in.Partitions[0].LastStableOffsetAfter = 13
	in.Partitions[0].HighWatermarkBefore = 13
	in.Partitions[0].HighWatermarkAfter = 13
	in.Partitions[0].RequiredEndExclusive = 13
	in.Records = append(in.Records, Record{EventID: "evt-aborted", Partition: 0, Offset: 12, PayloadSHA256: digestA, EffectKey: "effect-aborted", TransactionState: Aborted})
	in.Partitions[0].GroupNextOffset = 13
	in.OffsetCommits[0].NextOffset = 13
	result := Evaluate(in)
	if result.Disposition != Qualified {
		t.Fatalf("aborted record should be invisible: %s %#v", result.Disposition, result.Findings)
	}
}

func TestAbortedRecordDeliveredBlocks(t *testing.T) {
	in := validInput()
	in.Partitions[0].RequiredEndExclusive = 13
	in.Partitions[0].LastStableOffset = 13
	in.Partitions[0].LastStableOffsetBefore = 13
	in.Partitions[0].LastStableOffsetAfter = 13
	in.Partitions[0].HighWatermarkBefore = 13
	in.Partitions[0].HighWatermarkAfter = 13
	in.Partitions[0].RequiredEndExclusive = 13
	in.Records = append(in.Records, Record{EventID: "evt-aborted", Partition: 0, Offset: 12, PayloadSHA256: digestA, EffectKey: "effect-aborted", TransactionState: Aborted})
	in.Partitions[0].GroupNextOffset = 13
	in.Processing = append(in.Processing, Processing{EventID: "evt-aborted", PayloadSHA256: digestA, EffectKey: "effect-aborted", Partition: 0, Offset: 12, Generation: 1, MemberID: "consumer-a", DeliverySeq: 7, ResolutionSeq: 8, Outcome: Applied})
	in.OffsetCommits[0].NextOffset = 13
	in.OffsetCommits[0].Seq = 9
	result := Evaluate(in)
	if result.Disposition != Blocked || !hasFinding(result, "non_committed_record_processed") {
		t.Fatalf("expected aborted record block: %s %#v", result.Disposition, result.Findings)
	}
}

func TestIncompleteInventoryIsIndeterminate(t *testing.T) {
	in := validInput()
	in.InventoryComplete = false
	result := Evaluate(in)
	if result.Disposition != Indeterminate || !hasFinding(result, "record_inventory_incomplete") {
		t.Fatalf("expected indeterminate: %s %#v", result.Disposition, result.Findings)
	}
}

func TestUnknownGroupPositionIsIndeterminate(t *testing.T) {
	in := validInput()
	in.Partitions[0].GroupPositionKnown = false
	result := Evaluate(in)
	if result.Disposition != Indeterminate || !hasFinding(result, "unknown_group_position") {
		t.Fatalf("expected indeterminate: %s %#v", result.Disposition, result.Findings)
	}
}

func TestChangedPayloadDigestBlocks(t *testing.T) {
	in := validInput()
	in.Processing[0].PayloadSHA256 = digestB
	result := Evaluate(in)
	if result.Disposition != Blocked || !hasFinding(result, "processing_payload_or_position_mismatch") {
		t.Fatalf("expected payload mismatch: %s %#v", result.Disposition, result.Findings)
	}
}

func TestOffsetRegressionBlocks(t *testing.T) {
	in := validInput()
	in.OffsetCommits = []OffsetCommit{{Partition: 0, NextOffset: 12, Generation: 1, MemberID: "consumer-a", Seq: 6}, {Partition: 0, NextOffset: 11, Generation: 1, MemberID: "consumer-a", Seq: 7}}
	in.Partitions[0].GroupNextOffset = 11
	result := Evaluate(in)
	if result.Disposition != Blocked || !hasFinding(result, "offset_commit_regression") {
		t.Fatalf("expected regression: %s %#v", result.Disposition, result.Findings)
	}
}

func TestReadUncommittedBlocks(t *testing.T) {
	in := validInput()
	in.ReadMode = "read_uncommitted"
	result := Evaluate(in)
	if result.Disposition != Blocked || !hasFinding(result, "unsafe_or_unknown_read_mode") {
		t.Fatalf("expected mode block: %s %#v", result.Disposition, result.Findings)
	}
}

func TestStaleOffsetCommitBlocks(t *testing.T) {
	in := validInput()
	in.Ownership = []Ownership{{Partition: 0, Generation: 1, MemberID: "consumer-a", StartSeq: 1, EndSeq: 5}, {Partition: 0, Generation: 2, MemberID: "consumer-b", StartSeq: 5, EndSeq: 100}}
	in.OffsetCommits[0].Generation = 1
	in.OffsetCommits[0].MemberID = "consumer-a"
	in.OffsetCommits[0].Seq = 6
	result := Evaluate(in)
	if result.Disposition != Blocked || !hasFinding(result, "stale_or_unassigned_consumer") {
		t.Fatalf("expected stale commit block: %s %#v", result.Disposition, result.Findings)
	}
}

func TestStrictDecoderRejectsTrailingJSON(t *testing.T) {
	_, err := DecodeStrict([]byte(`{"version":"MON-059-v0.1"} {}`))
	if err == nil || !strings.Contains(err.Error(), "trailing JSON") {
		t.Fatalf("expected trailing JSON error, got %v", err)
	}
}

func TestResultDigestIndependentOfSliceOrder(t *testing.T) {
	in := validInput()
	first := Evaluate(in)
	in.Records[0], in.Records[1] = in.Records[1], in.Records[0]
	in.Processing[0], in.Processing[1] = in.Processing[1], in.Processing[0]
	second := Evaluate(in)
	if first.InputDigest != second.InputDigest || first.ResultDigest != second.ResultDigest {
		t.Fatalf("canonical digests changed after reorder: %s/%s vs %s/%s", first.InputDigest, first.ResultDigest, second.InputDigest, second.ResultDigest)
	}
}

func TestJSONInputRoundTrip(t *testing.T) {
	in := validInput()
	data, err := json.Marshal(in)
	if err != nil {
		t.Fatal(err)
	}
	decoded, err := DecodeStrict(data)
	if err != nil {
		t.Fatal(err)
	}
	if got := Evaluate(decoded); got.Disposition != Qualified {
		t.Fatalf("round trip did not qualify: %#v", got.Findings)
	}
}

func TestDuplicateNoopBeforeOriginalEffectBlocks(t *testing.T) {
	in := validInput()
	in.Ownership = []Ownership{{Partition: 0, Generation: 1, MemberID: "consumer-a", StartSeq: 1, EndSeq: 100}}
	in.Processing = []Processing{
		{EventID: "evt-10", PayloadSHA256: digestA, EffectKey: "effect-10", Partition: 0, Offset: 10, Generation: 1, MemberID: "consumer-a", DeliverySeq: 2, TransactionStartSeq: 3, ResolutionSeq: 4, Outcome: Duplicate},
		{EventID: "evt-10", PayloadSHA256: digestA, EffectKey: "effect-10", Partition: 0, Offset: 10, Generation: 1, MemberID: "consumer-a", DeliverySeq: 5, TransactionStartSeq: 6, ResolutionSeq: 7, Outcome: Applied},
		in.Processing[1],
	}
	in.OffsetCommits[0].Seq = 9
	result := Evaluate(in)
	if result.Disposition != Blocked || !hasFinding(result, "duplicate_without_prior_durable_effect") {
		t.Fatalf("expected duplicate-before-effect block: %s %#v", result.Disposition, result.Findings)
	}
}

func TestEffectKeyReuseAcrossCommittedRecordsBlocks(t *testing.T) {
	in := validInput()
	in.Records[1].EffectKey = in.Records[0].EffectKey
	in.Processing[1].EffectKey = in.Records[0].EffectKey
	result := Evaluate(in)
	if result.Disposition != Blocked || !hasFinding(result, "duplicate_source_effect_key") {
		t.Fatalf("expected source effect-key collision block: %s %#v", result.Disposition, result.Findings)
	}
}

func TestOverlapBetweenPartitionOwnersBlocks(t *testing.T) {
	in := validInput()
	in.Ownership = []Ownership{
		{Partition: 0, Generation: 1, MemberID: "consumer-a", StartSeq: 1, EndSeq: 8},
		{Partition: 0, Generation: 2, MemberID: "consumer-b", StartSeq: 7, EndSeq: 100},
	}
	result := Evaluate(in)
	if result.Disposition != Blocked || !hasFinding(result, "overlapping_ownership_intervals") {
		t.Fatalf("expected overlapping owner block: %s %#v", result.Disposition, result.Findings)
	}
}

func TestUnknownSourceTransactionVisibilityIsIndeterminate(t *testing.T) {
	in := validInput()
	in.Records[1].TransactionState = Unknown
	in.Processing = in.Processing[:1]
	in.Partitions[0].RequiredEndExclusive = 12
	result := Evaluate(in)
	if result.Disposition != Indeterminate || !hasFinding(result, "unknown_transaction_visibility") {
		t.Fatalf("expected unknown transaction visibility: %s %#v", result.Disposition, result.Findings)
	}
}

func TestRolledBackAttemptDoesNotSatisfyRequiredBusinessEffect(t *testing.T) {
	in := validInput()
	in.Processing[0].Outcome = RolledBack
	result := Evaluate(in)
	if result.Disposition != Blocked || !hasFinding(result, "missing_committed_business_effect") {
		t.Fatalf("expected rolled-back attempt to remain unqualified: %s %#v", result.Disposition, result.Findings)
	}
}

func TestInFlightCountRequiresValidOriginalOwnership(t *testing.T) {
	in := validInput()
	in.Ownership = []Ownership{{Partition: 0, Generation: 2, MemberID: "consumer-b", StartSeq: 5, EndSeq: 100}}
	in.Processing[0].Generation = 1
	in.Processing[0].MemberID = "consumer-a"
	in.Processing[0].DeliverySeq = 2
	in.Processing[0].TransactionStartSeq = 3
	in.Processing[0].ResolutionSeq = 6
	result := Evaluate(in)
	if result.Counts.InFlightCompletionsAfterRevoke != 0 {
		t.Fatalf("unknown/stale ownership must not be counted as valid in-flight completion: %#v", result.Counts)
	}
}

func TestRawInputDigestBindsExactInputBytes(t *testing.T) {
	in := validInput()
	data, err := json.Marshal(in)
	if err != nil {
		t.Fatal(err)
	}
	withWhitespace := append([]byte("  "), data...)
	first := EvaluateWithInputDigest(in, RawInputDigest(data))
	second := EvaluateWithInputDigest(in, RawInputDigest(withWhitespace))
	if first.Disposition != Qualified || second.Disposition != Qualified {
		t.Fatalf("raw digest must not change semantic outcome: %s / %s", first.Disposition, second.Disposition)
	}
	if first.InputDigest == second.InputDigest || first.ResultDigest == second.ResultDigest {
		t.Fatal("raw-byte receipts must differ when exact source bytes differ")
	}
}

func TestInvalidSuppliedInputDigestIsIndeterminate(t *testing.T) {
	result := EvaluateWithInputDigest(validInput(), "not-a-sha256")
	if result.Disposition != Indeterminate || !hasFinding(result, "invalid_input_digest") {
		t.Fatalf("expected invalid input digest indeterminate: %s %#v", result.Disposition, result.Findings)
	}
}

func TestDegenerateEvaluatorMutantsFailKnownAnswerCorpus(t *testing.T) {
	positive := validInput()
	blocked := validInput()
	blocked.Processing[1].ResolutionSeq = 9
	blocked.OffsetCommits[0].Seq = 8
	indeterminate := validInput()
	indeterminate.InventoryComplete = false
	cases := []struct {
		name  string
		input Input
		want  Disposition
	}{
		{name: "positive", input: positive, want: Qualified},
		{name: "offset-before-effect", input: blocked, want: Blocked},
		{name: "incomplete-inventory", input: indeterminate, want: Indeterminate},
	}
	for _, mutant := range []Disposition{Blocked, Indeterminate} {
		allMatch := true
		for _, tc := range cases {
			if mutant != tc.want {
				allMatch = false
			}
		}
		if allMatch {
			t.Fatalf("degenerate always-%s evaluator unexpectedly passes all known answers", mutant)
		}
	}
	for _, tc := range cases {
		got := Evaluate(tc.input).Disposition
		if got != tc.want {
			t.Fatalf("known-answer case %s: got %s want %s", tc.name, got, tc.want)
		}
	}
}

func TestRequiredRecoveryCutBeyondLastStableOffsetIsIndeterminate(t *testing.T) {
	in := validInput()
	in.Partitions[0].LastStableOffset = 11
	in.Partitions[0].LastStableOffsetBefore = 11
	in.Partitions[0].LastStableOffsetAfter = 11
	in.Partitions[0].HighWatermarkBefore = 11
	in.Partitions[0].HighWatermarkAfter = 11
	in.Partitions[0].GroupNextOffset = 11
	in.OffsetCommits[0].NextOffset = 11
	result := Evaluate(in)
	if result.Disposition != Indeterminate || !hasFinding(result, "required_cut_beyond_last_stable_offset") {
		t.Fatalf("expected LSO-limited indeterminate result: %s %#v", result.Disposition, result.Findings)
	}
}

func TestCommittedGroupOffsetBeyondLSOBlocks(t *testing.T) {
	in := validInput()
	in.Partitions[0].LastStableOffset = 11
	result := Evaluate(in)
	if result.Disposition != Blocked || !hasFinding(result, "group_offset_beyond_last_stable_offset") {
		t.Fatalf("expected group offset beyond LSO block: %s %#v", result.Disposition, result.Findings)
	}
}

func TestUnknownTopicIncarnationIsIndeterminate(t *testing.T) {
	in := validInput()
	in.TopicID = ""
	result := Evaluate(in)
	if result.Disposition != Indeterminate || !hasFinding(result, "missing_topic_incarnation") {
		t.Fatalf("expected unknown topic incarnation: %s %#v", result.Disposition, result.Findings)
	}
}

func TestIncompleteMON038CaptureIsIndeterminate(t *testing.T) {
	in := validInput()
	in.Partitions[0].CaptureComplete = false
	result := Evaluate(in)
	if result.Disposition != Indeterminate || !hasFinding(result, "partition_capture_incomplete") {
		t.Fatalf("incomplete MON-038 capture must be indeterminate: %s %#v", result.Disposition, result.Findings)
	}
}

func TestCompactedTopicBlocksExactHistoryRecovery(t *testing.T) {
	in := validInput()
	in.Partitions[0].CleanupPolicy = "compact,delete"
	result := Evaluate(in)
	if result.Disposition != Blocked || !hasFinding(result, "unsupported_topic_cleanup_policy") {
		t.Fatalf("compacted topic must block exact-history capture: %s %#v", result.Disposition, result.Findings)
	}
}

func TestLogStartAdvancingPastRequiredStartBlocks(t *testing.T) {
	in := validInput()
	in.Partitions[0].LogStartOffsetAtEnd = 11
	result := Evaluate(in)
	if result.Disposition != Blocked || !hasFinding(result, "capture_start_truncated") {
		t.Fatalf("capture range whose start was truncated must block: %s %#v", result.Disposition, result.Findings)
	}
}

func TestUnstableLogStartIsIndeterminate(t *testing.T) {
	in := validInput()
	in.Partitions[0].LogStartOffsetAtStart = 0
	in.Partitions[0].LogStartOffsetAtEnd = 1
	result := Evaluate(in)
	if result.Disposition != Indeterminate || !hasFinding(result, "unstable_log_start_offset") {
		t.Fatalf("unstable log start must be indeterminate: %s %#v", result.Disposition, result.Findings)
	}
}

func TestOpenTransactionBetweenLSOAndHighWatermarkIsIndeterminate(t *testing.T) {
	in := validInput()
	in.Partitions[0].HighWatermarkBefore = 15
	in.Partitions[0].HighWatermarkAfter = 15
	result := Evaluate(in)
	if result.Disposition != Indeterminate || !hasFinding(result, "open_transaction_visibility_boundary") {
		t.Fatalf("LSO below high watermark must be indeterminate: %s %#v", result.Disposition, result.Findings)
	}
}

func TestLeaderEpochChangeDuringCaptureIsIndeterminate(t *testing.T) {
	in := validInput()
	in.Partitions[0].LeaderEpochAfter = 2
	result := Evaluate(in)
	if result.Disposition != Indeterminate || !hasFinding(result, "unstable_partition_capture_boundary") {
		t.Fatalf("leader epoch movement must be indeterminate: %s %#v", result.Disposition, result.Findings)
	}
}

func TestMissingDebeziumTransactionClosureIsIndeterminate(t *testing.T) {
	in := validInput()
	in.DebeziumTransactionClosure = Indeterminate
	result := Evaluate(in)
	if result.Disposition != Indeterminate || !hasFinding(result, "debezium_transaction_closure_indeterminate") {
		t.Fatalf("missing MON-032 transaction closure must be indeterminate: %s %#v", result.Disposition, result.Findings)
	}
}

func TestDebeziumTransactionClosureContradictionBlocks(t *testing.T) {
	in := validInput()
	in.DebeziumTransactionClosure = Blocked
	result := Evaluate(in)
	if result.Disposition != Blocked || !hasFinding(result, "debezium_transaction_closure_blocked") {
		t.Fatalf("known MON-032 transaction closure contradiction must block: %s %#v", result.Disposition, result.Findings)
	}
}

func TestQualifiedDebeziumClosureRequiresExactReportDigest(t *testing.T) {
	in := validInput()
	in.DebeziumTransactionClosureSHA256 = ""
	result := Evaluate(in)
	if result.Disposition != Indeterminate || !hasFinding(result, "invalid_debezium_transaction_closure_digest") {
		t.Fatalf("qualified transaction closure must bind its report: %s %#v", result.Disposition, result.Findings)
	}
}

func TestMissingTopicPartitionBoundaryIsIndeterminate(t *testing.T) {
	in := validInput()
	in.TopicPartitionCount = 2
	result := Evaluate(in)
	if result.Disposition != Indeterminate || !hasFinding(result, "missing_topic_partition_boundary") {
		t.Fatalf("missing declared topic partition must be indeterminate: %s %#v", result.Disposition, result.Findings)
	}
}

func TestPartitionBeyondTopicInventoryBlocks(t *testing.T) {
	in := validInput()
	in.Partitions[0].Partition = 1
	result := Evaluate(in)
	if result.Disposition != Blocked || !hasFinding(result, "partition_outside_topic_inventory") {
		t.Fatalf("partition outside declared topic inventory must block: %s %#v", result.Disposition, result.Findings)
	}
}

func TestMissingMON038ReceiptDigestIsIndeterminate(t *testing.T) {
	in := validInput()
	in.CaptureVectorSHA256 = ""
	in.Partitions[0].RangeManifestSHA256 = ""
	result := Evaluate(in)
	if result.Disposition != Indeterminate || !hasFinding(result, "invalid_capture_vector_digest") || !hasFinding(result, "invalid_partition_manifest_digest") {
		t.Fatalf("missing MON-038 digests must be indeterminate: %s %#v", result.Disposition, result.Findings)
	}
}

func TestCanonicalDigestBreaksTiesAcrossConflictingRecordPayloads(t *testing.T) {
	in := validInput()
	duplicate := in.Records[0]
	duplicate.PayloadSHA256 = digestB
	in.Records = append(in.Records, duplicate)
	a := Evaluate(in)
	in.Records[0], in.Records[2] = in.Records[2], in.Records[0]
	b := Evaluate(in)
	if a.InputDigest != b.InputDigest || a.ResultDigest != b.ResultDigest {
		t.Fatalf("canonical digest depends on input ordering for conflicting same-key records: %s/%s != %s/%s", a.InputDigest, a.ResultDigest, b.InputDigest, b.ResultDigest)
	}
}

func TestFrozenChallengeFixtures(t *testing.T) {
	cases := []struct {
		name    string
		want    Disposition
		finding string
	}{
		{name: "POSITIVE-v0.1.json", want: Qualified},
		{name: "LOST-ACK-REPLAY-v0.1.json", want: Qualified},
		{name: "OFFSET-BEFORE-EFFECT-v0.1.json", want: Blocked, finding: "offset_advanced_before_business_commit"},
		{name: "LSO-BEHIND-v0.1.json", want: Indeterminate, finding: "required_cut_beyond_last_stable_offset"},
		{name: "ABORTED-OFFSET-GAP-v0.1.json", want: Qualified},
		{name: "STALE-GENERATION-v0.1.json", want: Blocked, finding: "stale_or_unassigned_consumer"},
		{name: "INCOMPLETE-INVENTORY-v0.1.json", want: Indeterminate, finding: "record_inventory_incomplete"},
		{name: "EFFECT-KEY-COLLISION-v0.1.json", want: Blocked, finding: "duplicate_source_effect_key"},
		{name: "PAYLOAD-CONFLICT-v0.1.json", want: Blocked, finding: "processing_payload_or_position_mismatch"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			data, err := os.ReadFile("testdata/" + tc.name)
			if err != nil {
				t.Fatal(err)
			}
			in, err := DecodeStrict(data)
			if err != nil {
				t.Fatal(err)
			}
			got := EvaluateWithInputDigest(in, RawInputDigest(data))
			if got.Disposition != tc.want {
				t.Fatalf("got %s want %s: %#v", got.Disposition, tc.want, got.Findings)
			}
			if tc.finding != "" && !hasFinding(got, tc.finding) {
				t.Fatalf("expected finding %q: %#v", tc.finding, got.Findings)
			}
		})
	}
}

func TestEmptyRecordInventoryCannotQualify(t *testing.T) {
	in := validInput()
	in.Records = nil
	in.Processing = nil
	result := Evaluate(in)
	if result.Disposition != Indeterminate || !hasFinding(result, "empty_record_inventory") {
		t.Fatalf("empty/no-op inventory must be indeterminate: %s %#v", result.Disposition, result.Findings)
	}
}

func TestChallengeMatrixFixtureBindings(t *testing.T) {
	type scenario struct {
		ID                  string      `json:"id"`
		ExpectedDisposition Disposition `json:"expected_disposition"`
		Fixture             string      `json:"fixture"`
	}
	var manifest struct {
		Profile   string     `json:"profile"`
		Scenarios []scenario `json:"scenarios"`
	}
	data, err := os.ReadFile("testdata/FAULT-MATRIX-v0.1.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &manifest); err != nil {
		t.Fatal(err)
	}
	if manifest.Profile != "mon059-consumer-group-effect-offset-v0.1" || len(manifest.Scenarios) < 18 {
		t.Fatalf("invalid/undersized fault matrix: profile=%q scenarios=%d", manifest.Profile, len(manifest.Scenarios))
	}
	seen := make(map[string]struct{}, len(manifest.Scenarios))
	for _, scenario := range manifest.Scenarios {
		if _, exists := seen[scenario.ID]; exists {
			t.Fatalf("duplicate challenge ID %s", scenario.ID)
		}
		seen[scenario.ID] = struct{}{}
		if scenario.Fixture == "" {
			continue
		}
		fixture, err := os.ReadFile("testdata/" + scenario.Fixture)
		if err != nil {
			t.Fatalf("%s references missing fixture %s: %v", scenario.ID, scenario.Fixture, err)
		}
		in, err := DecodeStrict(fixture)
		if err != nil {
			t.Fatalf("%s fixture decode: %v", scenario.ID, err)
		}
		got := EvaluateWithInputDigest(in, RawInputDigest(fixture))
		if got.Disposition != scenario.ExpectedDisposition {
			t.Fatalf("%s fixture %s: got %s want %s: %#v", scenario.ID, scenario.Fixture, got.Disposition, scenario.ExpectedDisposition, got.Findings)
		}
	}
}
