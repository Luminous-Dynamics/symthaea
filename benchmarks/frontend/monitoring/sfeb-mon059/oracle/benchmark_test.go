package oracle

import (
	"fmt"
	"testing"
)

func benchmarkInput(n int) Input {
	in := Input{
		Version: ContractVersion, ClusterID: "bench-cluster", TopicName: "bench-topic", TopicID: "bench-topic-uuid", TopicConfigSHA256: digestA, TopicPartitionCount: 1, CaptureVectorSHA256: digestB, DebeziumTransactionClosure: Qualified, DebeziumTransactionClosureSHA256: digestA, GroupID: "bench-group", ReadMode: "read_committed",
		InventoryComplete: true, ObservationComplete: true,
		Partitions: []Partition{{Partition: 0, RequiredStartInclusive: 0, RequiredEndExclusive: int64(n), LogStartOffsetAtStart: 0, LogStartOffsetAtEnd: 0, LastStableOffset: int64(n), LastStableOffsetBefore: int64(n), LastStableOffsetAfter: int64(n), HighWatermarkBefore: int64(n), HighWatermarkAfter: int64(n), LeaderEpochBefore: 1, LeaderEpochAfter: 1, CaptureComplete: true, CleanupPolicy: "delete", RangeManifestSHA256: digestA, LastStableOffsetKnown: true, GroupNextOffset: int64(n), GroupPositionKnown: true}},
		Ownership:  []Ownership{{Partition: 0, Generation: 1, MemberID: "bench-consumer", StartSeq: 1, EndSeq: uint64(3*n + 10)}},
		Records:    make([]Record, 0, n), Processing: make([]Processing, 0, n),
		OffsetCommits: []OffsetCommit{{Partition: 0, NextOffset: int64(n), Generation: 1, MemberID: "bench-consumer", Seq: uint64(3*n + 1)}},
	}
	for i := 0; i < n; i++ {
		eventID := fmt.Sprintf("e-%08d", i)
		effectKey := "fx-" + eventID
		in.Records = append(in.Records, Record{EventID: eventID, Partition: 0, Offset: int64(i), PayloadSHA256: digestA, EffectKey: effectKey, TransactionState: Committed})
		base := uint64(3*i + 1)
		in.Processing = append(in.Processing, Processing{EventID: eventID, PayloadSHA256: digestA, EffectKey: effectKey, Partition: 0, Offset: int64(i), Generation: 1, MemberID: "bench-consumer", DeliverySeq: base, TransactionStartSeq: base + 1, ResolutionSeq: base + 2, Outcome: Applied})
	}
	return in
}

func BenchmarkEvaluate1K(b *testing.B)   { benchmarkEvaluate(b, 1_000) }
func BenchmarkEvaluate10K(b *testing.B)  { benchmarkEvaluate(b, 10_000) }
func BenchmarkEvaluate100K(b *testing.B) { benchmarkEvaluate(b, 100_000) }
func BenchmarkEvaluate1M(b *testing.B)   { benchmarkEvaluate(b, 1_000_000) }

func benchmarkEvaluate(b *testing.B, n int) {
	in := benchmarkInput(n)
	// This benchmark isolates evaluator cost after parsing and input hashing.
	// End-to-end parsing/hash cost is measured separately by the CLI workflow.
	inputDigest := RawInputDigest([]byte("mon059-prehashed-reference-benchmark-v0.1"))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		result := EvaluateWithInputDigest(in, inputDigest)
		if result.Disposition != Qualified {
			b.Fatalf("unexpected disposition for %d records: %s", n, result.Disposition)
		}
	}
}
