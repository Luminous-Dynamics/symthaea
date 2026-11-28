package recovery

import (
	"fmt"
	"testing"
)

func benchmarkInput(transactions int) Input {
	const partitions = 4
	in := Input{Version: ContractVersion, CutKnown: true, CutCommitSequence: uint64(transactions), InventoryComplete: true, InitialBalances: map[string]int64{"account": 0}, ProjectedBalances: map[string]int64{"account": int64(transactions)}}
	in.Partitions = make([]PartitionBoundary, partitions)
	for p := 0; p < partitions; p++ { in.Partitions[p] = PartitionBoundary{Partition: p, Known: true} }
	for i := 0; i < transactions; i++ {
		p := i % partitions
		off := in.Partitions[p].RequiredEndExclusive
		e := Event{EventID: fmt.Sprintf("event-%08d", i), TransactionID: fmt.Sprintf("tx-%08d", i), CommitSequence: uint64(i + 1), Partition: p, Offset: off, AccountID: "account", DeltaCents: 1, EffectKey: fmt.Sprintf("effect-%08d", i), RequiresDelivery: true}
		in.SourceTransactions = append(in.SourceTransactions, SourceTransaction{TransactionID: e.TransactionID, CommitSequence: e.CommitSequence, State: Committed, Events: []Event{e}})
		in.CapturedEvents = append(in.CapturedEvents, e)
		in.Effects = append(in.Effects, EffectApplication{EffectKey: e.EffectKey, AppliedCount: 1, OutboxPresent: true, InboxPresent: true})
		in.Partitions[p].RequiredEndExclusive++; in.Partitions[p].CapturedEndExclusive++
	}
	return in
}

func BenchmarkEvaluate(b *testing.B) {
	for _, n := range []int{100, 1000, 10000, 100000} {
		b.Run(fmt.Sprintf("transactions_%d", n), func(b *testing.B) {
			in := benchmarkInput(n); b.ReportAllocs(); b.ResetTimer()
			for i := 0; i < b.N; i++ { _ = Evaluate(in) }
		})
	}
}
