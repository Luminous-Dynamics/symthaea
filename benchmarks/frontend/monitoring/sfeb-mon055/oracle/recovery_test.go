package recovery

import (
	"encoding/json"
	"testing"
)

func validInput() Input {
	e1 := Event{EventID: "e-debit", TransactionID: "tx-transfer", CommitSequence: 7, Partition: 0, Offset: 10, AccountID: "alice", DeltaCents: -2500, EffectKey: "fx-transfer", RequiresDelivery: true}
	e2 := Event{EventID: "e-credit", TransactionID: "tx-transfer", CommitSequence: 7, Partition: 1, Offset: 20, AccountID: "bob", DeltaCents: 2500, EffectKey: "fx-transfer-credit"}
	return Input{
		Version: ContractVersion, CutKnown: true, CutCommitSequence: 7, InventoryComplete: true,
		SourceTransactions: []SourceTransaction{{TransactionID: "tx-transfer", CommitSequence: 7, State: Committed, Events: []Event{e1, e2}}},
		CapturedEvents: []Event{e1, e2},
		Partitions: []PartitionBoundary{{Partition: 0, Known: true, RequiredEndExclusive: 11, CapturedEndExclusive: 11}, {Partition: 1, Known: true, RequiredEndExclusive: 21, CapturedEndExclusive: 21}},
		InitialBalances: map[string]int64{"alice": 10000, "bob": 500},
		ProjectedBalances: map[string]int64{"alice": 7500, "bob": 3000},
		Effects: []EffectApplication{{EffectKey: "fx-transfer", AppliedCount: 1, OutboxPresent: true, InboxPresent: true}},
	}
}
func hasCode(r Result, code string) bool { for _, f := range r.Findings { if f.Code == code { return true } }; return false }
func requireDisposition(t *testing.T, in Input, want Disposition, code string) {
	t.Helper()
	r := Evaluate(in)
	if r.Disposition != want { t.Fatalf("disposition=%s want=%s findings=%+v", r.Disposition, want, r.Findings) }
	if code != "" && !hasCode(r, code) { t.Fatalf("missing finding %q: %+v", code, r.Findings) }
}
func TestPositiveTransferAndReplaySafeEffect(t *testing.T) {
	r := Evaluate(validInput())
	if r.Disposition != Qualified { t.Fatalf("%+v", r) }
	if r.ExpectedBalances["alice"] != 7500 || r.ExpectedBalances["bob"] != 3000 { t.Fatalf("balances: %#v", r.ExpectedBalances) }
	if len(r.Digest) != 64 { t.Fatalf("digest=%q", r.Digest) }
}
func TestMissingCommittedEventBlocks(t *testing.T) { in:=validInput(); in.CapturedEvents=in.CapturedEvents[:1]; requireDisposition(t,in,Blocked,"missing_committed_event") }
func TestDuplicateCapturedEventBlocks(t *testing.T) { in:=validInput(); in.CapturedEvents=append(in.CapturedEvents,in.CapturedEvents[0]); requireDisposition(t,in,Blocked,"duplicate_captured_event") }
func TestPartialMultiEventTransactionBlocks(t *testing.T) { in:=validInput(); in.CapturedEvents=in.CapturedEvents[:1]; requireDisposition(t,in,Blocked,"transaction_not_closed") }
func TestUncommittedTransactionCannotEnterCut(t *testing.T) {
	in:=validInput(); e:=Event{EventID:"e-uncommitted",TransactionID:"tx-pending",CommitSequence:8,Partition:0,Offset:11,AccountID:"alice",DeltaCents:-1,EffectKey:"fx-pending"}
	in.SourceTransactions=append(in.SourceTransactions,SourceTransaction{TransactionID:"tx-pending",CommitSequence:8,State:Uncommitted,Events:[]Event{e}}); in.CapturedEvents=append(in.CapturedEvents,e); in.Partitions[0].CapturedEndExclusive=12
	requireDisposition(t,in,Blocked,"uncommitted_transaction_included")
}
func TestAbortedTransactionCannotEnterCut(t *testing.T) {
	in:=validInput(); e:=Event{EventID:"e-aborted",TransactionID:"tx-abort",CommitSequence:6,Partition:0,Offset:9,AccountID:"alice",DeltaCents:-1,EffectKey:"fx-abort"}
	in.SourceTransactions=append(in.SourceTransactions,SourceTransaction{TransactionID:"tx-abort",CommitSequence:6,State:Aborted,Events:[]Event{e}}); in.CapturedEvents=append(in.CapturedEvents,e)
	requireDisposition(t,in,Blocked,"aborted_transaction_included")
}
func TestPostCutEventCannotEnterRecovery(t *testing.T) {
	in:=validInput(); e:=Event{EventID:"e-later",TransactionID:"tx-later",CommitSequence:9,Partition:0,Offset:11,AccountID:"alice",DeltaCents:5,EffectKey:"fx-later"}
	in.SourceTransactions=append(in.SourceTransactions,SourceTransaction{TransactionID:"tx-later",CommitSequence:9,State:Committed,Events:[]Event{e}}); in.CapturedEvents=append(in.CapturedEvents,e); in.Partitions[0].CapturedEndExclusive=12
	requireDisposition(t,in,Blocked,"post_cut_event_included")
}
func TestPartitionTruncationBlocks(t *testing.T) { in:=validInput(); in.Partitions[1].CapturedEndExclusive=20; requireDisposition(t,in,Blocked,"partition_capture_truncated") }
func TestUnknownPartitionBoundaryIsIndeterminate(t *testing.T) { in:=validInput(); in.Partitions[0].Known=false; requireDisposition(t,in,Indeterminate,"unknown_partition_boundary") }
func TestUnknownCutIsIndeterminate(t *testing.T) { in:=validInput(); in.CutKnown=false; requireDisposition(t,in,Indeterminate,"unknown_recovery_cut") }
func TestIncompleteInventoryIsIndeterminate(t *testing.T) { in:=validInput(); in.InventoryComplete=false; requireDisposition(t,in,Indeterminate,"source_inventory_incomplete") }
func TestPayloadMutationBlocks(t *testing.T) { in:=validInput(); in.CapturedEvents[0].DeltaCents=-2499; requireDisposition(t,in,Blocked,"event_payload_or_binding_mismatch") }
func TestWrongProjectionBlocks(t *testing.T) { in:=validInput(); in.ProjectedBalances["bob"]++; requireDisposition(t,in,Blocked,"business_projection_mismatch") }
func TestGhostProjectionAccountBlocks(t *testing.T) { in:=validInput(); in.ProjectedBalances["ghost"]=99; requireDisposition(t,in,Blocked,"business_projection_mismatch") }
func TestDuplicateEffectApplicationBlocks(t *testing.T) { in:=validInput(); in.Effects[0].AppliedCount=2; requireDisposition(t,in,Blocked,"effect_not_exactly_once") }
func TestMissingInboxOrOutboxBlocks(t *testing.T) {
	in:=validInput(); in.Effects[0].InboxPresent=false; in.Effects[0].OutboxPresent=false; r:=Evaluate(in)
	if r.Disposition!=Blocked || !hasCode(r,"missing_inbox_evidence") || !hasCode(r,"missing_outbox_evidence") { t.Fatalf("%+v",r) }
}
func TestGhostEffectBlocks(t *testing.T) { in:=validInput(); in.Effects=append(in.Effects,EffectApplication{EffectKey:"ghost",AppliedCount:1,OutboxPresent:true,InboxPresent:true}); requireDisposition(t,in,Blocked,"ghost_effect_application") }
func TestPerPartitionOffsetRegressionBlocks(t *testing.T) {
	in:=validInput(); later:=in.CapturedEvents[1]; later.Partition=0; later.Offset=11; in.CapturedEvents=[]Event{later,in.CapturedEvents[0]}
	requireDisposition(t,in,Blocked,"partition_order_regression")
}
func TestDeterministicJSONAndDigest(t *testing.T) {
	in:=validInput(); a,b:=Evaluate(in),Evaluate(in)
	if a.Digest!=b.Digest { t.Fatalf("non-deterministic digest %s != %s",a.Digest,b.Digest) }
	if _,err:=json.Marshal(a); err!=nil { t.Fatal(err) }
	in.ProjectedBalances["bob"]++
	if Evaluate(in).Digest==a.Digest { t.Fatal("digest did not bind mutated input") }
}
func TestAllBlockedEvaluatorCannotPassPositiveControl(t *testing.T) { if Evaluate(validInput()).Disposition!=Qualified { t.Fatal("positive control must qualify") } }
func TestUnknownDoesNotMaskDefiniteBlock(t *testing.T) { in:=validInput(); in.CutKnown=false; in.CapturedEvents=in.CapturedEvents[:1]; requireDisposition(t,in,Blocked,"missing_committed_event") }
