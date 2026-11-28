package recovery

import "testing"

func TestUnknownSourceTransactionStateIsIndeterminate(t *testing.T) {
	in:=validInput()
	e:=Event{EventID:"e-state-unknown",TransactionID:"tx-state-unknown",CommitSequence:7,Partition:0,Offset:9,AccountID:"alice",DeltaCents:1,EffectKey:"fx-unknown"}
	in.SourceTransactions=append(in.SourceTransactions,SourceTransaction{TransactionID:"tx-state-unknown",CommitSequence:7,State:"unknown",Events:[]Event{e}})
	in.CapturedEvents=append([]Event{e},in.CapturedEvents...)
	requireDisposition(t,in,Indeterminate,"captured_event_transaction_state_unknown")
}
