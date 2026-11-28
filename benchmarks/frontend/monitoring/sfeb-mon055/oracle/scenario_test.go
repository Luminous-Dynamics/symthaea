package recovery

import (
	"encoding/json"
	"os"
	"testing"
)

type scenarioManifest struct {
	Cases []struct {
		ID string `json:"id"`
		Mutation string `json:"mutation"`
		ExpectedDisposition Disposition `json:"expected_disposition"`
		ExpectedFinding string `json:"expected_finding"`
	} `json:"cases"`
}

func loadScenarioInput(t *testing.T) Input {
	t.Helper()
	b,err:=os.ReadFile("../fixtures/BASE-TRANSFER-v0.1.json"); if err!=nil { t.Fatal(err) }
	var in Input; if err:=json.Unmarshal(b,&in); err!=nil { t.Fatal(err) }; return in
}
func mutateScenario(t *testing.T,in Input,name string) Input {
	t.Helper()
	clone,err:=json.Marshal(in); if err!=nil { t.Fatal(err) }; if err:=json.Unmarshal(clone,&in); err!=nil { t.Fatal(err) }
	switch name {
	case "none":
	case "drop-one-captured-event": in.CapturedEvents=in.CapturedEvents[:1]
	case "duplicate-one-captured-event": in.CapturedEvents=append(in.CapturedEvents,in.CapturedEvents[0])
	case "include-uncommitted-event":
		e:=Event{EventID:"e-pending",TransactionID:"tx-pending",CommitSequence:8,Partition:0,Offset:11,AccountID:"alice",DeltaCents:-1,EffectKey:"fx-pending"}
		in.SourceTransactions=append(in.SourceTransactions,SourceTransaction{TransactionID:"tx-pending",CommitSequence:8,State:Uncommitted,Events:[]Event{e}}); in.CapturedEvents=append(in.CapturedEvents,e); in.Partitions[0].CapturedEndExclusive=12
	case "include-aborted-event":
		e:=Event{EventID:"e-abort",TransactionID:"tx-abort",CommitSequence:6,Partition:0,Offset:9,AccountID:"alice",DeltaCents:-1,EffectKey:"fx-abort"}
		in.SourceTransactions=append(in.SourceTransactions,SourceTransaction{TransactionID:"tx-abort",CommitSequence:6,State:Aborted,Events:[]Event{e}}); in.CapturedEvents=append(in.CapturedEvents,e)
	case "include-post-cut-event":
		e:=Event{EventID:"e-later",TransactionID:"tx-later",CommitSequence:8,Partition:0,Offset:11,AccountID:"alice",DeltaCents:5,EffectKey:"fx-later"}
		in.SourceTransactions=append(in.SourceTransactions,SourceTransaction{TransactionID:"tx-later",CommitSequence:8,State:Committed,Events:[]Event{e}}); in.CapturedEvents=append(in.CapturedEvents,e); in.Partitions[0].CapturedEndExclusive=12
	case "truncate-partition-one": in.Partitions[1].CapturedEndExclusive=in.Partitions[1].RequiredEndExclusive-1
	case "unknown-partition-zero": in.Partitions[0].Known=false
	case "unknown-cut": in.CutKnown=false
	case "incomplete-inventory": in.InventoryComplete=false
	case "mutate-captured-amount": in.CapturedEvents[0].DeltaCents++
	case "mutate-projected-balance": in.ProjectedBalances["bob"]++
	case "add-ghost-account": in.ProjectedBalances["ghost"]=99
	case "duplicate-effect-application": in.Effects[0].AppliedCount=2
	case "remove-inbox-proof": in.Effects[0].InboxPresent=false
	case "add-ghost-effect": in.Effects=append(in.Effects,EffectApplication{EffectKey:"ghost-effect",AppliedCount:1,OutboxPresent:true,InboxPresent:true})
	case "reverse-partition-zero":
		e:=Event{EventID:"e-carol",TransactionID:"tx-carol",CommitSequence:7,Partition:0,Offset:11,AccountID:"carol",DeltaCents:5,EffectKey:"fx-carol"}
		in.SourceTransactions=append(in.SourceTransactions,SourceTransaction{TransactionID:"tx-carol",CommitSequence:7,State:Committed,Events:[]Event{e}})
		in.CapturedEvents=append([]Event{e},in.CapturedEvents...); in.InitialBalances["carol"]=0; in.ProjectedBalances["carol"]=5
		in.Partitions[0].RequiredEndExclusive=12; in.Partitions[0].CapturedEndExclusive=12
	case "move-captured-event-past-end": in.CapturedEvents[0].Offset=15
	case "change-contract-version": in.Version="MON-055-unsupported"
	case "include-unknown-transaction-state":
		e:=Event{EventID:"e-unknown-state",TransactionID:"tx-unknown",CommitSequence:7,Partition:0,Offset:9,AccountID:"alice",DeltaCents:1,EffectKey:"fx-unknown"}
		in.SourceTransactions=append(in.SourceTransactions,SourceTransaction{TransactionID:"tx-unknown",CommitSequence:7,State:"unknown",Events:[]Event{e}})
		in.CapturedEvents=append([]Event{e},in.CapturedEvents...)
	case "unknown-cut-and-drop-event": in.CutKnown=false; in.CapturedEvents=in.CapturedEvents[:1]
	default: t.Fatalf("unknown scenario mutation %q",name)
	}
	return in
}

func TestFrozenScenarioManifest(t *testing.T) {
	b,err:=os.ReadFile("../fixtures/SCENARIOS-v0.1.json"); if err!=nil { t.Fatal(err) }
	var manifest scenarioManifest; if err:=json.Unmarshal(b,&manifest); err!=nil { t.Fatal(err) }
	if len(manifest.Cases)<22 { t.Fatalf("scenario coverage unexpectedly small: %d",len(manifest.Cases)) }
	seen:=map[string]bool{}
	for _,tc:=range manifest.Cases { tc:=tc; t.Run(tc.ID,func(t *testing.T) {
		if seen[tc.ID] { t.Fatalf("duplicate scenario id %s",tc.ID) }; seen[tc.ID]=true
		got:=Evaluate(mutateScenario(t,loadScenarioInput(t),tc.Mutation))
		if got.Disposition!=tc.ExpectedDisposition { t.Fatalf("disposition=%s want=%s findings=%+v",got.Disposition,tc.ExpectedDisposition,got.Findings) }
		if tc.ExpectedFinding!="" && !hasCode(got,tc.ExpectedFinding) { t.Fatalf("missing finding %s: %+v",tc.ExpectedFinding,got.Findings) }
	}) }
	if len(seen)!=len(manifest.Cases) { t.Fatalf("executed %d/%d cases",len(seen),len(manifest.Cases)) }
}
