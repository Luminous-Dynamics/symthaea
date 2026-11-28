// Package recovery provides a deterministic reference oracle for semantic recovery.
// It is deliberately adapter-free: production systems must translate source,
// capture, transaction-boundary and projection evidence into this typed contract.
package recovery

import (
	"fmt"
	"math"
	"sort"
)

const ContractVersion = "MON-055-v0.1"

type Disposition string

const (
	Qualified Disposition = "qualified"
	Blocked Disposition = "blocked"
	Indeterminate Disposition = "indeterminate"
)

type TransactionState string

const (
	Committed TransactionState = "committed"
	Aborted TransactionState = "aborted"
	Uncommitted TransactionState = "uncommitted"
)

type Event struct {
	EventID string `json:"event_id"`
	TransactionID string `json:"transaction_id"`
	CommitSequence uint64 `json:"commit_sequence"`
	Partition int `json:"partition"`
	Offset int64 `json:"offset"`
	AccountID string `json:"account_id"`
	DeltaCents int64 `json:"delta_cents"`
	EffectKey string `json:"effect_key"`
	RequiresDelivery bool `json:"requires_delivery"`
}

type SourceTransaction struct {
	TransactionID string `json:"transaction_id"`
	CommitSequence uint64 `json:"commit_sequence"`
	State TransactionState `json:"state"`
	Events []Event `json:"events"`
}
type PartitionBoundary struct {
	Partition int `json:"partition"`
	Known bool `json:"known"`
	RequiredEndExclusive int64 `json:"required_end_exclusive"`
	CapturedEndExclusive int64 `json:"captured_end_exclusive"`
}
type EffectApplication struct {
	EffectKey string `json:"effect_key"`
	AppliedCount uint64 `json:"applied_count"`
	OutboxPresent bool `json:"outbox_present"`
	InboxPresent bool `json:"inbox_present"`
}
type Input struct {
	Version string `json:"version"`
	CutKnown bool `json:"cut_known"`
	CutCommitSequence uint64 `json:"cut_commit_sequence"`
	InventoryComplete bool `json:"inventory_complete"`
	SourceTransactions []SourceTransaction `json:"source_transactions"`
	CapturedEvents []Event `json:"captured_events"`
	Partitions []PartitionBoundary `json:"partitions"`
	InitialBalances map[string]int64 `json:"initial_balances_cents"`
	ProjectedBalances map[string]int64 `json:"projected_balances_cents"`
	Effects []EffectApplication `json:"effects"`
}
type Counts struct {
	ExpectedEvents int `json:"expected_events"`
	CapturedEvents int `json:"captured_events"`
	MissingEvents int `json:"missing_events"`
	DuplicateEvents int `json:"duplicate_events"`
	UnexpectedEvents int `json:"unexpected_events"`
	ExpectedEffects int `json:"expected_effects"`
	BalanceAccounts int `json:"balance_accounts"`
}
type Finding struct {
	Code string `json:"code"`
	Subject string `json:"subject,omitempty"`
	Detail string `json:"detail"`
}
type Result struct {
	Version string `json:"version"`
	Disposition Disposition `json:"disposition"`
	Counts Counts `json:"counts"`
	Findings []Finding `json:"findings"`
	ExpectedBalances map[string]int64 `json:"expected_balances_cents,omitempty"`
	Digest string `json:"digest,omitempty"`
}

// Evaluate is deterministic and side-effect free. A qualified result means only
// that the supplied reference inputs agree; it does not authenticate their origin.
func Evaluate(in Input) Result {
	r := Result{Version: ContractVersion, Disposition: Qualified, Findings: []Finding{}}
	blocked, unknown := false, false
	add := func(code, subject, detail string, isBlocked bool) {
		r.Findings = append(r.Findings, Finding{Code: code, Subject: subject, Detail: detail})
		if isBlocked { blocked = true } else { unknown = true }
	}
	if in.Version != ContractVersion { add("contract_version_mismatch", "version", "Input contract version is missing or unsupported.", false) }
	if !in.CutKnown { add("unknown_recovery_cut", "cut_commit_sequence", "The recovery cut cannot be placed on a known committed transaction boundary.", false) }
	if !in.InventoryComplete { add("source_inventory_incomplete", "source_transactions", "The source transaction inventory is not independently declared complete.", false) }
	if len(in.SourceTransactions) == 0 { add("empty_source_inventory", "source_transactions", "A non-empty authoritative source transaction inventory is required.", false) }
	if len(in.Partitions) == 0 { add("missing_partition_boundaries", "partitions", "At least one explicit partition boundary is required.", false) }

	txSeen := map[string]bool{}
	txStateByID := map[string]TransactionState{}
	expected := map[string]Event{}
	txExpectedCount, txPresentCount := map[string]int{}, map[string]int{}
	expectedEffect := map[string]bool{}
	for _, tx := range in.SourceTransactions {
		if tx.TransactionID == "" || txSeen[tx.TransactionID] {
			add("invalid_or_duplicate_source_transaction", tx.TransactionID, "Source transaction IDs must be non-empty and unique.", false)
			continue
		}
		txSeen[tx.TransactionID] = true
		txStateByID[tx.TransactionID] = tx.State
		if tx.State != Committed && tx.State != Aborted && tx.State != Uncommitted {
			add("unknown_transaction_state", tx.TransactionID, "Transaction state is not recognized.", false)
			continue
		}
		if tx.State != Committed || tx.CommitSequence > in.CutCommitSequence { continue }
		if len(tx.Events) == 0 {
			add("committed_transaction_without_events", tx.TransactionID, "A committed in-cut transaction has no source events.", false)
			continue
		}
		for _, ev := range tx.Events {
			if ev.EventID == "" || ev.TransactionID != tx.TransactionID || ev.CommitSequence != tx.CommitSequence || ev.AccountID == "" || ev.EffectKey == "" {
				add("invalid_source_event", tx.TransactionID, "Source event identity, transaction binding, sequence, account and effect key must be complete.", false)
				continue
			}
			if _, exists := expected[ev.EventID]; exists {
				add("duplicate_source_event_id", ev.EventID, "Source event IDs must be globally unique.", false)
				continue
			}
			expected[ev.EventID] = ev
			txExpectedCount[tx.TransactionID]++
			if ev.RequiresDelivery {
				if expectedEffect[ev.EffectKey] {
					add("duplicate_required_effect_key", ev.EffectKey, "Delivery effect keys must identify exactly one business effect.", false)
				} else { expectedEffect[ev.EffectKey] = true }
			}
		}
	}

	partitionSeen := map[int]bool{}
	for _, p := range in.Partitions {
		if p.Partition < 0 { add("invalid_partition_id", fmt.Sprint(p.Partition), "Partition IDs must be non-negative.", false) }
		if partitionSeen[p.Partition] {
			add("duplicate_partition_boundary", fmt.Sprint(p.Partition), "Partition boundaries must be unique.", false)
			continue
		}
		partitionSeen[p.Partition] = true
		if !p.Known {
			add("unknown_partition_boundary", fmt.Sprint(p.Partition), "Partition boundary is unknown.", false)
			continue
		}
		if p.RequiredEndExclusive < 0 || p.CapturedEndExclusive < 0 {
			add("invalid_partition_boundary", fmt.Sprint(p.Partition), "Partition offsets must be non-negative.", false)
		} else if p.CapturedEndExclusive < p.RequiredEndExclusive {
			add("partition_capture_truncated", fmt.Sprint(p.Partition), "Captured exclusive end is before the required exclusive end.", true)
		}
	}
	partitionByID := make(map[int]PartitionBoundary, len(in.Partitions))
	for _, p := range in.Partitions { partitionByID[p.Partition] = p }
	for _, ev := range expected {
		found, ok := partitionByID[ev.Partition]
		if !partitionSeen[ev.Partition] || !ok {
			add("missing_expected_partition", fmt.Sprint(ev.Partition), "An expected source event has no declared partition boundary.", false)
		} else if found.Known && (ev.Offset < 0 || ev.Offset >= found.RequiredEndExclusive) {
			add("source_event_outside_required_partition_cut", ev.EventID, "An authoritative in-cut event lies outside its declared source partition boundary.", false)
		}
	}

	capturedByID := map[string][]Event{}
	capturedOffset := map[int]map[int64]bool{}
	lastOffset, lastSeen := map[int]int64{}, map[int]bool{}
	for _, ev := range in.CapturedEvents {
		r.Counts.CapturedEvents++
		capturedByID[ev.EventID] = append(capturedByID[ev.EventID], ev)
		if p, ok := partitionByID[ev.Partition]; ok && p.Known && (ev.Offset < 0 || ev.Offset >= p.CapturedEndExclusive) {
			add("captured_event_outside_capture_boundary", ev.EventID, "Captured event offset is outside its declared exclusive capture boundary.", true)
		}
		if capturedOffset[ev.Partition] == nil { capturedOffset[ev.Partition] = map[int64]bool{} }
		if capturedOffset[ev.Partition][ev.Offset] {
			add("duplicate_partition_offset", fmt.Sprintf("%d:%d", ev.Partition, ev.Offset), "Two captured records claim the same partition offset.", true)
		}
		capturedOffset[ev.Partition][ev.Offset] = true
		if lastSeen[ev.Partition] && ev.Offset < lastOffset[ev.Partition] {
			add("partition_order_regression", fmt.Sprint(ev.Partition), "Captured records regress in offset within a partition.", true)
		}
		lastOffset[ev.Partition], lastSeen[ev.Partition] = ev.Offset, true
	}
	r.Counts.ExpectedEvents = len(expected)
	for id, want := range expected {
		got := capturedByID[id]
		if len(got) == 0 {
			r.Counts.MissingEvents++
			add("missing_committed_event", id, "A committed in-cut source event is absent from the captured stream.", true)
			continue
		}
		if len(got) > 1 {
			r.Counts.DuplicateEvents += len(got)-1
			add("duplicate_captured_event", id, "A source event appears more than once in the captured stream.", true)
		}
		txPresentCount[want.TransactionID]++
		for _, observed := range got {
			if observed != want { add("event_payload_or_binding_mismatch", id, "Captured event differs from the authoritative source event.", true) }
		}
	}
	for id, got := range capturedByID {
		if _, ok := expected[id]; ok { continue }
		r.Counts.UnexpectedEvents += len(got)
		for _, ev := range got {
			code, detail, definite := "unexpected_captured_event", "Captured event is not part of the committed source state at the declared cut.", true
			switch txStateByID[ev.TransactionID] {
			case Aborted:
				code, detail = "aborted_transaction_included", "An event from an aborted transaction was included."
			case Uncommitted:
				code, detail = "uncommitted_transaction_included", "An uncommitted transaction was included."
			case "":
				if ev.CommitSequence > in.CutCommitSequence { code, detail = "post_cut_event_included", "A post-cut event was included in the recovery image." }
			case Committed:
				if ev.CommitSequence > in.CutCommitSequence { code, detail = "post_cut_event_included", "A post-cut event was included in the recovery image." }
			default:
				code, detail, definite = "captured_event_transaction_state_unknown", "Captured event belongs to a source transaction whose commit state is unknown.", false
			}
			add(code, id, detail, definite)
		}
	}
	for txID, expectedCount := range txExpectedCount {
		present := txPresentCount[txID]
		if present > 0 && present < expectedCount {
			add("transaction_not_closed", txID, "Only part of a committed transaction is present in the captured stream.", true)
		}
	}

	balances := map[string]int64{}
	for account, amount := range in.InitialBalances { balances[account] = amount }
	expectedEvents := make([]Event, 0, len(expected))
	for _, ev := range expected { expectedEvents = append(expectedEvents, ev) }
	sort.Slice(expectedEvents, func(i,j int) bool {
		if expectedEvents[i].CommitSequence != expectedEvents[j].CommitSequence { return expectedEvents[i].CommitSequence < expectedEvents[j].CommitSequence }
		if expectedEvents[i].Partition != expectedEvents[j].Partition { return expectedEvents[i].Partition < expectedEvents[j].Partition }
		if expectedEvents[i].Offset != expectedEvents[j].Offset { return expectedEvents[i].Offset < expectedEvents[j].Offset }
		return expectedEvents[i].EventID < expectedEvents[j].EventID
	})
	for _, ev := range expectedEvents {
		old := balances[ev.AccountID]
		if (ev.DeltaCents > 0 && old > math.MaxInt64-ev.DeltaCents) || (ev.DeltaCents < 0 && old < math.MinInt64-ev.DeltaCents) {
			add("reference_balance_overflow", ev.AccountID, "Applying authoritative source events overflows signed 64-bit cents.", false)
			continue
		}
		balances[ev.AccountID] = old+ev.DeltaCents
	}
	r.ExpectedBalances = balances
	accounts := map[string]bool{}
	for a := range balances { accounts[a] = true }
	for a := range in.ProjectedBalances { accounts[a] = true }
	r.Counts.BalanceAccounts = len(accounts)
	for a := range accounts {
		want, wok := balances[a]; got, gok := in.ProjectedBalances[a]
		if !wok || !gok || want != got {
			add("business_projection_mismatch", a, fmt.Sprintf("Expected balance %d (present=%t), observed %d (present=%t).",want,wok,got,gok), true)
		}
	}

	effects, effectCounts := map[string]EffectApplication{}, map[string]int{}
	for _, e := range in.Effects { effects[e.EffectKey]=e; effectCounts[e.EffectKey]++ }
	r.Counts.ExpectedEffects = len(expectedEffect)
	for key := range expectedEffect {
		e, exists := effects[key]
		if !exists || effectCounts[key] != 1 {
			add("effect_application_cardinality",key,"Each required effect must have exactly one effect-application record.",true); continue
		}
		if e.AppliedCount != 1 { add("effect_not_exactly_once",key,"The business effect must be applied exactly once after replay/deduplication.",true) }
		if !e.OutboxPresent { add("missing_outbox_evidence",key,"Required transactional outbox evidence is absent.",true) }
		if !e.InboxPresent { add("missing_inbox_evidence",key,"Required consumer inbox/deduplication evidence is absent.",true) }
	}
	for key := range effects { if !expectedEffect[key] { add("ghost_effect_application",key,"An effect was applied without a corresponding committed in-cut source event.",true) } }

	sort.Slice(r.Findings,func(i,j int) bool {
		if r.Findings[i].Code != r.Findings[j].Code { return r.Findings[i].Code < r.Findings[j].Code }
		if r.Findings[i].Subject != r.Findings[j].Subject { return r.Findings[i].Subject < r.Findings[j].Subject }
		return r.Findings[i].Detail < r.Findings[j].Detail
	})
	if blocked { r.Disposition=Blocked } else if unknown { r.Disposition=Indeterminate }
	r.Digest=computeDigest(in,r)
	return r
}
