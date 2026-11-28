package recovery

import (
	"bufio"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"hash"
	"sort"
)

type digestEncoder struct {
	h    hash.Hash
	w    *bufio.Writer
	word [8]byte
	one  [1]byte
}

func (d *digestEncoder) u64(v uint64) {
	binary.BigEndian.PutUint64(d.word[:], v)
	_, _ = d.w.Write(d.word[:])
}
func (d *digestEncoder) i64(v int64) { d.u64(uint64(v)) }
func (d *digestEncoder) str(v string) {
	d.u64(uint64(len(v)))
	_, _ = d.w.WriteString(v)
}
func (d *digestEncoder) boolean(v bool) {
	if v {
		d.one[0] = 1
	} else {
		d.one[0] = 0
	}
	_, _ = d.w.Write(d.one[:])
}
func (d *digestEncoder) event(e Event) {
	d.str(e.EventID)
	d.str(e.TransactionID)
	d.u64(e.CommitSequence)
	d.i64(int64(e.Partition))
	d.i64(e.Offset)
	d.str(e.AccountID)
	d.i64(e.DeltaCents)
	d.str(e.EffectKey)
	d.boolean(e.RequiresDelivery)
}
func (d *digestEncoder) balances(m map[string]int64) {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	d.u64(uint64(len(keys)))
	for _, k := range keys {
		d.str(k)
		d.i64(m[k])
	}
}

// computeDigest uses a domain-separated, length-prefixed binary encoding. It is
// stable for this contract version, not a general-purpose serialization format.
func computeDigest(in Input, r Result) string {
	h := sha256.New()
	d := digestEncoder{h: h, w: bufio.NewWriterSize(h, 64*1024)}
	d.str("MON-055-RESULT-DIGEST-v1")
	d.str(in.Version)
	d.boolean(in.CutKnown)
	d.u64(in.CutCommitSequence)
	d.boolean(in.InventoryComplete)
	d.u64(uint64(len(in.SourceTransactions)))
	for _, tx := range in.SourceTransactions {
		d.str(tx.TransactionID)
		d.u64(tx.CommitSequence)
		d.str(string(tx.State))
		d.u64(uint64(len(tx.Events)))
		for _, e := range tx.Events {
			d.event(e)
		}
	}
	d.u64(uint64(len(in.CapturedEvents)))
	for _, e := range in.CapturedEvents {
		d.event(e)
	}
	d.u64(uint64(len(in.Partitions)))
	for _, p := range in.Partitions {
		d.i64(int64(p.Partition))
		d.boolean(p.Known)
		d.i64(p.RequiredEndExclusive)
		d.i64(p.CapturedEndExclusive)
	}
	d.balances(in.InitialBalances)
	d.balances(in.ProjectedBalances)
	d.u64(uint64(len(in.Effects)))
	for _, e := range in.Effects {
		d.str(e.EffectKey)
		d.u64(e.AppliedCount)
		d.boolean(e.OutboxPresent)
		d.boolean(e.InboxPresent)
	}

	d.str(r.Version)
	d.str(string(r.Disposition))
	d.i64(int64(r.Counts.ExpectedEvents))
	d.i64(int64(r.Counts.CapturedEvents))
	d.i64(int64(r.Counts.MissingEvents))
	d.i64(int64(r.Counts.DuplicateEvents))
	d.i64(int64(r.Counts.UnexpectedEvents))
	d.i64(int64(r.Counts.ExpectedEffects))
	d.i64(int64(r.Counts.BalanceAccounts))
	d.u64(uint64(len(r.Findings)))
	for _, f := range r.Findings {
		d.str(f.Code)
		d.str(f.Subject)
		d.str(f.Detail)
	}
	d.balances(r.ExpectedBalances)
	_ = d.w.Flush()
	return hex.EncodeToString(h.Sum(nil))
}
