// Package cut evaluates vector recovery cuts over a typed causal dependency DAG.
// Wall-clock timestamps are diagnostic only; they never establish causality.
package cut

import (
 "crypto/sha256"
 "encoding/binary"
 "encoding/hex"
 "fmt"
 "hash"
 "io"
 "sort"
 "strconv"
)

const ContractVersion = "MON-056-v0.1"

type Disposition string
const (
 Qualified Disposition = "qualified"
 Blocked Disposition = "blocked"
 Indeterminate Disposition = "indeterminate"
)

type StreamCut struct {
 Epoch string `json:"epoch"`
 StartInclusive uint64 `json:"start_inclusive"`
 EndExclusive uint64 `json:"end_exclusive"`
 Known bool `json:"known"`
}
type Node struct {
 ID string `json:"id"`
 StreamID string `json:"stream_id"`
 StreamEpoch string `json:"stream_epoch"`
 Position uint64 `json:"position"`
 AtomicGroup string `json:"atomic_group,omitempty"`
 Kind string `json:"kind"`
 TimestampUnixNanos int64 `json:"timestamp_unix_nanos,omitempty"`
}
type Edge struct {
 Predecessor string `json:"predecessor"`
 Successor string `json:"successor"`
 Kind string `json:"kind"`
 Required bool `json:"required"`
 SatisfiedByBase bool `json:"satisfied_by_base,omitempty"`
}
type Input struct {
 Version string `json:"version"`
 GraphComplete bool `json:"graph_complete"`
 CutKnown bool `json:"cut_known"`
 Cuts map[string]StreamCut `json:"cuts"`
 Nodes []Node `json:"nodes"`
 Edges []Edge `json:"edges"`
}
type Finding struct {
 Code string `json:"code"`
 Subject string `json:"subject,omitempty"`
 Detail string `json:"detail"`
}
type Counts struct {
 Nodes int `json:"nodes"`
 Included int `json:"included"`
 Excluded int `json:"excluded"`
 Edges int `json:"edges"`
 AtomicGroups int `json:"atomic_groups"`
}
type Result struct {
 Version string `json:"version"`
 Disposition Disposition `json:"disposition"`
 Counts Counts `json:"counts"`
 IncludedNodeIDs []string `json:"included_node_ids"`
 ExcludedNodeIDs []string `json:"excluded_node_ids"`
 Findings []Finding `json:"findings"`
 Digest string `json:"digest"`
}

func Evaluate(in Input) Result {
 r:=Result{Version:ContractVersion,Disposition:Qualified,Findings:[]Finding{},IncludedNodeIDs:[]string{},ExcludedNodeIDs:[]string{}}
 blocked,unknown:=false,false
 add:=func(code,subject,detail string,definite bool){r.Findings=append(r.Findings,Finding{code,subject,detail});if definite{blocked=true}else{unknown=true}}
 if in.Version!=ContractVersion {add("contract_version_mismatch","version","Input contract version is unsupported.",false)}
 if !in.GraphComplete {add("causal_graph_incomplete","graph_complete","The dependency graph is not declared complete.",false)}
 if !in.CutKnown {add("unknown_vector_cut","cut_known","The candidate recovery vector is not fully known.",false)}
 if len(in.Cuts)==0 {add("empty_cut_vector","cuts","At least one stream coordinate is required.",false)}
 for stream,c:=range in.Cuts {
  if stream=="" {add("empty_stream_id",stream,"Stream identity must be non-empty.",false)}
  if !c.Known {add("unknown_stream_coordinate",stream,"Stream epoch or exclusive offset is unknown.",false);continue}
  if c.Epoch=="" {add("unknown_stream_epoch",stream,"A known stream coordinate must bind an epoch/incarnation.",false)}
  if c.StartInclusive>c.EndExclusive {add("invalid_stream_range",stream,"Inclusive start exceeds exclusive end.",true)}
 }
 nodeByID:=make(map[string]Node,len(in.Nodes))
 included,statusKnown:=map[string]bool{},map[string]bool{}
 positions:=map[string]map[uint64]string{}
 groups:=map[string][]string{}
 for _,n:=range in.Nodes {
  r.Counts.Nodes++
  if n.ID=="" {add("empty_node_id","","Node IDs must be non-empty.",false);continue}
  if _,ok:=nodeByID[n.ID];ok {add("duplicate_node_id",n.ID,"Node IDs must be unique.",true);continue}
  nodeByID[n.ID]=n
  c,ok:=in.Cuts[n.StreamID]
  if !ok {add("missing_stream_coordinate",n.StreamID,"A graph node references a stream absent from the recovery vector.",false);continue}
  if !c.Known||c.Epoch=="" {continue}
  if n.StreamEpoch=="" {add("unknown_node_epoch",n.ID,"Node does not bind a source stream epoch.",false);continue}
  if n.StreamEpoch!=c.Epoch {add("stream_epoch_mismatch",n.ID,"Node epoch does not match the stream incarnation in the candidate cut.",true);continue}
  statusKnown[n.ID]=true
  included[n.ID]=n.Position>=c.StartInclusive&&n.Position<c.EndExclusive
  key:=n.StreamID+"\x00"+n.StreamEpoch
  if positions[key]==nil {positions[key]=map[uint64]string{}}
  if prior,ok:=positions[key][n.Position];ok {add("duplicate_stream_position",fmt.Sprintf("%s:%d",n.StreamID,n.Position),"Two distinct nodes claim one stream position: "+prior+" and "+n.ID,true)} else {positions[key][n.Position]=n.ID}
  if n.AtomicGroup!="" {groups[n.AtomicGroup]=append(groups[n.AtomicGroup],n.ID)}
 }
 r.Counts.Edges=len(in.Edges)
 adjacency:=map[string][]string{}
 indegree:=map[string]int{}
 edgeSeen:=map[string]bool{}
 for _,e:=range in.Edges {
  if e.Predecessor==""||e.Successor=="" {add("invalid_causal_edge",e.Predecessor+"->"+e.Successor,"Causal edge endpoints must be non-empty.",false);continue}
  if _,ok:=nodeByID[e.Predecessor];!ok {add("dangling_predecessor",e.Predecessor,"Causal edge predecessor is absent from the graph.",false);continue}
  if _,ok:=nodeByID[e.Successor];!ok {add("dangling_successor",e.Successor,"Causal edge successor is absent from the graph.",false);continue}
  key:=e.Predecessor+"\x00"+e.Successor+"\x00"+e.Kind
  if edgeSeen[key] {add("duplicate_causal_edge",e.Predecessor+"->"+e.Successor,"Duplicate causal dependency edge.",true);continue}
  edgeSeen[key]=true
  if e.Required {adjacency[e.Predecessor]=append(adjacency[e.Predecessor],e.Successor);indegree[e.Successor]++}
 }
 // Kahn's algorithm checks required-edge acyclicity in O(V+E).
 queue:=make([]string,0,len(nodeByID))
 for id:=range nodeByID {if indegree[id]==0{queue=append(queue,id)}}
 visited:=0
 for len(queue)>0 {id:=queue[0];queue=queue[1:];visited++;for _,to:=range adjacency[id]{indegree[to]--;if indegree[to]==0{queue=append(queue,to)}}}
 if visited<len(nodeByID) {add("causal_cycle","edges","Required dependency graph contains a directed cycle.",true)}
 baseSatisfied:=map[string]bool{}
 for _,e:=range in.Edges {
  if !e.Required {continue}
  if !statusKnown[e.Predecessor]||!statusKnown[e.Successor] {add("causal_edge_status_unknown",e.Predecessor+"->"+e.Successor,"Cannot determine closure because one endpoint has no comparable coordinate.",false);continue}
  if included[e.Successor]&&!included[e.Predecessor] {
   pred:=nodeByID[e.Predecessor];c,ok:=in.Cuts[pred.StreamID]
   predInBase:=ok&&c.Known&&c.Epoch==pred.StreamEpoch&&pred.Position<c.StartInclusive
   if e.SatisfiedByBase&&predInBase {baseSatisfied[e.Predecessor]=true;continue}
   if e.SatisfiedByBase&&!predInBase {add("invalid_base_boundary_proof",e.Predecessor+"->"+e.Successor,"Base-snapshot proof does not place the predecessor before the candidate range.",true)
   } else {add("causal_cut_not_downward_closed",e.Predecessor+"->"+e.Successor,"Included successor has an excluded required predecessor.",true)}
  }
 }
 for group,ids:=range groups {
  r.Counts.AtomicGroups++
  anyIn,anyOut,anyUnknown:=false,false,false
  for _,id:=range ids {if !statusKnown[id]{anyUnknown=true}else if included[id]||baseSatisfied[id]{anyIn=true}else{anyOut=true}}
  if anyUnknown {add("atomic_group_status_unknown",group,"One or more atomic-group members have unknown cut membership.",false)
  } else if anyIn&&anyOut {add("atomic_group_fractured",group,"Candidate vector includes only part of an atomic transaction group.",true)}
 }
 for id:=range nodeByID {if !statusKnown[id]{continue};if included[id]{r.IncludedNodeIDs=append(r.IncludedNodeIDs,id)}else{r.ExcludedNodeIDs=append(r.ExcludedNodeIDs,id)}}
 sort.Strings(r.IncludedNodeIDs);sort.Strings(r.ExcludedNodeIDs)
 r.Counts.Included=len(r.IncludedNodeIDs);r.Counts.Excluded=len(r.ExcludedNodeIDs)
 sort.Slice(r.Findings,func(i,j int)bool{a,b:=r.Findings[i],r.Findings[j];if a.Code!=b.Code{return a.Code<b.Code};if a.Subject!=b.Subject{return a.Subject<b.Subject};return a.Detail<b.Detail})
 if blocked {r.Disposition=Blocked}else if unknown{r.Disposition=Indeterminate}
 r.Digest=digest(in,r)
 return r
}

// digest is a versioned, domain-separated, length-prefixed binary encoding.
 // It is deterministic for this contract, but is neither JCS nor a signature.
 type digestEncoder struct { h hash.Hash; tmp [32]byte }
 func (d *digestEncoder) str(s string) {
  b:=strconv.AppendInt(d.tmp[:0],int64(len(s)),10); b=append(b,':')
  _,_=d.h.Write(b); _,_=io.WriteString(d.h,s)
 }
 func (d *digestEncoder) bool(v bool) { if v {d.tmp[0]=1} else {d.tmp[0]=0}; _,_=d.h.Write(d.tmp[:1]) }
 func (d *digestEncoder) u64(v uint64) { binary.BigEndian.PutUint64(d.tmp[:8],v); _,_=d.h.Write(d.tmp[:8]) }
 func (d *digestEncoder) i64(v int64) { d.u64(uint64(v)) }

 func digest(in Input,r Result) string {
  h:=sha256.New(); d:=digestEncoder{h:h}
  d.str("MON-056-RESULT-v1"); d.str(in.Version); d.bool(in.GraphComplete); d.bool(in.CutKnown)
  keys:=make([]string,0,len(in.Cuts)); for k:=range in.Cuts {keys=append(keys,k)}; sort.Strings(keys)
  for _,k:=range keys {c:=in.Cuts[k];d.str(k);d.str(c.Epoch);d.u64(c.StartInclusive);d.u64(c.EndExclusive);d.bool(c.Known)}
  nodes:=append([]Node(nil),in.Nodes...)
  sort.Slice(nodes,func(i,j int)bool{
   a,b:=nodes[i],nodes[j]
   if a.ID!=b.ID{return a.ID<b.ID};if a.StreamID!=b.StreamID{return a.StreamID<b.StreamID}
   if a.StreamEpoch!=b.StreamEpoch{return a.StreamEpoch<b.StreamEpoch};if a.Position!=b.Position{return a.Position<b.Position}
   if a.AtomicGroup!=b.AtomicGroup{return a.AtomicGroup<b.AtomicGroup};if a.Kind!=b.Kind{return a.Kind<b.Kind}
   return a.TimestampUnixNanos<b.TimestampUnixNanos
  })
  for _,n:=range nodes {d.str(n.ID);d.str(n.StreamID);d.str(n.StreamEpoch);d.u64(n.Position);d.str(n.AtomicGroup);d.str(n.Kind);d.i64(n.TimestampUnixNanos)}
  edges:=append([]Edge(nil),in.Edges...)
  sort.Slice(edges,func(i,j int)bool{
   a,b:=edges[i],edges[j]
   if a.Predecessor!=b.Predecessor{return a.Predecessor<b.Predecessor};if a.Successor!=b.Successor{return a.Successor<b.Successor}
   if a.Kind!=b.Kind{return a.Kind<b.Kind};if a.Required!=b.Required{return !a.Required&&b.Required}
   return !a.SatisfiedByBase&&b.SatisfiedByBase
  })
  for _,e:=range edges {d.str(e.Predecessor);d.str(e.Successor);d.str(e.Kind);d.bool(e.Required);d.bool(e.SatisfiedByBase)}
  d.str(string(r.Disposition));for _,f:=range r.Findings {d.str(f.Code);d.str(f.Subject);d.str(f.Detail)}
  return hex.EncodeToString(h.Sum(nil))
}
