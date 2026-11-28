package cut

import("encoding/json";"os";"testing")

func fixture()Input{return Input{Version:ContractVersion,GraphComplete:true,CutKnown:true,Cuts:map[string]StreamCut{
 "pg:timeline-4":{Epoch:"timeline-4",StartInclusive:0,EndExclusive:110,Known:true},
 "kafka:orders-3:0":{Epoch:"topic-epoch-9",StartInclusive:0,EndExclusive:51,Known:true},
},Nodes:[]Node{
 {ID:"db-commit-1",StreamID:"pg:timeline-4",StreamEpoch:"timeline-4",Position:100,AtomicGroup:"tx-1",Kind:"postgres-commit"},
 {ID:"outbox-1",StreamID:"pg:timeline-4",StreamEpoch:"timeline-4",Position:101,AtomicGroup:"tx-1",Kind:"outbox-row"},
 {ID:"cdc-1",StreamID:"kafka:orders-3:0",StreamEpoch:"topic-epoch-9",Position:50,AtomicGroup:"tx-1",Kind:"cdc-record"},
},Edges:[]Edge{
 {Predecessor:"db-commit-1",Successor:"outbox-1",Kind:"same-db-transaction",Required:true},
 {Predecessor:"outbox-1",Successor:"cdc-1",Kind:"cdc-publication",Required:true},
}}}
func has(r Result,code string)bool{for _,f:=range r.Findings{if f.Code==code{return true}};return false}
func assert(t *testing.T,in Input,want Disposition,code string){t.Helper();r:=Evaluate(in);if r.Disposition!=want{t.Fatalf("got %s want %s findings=%+v",r.Disposition,want,r.Findings)};if code!=""&&!has(r,code){t.Fatalf("missing %s: %+v",code,r.Findings)}}

func TestPositiveCausalVectorCut(t *testing.T){r:=Evaluate(fixture());if r.Disposition!=Qualified{t.Fatalf("%+v",r)};if r.Counts.Included!=3{t.Fatalf("counts=%+v",r.Counts)}}
func TestIncludedChildWithOmittedPredecessorBlocks(t *testing.T){in:=fixture();c:=in.Cuts["pg:timeline-4"];c.EndExclusive=101;in.Cuts["pg:timeline-4"]=c;assert(t,in,Blocked,"causal_cut_not_downward_closed")}
func TestAtomicGroupCannotBeFractured(t *testing.T){in:=fixture();c:=in.Cuts["kafka:orders-3:0"];c.EndExclusive=50;in.Cuts["kafka:orders-3:0"]=c;assert(t,in,Blocked,"atomic_group_fractured")}
func TestUnknownCoordinateIsIndeterminate(t *testing.T){in:=fixture();c:=in.Cuts["kafka:orders-3:0"];c.Known=false;in.Cuts["kafka:orders-3:0"]=c;assert(t,in,Indeterminate,"unknown_stream_coordinate")}
func TestWrongTopicEpochBlocks(t *testing.T){in:=fixture();in.Nodes[2].StreamEpoch="old-topic-epoch";assert(t,in,Blocked,"stream_epoch_mismatch")}
func TestMissingStreamCoordinateIndeterminate(t *testing.T){in:=fixture();delete(in.Cuts,"kafka:orders-3:0");assert(t,in,Indeterminate,"missing_stream_coordinate")}
func TestCausalCycleBlocks(t *testing.T){in:=fixture();in.Edges=append(in.Edges,Edge{Predecessor:"cdc-1",Successor:"db-commit-1",Kind:"cycle",Required:true});assert(t,in,Blocked,"causal_cycle")}
func TestDanglingRequiredDependencyIndeterminate(t *testing.T){in:=fixture();in.Edges=append(in.Edges,Edge{Predecessor:"missing",Successor:"cdc-1",Kind:"lost-lineage",Required:true});assert(t,in,Indeterminate,"dangling_predecessor")}
func TestDuplicateStreamPositionBlocks(t *testing.T){in:=fixture();in.Nodes=append(in.Nodes,Node{ID:"db-other",StreamID:"pg:timeline-4",StreamEpoch:"timeline-4",Position:100,Kind:"different-commit"});assert(t,in,Blocked,"duplicate_stream_position")}
func TestGraphCompletenessRequired(t *testing.T){in:=fixture();in.GraphComplete=false;assert(t,in,Indeterminate,"causal_graph_incomplete")}
func TestUnknownCutRequired(t *testing.T){in:=fixture();in.CutKnown=false;assert(t,in,Indeterminate,"unknown_vector_cut")}
func TestUnknownCannotHideKnownCausalViolation(t *testing.T){in:=fixture();in.CutKnown=false;c:=in.Cuts["pg:timeline-4"];c.EndExclusive=101;in.Cuts["pg:timeline-4"]=c;assert(t,in,Blocked,"causal_cut_not_downward_closed")}
func TestWallClockNeverEstablishesCausality(t *testing.T){in:=fixture();in.Nodes[0].TimestampUnixNanos=900;in.Nodes[1].TimestampUnixNanos=100;in.Nodes[2].TimestampUnixNanos=-500;if r:=Evaluate(in);r.Disposition!=Qualified{t.Fatalf("timestamps overrode happens-before: %+v",r.Findings)}}
func TestBaseSnapshotCanSatisfyPredecessor(t *testing.T){in:=fixture();c:=in.Cuts["pg:timeline-4"];c.StartInclusive=101;in.Cuts["pg:timeline-4"]=c;in.Edges[0].SatisfiedByBase=true;if r:=Evaluate(in);r.Disposition!=Qualified{t.Fatalf("base proof rejected: %+v",r.Findings)}}
func TestInvalidBaseSnapshotProofBlocks(t *testing.T){in:=fixture();c:=in.Cuts["pg:timeline-4"];c.EndExclusive=101;in.Cuts["pg:timeline-4"]=c;in.Edges[1].SatisfiedByBase=true;assert(t,in,Blocked,"invalid_base_boundary_proof")}
func TestBaseFixtureJSON(t *testing.T){b,e:=os.ReadFile("../fixtures/BASE-CAUSAL-CUT-v0.1.json");if e!=nil{t.Fatal(e)};var in Input;if e=json.Unmarshal(b,&in);e!=nil{t.Fatal(e)};if r:=Evaluate(in);r.Disposition!=Qualified{t.Fatalf("fixture did not qualify: %+v",r.Findings)}}
func TestSliceOrderingDoesNotChangeDigest(t *testing.T){in:=fixture();a:=Evaluate(in);in.Nodes[0],in.Nodes[2]=in.Nodes[2],in.Nodes[0];in.Edges[0],in.Edges[1]=in.Edges[1],in.Edges[0];b:=Evaluate(in);if a.Digest!=b.Digest{t.Fatalf("input ordering changed digest: %s != %s",a.Digest,b.Digest)}}

func TestFrozenScenarioManifest(t *testing.T){
 b,e:=os.ReadFile("../fixtures/SCENARIOS-v0.1.json");if e!=nil{t.Fatal(e)}
 var m struct{Cases []struct{ID string `json:"id"`;Mutation string `json:"mutation"`;Want Disposition `json:"expected_disposition"`;Finding string `json:"expected_finding"`} `json:"cases"`}
 if e=json.Unmarshal(b,&m);e!=nil{t.Fatal(e)}
 for _,tc:=range m.Cases{t.Run(tc.ID,func(t *testing.T){in:=fixture();switch tc.Mutation{
 case "none":
 case "omit-db-predecessor":c:=in.Cuts["pg:timeline-4"];c.EndExclusive=101;in.Cuts["pg:timeline-4"]=c
 case "fracture-atomic-group":c:=in.Cuts["kafka:orders-3:0"];c.EndExclusive=50;in.Cuts["kafka:orders-3:0"]=c
 case "unknown-kafka-vector":c:=in.Cuts["kafka:orders-3:0"];c.Known=false;in.Cuts["kafka:orders-3:0"]=c
 case "topic-incarnation-mismatch":in.Nodes[2].StreamEpoch="previous-topic"
 case "omit-lineage-source":in.Edges=append(in.Edges[:1],in.Edges[2:]...);in.GraphComplete=false
 case "cycle":in.Edges=append(in.Edges,Edge{Predecessor:"cdc-1",Successor:"db-commit-1",Kind:"cycle",Required:true})
 case "clock-skew":in.Nodes[0].TimestampUnixNanos=900;in.Nodes[1].TimestampUnixNanos=100
 case "incomplete-graph":in.GraphComplete=false
 default:t.Fatalf("unknown mutation %q",tc.Mutation)
 };r:=Evaluate(in);if r.Disposition!=tc.Want{t.Fatalf("got %s want %s: %+v",r.Disposition,tc.Want,r.Findings)};if tc.Finding!=""&&!has(r,tc.Finding){t.Fatalf("missing %s: %+v",tc.Finding,r.Findings)}})}
}
