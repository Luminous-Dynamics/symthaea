package bundle
import("encoding/json";"os";"testing")
func TestFrozenScenarioManifest(t *testing.T){
 b,e:=os.ReadFile("../fixtures/SCENARIOS-v0.1.json");if e!=nil{t.Fatal(e)}
 var m struct{Cases []struct{ID string `json:"id"`;Mutation string `json:"mutation"`;Want Disposition `json:"expected_disposition"`;Finding string `json:"expected_finding"`}`json:"cases"`};if e=json.Unmarshal(b,&m);e!=nil{t.Fatal(e)}
 for _,tc:=range m.Cases{t.Run(tc.ID,func(t *testing.T){in:=fixture();switch tc.Mutation{
 case "none":
 case "omit-inventory":in.Proofs=in.Proofs[1:]
 case "optional-substitution":in.Proofs=in.Proofs[1:];in.Proofs=append(in.Proofs,Proof{Role:"performance",ClaimID:in.Claim.ID,TargetID:in.Claim.TargetID,ScopeDigest:in.Claim.ScopeDigest,CutDigest:in.Claim.CutDigest,ContractVersion:"v1",Digest:"sha256:optional",Status:ProofQualified,ExpiresAtUnix:2000})
 case "wrong-target":in.Proofs[0].TargetID="other"
 case "duplicate-role":in.Proofs=append(in.Proofs,in.Proofs[0])
 case "expired":in.Proofs[0].ExpiresAtUnix=in.EvaluationTimeUnix
 case "unknown-expiry":in.Proofs[0].ExpiresAtUnix=0
 case "blocked-semantic":in.Proofs[1].Status=ProofBlocked
 case "indeterminate-causal":in.Proofs[2].Status=ProofIndeterminate
 case "unexpected-role":p:=in.Proofs[0];p.Role="rogue";in.Proofs=append(in.Proofs,p)
 case "unknown-disposition":in.Proofs[0].Status="maybe"
 case "no-required-roles":in.RequiredRoles=nil;in.OptionalRoles=nil;in.Proofs=nil
 default:t.Fatalf("unknown mutation %q",tc.Mutation)
 };r:=Evaluate(in);if r.Disposition!=tc.Want{t.Fatalf("got %s want %s findings=%+v",r.Disposition,tc.Want,r.Findings)};if tc.Finding!=""&&!has(r,tc.Finding){t.Fatalf("missing %s: %+v",tc.Finding,r.Findings)}})}
}
