package bundle

import "testing"

func fixture()Input{
 c:=Claim{ID:"claim-1",TargetID:"prod-db-cluster",ScopeDigest:"sha256:scope-1",CutDigest:"sha256:cut-1"}
 proofs:=[]Proof{}
 for _,role:=range []string{"inventory","semantic","causal","custody","temporal","dependency"}{proofs=append(proofs,Proof{Role:role,ClaimID:c.ID,TargetID:c.TargetID,ScopeDigest:c.ScopeDigest,CutDigest:c.CutDigest,ContractVersion:"v1",Digest:"sha256:"+role,Status:ProofQualified,ExpiresAtUnix:2000})}
 return Input{Version:ContractVersion,Claim:c,RequiredRoles:[]string{"inventory","semantic","causal","custody","temporal","dependency"},OptionalRoles:[]string{"performance"},Proofs:proofs,EvaluationTimeUnix:1000}
}
func has(r Result,code string)bool{for _,f:=range r.Findings{if f.Code==code{return true}};return false}
func assert(t *testing.T,in Input,want Disposition,code string){t.Helper();r:=Evaluate(in);if r.Disposition!=want{t.Fatalf("got %s want %s findings=%+v",r.Disposition,want,r.Findings)};if code!=""&&!has(r,code){t.Fatalf("missing %s: %+v",code,r.Findings)}}

func TestAllRequiredProofRolesQualify(t *testing.T){r:=Evaluate(fixture());if r.Disposition!=Qualified{t.Fatalf("%+v",r)};if r.MinimumExpiresAtUnix!=2000{t.Fatalf("lease=%d",r.MinimumExpiresAtUnix)};if r.ProductionUsePermitted{t.Fatal("compiler must never grant production authority")}}
func TestMissingRequiredRoleIndeterminate(t *testing.T){in:=fixture();in.Proofs=in.Proofs[:5];assert(t,in,Indeterminate,"missing_required_proof")}
func TestOptionalRoleCannotSubstituteForRequired(t *testing.T){in:=fixture();in.Proofs=in.Proofs[:5];in.Proofs=append(in.Proofs,Proof{Role:"performance",ClaimID:in.Claim.ID,TargetID:in.Claim.TargetID,ScopeDigest:in.Claim.ScopeDigest,CutDigest:in.Claim.CutDigest,ContractVersion:"v1",Digest:"sha256:performance",Status:ProofQualified,ExpiresAtUnix:2000});assert(t,in,Indeterminate,"missing_required_proof")}
func TestUnknownExtraRoleBlocks(t *testing.T){in:=fixture();p:=in.Proofs[0];p.Role="semantic-ish";in.Proofs=append(in.Proofs,p);assert(t,in,Indeterminate,"unexpected_proof_role")}
func TestTargetScopeCutBindingMismatchBlocks(t *testing.T){in:=fixture();in.Proofs[0].TargetID="staging-db";assert(t,in,Blocked,"proof_binding_mismatch")}
func TestRequiredBlockedProofBlocks(t *testing.T){in:=fixture();in.Proofs[0].Status=ProofBlocked;assert(t,in,Blocked,"required_proof_blocked")}
func TestRequiredIndeterminateProofIndeterminate(t *testing.T){in:=fixture();in.Proofs[0].Status=ProofIndeterminate;assert(t,in,Indeterminate,"required_proof_indeterminate")}
func TestExpiredRequiredProofBlocks(t *testing.T){in:=fixture();in.Proofs[0].ExpiresAtUnix=1000;assert(t,in,Blocked,"required_proof_expired")}
func TestUnknownExpiryIndeterminate(t *testing.T){in:=fixture();in.Proofs[0].ExpiresAtUnix=0;assert(t,in,Indeterminate,"required_proof_expiry_unknown")}
func TestLeaseIsMinimumRequiredExpiry(t *testing.T){in:=fixture();in.Proofs[0].ExpiresAtUnix=1500;in.Proofs[len(in.Proofs)-1].ExpiresAtUnix=1900;r:=Evaluate(in);if r.MinimumExpiresAtUnix!=1500{t.Fatalf("lease=%d",r.MinimumExpiresAtUnix)}}
func TestIncompleteBundleDoesNotExposePartialLease(t *testing.T){in:=fixture();in.Proofs=in.Proofs[:5];r:=Evaluate(in);if r.MinimumExpiresAtUnix!=0{t.Fatalf("partial lease leaked: %d",r.MinimumExpiresAtUnix)}}
func TestDuplicateRoleBlocks(t *testing.T){in:=fixture();in.Proofs=append(in.Proofs,in.Proofs[0]);assert(t,in,Blocked,"duplicate_proof_role")}
func TestNoRequiredRolesCannotQualify(t *testing.T){in:=fixture();in.RequiredRoles=nil;in.OptionalRoles=nil;in.Proofs=nil;assert(t,in,Indeterminate,"no_required_roles")}
func TestAllIndeterminateCannotPass(t *testing.T){in:=fixture();for i:=range in.Proofs{in.Proofs[i].Status=ProofIndeterminate};assert(t,in,Indeterminate,"required_proof_indeterminate")}
func TestNoProofDigestCannotQualify(t *testing.T){in:=fixture();in.Proofs[0].Digest="";assert(t,in,Indeterminate,"missing_proof_identity")}
func TestUnknownProofStatusIsIndeterminate(t *testing.T){in:=fixture();in.Proofs[0].Status="maybe";assert(t,in,Indeterminate,"unknown_proof_disposition")}
func TestProofOrderDoesNotChangeDigest(t *testing.T){in:=fixture();a:=Evaluate(in);in.Proofs[0],in.Proofs[5]=in.Proofs[5],in.Proofs[0];in.RequiredRoles[0],in.RequiredRoles[5]=in.RequiredRoles[5],in.RequiredRoles[0];b:=Evaluate(in);if a.Digest!=b.Digest{t.Fatalf("digest changed %s != %s",a.Digest,b.Digest)}}

func TestRoleResultsReflectSubproofDisposition(t *testing.T) {
 in:=fixture()
 r:=Evaluate(in)
 if r.Disposition!=Qualified { t.Fatalf("%+v",r) }
 for _,role:=range r.Roles { if role.Required && role.Disposition!=Qualified { t.Fatalf("role %s is %s",role.Role,role.Disposition) } }
 in.Proofs[0].Status=ProofBlocked
 r=Evaluate(in)
 for _,role:=range r.Roles { if role.Role=="inventory" && role.Disposition!=Blocked { t.Fatalf("role %s is %s",role.Role,role.Disposition) } }
}

func TestBlockedBundleDoesNotExposeLease(t *testing.T) {
 in:=fixture(); in.Proofs[0].Status=ProofBlocked
 r:=Evaluate(in)
 if r.MinimumExpiresAtUnix!=0 { t.Fatalf("lease on blocked claim: %d",r.MinimumExpiresAtUnix) }
}
