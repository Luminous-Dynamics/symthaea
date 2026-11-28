// Package bundle composes independently evaluated recovery proof roles.
// It does not verify source authenticity, signatures, revocation or production authority.
package bundle

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"sort"
)

const ContractVersion = "MON-057-v0.1"

type Disposition string
const (
	Qualified Disposition = "qualified"
	Blocked Disposition = "blocked"
	Indeterminate Disposition = "indeterminate"
)

type Claim struct {
	ID string `json:"id"`
	TargetID string `json:"target_id"`
	ScopeDigest string `json:"scope_digest"`
	CutDigest string `json:"cut_digest"`
}
type ProofStatus string
const (
	ProofQualified ProofStatus = "qualified"
	ProofBlocked ProofStatus = "blocked"
	ProofIndeterminate ProofStatus = "indeterminate"
)
type Proof struct {
	Role string `json:"role"`
	ClaimID string `json:"claim_id"`
	TargetID string `json:"target_id"`
	ScopeDigest string `json:"scope_digest"`
	CutDigest string `json:"cut_digest"`
	ContractVersion string `json:"contract_version"`
	Digest string `json:"digest"`
	Status ProofStatus `json:"status"`
	ExpiresAtUnix int64 `json:"expires_at_unix"`
}
type Input struct {
	Version string `json:"version"`
	Claim Claim `json:"claim"`
	RequiredRoles []string `json:"required_roles"`
	OptionalRoles []string `json:"optional_roles"`
	Proofs []Proof `json:"proofs"`
	EvaluationTimeUnix int64 `json:"evaluation_time_unix"`
}
type Finding struct {
	Code string `json:"code"`
	Subject string `json:"subject,omitempty"`
	Detail string `json:"detail"`
}
type RoleResult struct {
	Role string `json:"role"`
	Required bool `json:"required"`
	Disposition Disposition `json:"disposition"`
	ProofDigest string `json:"proof_digest,omitempty"`
	ExpiresAtUnix int64 `json:"expires_at_unix,omitempty"`
	Findings []string `json:"findings"`
}
type Result struct {
	Version string `json:"version"`
	ClaimID string `json:"claim_id"`
	Disposition Disposition `json:"disposition"`
	MinimumExpiresAtUnix int64 `json:"minimum_expires_at_unix,omitempty"`
	MissingRequiredRoles []string `json:"missing_required_roles"`
	UnexpectedRoles []string `json:"unexpected_roles"`
	Roles []RoleResult `json:"roles"`
	Findings []Finding `json:"findings"`
	ProductionUsePermitted bool `json:"production_use_permitted"`
	Digest string `json:"digest"`
}

func Evaluate(in Input) Result {
	r:=Result{Version:ContractVersion,ClaimID:in.Claim.ID,Disposition:Qualified,MissingRequiredRoles:[]string{},UnexpectedRoles:[]string{},Roles:[]RoleResult{},Findings:[]Finding{},ProductionUsePermitted:false}
	blocked,unknown:=false,false
	add:=func(code,subject,detail string,definite bool){r.Findings=append(r.Findings,Finding{code,subject,detail});if definite{blocked=true}else{unknown=true}}
	if in.Version!=ContractVersion{add("contract_version_mismatch","version","Unsupported proof-bundle contract version.",false)}
	if in.Claim.ID==""||in.Claim.TargetID==""||in.Claim.ScopeDigest==""||in.Claim.CutDigest==""{add("incomplete_claim_binding","claim","Claim ID, target, scope digest and cut digest are all mandatory.",false)}
	if in.EvaluationTimeUnix<=0{add("unknown_evaluation_time","evaluation_time_unix","A positive evaluation time is required for expiry checks.",false)}
	if len(in.RequiredRoles)==0{add("no_required_roles","required_roles","At least one mandatory proof role must be declared.",false)}

	required:=map[string]bool{};optional:=map[string]bool{}
	for _,role:=range in.RequiredRoles{
		if role==""{add("empty_required_role",role,"Required role names must be non-empty.",false);continue}
		if required[role]{add("duplicate_required_role",role,"Required proof roles must be unique.",true)}
		required[role]=true
	}
	for _,role:=range in.OptionalRoles{
		if role==""{add("empty_optional_role",role,"Optional role names must be non-empty.",false);continue}
		if required[role]{add("role_required_optional_overlap",role,"A role cannot be both required and optional.",true)}
		if optional[role]{add("duplicate_optional_role",role,"Optional proof roles must be unique.",true)}
		optional[role]=true
	}

	proofsByRole:=map[string]Proof{}
	counts:=map[string]int{}
	for _,p:=range in.Proofs{
		counts[p.Role]++
		if p.Role==""{add("empty_proof_role","","A proof must declare a role.",false);continue}
		if !required[p.Role]&&!optional[p.Role]{
			r.UnexpectedRoles=append(r.UnexpectedRoles,p.Role)
			add("unexpected_proof_role",p.Role,"Proof role is neither a required nor explicitly optional role.",false)
		}
		if counts[p.Role]>1{add("duplicate_proof_role",p.Role,"Exactly one proof per declared role is permitted.",true)}
		proofsByRole[p.Role]=p
		if p.ClaimID!=in.Claim.ID||p.TargetID!=in.Claim.TargetID||p.ScopeDigest!=in.Claim.ScopeDigest||p.CutDigest!=in.Claim.CutDigest{
			add("proof_binding_mismatch",p.Role,"Sub-proof is not bound to the exact claim, target, scope and recovery cut.",true)
		}
		if p.ContractVersion==""||p.Digest==""{add("missing_proof_identity",p.Role,"Sub-proof contract version and opaque evidence digest are mandatory.",false)}
		if p.Status!=ProofQualified&&p.Status!=ProofBlocked&&p.Status!=ProofIndeterminate{add("unknown_proof_disposition",p.Role,"Sub-proof disposition is not recognized.",false)}
	}
	for role:=range required{
		if counts[role]==0{r.MissingRequiredRoles=append(r.MissingRequiredRoles,role);add("missing_required_proof",role,"A mandatory proof role is absent.",false)}
	}
	sort.Strings(r.MissingRequiredRoles);sort.Strings(r.UnexpectedRoles)
	roles:=make([]string,0,len(required)+len(optional))
	for role:=range required{roles=append(roles,role)}
	for role:=range optional{roles=append(roles,role)}
	sort.Strings(roles)

	minExpiry:=int64(0)
	leaseComplete:=true
	for _,role:=range roles{
		isRequired:=required[role]
		rr:=RoleResult{Role:role,Required:isRequired,Disposition:Indeterminate,Findings:[]string{}}
		p,exists:=proofsByRole[role]
		if !exists{
			if isRequired{leaseComplete=false}
			rr.Findings=append(rr.Findings,"proof_absent")
			r.Roles=append(r.Roles,rr)
			continue
		}
		rr.ProofDigest=p.Digest;rr.ExpiresAtUnix=p.ExpiresAtUnix
		switch p.Status { case ProofQualified: rr.Disposition=Qualified; case ProofBlocked: rr.Disposition=Blocked; case ProofIndeterminate: rr.Disposition=Indeterminate; default: rr.Disposition=Indeterminate }
		if p.ContractVersion==""||p.Digest==""{
			rr.Disposition=Indeterminate;rr.Findings=append(rr.Findings,"missing_proof_identity")
			if isRequired{leaseComplete=false}
		}
		switch p.Status{
		case ProofBlocked:
			rr.Disposition=Blocked
			if isRequired{leaseComplete=false;add("required_proof_blocked",role,"A required sub-proof is blocked.",true)}
		case ProofIndeterminate:
			rr.Disposition=Indeterminate
			if isRequired{leaseComplete=false;add("required_proof_indeterminate",role,"A required sub-proof is indeterminate.",false)}
		case ProofQualified:
			if isRequired{
				if p.ExpiresAtUnix<=0{
					leaseComplete=false;rr.Disposition=Indeterminate;rr.Findings=append(rr.Findings,"unknown_expiry")
					add("required_proof_expiry_unknown",role,"A qualified required proof has no known expiry.",false)
				}else if in.EvaluationTimeUnix>=p.ExpiresAtUnix{
					leaseComplete=false;rr.Disposition=Blocked;rr.Findings=append(rr.Findings,"expired")
					add("required_proof_expired",role,"A required proof has expired at evaluation time.",true)
				}else if minExpiry==0||p.ExpiresAtUnix<minExpiry{minExpiry=p.ExpiresAtUnix}
			}
		default:
			rr.Disposition=Indeterminate
			if isRequired{leaseComplete=false}
		}
		r.Roles=append(r.Roles,rr)
	}
	if leaseComplete&&minExpiry>0&&!blocked&&!unknown{r.MinimumExpiresAtUnix=minExpiry}
	sort.Slice(r.Roles,func(i,j int)bool{return r.Roles[i].Role<r.Roles[j].Role})
	sort.Slice(r.Findings,func(i,j int)bool{a,b:=r.Findings[i],r.Findings[j];if a.Code!=b.Code{return a.Code<b.Code};if a.Subject!=b.Subject{return a.Subject<b.Subject};return a.Detail<b.Detail})
	if blocked{r.Disposition=Blocked}else if unknown{r.Disposition=Indeterminate}
	r.Digest=digest(in,r)
	return r
}

func digest(in Input,r Result)string{
	roles:=func(v []string)[]string{out:=append([]string(nil),v...);sort.Strings(out);return out}
	proofs:=append([]Proof(nil),in.Proofs...)
	sort.Slice(proofs,func(i,j int)bool{
		a,b:=proofs[i],proofs[j]
		if a.Role!=b.Role{return a.Role<b.Role};if a.Digest!=b.Digest{return a.Digest<b.Digest}
		if a.ClaimID!=b.ClaimID{return a.ClaimID<b.ClaimID};if a.TargetID!=b.TargetID{return a.TargetID<b.TargetID}
		if a.ScopeDigest!=b.ScopeDigest{return a.ScopeDigest<b.ScopeDigest};if a.CutDigest!=b.CutDigest{return a.CutDigest<b.CutDigest}
		if a.ContractVersion!=b.ContractVersion{return a.ContractVersion<b.ContractVersion};if a.Status!=b.Status{return a.Status<b.Status}
		return a.ExpiresAtUnix<b.ExpiresAtUnix
	})
	canonical:=struct{Version string `json:"version"`;Claim Claim `json:"claim"`;Required []string `json:"required"`;Optional []string `json:"optional"`;Proofs []Proof `json:"proofs"`;Now int64 `json:"now"`;Disposition Disposition `json:"disposition"`;Expiry int64 `json:"expiry"`;Findings []Finding `json:"findings"`}{in.Version,in.Claim,roles(in.RequiredRoles),roles(in.OptionalRoles),proofs,in.EvaluationTimeUnix,r.Disposition,r.MinimumExpiresAtUnix,r.Findings}
	b,err:=json.Marshal(canonical);if err!=nil{return ""}
	sum:=sha256.Sum256(append([]byte("MON-057-PROOF-BUNDLE-DIGEST-v1:"),b...))
	return hex.EncodeToString(sum[:])
}

func (r Result) String()string{return fmt.Sprintf("claim=%s disposition=%s roles=%d expiry=%d",r.ClaimID,r.Disposition,len(r.Roles),r.MinimumExpiresAtUnix)}
