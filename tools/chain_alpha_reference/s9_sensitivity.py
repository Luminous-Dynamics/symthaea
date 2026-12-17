#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exact-decimal audit of the finite alternatives tabulated in Chain Theory Supplement S9.

The table's entries are model-convention variants, not all physically admissible
models. Comparison to measurement is descriptive and does not make a mutant a
competing physical theory. CODATA is an adjustment, not an independent fourth
experimental result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from decimal import Decimal, localcontext
from pathlib import Path

PRECISION = 90

@dataclass(frozen=True)
class Variant:
    variant_id: str
    name: str
    status: str
    coefficients: tuple[int, int, int, int] | None
    denominator: int | None
    author_reason: str

VARIANTS = (
    Variant("selected", "Computed convention: X at qutrit, Y at qubit, sqrt(k) weights", "selected", (79,48,42,3),31104,"Author's selected conventions."),
    Variant("ends_swapped", "Two ends swapped", "evaluated_alternative", (79,42,48,3),31104,"Excluded by the stated end rule."),
    Variant("both_qubit", "Both exchanges at the qubit end", "evaluated_alternative", (85,90,0,0),31104,"Excluded by the stated end rule."),
    Variant("both_qutrit", "Both exchanges at the qutrit end", "evaluated_alternative", (88,0,90,0),31104,"Excluded because the shared qutrit is one qudit; link exchange moves only the qubits."),
    Variant("reads_where_letters_sit", "Exchange of reads placed where the letters sit", "evaluated_alternative", (85,54,36,0),31104,"Excluded by the definition that a read acts at the end where it is taken."),
    Variant("qq_records_moved", "Qubit-qubit records counted as moved by link exchange", "evaluated_alternative", (79,48,36,9),31104,"Excluded because the records occupy the same two qubits after the exchange."),
    Variant("shared_qutrit_separate", "Copies of shared qutrit treated as separate qudits", "evaluated_alternative", (79,0,42,51),31104,"Excluded by the definition that a shared qudit is one qudit."),
    Variant("ignore_own_sign", "Survival without the record's own sign", "evaluated_alternative", (82,48,42,0),31104,"Excluded by the known-record definition; commutator records carry the order sign."),
    Variant("commutator_x_only", "Commutator records survive X only", "evaluated_alternative", (79,48,45,0),31104,"Excluded because link exchange moves them between the read qubits."),
    Variant("commutator_sums_and_differences", "Both sums and differences of commutators retained", "evaluated_alternative", (79,48,42,6),31104,"Excluded because sums have exchange sign +1, not the required order sign."),
    Variant("no_commutator", "No commutator records", "evaluated_alternative", (79,48,42,0),31104,"Excluded by the known-record definition."),
    Variant("born_k", "Born weights k instead of sqrt(k)", "evaluated_alternative", (319,0,0,0),31104,"Excluded by the stated two-point readout; k gives a four-point-style weighting."),
    Variant("count_read_ends", "Count read ends instead of units of charge", "evaluated_alternative", (158,96,82,3),31104,"Excluded as not a coupling per unit of the conserved count."),
    Variant("normalize_172", "Normalize by 172 records rather than N", "evaluated_alternative", (79,48,42,3),172,"Excluded as a coupling per record rather than per unit of conserved count."),
    Variant("no_weights", "No weights", "evaluated_alternative", (172,0,0,0),31104,"Excluded by the sqrt(d) factor when a record survives an exchange."),
    Variant("smallest_configuration", "Smallest readable configuration: two (2,2) reads at a shared qubit", "evaluated_alternative", (30,30,0,0),256,"Excluded because (2,2) carries no acting charge and the configuration has no unread link."),
    Variant("two_23_reads_shared_qubit", "Two (2,3) reads at a shared qubit with a (2,3) unread link", "not_evaluated", None,None,"Author marks not evaluated; same readout dimension, 174 records."),
    Variant("other_configurations", "Other configurations from the configuration table", "not_evaluated", None,None,"Author marks not evaluated; excluded by end rule, two-point definition, or no acting charge."),
)

MEASUREMENTS = (
    {"id":"electron_g2_2023", "name":"Electron anomalous magnetic moment (Fan et al. 2023)", "inverse_alpha":"137.035999166", "standard_uncertainty":"0.000000015", "kind":"direct_experimental_determination", "note":"Paper-cited direct determination."},
    {"id":"rubidium_recoil_2020", "name":"Rubidium recoil (Morel et al. 2020)", "inverse_alpha":"137.035999206", "standard_uncertainty":"0.000000011", "kind":"direct_experimental_determination", "note":"Paper-cited direct determination."},
    {"id":"cesium_recoil_2018", "name":"Cesium recoil (Parker et al. 2018)", "inverse_alpha":"137.035999046", "standard_uncertainty":"0.000000027", "kind":"direct_experimental_determination", "note":"Paper-cited direct determination; discrepant with selected candidate."},
    {"id":"codata_2022", "name":"CODATA 2022 adjustment", "inverse_alpha":"137.035999177", "standard_uncertainty":"0.000000021", "kind":"recommended_adjustment_not_independent_experiment", "note":"Adjustment using multiple inputs; do not count as an independent experiment alongside its constituents."},
)

def inverse_candidate(coefficients: tuple[int,int,int,int], denominator: int) -> Decimal:
    a,b,c,d=coefficients
    numerator=Decimal(a)+Decimal(b)*Decimal(2).sqrt()+Decimal(c)*Decimal(3).sqrt()+Decimal(d)*Decimal(6).sqrt()
    if numerator<=0:
        raise ValueError("radical numerator must be positive")
    return Decimal(denominator)/numerator

def pct_delta(value: Decimal, baseline: Decimal) -> Decimal:
    return Decimal(100)*(value/baseline-Decimal(1))

def build_report() -> dict:
    with localcontext() as ctx:
        ctx.prec=PRECISION
        selected=next(v for v in VARIANTS if v.variant_id=="selected")
        assert selected.coefficients and selected.denominator
        selected_inverse=inverse_candidate(selected.coefficients,selected.denominator)
        rows=[]
        for variant in VARIANTS:
            if variant.status=="not_evaluated":
                rows.append({
                    "variant_id":variant.variant_id,"name":variant.name,"status":variant.status,
                    "author_reason":variant.author_reason,"inverse_alpha_candidate":None,
                    "relative_delta_from_selected_percent":None,"measurement_residuals":None})
                continue
            assert variant.coefficients and variant.denominator
            inverse=inverse_candidate(variant.coefficients,variant.denominator)
            residuals=[]
            for measurement in MEASUREMENTS:
                measured=Decimal(measurement["inverse_alpha"])
                uncertainty=Decimal(measurement["standard_uncertainty"])
                residuals.append({
                    "measurement_id":measurement["id"],"kind":measurement["kind"],
                    "signed_difference":str(inverse-measured),
                    "standardized_residual_sigma":str((inverse-measured)/uncertainty)})
            rows.append({
                "variant_id":variant.variant_id,"name":variant.name,"status":variant.status,
                "author_reason":variant.author_reason,
                "radical_coefficients":{"rational":variant.coefficients[0],"sqrt2":variant.coefficients[1],
                    "sqrt3":variant.coefficients[2],"sqrt6":variant.coefficients[3]},
                "denominator":variant.denominator,"inverse_alpha_candidate":str(inverse),
                "relative_delta_from_selected_percent":str(pct_delta(inverse,selected_inverse)),
                "measurement_residuals":residuals})
        return {
            "suite":"CHAIN_ALPHA_SUPPLEMENT_S9_SENSITIVITY_AUDIT","version":"0.1.0",
            "source_snapshot":{"repository":"physical-superintelligence/chain-theory",
                "commit":"a28db8998bce5bd5ef11195c05f13c86cd9dac5c",
                "supplement_source":"papers/alpha/supplement.tex",
                "author_pdf":"https://github.com/physical-superintelligence/chain-theory/blob/a28db8998bce5bd5ef11195c05f13c86cd9dac5c/papers/alpha/alpha.pdf"},
            "selected_inverse_alpha":str(selected_inverse),"measurements":list(MEASUREMENTS),
            "variant_count":len(VARIANTS),
            "evaluated_variant_count":sum(v.status!="not_evaluated" for v in VARIANTS),
            "not_evaluated_variant_count":sum(v.status=="not_evaluated" for v in VARIANTS),
            "variants":rows,
            "interpretation":{
                "scope":"This audits only the finite alternatives printed in Supplement S9, not the full space of possible models or definitions.",
                "within_one_percent_of_selected":"A relative match to the selected candidate is not a match to measured alpha and is not evidence of empirical adequacy.",
                "sigma_residuals":"Residuals divide each alternative inverse value's difference from a paper-cited measurement central value by that input's quoted standard uncertainty. They are descriptive, not a joint likelihood or model probability.",
                "codata":"CODATA 2022 is an adjustment, not an independent experiment; do not count it as an additional independent observation alongside g-2 and recoil inputs.",
                "selection":"The audit does not establish whether the selected conventions were chosen before or after inspecting alpha; that requires a provenance/preregistration record beyond S9 itself.",
                "claim_ceiling":"Model sensitivity arithmetic only. Not a refutation or confirmation of Chain Theory, and not an allegation of misconduct."}}

def main() -> int:
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    report=build_report()
    payload=json.dumps(report,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()
    report["result_sha256"]=hashlib.sha256(payload).hexdigest()
    rendered=json.dumps(report,indent=2,sort_keys=True,ensure_ascii=False)+"\n"
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(rendered,encoding="utf-8")
    else:
        print(rendered,end="")
    return 0

if __name__=="__main__":
    raise SystemExit(main())
