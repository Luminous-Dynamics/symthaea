# SDCB evidence-independence and shared-ancestry controls v1

**Status:** standalone Rust reference and frozen JSON known answers authored. Rust compilation/execution and hosted CI remain pending. This is a structural evidence-dependence fixture, not a production provenance ledger.

## Paradigm

A different sensor serial number is not necessarily a new independent measurement. Independence is a property of the measurement-error and evidence-generating process, not a count of channels or database rows.

The fixture distinguishes:
- **DEPENDENT:** a known physical identity, source block, calibration ancestor or declared common-failure domain is shared.
- **INDEPENDENT_UNDER_DECLARED_MODEL:** all relevant lineage is complete, the dependence scope has been qualified, and no declared shared error source is present.
- **UNKNOWN:** the lineage is incomplete, an ancestor is missing, or the dependence scope is not qualified.

The third status is deliberately not called simply INDEPENDENT. Graph non-intersection cannot prove that no unmodelled physical common cause exists. It only supports a scoped claim under a declared error/dependence model.

## Frozen challenges

1. **Alias mutation:** a second channel label references the same physical instrument. It remains dependent.
2. **Shared reference standard:** two reference instruments descend from one calibration standard. They remain dependent until that ancestry is independently qualified/replaced.
3. **Shared raw source:** two transformations of one raw measurement block do not create two independent replications.
4. **Qualified disjoint chains:** two distinct reference instruments with complete disjoint error/calibration ancestry and qualified dependence scope may be treated as independent under the declared model.
5. **Common environment failure:** distinct serials share an environmental-ingress failure domain. They remain dependent.
6. **Missing ancestry:** a missing calibration ancestor yields UNKNOWN, never optimistic independence.
7. **Unqualified scope:** missing qualification of common-cause coverage yields UNKNOWN even when no overlap is currently listed.

## Data model contract

Each evidence record binds:
- stable evidence ID;
- physical instrument identity (where applicable);
- parent evidence/calibration/source identities;
- raw source-block identity;
- declared common-error/dependence domains;
- completeness of the ancestry record;
- qualification of the declared dependence scope.

The parents relation represents calibration/error lineage and data derivation. It must not automatically include the shared target measurand as a common error source: both instruments may be measuring the same physical event while their instrument error chains remain independent. Common exposure, power, clock, acquisition, preprocessing or environmental ingress must instead be represented when it can induce correlated error.

## Acceptance properties

- Renaming or aliasing an existing physical instrument cannot increase independent evidence.
- Reusing a raw block under different scenario labels cannot increase replication count.
- Shared standards and common failure domains prevent an independence claim, including when their metadata is attached to distinct upstream ancestors rather than the leaf records.
- Incomplete lineage or unqualified dependence scope produces UNKNOWN.
- Complete disjoint lineage produces only INDEPENDENT_UNDER_DECLARED_MODEL.
- No effective sample size is inferred from pairwise labels. Joint independence requires a joint dependence model; pairwise non-overlap is not enough.
- No provenance graph alone establishes metrological traceability. Traceability requires the actual unbroken calibration chain and uncertainty contributions.

The Rust reference implements only these frozen checks. It is not a generic graph database, causal discovery algorithm, metrology certificate authority or evidence ledger.

## Validation ledger

- Rust source and fourteen tests authored, including direct shared-source-block, cyclic-lineage, and ancestor-inherited physical/source-block/common-domain controls.
- JSON known-answer manifest authored and parsed at authoring time.
- Rust compilation / execution: pending (no Rust compiler in this authoring environment).
- Hosted CI / Governance: pending.
- Physical independence, calibration traceability and field performance: not established.
