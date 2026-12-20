
# Secure Network Appliance — Existing Work Integration Map v0.1

**Status:** research coordination addendum  
**Purpose:** prevent duplicate security, network-continuity, identity, evidence, and hardware programmes.

## 1. Executive finding

A repository and issue audit found that Luminous already has several substantial programmes adjacent to secure networking hardware. The new Secure Network Appliance programme should therefore be treated as a **hardware target profile and integration/qualification workstream**, not a replacement for the existing network-continuity, RATS/EAT, TPM/IMA, or identity-composition architecture.

The central new question is:

> Can we qualify an operator-owned network appliance—its boot chain, device identity, firmware, NIC/switch components, updates, recovery, and actual network behavior—as one precisely scoped, independently appraised physical system?

That work should compose the existing infrastructure rather than create parallel identity, evidence, continuity, or attestation systems.

## 2. Canonical adjacent work

Status wording below is intentionally conservative: an open issue or draft PR is an architecture/work item, not evidence that the implementation or physical qualification has passed.

### 2.1 Network device and fabric continuity — issue #1100

[spore/network: build network-device and fabric continuity adapter program](https://github.com/Luminous-Dynamics/symthaea/issues/1100)

This is the closest canonical owner for network equipment and fabric behavior. It already defines:

- OpenConfig/gNMI observation;
- NETCONF/RESTCONF and gNOI lifecycle adapters;
- Redfish/BMC observations;
- Batfish static verification;
- KNE/containerlab/Linux namespaces + FRR network-twin backends;
- vendor adapters, including OpenWrt and SONiC;
- reachability, isolation, routing, convergence, redundancy, management recovery, and performance requirements;
- fail-closed handling for unknown model coverage, stale topology, detached device evidence, and unverified rollback.

**Integration decision:** do not build a second generic network continuity kernel, network twin, configuration translator, or device orchestration system. The Secure Network Appliance work supplies a concrete appliance hardware profile, boot/update evidence, physical test target, and benchmark corpus to #1100's network-behavior obligations.

Important boundary from #1100:

~~~~text
ConfigurationAccepted
!= NetworkBehaviorVerified
!= FabricContinuityQualified
!= ExecutionAuthority
~~~~

A router accepting a configuration or update does not prove reachability, segmentation, route convergence, failover, or safe recovery.

### 2.2 Typed continuity subjects and distributed transition witnesses — #1092 to #1097

- [#1092 — typed enterprise continuity subjects](https://github.com/Luminous-Dynamics/symthaea/pull/1092)
- [#1093 — bind validated contracts to exact typed subjects](https://github.com/Luminous-Dynamics/symthaea/pull/1093)
- [#1094 — retain exact subject through witness qualification](https://github.com/Luminous-Dynamics/symthaea/pull/1094)
- [#1097 — protocol-neutral distributed change budgets](https://github.com/Luminous-Dynamics/symthaea/pull/1097)

The lineage provides typed scopes including NetworkDevice and NetworkFabric, subject-bound contracts, subject-retaining qualified witnesses, and distributed transition budgets for participant health, mutual exclusion, and recovery-path policy.

**Integration decision:** appliance evidence must bind to the exact NetworkDevice subject, and fabric tests to the exact NetworkFabric subject. Do not invent another subject identity, continuity contract, witness format, or distributed change-budget model.

The exact merge/qualification status of each parent and child must be checked at the commit used by an implementation. A draft or stacked PR does not become an available dependency merely because its design is strong.

### 2.3 RATS/EAT device and measured-state adapter — issue #4616

[EXEC-ID-001D2: RATS/EAT device and measured-state attestation adapter](https://github.com/Luminous-Dynamics/symthaea/issues/4616)

This work already specifies a standards-native device/measured-state adapter rather than a Symthaea-only remote-attestation protocol. It calls for:

- RATS Attester → Evidence → Verifier → Attestation Result → Relying Party flow;
- EAT (RFC 9711) and EAT Measured Component (RFC 10013) as standard evidence vehicles;
- freshness and exact challenge binding;
- exact target-environment/device identity;
- verifier identity, appraisal profile, reference-value policy and currentness;
- explicit failures for wrong subject, wrong challenge, stale evidence, untrusted verifier, mismatched measured components, or detached results;
- separation of DeviceIdentity, MeasuredState, Software, Workload, and authority claims.

**Integration decision:** the appliance contributes a concrete device/firmware/component evidence source to this adapter. Do not create a second RATS/EAT abstraction or treat a hostname, MAC address, serial string, or self-reported model as hardware identity.

### 2.4 Physical TPM2 + IMA qualification — issue #2875

[ASSURE-RUNTIME-002: real TPM2 + IMA measured-runtime provider qualification](https://github.com/Luminous-Dynamics/symthaea/issues/2875)

This work defines a theorem ladder that keeps distinct:

1. raw TPM2 quote verification;
2. AK possession and policy commitment;
3. canonical IMA measurement-list replay;
4. TPM↔IMA PCR provenance composition;
5. measured runtime-artifact roles;
6. process/load association and runtime continuity;
7. continuous verifier execution and verifier independence.

**Integration decision:** reuse the qualified Linux TPM2/IMA provider profile when appropriate. Do not call a TPM quote “runtime integrity,” infer process identity from PCRs, or accept a software/emulated quote as physical hardware evidence. Each provider stage must retain its own qualification state and claims ceiling.

### 2.5 Secure Boot profile and evidence receipts — issues #7430 and #7710

- [#7430 — make Secure Boot choice explicit and align Lanzaboote key enrollment](https://github.com/Luminous-Dynamics/symthaea/issues/7430)
- [#7710 — replace Secure Boot approval booleans with verifiable evidence receipts](https://github.com/Luminous-Dynamics/symthaea/issues/7710)

These findings already identify consent, key-store consistency, version-pinned enrollment, evidence provenance, freshness, replay protection, and recovery qualification as concerns.

**Integration decision:** treat the existing Spore Secure Boot probe as discovery/guidance, not attestation. Add the newly identified absent-EFI-variable regression to #7430's test scope: when mokutil is unavailable and the UEFI SecureBoot variable is absent, report unknown / indeterminate, not disabled. Missing evidence must not create a weaker security conclusion.

### 2.6 Repairable hardware and board design — #5796, #8459, #10886

- [#5796 — repairable computer/electronics productive-closure ladder](https://github.com/Luminous-Dynamics/symthaea/issues/5796)
- [#8459 — phone/laptop CPU/GPU and Symthaea accelerator co-design](https://github.com/Luminous-Dynamics/symthaea/issues/8459)
- [#10886 — repairable Luminous reference compute board and carrier platform](https://github.com/Luminous-Dynamics/symthaea/issues/10886)

These programmes own broader compute-board, repairability, SoC, carrier, accelerator, and manufacturing questions.

**Integration decision:** the first secure network appliance should use an independently sourced, supported board or compute module. Later, #10886 may provide a repairable carrier/board profile if it satisfies the network requirements. Do not block the first software/hardware validation on a custom CPU or custom SoC.

## 3. What the appliance programme adds

The identified work leaves a concrete integration/qualification gap for a real router/firewall appliance.

### A. One hardware profile with end-to-end component coverage

Define an exact, versioned hardware profile covering:

- SoC, immutable boot anchor, ROM and first-stage firmware;
- TPM 2.0 / secure element / integrated RoT;
- UEFI or vendor bootloader and kernel;
- root filesystem and security-critical services;
- switch ASIC, Ethernet MAC, PHY, Wi-Fi chipset and firmware;
- NIC firmware and PCIe device identity where present;
- BMC or service controller if present;
- debug lifecycle, recovery flash, watchdog, storage, power and thermal sensors.

Each component must be classified as measured, authenticated but not measured, observed only, unsupported, or unknown. Do not advertise a whole-device assurance level based only on the CPU's TPM.

### B. Component attestation, not only host attestation

Use the Open Compute Project's system/component-attestation model as a reference point: platform verification should consider security-relevant components such as NICs, storage devices, and controllers, not only the host CPU. Component identity, measurement coverage, provenance, and verifier trust must remain explicit.

### C. Physical update and recovery qualification

Bind the exact firmware update to:

- device and component subject identities;
- signed update metadata and target version;
- firmware / boot / configuration digests;
- monotonic rollback floor;
- update state and selected slot;
- physical interruption point;
- recovery outcome and measured duration.

QEMU, swtpm, and software traffic generators support fast contract and negative testing. They cannot qualify a physical board, flash device, power path, TPM, or NIC.

### D. Network-performance and security-overhead qualification

The appliance needs a fixed hardware-and-topology test profile that composes RFC 2544 / RFC 2889 methodology with security settings enabled:

- L2, routed, firewall, NAT, IPv4/IPv6, VLAN and VPN throughput;
- packet-size sweep and small-packet performance;
- p50/p95/p99/p99.9 latency under load;
- connection churn, burst traffic, multicast and asymmetric traffic;
- SQM/bufferbloat and fairness;
- WireGuard performance;
- WAN failover and routing convergence;
- sustained thermal performance, watts and joules/GB;
- update, attestation, logging and key-rotation overhead.

Every result binds exact board revision, firmware, configuration, traffic generator, topology, ambient temperature, raw counters and evidence class.

### E. Owner-controlled trust lifecycle

Define physical provisioning and lifecycle procedures for:

- initial owner enrollment;
- manufacturer endorsement versus owner authority;
- key rotation and revocation;
- secure transfer / resale / refurbishing;
- lost-administrator recovery;
- debug-port closure and authorized service access;
- safe retirement and data/key destruction.

The owner must not need a vendor cloud to keep the router operational, recover it, or rotate trust.

## 4. Integration architecture

~~~~text
Physical appliance / components
        |
        +--> RATS/EAT + TPM2/IMA device evidence (#4616, #2875)
        |
        +--> firmware/recovery evidence (#7430, #7710)
        |
        +--> network capability + observations (#1100)
        |
        +--> exact NetworkDevice / NetworkFabric subject (#1092-#1097)
                         |
                         v
            independent verifier / witness composition
                         |
                         v
            bounded owner-authorized change/recovery
                         |
                         v
            physical post-change network verification
                         |
                         v
            retained evidence bundle + benchmark receipt
~~~~

Symthaea should not put AI reasoning or distributed governance inside the packet-forwarding fast path. The data plane remains small and deterministic. Mycelix may carry provenance, identity, revocation and governance records, but does not decide whether a measured boot is valid. Symthaea may assist with diagnosis and anomaly discovery, but does not mint its own authorization.

## 5. Concrete next work packages

| ID | Work package | Compose with | Output |
|---|---|---|---|
| NW-HW-01 | Select and audit the first router hardware profile | #1100, #10886, OCP Security | Hardware capability + trust-coverage matrix; no procurement assumption |
| NW-HW-02 | Bind physical component/boot evidence to RATS/EAT | #4616, #2875 | Provider-specific attestation profile and hostile corpus |
| NW-HW-03 | Close Secure Boot state/consent/evidence gaps | #7430, #7710, Spore secure_boot.rs | Explicit unknown states and evidence-backed recovery profile |
| NW-HW-04 | Compose physical network tests with continuity witnesses | #1100, #1092-#1097 | Router/fabric requirement corpus and exact subject-bound receipts |
| NW-HW-05 | Freeze the performance/energy/security benchmark | RFC 2544/2889, DPDK DTS, #1100 | Repeatable hardware-and-topology benchmark suite |
| NW-HW-06 | Qualify update interruption and owner recovery | #1100, #7710, NIST SP 800-193, TUF | Physical recovery receipts with rollback/failure evidence |

These are work-package labels for the programme, not newly opened GitHub issues. Reuse and extend canonical owners before requesting new repositories or duplicate abstractions.

## 6. Immediate prioritization

1. **Do a platform survey before purchasing hardware.** Compare a supported x86-64 TPM2 appliance, an OpenWrt One-class board, and one ARM board with documented boot/recovery capabilities. Record exact unknowns and component coverage.
2. **Start with the real RATS/EAT and TPM2/IMA adapters.** Build on #4616 and #2875; use swtpm only for schema and verifier contract tests.
3. **Extend #1100's network continuity corpus with router-specific cases.** Include WAN edge, NAT/firewall, VLAN/VRF isolation, VPN, DNS/DHCP, dual-WAN, recovery management path, route leaks, and malformed/update failure conditions.
4. **Repair the Secure Boot discovery false conclusion.** Add a regression test so absent EFI variable becomes unknown, and preserve the explicit user-consent/key-enrollment requirements already identified in #7430.
5. **Keep physical qualification distinct.** Do not claim hardware Root of Trust, physical measured boot, power-loss recovery, or production performance until the exact board and device components have produced retained physical evidence.

## 7. Non-duplication rules

- Do not implement another generic continuity kernel, subject identity, distributed change budget, attestation envelope, TPM quote verifier, IMA replay engine, trust ledger, or network emulator if an existing canonical owner already provides it.
- Do not call device configuration acceptance, signed firmware, boot success, valid PCRs, or a vendor endorsement a complete device qualification.
- Do not treat an HSM/TPM software mock as physical proof.
- Do not treat host attestation as proof of NIC, switch, PHY, Wi-Fi, BMC, or storage firmware unless those components are actually covered.
- Do not allow Mycelix consensus or Symthaea inference to replace cryptographic appraisal by an independent verifier.
- Do not combine simulated, emulated, physical, and externally assessed evidence into one undifferentiated green status.

## 8. External reference anchors

- OCP Security Project: https://www.opencompute.org/projects/security/
- OCP Attestation of System Components: https://www.opencompute.org/documents/attestation-of-system-components
- IETF RATS Architecture, RFC 9334: https://www.rfc-editor.org/rfc/rfc9334.html
- EAT, RFC 9711: https://www.rfc-editor.org/rfc/rfc9711.html
- EAT Measured Component, RFC 10013: https://www.rfc-editor.org/rfc/rfc10013.html
- NIST SP 800-193, Platform Firmware Resiliency Guidelines: https://csrc.nist.gov/pubs/sp/800/193/final
- TUF security model: https://theupdateframework.io/docs/security/
- RFC 2544: https://www.rfc-editor.org/rfc/rfc2544.html
- RFC 2889: https://www.rfc-editor.org/rfc/rfc2889.html
