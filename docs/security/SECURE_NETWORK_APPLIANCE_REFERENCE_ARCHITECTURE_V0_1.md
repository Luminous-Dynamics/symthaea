
# Secure Network Appliance — Reference Architecture v0.1

**Status:** research architecture / proposed design  
**Scope:** open, secure, resilient router / firewall / network gateway hardware  
**Assurance rule:** no physical-security, silicon-root, performance, or certification claim without matching evidence.

## 1. Executive decision

Build a small, modular network appliance around four independently testable planes:

1. **Root-of-trust and recovery plane** — hardware identity, secure/measured boot, key custody, rollback protection, watchdog, and independently recoverable firmware.
2. **Control plane** — operator-owned policy, device configuration, routing, update orchestration, and audit.
3. **Data plane** — packet forwarding, filtering, NAT, VPN, QoS, and optional programmable acceleration.
4. **Evidence plane** — attestation, reference values, build provenance, SBOM, runtime state, and reproducible benchmark receipts.

The core design principle is **evidence before authorization**. A device is not trusted merely because it has a TPM, Secure Boot enabled, a signed image, or a manufacturer certificate. Each claim must identify what was measured, by which component, under what policy, and with what limitations.

The first deliverable is not custom silicon. It is a reproducible reference appliance and test programme that can later be mapped onto a better board or an integrated silicon root of trust.

## 2. Paradigm shifts

### 2.1 From trusted products to appraised evidence

Replace static product trust with continuous appraisal of signed evidence. A node should be able to prove a fresh boot state, firmware set, configuration digest, device identity, and relevant runtime posture to an independent verifier. A relying party decides what actions are permitted from the verifier's result.

Use the IETF RATS role separation: Attester, Verifier, Reference Value Provider, Endorser, and Relying Party. The device creates evidence; it must not be the sole judge of its own evidence.

### 2.2 From secure boot to secure lifecycle

Secure boot is only the beginning. The full lifecycle includes factory provisioning, owner enrollment, firmware updates, anti-rollback, key rotation, revocation, ownership transfer, recovery, and retirement. Recovery must be protected at least as carefully as normal boot.

### 2.3 From software-only assurance to layered assurance

Measure each layer that can alter packet handling or device trust: SoC boot ROM, root-of-trust firmware, first-stage bootloader, U-Boot/UEFI, kernel, root filesystem, device configuration, switch/NIC firmware, programmable logic, and any management controller. An unmeasured NIC or BMC remains an explicit gap.

### 2.4 From vendor cloud dependence to operator sovereignty

The owner must be able to provision, update, inspect, recover, and transfer the device without a mandatory vendor cloud account. Manufacturer endorsements may help establish provenance, but must not become an unrevocable source of operational authority.

### 2.5 From “secure update” to demonstrated recoverability

A correctly signed update can still brick a router through power loss, storage failure, a bad migration, or incompatible components. Use A/B images, atomic activation, monotonic rollback floors, and a protected recovery image. Test interruption at every update stage.

### 2.6 From security as a checkbox to a measurable budget

Report security overhead in throughput, p99 latency, power, boot time, update duration, and recovery time. A cryptographic feature that makes the appliance unusable will be disabled; a fast feature with unmeasured trust claims is not acceptable.

## 3. Threat model and non-goals

### In scope

- Remote attackers on WAN, LAN, Wi-Fi, or management interfaces.
- Malicious or compromised network peers, DHCP/DNS services, and discovery traffic.
- Replay, downgrade, stale-update, freeze, mix-and-match, and malformed-update attacks.
- Compromised user-space services or a compromised host operating system.
- Theft or misuse of signing credentials, stale device enrollment, and unauthorized ownership transfer.
- Power interruption, flash corruption, watchdog failure, thermal stress, and partial hardware failure.
- Malicious or substituted firmware, build artifacts, dependencies, or peripheral firmware.
- Physical access to exposed debug interfaces, removable storage, and recovery controls.

### Explicit limitations

- Open RTL or open schematics do not establish trusted fabrication, correct assembly, or absence of malicious substitutions.
- A TPM quote proves a key signed selected measurements; it does not prove that every relevant component was measured or that the measured software is vulnerability-free.
- A software reference signer, emulator, or virtual TPM is useful for contract tests but is not physical hardware evidence.
- Tamper evidence is not the same as tamper resistance.
- No design should claim FIPS, Common Criteria, CNSA, or other certification without the relevant certified configuration and independent assessment.
- Denial of service cannot be eliminated. The design goal is bounded resource use, isolation, graceful degradation, and recovery.

## 4. Proposed architecture

### 4.1 Root-of-trust and recovery plane

Minimum responsibilities:

- immutable or hardware-protected first trust anchor;
- device-unique identity and protected attestation key;
- measured boot or equivalent authenticated measurement chain;
- protected monotonic counter or rollback floor;
- cryptographic verification of firmware and recovery images;
- protected update-state storage;
- independently triggered recovery path;
- hardware watchdog with documented reset behavior;
- debug lifecycle controls (development, provisioning, production, recovery).

The host OS must not be able to rewrite the root key, lower the rollback floor, or silently switch a production device back to an untrusted debug lifecycle.

For a practical prototype, use a physical TPM 2.0 where available and collect event logs plus nonce-bound quotes. Treat this as a measured-boot prototype only when firmware actually extends the relevant measurements into PCRs and the event log is validated. A TPM added to a board does not automatically create a complete chain of trust.

Longer term, evaluate an integrated or discrete silicon RoT. OpenTitan and Caliptra are credible foundations to study, but they are not drop-in consumer-router modules: OpenTitan's production deployment is real, while lowRISC notes that its silicon is not currently open-market stock; Caliptra is designed as an integrated RoT IP block for SoCs.

### 4.2 Boot chain

The intended chain is:

1. SoC immutable boot ROM or equivalent hardware anchor.
2. Root-of-trust measurement and verification.
3. First-stage bootloader and platform firmware.
4. Main bootloader / UEFI.
5. Kernel and initramfs.
6. Root filesystem and security-critical services.
7. Device configuration and policy.
8. NIC, switch, PHY, BMC, CPLD, and accelerator firmware where measurable.

Each stage either verifies the next stage, measures it into protected state, or is recorded as an explicit unmeasured dependency. Never describe an incomplete chain as “fully measured.”

### 4.3 Attestation and authorization

Use the RATS model:

- **Attester:** appliance hardware / firmware creates fresh evidence.
- **Verifier:** an independently administered service validates signatures, freshness, event logs, measurements, endorsements, reference values, and policy.
- **Reference Value Provider:** distributes versioned, signed expected measurements and known-vulnerable states.
- **Relying Party:** applies local policy to decide whether to grant management access, peer admission, sensitive routes, or update authority.

Every challenge includes a cryptographically random nonce and policy/version context. Evidence must bind to the device identity and exact measured subject. Reject stale, replayed, cross-device, wrong-policy, downgraded, or incomplete evidence.

Attestation results should be richer than a boolean. Use explicit states such as **verified**, **verified with gaps**, **stale**, **revoked**, **unknown**, and **rejected**, with machine-readable reasons. Unknown evidence must never be silently promoted to verified.

Do not make a distributed consensus score a substitute for device truth. Mycelix can carry provenance, policy, identity, revocation, and governance records; Symthaea can assist with anomaly discovery and operator explanation; neither can self-authorize a device or redefine the verifier's reference values.

### 4.4 Firmware and configuration updates

Adopt The Update Framework (TUF) principles for metadata and key separation:

- threshold authorization for root metadata;
- distinct roles for targets, snapshot, and timestamp metadata;
- version and expiry validation;
- explicit rollback and freeze resistance;
- offline root-key recovery and rotation;
- artifact digest verification;
- staged deployment rings;
- update compatibility constraints across bootloader, kernel, rootfs, NIC, and switch firmware.

On-device update flow:

1. Download candidate into inactive slot.
2. Verify metadata, signatures, version, compatibility, and digest.
3. Verify configuration migration in a disposable or read-only context.
4. Mark candidate pending with a bounded boot-attempt counter.
5. Boot candidate and run local health checks.
6. Commit only after the health policy passes.
7. Otherwise return to the last known-good slot and preserve failure evidence.

A signed update is not healthy merely because it boots. Health checks include interface state, forwarding, management reachability, policy load, and attestation.

### 4.5 Network planes

| Plane | Responsibilities | Isolation requirement |
|---|---|---|
| Management | Owner identity, configuration, updates, diagnostics | Separate interface/VLAN; no WAN-exposed admin by default |
| Control | Routing, policy compilation, orchestration | Least privilege; explicit IPC/API contracts |
| Data | L2/L3 forwarding, firewall, NAT, VPN, QoS | Minimal code in fast path; bounded state and memory |
| Recovery | Boot selection, image restore, rescue interface | Independent of normal root filesystem |
| Evidence | Measurements, event logs, attestation, audit receipts | Append-only records; independent appraisal |

Do not put dynamic AI inference or governance consensus in the packet-forwarding hot path. The fast path should be deterministic, bounded, and independently testable.

## 5. Software and project boundaries

### Initial software baseline

- **OpenWrt** is the preferred first router/NAT/firewall baseline because it is designed for network appliances and has a large hardware-support ecosystem.
- **Linux nftables, tc, WireGuard, and XDP/eBPF** are candidates for policy, VPN, traffic management, and measured acceleration.
- **SONiC** is relevant to a later data-center switching profile, not the first small router. Its ASIC/SAI-oriented ecosystem adds a different integration burden.
- **P4** should be an experimental offload lane after the basic system is measured. It is not a prerequisite for a credible secure router.

Prefer a small trusted computing base. Keep administrative APIs and dashboards out of the privileged forwarding process wherever possible. Use Rust for new control, evidence, and verifier components; reuse mature Linux networking primitives rather than rewriting the packet stack.

### Existing Luminous integration points

- Symthaea Spore's secure_boot.rs detects UEFI Secure Boot state and guides enrollment. It is a useful discovery/UI layer, not measured-boot attestation. Extend it with event-log parsing, TPM quote collection, nonce binding, and an independent verifier. The current Linux probe also treats a missing SecureBoot EFI variable as disabled; that case should become unknown unless another trustworthy source establishes the state.
- Symthaea Swarm's authenticated networking work already distinguishes signed messages, session-local sequence numbers, replay rejection, bounded per-neighbor budgets, and best-effort versus durable queues. Preserve these semantics for management/evidence transport, but do not confuse authenticated gossip delivery with hardware-rooted device attestation.
- The checkpoint hardware-signing module already has a provider abstraction and explicitly labels its in-process signer as a software reference. A production adapter must be tied to a real TPM, secure element, HSM, or independently isolated service. The Series 22 hardware/time/gossip campaign is useful adjacent work, but its own documentation says software references cannot satisfy hardware promotion. Its Track B recovery plan also records missing Series 20 prerequisites and a policy-field mismatch; resolve that subsystem on its own terms rather than treating it as completed hardware integration.
- The Symtropy networking decision cleanly separates ephemeral real-time transport, deterministic device transactions, and durable Mycelix/Chronicle history. Reuse that boundary discipline: router packet handling, operator authorization, and durable evidence are distinct systems.

## 6. Hardware platform strategy

### Track A — runner-independent software and emulation

- OpenWrt x86 or a documented Linux appliance image in QEMU.
- swtpm for protocol and verifier contract tests only.
- QEMU fault injection for boot/update state transitions.
- Two independent Nix build environments for reproducibility comparisons.
- Synthetic network traffic and software traffic generators for early functional tests.

Label all results simulated or emulated. They cannot satisfy physical hardware gates.

### Track B — accessible physical prototype

Candidate classes:

1. x86-64 appliance with UEFI Secure Boot, a discrete TPM 2.0, and replaceable NICs;
2. an OpenWrt-supported ARM board with documented bootloader/recovery behavior and a separate security element;
3. later, a platform with an integrated silicon RoT or a documented open RoT integration.

OpenWrt One is a strong OpenWrt community board for network-software and recovery experiments: its published design includes 2.5GbE + 1GbE, dual flash (including a normally write-protected recovery NOR), 1 GB RAM, a watchdog, and exposed debug interfaces. The published specification does not establish a complete measured-boot chain, hardware attestation, or secure silicon lifecycle. Therefore it is a useful functional/recovery candidate, not yet a high-assurance reference platform.

### Track C — production-oriented reference design

After platform audit, define:

- component and firmware bill of materials;
- SoC boot-ROM and key-provisioning evidence;
- trust-anchor integration;
- debug-port lifecycle;
- NIC / switch / PHY firmware update chain;
- power and thermal envelope;
- manufacturing and ownership-transfer procedure;
- long-term recovery and parts availability.

Do not select a production board by CPU speed alone. Prefer a documented boot chain, accessible firmware sources, a viable recovery story, and clear ownership of signing keys.

## 7. Benchmark programme

Every result must record: exact hardware revision, firmware versions, image digest, build provenance, configuration digest, traffic generator, cable/link topology, ambient temperature, test duration, warm-up, CPU governor, interrupt/queue settings, sample count, and raw packet counters. Publish the baseline, the secure configuration, and the delta.

### 7.1 Network performance

Use RFC 2544 for interconnect-device throughput, latency, frame loss, and back-to-back behavior; RFC 2889 for LAN switching and mesh cases; RFC 9004 for corrected back-to-back measurement considerations. Use TRex or DPDK TestPMD where suitable. Do not compare a vendor datasheet number against a different topology or packet-size distribution.

| Metric | First acceptance target | Stretch target / method |
|---|---:|---|
| L2 throughput, 1518-byte frames | ≥99% of line rate, zero loss at accepted offered load | Repeat at all supported frame sizes and full mesh |
| Routed/firewall throughput | ≥95% line rate for 1518-byte frames on the selected target platform | ≥95% at mixed IMIX and multiple flows |
| Small-packet forwarding | ≥90% of theoretical line-rate packet rate for hardware-offloaded L2 | ≥85% routed/firewall target on the selected 2.5GbE platform; report CPU and queue saturation |
| Latency | Report p50/p95/p99/p99.9 at 50%, 80%, and 95% offered load | p99 <500 µs for the initial low-latency profile at ≤70% load; disclose topology |
| Bufferbloat | With configured SQM, loaded latency increase ≤5 ms at 95% of measured bottleneck rate | Compare CAKE/fq_codel configurations and flows |
| WireGuard | ≥80% of matched raw routed throughput where CPU resources allow | Sustain target WAN rate with no policy bypass |
| Failover | ≤3 seconds for configured WAN failover | ≤1 second where hardware and routing protocol support it |
| Thermal stability | <5% throughput degradation after 2-hour sustained load at declared ambient temperature | Repeat at the declared maximum operating temperature |
| Energy efficiency | Publish idle watts and joules/GB for every profile | ≥20% lower joules/GB than the matched baseline at equivalent throughput |

Targets are proposed programme gates, not claims about current hardware. If a board cannot meet them, report the measured ceiling and identify the bottleneck rather than quietly reducing the test.

Test frame sizes at minimum: 64, 128, 256, 512, 1024, 1280, and 1518 bytes; include jumbo frames only where supported. Test IPv4 and IPv6, TCP and UDP, one and many flows, NAT, VLAN, ACLs, connection churn, multicast, and asymmetric/bursty traffic.

### 7.2 Security and lifecycle

| Test family | Required gate |
|---|---|
| Boot-chain integrity | Every defined unsigned, altered, wrong-key, and disallowed-stage image is rejected |
| Measurement integrity | Wrong PCR, malformed event log, unbound event log, wrong device, wrong nonce, and quote replay are rejected |
| Update authorization | Invalid signature, insufficient threshold, expired metadata, freeze, rollback, mix-and-match, and wrong-target update are rejected |
| Power-loss recovery | No unrecoverable device state in the preregistered interruption campaign; test every state transition and retain boot-slot receipts |
| Key lifecycle | Rotation, revocation, owner transfer, lost-admin recovery, and threshold loss are exercised |
| Management isolation | WAN access to privileged management is denied by default; cross-plane privilege escalation tests fail |
| Resource exhaustion | Message size, connection count, parser depth, per-peer rate, queue, and memory limits are enforced |
| Evidence freshness | Stale, replayed, duplicated, cross-device, and policy-mismatched evidence is rejected |
| Supply chain | Two independent builds reproduce identical artifacts where deterministic builds are supported; SBOM and provenance are published |
| Long soak | Seven-day initial soak, progressing to 30 days; zero unexplained reboot, kernel panic, or silent policy reset |

For a first frozen assurance campaign, aim for 300 positive cases and at least 3,000 deliberately constructed hard-negative cases across the attestation and update verifier. Require zero false acceptance in the negative set and ≤1% false rejection in the positive set. These are empirical campaign gates, not a mathematical proof of zero risk.

### 7.3 Recovery evidence

For every update, capture:

- old and candidate image digests;
- metadata and signer threshold;
- monotonic version floor before and after;
- update state transitions;
- fault-injection point;
- selected boot slot after restart;
- health-check result;
- recovery duration;
- final evidence-bundle digest.

Start with QEMU/swtpm fault injection. Then repeat on physical hardware with controlled power interruption and independently recorded instrumentation. A simulated successful recovery must never be labeled a physical power-loss pass.

## 8. Industry and state-of-the-art comparison

| Existing work | What it already does well | What we should reuse | Gap our programme targets |
|---|---|---|---|
| OpenWrt | Open router OS, broad device support, practical routing/firewall ecosystem | Base OS and hardware-support knowledge | Consistent end-to-end measured boot and interoperable device attestation are not guaranteed across arbitrary supported boards |
| OpenWrt One | Community-designed OpenWrt board, dual-flash recovery design, 2.5GbE | Early hardware / recovery experiments | Published board specification is not a complete RoT or attestation proof |
| SONiC | Open data-center NOS with hardware abstraction through SAI | Later switch profile and interoperability ideas | Not a turnkey small router or unified hardware lifecycle security design |
| OpenTitan | Open-source silicon Root of Trust; production deployment announced in Chromebooks in March 2026 | RoT design, security model, verification practices | Not an off-the-shelf router module; silicon availability and integration are separate constraints |
| Caliptra | Open integrated RoT IP for datacenter-class SoCs | Measurement and attestation model, open IP ecosystem | Requires an SoC vendor/design integration; not a drop-in standalone router solution |
| OCP Security | Common guidance for secure boot, provisioning, ownership transfer, updates, and recovery | Requirements and integration pattern | Our target is a reproducible operator-facing network appliance plus a public end-to-end evidence suite |
| Cisco / Juniper platforms | Commercial secure boot and hardware trust-anchor features | Realistic enterprise security baseline | Proprietary implementations and vendor-specific trust/repair paths limit independent reproducibility |

We should not claim to outperform all industry products at once. We can credibly aim to outperform a selected comparison set on **independent verifiability, reproducible builds, recovery transparency, operator control, and public negative-test coverage**, while matching defined throughput and latency classes.

## 9. Where to exceed the current baseline

The differentiator is a public, repeatable security-performance scorecard:

- a device identity and provenance bundle that can be independently checked;
- boot and update evidence tied to exact firmware digests;
- interoperable attestation results rather than vendor-only dashboards;
- reproducible software images and published SBOM/provenance;
- update recovery proven under fault injection;
- transparent performance and energy trade-offs with security enabled;
- a local owner-controlled recovery and key-rotation path;
- explicit distinction among simulated, emulated, measured, and independently assessed claims.

This is more achievable and more defensible than inventing a new router CPU or claiming a novel secure-boot algorithm.

## 10. Runner-independent work that can start now

1. Freeze the threat model, trust boundaries, evidence schema, and claim levels.
2. Add a typed Rust model for device identity, boot measurements, event-log digest, nonce-bound quote, firmware reference values, policy digest, counters, and verifier result. Keep the hardware transport behind a trait.
3. Add negative fixtures for replay, stale evidence, cross-device substitution, mismatched event logs, rollback, wrong signer, and missing measurements.
4. Add a Nix-based reproducibility job with two independently realized builders and artifact digests.
5. Define an OpenWrt baseline configuration and a machine-readable traffic-test manifest.
6. Create a platform survey recording SoC, boot ROM documentation, firmware provenance, secure-boot capability, TPM/SE, debug locks, NIC firmware, recovery path, and open schematic/firmware status.
7. Write an adapter contract for physical TPM 2.0 and, separately, a future secure-element / integrated-RoT implementation.
8. Keep simulated, emulated, physical, and externally assessed evidence in separate namespaces; a green emulator test cannot satisfy a physical gate.

## 11. Promotion gates

- **P0 — Architecture:** threat model, data flows, trust boundaries, test manifests, and evidence schema reviewed.
- **P1 — Software prototype:** OpenWrt/Linux baseline, verifier contracts, TUF metadata validation, and all defined negative fixtures pass under emulation.
- **P2 — Physical measured boot:** a physical board supplies a nonce-bound hardware quote and event log; independent verification succeeds; all relevant unmeasured components are enumerated.
- **P3 — Recoverable appliance:** physical update interruption, rollback, recovery, and key-lifecycle tests pass on the exact board/firmware combination.
- **P4 — Performance qualification:** RFC-based network results and energy/thermal measurements pass on named hardware revisions.
- **P5 — Independent assessment:** external review, reproducible test bundle, and published limitations.

A gate is not passed because a test was skipped, queued, simulated, or run against a different commit or hardware revision. Missing evidence remains **not exercised**.

## 12. Primary references

- IETF RATS Architecture, RFC 9334: https://www.rfc-editor.org/rfc/rfc9334.html
- TCG DICE Attestation Architecture: https://www.trustedcomputinggroup.org/resources/documents/dice-attestation-architecture
- NIST SP 800-193, Platform Firmware Resiliency Guidelines: https://csrc.nist.gov/pubs/sp/800/193/final
- OpenTitan security model: https://opentitan.org/book/doc/security/index.html
- OpenTitan roadmap: https://opentitan.org/roadmap/
- OpenTitan production deployment, 4 March 2026: https://opensource.googleblog.com/2026/03/opentitan-shipping-in-production.html
- Caliptra R1, Open Compute Project: https://www.opencompute.org/products/575/caliptra
- OCP Security Project: https://www.opencompute.org/projects/security/
- OpenWrt One hardware reference: https://docs.banana-pi.org/en/OpenWRT-One/BananaPi_OpenWRT-One
- SONiC architecture: https://developer.cisco.com/docs/sonic/sonic-architecture/
- TUF security model: https://theupdateframework.io/docs/security/
- RFC 2544: https://www.rfc-editor.org/rfc/rfc2544.html
- RFC 2889: https://www.rfc-editor.org/rfc/rfc2889.html
- RFC 9004: https://www.rfc-editor.org/rfc/rfc9004.html
- NixOS reproducible builds: https://reproducible.nixos.org/

## 13. Status and claims ceiling

This document is an architecture and research plan. It does not report a built appliance, selected production board, physical TPM quote, hardware-rooted measurement, completed fault-injection campaign, achieved throughput, certification, or independent audit. Those claims require the corresponding named hardware, raw data, and reproducible evidence bundle.
