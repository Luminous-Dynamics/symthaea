# Secure Network Appliance — Physical Lab Qualification Protocol v0.1

**Status:** proposed preregistration protocol; no physical results claimed.  
**Date:** 2026-12-20  
**Parent:** [Benchmark Protocol v0.2](SECURE_NETWORK_APPLIANCE_BENCHMARK_PROTOCOL_V0_2.md)  
**Candidate audit:** [BPI-R4 Pro 8X audit v0.1](BPI_R4_PRO_8X_BOOT_AND_COMPONENT_TRUST_AUDIT_V0_1.md)  
**Machine-readable inventory:** [component inventory v0.1](SECURE_NETWORK_APPLIANCE_COMPONENT_INVENTORY_V0_1.yaml)

## 1. Objective

Qualify three distinct systems that must all work:

1. **Network system:** packets are forwarded, filtered, isolated and recovered correctly.
2. **Trust/lifecycle system:** each relevant component has explicit identity, provenance, update, rollback and measurement status.
3. **Evidence system:** an independent verifier and observer can reproduce the result from raw artifacts.

Configuration accepted by an API is not proof that a packet traversed the device correctly. A signed update is not proof that every component booted intended firmware. Emulator tests are not physical qualification.

## 2. Physical testbed topology

Use distinct roles:

- DUT: exact board/SKU/PCB revision;
- traffic generator A/B: independent hosts or calibrated hardware generator;
- witness hosts: one per relevant user port/VLAN where practical;
- passive TAP or validated mirror: independent wire observation;
- verifier: separate machine/service, not the DUT;
- management/recovery console: out-of-band where possible;
- synchronized time source;
- append-only evidence archive.

Before testing, run generator-to-generator bypass calibration. Verify generator, NICs, intermediate switches, optics and cables can exceed offered load. Saturation outside the DUT invalidates the run.

## 3. Frozen run identity

Every result includes:

- vendor, model, PCB revision, serial reference (local-only), SoC stepping, DRAM/storage;
- port mapping for the two 10G combo pairs, four 2.5G RJ45, 1G RJ45 and 1G FPC LAN path; PHY, switch, radio and transceiver part numbers;
- boot ROM/BL2/TF-A/U-Boot versions and digests where available;
- kernel, device tree, rootfs, driver, package and configuration digests;
- switch, PHY, Wi-Fi, WED and peripheral firmware versions/digests;
- update source, trust metadata snapshot, signer identity and rollback floor;
- topology, cable/optic, FEC, MTU, VLANs, routing, queues and flow-offload state;
- CPU governor, IRQ/RSS affinity, ambient/device temperature, airflow and power;
- generator software/firmware, profile digest, test duration and calibration receipts;
- raw PCAP/PCAPNG, generator/DUT counters, system logs and artifact digests;
- evidence class: simulated, emulated, physical_measured or independently_assessed.

Changing a relevant component creates a new test identity. Never merge results from different switch firmware or DSA driver revisions.

## 4. Functional network qualification

### 4.1 L2 switching and VLAN correctness

Required suite:

- same-VLAN unicast, broadcast, multicast and ARP between every relevant pair of user ports, including the 1G RJ45 path where externally accessible;
- identify and electrically qualify the 1G FPC interface before using it as a traffic port; until then, record it as vendor-documented and not exercised;
- tagged/tagged, tagged/untagged and untagged/PVID behavior across the full ingress/egress port-role matrix;
- multiple concurrent VLANs, including a VLAN without a router L3 interface;
- 802.1Q single-tag, 802.1ad single-tag, 802.1Q outer + 802.1ad inner QinQ, and the reverse stack only where exact hardware/driver supports it;
- LAG member loss/rejoin and VLAN behavior across LAG failover where supported;
- runtime tag-protocol change, DSA tagger reconfiguration, cold/warm reboot and firmware/driver transition;
- separately label the #26882 merged management-tag fix and any later mixed-tag/QinQ follow-on commit; freeze exact source commits for each run;
- inter-VLAN isolation and explicit routed inter-VLAN policy;
- VLAN-aware bridge FDB learning, ageing, flush and MAC move;
- 802.1Q and, where supported, 802.1ad stacked tags;
- port isolation, storm control and ACL behavior where implemented;
- port link-down/up, SFP module insertion/removal and combo-port mode change;
- reboot persistence of VLAN and port configuration;
- management-tag insertion/removal behavior for DSA taggers.

Regression anchor: reproduce the #25979 symptom where router-local VLAN reachability succeeds but host-to-host ARP on the same tagged VLAN fails. The issue author reported an earlier proposed patch variant physically tested on an 8X on 2026-10-26 for VLAN 70, tagged VLAN 50 and untagged LAN; this is historical evidence for that particular patch/test subset only. The later PR #26882 final revision was built for a Pro 4E and addressed management-tag handling; its description listed mixed VLAN-aware egress as separate follow-on work. Its later discussion records an 802.1Q-outer / 802.1ad-inner QinQ egress case still needing physical regression. Therefore the final merged commit and mixed-tag combinations must be tested on the exact 8X hardware tuple; do not reuse the earlier 8X test as a pass.

For each VLAN case, independently verify:
1. expected ingress tag at the physical port;
2. bridge membership and control-plane state;
3. switch/ASIC egress rules and counters where available;
4. expected tag on the wire at egress;
5. delivery only to authorized members.

Host-side packet capture is insufficient by itself because VLAN hardware offload changes packet representation. Prefer a TAP; otherwise disclose observation point and account for offloads.

### 4.2 L3 routing and firewall

Test IPv4 and IPv6 independently:

- static routes, dynamic routes where implemented, ARP and IPv6 ND;
- stateful firewall and ACL allow/deny policy;
- NAT44, NAT66/NPTv6 only if implemented and profiled;
- DHCP, DHCPv6, DNS relay and RA behavior;
- conntrack exhaustion and recovery;
- asymmetric/bursty flows and many independent 5-tuples;
- fragmentation, PMTU and ICMP behavior;
- invalid source, malformed packets and policy-bypass negatives.

Required invariants: no unauthorized path, no silent policy reset, no state leak across trust zones, and no management-plane reachability from untrusted interfaces unless explicitly authorized.

### 4.3 Management and control plane

Exercise OpenConfig/gNMI, NETCONF/RESTCONF, gNOI or native interfaces only where implemented. For each operation, verify:
- request accepted/rejected;
- realized configuration;
- observed packet behavior;
- independent state witness;
- rollback/safe recovery when realization differs from intent.

Do not equate ConfigAccepted with NetworkBehaviorVerified.

## 5. Performance and SOTA comparison

Run methodology-specific suites:

- RFC 2544 forwarding: throughput, latency, frame loss, back-to-back;
- RFC 2889 switching: full mesh, address learning, forwarding/filtering;
- RFC 9411 NGFW/NGIPS only for devices implementing the tested security functions;
- NetSecOPEN methodology 1.1 for version-pinned CVE, malware and evasion tests where supported;
- DPDK DTS or TRex as pinned traffic-generation/orchestration options, never as the sole source of truth.

### Wire-rate accounting

For every Ethernet frame, record frame bytes from destination MAC through FCS. For on-wire packet-rate calculations add the standard 8-byte preamble/SFD and 12-byte IFG. Formula: theoretical pps = link_rate_bits_per_second / (8 × (frame_bytes + 20)). A single 802.1Q tag adds 4 bytes; QinQ adds 8 bytes over the untagged frame. Use the same convention across all products and report per direction.

| Link | 64 B frame | 1518 B untagged | 1522 B 802.1Q | 1526 B QinQ |
|---|---:|---:|---:|---:|
| 10GbE | 14.881 Mpps | 812.744 kpps | 810.636 kpps | 808.538 kpps |
| 2.5GbE | 3.720 Mpps | 203.186 kpps | 202.659 kpps | 202.135 kpps |
| 1GbE | 1.488 Mpps | 81.274 kpps | 81.064 kpps | 80.854 kpps |

### Proposed initial gates (targets, not measured results)

| Metric | Initial target | Required disclosure |
|---|---|---|
| 1518-byte L2 forwarding | ≥99% theoretical line rate per tested full-duplex port | per-port/aggregate, loss, latency |
| 64-byte L2 forwarding | ≥90% theoretical packet rate for hardware-offloaded switching profile | pps, CPU, queue drops |
| 1518-byte routed/NAT/firewall | ≥95% matched line rate where profile claims hardware support | feature state, flows, CPU, p99 |
| Security inspection | inspected throughput and efficacy reported separately | RFC 9411 profile, corpus/version digest, FP/FN |
| Latency under load | p50/p95/p99/p99.9 at 50/80/95% offered load | unloaded baseline and traffic profile |
| Bufferbloat | ≤5 ms loaded-latency increase at 95% bottleneck with CAKE/fq_codel | throughput and fairness |
| WireGuard | ≥80% matched raw routed throughput where CPU allows | crypto settings, MTU, CPU, p99 |
| Failover | ≤3 s for declared WAN failover; stretch ≤1 s | transition loss and convergence |
| Sustained operation | <5% throughput degradation over 2 h thermal run | ambient, sensor locations, fan settings |
| Energy | idle W and J/GB delivered for every profile | throughput, latency, loss and feature set |

A line-rate target is per port and direction. Do not add port labels to claim aggregate throughput without a topology actually driving every port simultaneously. Routing, security and VLAN features must remain enabled exactly as declared.

### Comparator policy

Compare only devices with the same product profile, security feature set, port speed, frame mix, direction, connection model, method/version and test corpus. Publish testbed limits.

Use a Pareto frontier over throughput, p99/p99.9 latency, loss, security efficacy, watts, recovery time, component coverage and repairability. No weighted scalar score may conceal failure in isolation or update recovery.

## 6. Security and lifecycle qualification

### 6.1 Boot chain and measurement

- trace BootROM to every mutable stage and fallback;
- record trust-anchor/key IDs and verification policy;
- test valid, unsigned, altered, wrong-key and wrong-device images;
- test stale-but-valid signatures for anti-rollback;
- collect fresh nonce-bound hardware quote and event log where supported;
- independently replay event logs and compare PCRs;
- reject replayed, stale, cross-device, malformed and policy-mismatched evidence;
- explicitly list components outside the measurement chain.

Software TPM/QEMU validates protocol contracts and negative fixtures only. It cannot pass a physical measured-boot gate.

### 6.2 Component firmware lifecycle

For each switch, PHY, radio, NIC and management component:
- identify actual component and current firmware;
- pin source/release metadata and trust-store state;
- validate payload signature and metadata;
- bind payload digest to target component and installed version;
- attempt wrong-device, altered and downgrade payloads;
- interrupt update at every state transition;
- confirm functional recovery and retained evidence;
- verify network behavior after update, not only version reporting.

### 6.3 Power-loss and recovery campaign

For every update state transition:
- record candidate and previous image digests;
- interrupt power at the preregistered point;
- restart using independent power control;
- capture selected slot, boot stage, console log and recovery time;
- verify policy, configuration and network reachability after boot;
- verify rollback floor cannot be reset by normal software.

Start with non-destructive software/emulation tests. Physical interruption requires a sacrificial or independently recoverable sample. No destructive fuse operation is in scope.

## 7. Evidence validity and acceptance

A run is **invalid** if generator/testbed capacity is insufficient, topology drifts, component identity is missing, raw evidence is missing, capture integrity is inadequate, or tested commit/firmware differs from the declared identity.

A result is **not exercised** if no physical test has run. A queued/skipped CI job is not a pass.

For attestation/update verifiers, proposed initial adversarial gates are zero false acceptance across ≥3,000 hard-negative fixtures and ≤1% false rejection across ≥300 positive fixtures. Publish fixture generator, class coverage and corpus digest. These are empirical campaign thresholds, not proof of zero risk.

## 8. Recommended benchmark release

Publish for every board profile:
- machine-readable run manifest;
- component inventory and coverage-state vector;
- raw PCAP/PCAPNG, counters and logs;
- build provenance, SBOM, config and firmware digests;
- calibration receipts and topology diagram;
- versioned test scripts and exact commit;
- per-test tables and a performance/security Pareto plot;
- explicit limitations and failed tests.

## 9. Programme gates

- **L0 — Desk inventory:** source-backed component list; no physical claims.
- **L1 — Software contracts:** parser, manifest and negative fixtures pass locally/CI.
- **L2 — Lab readiness:** calibrated generator, witness hosts, TAP/mirror validation and power controller.
- **L3 — Physical network behavior:** VLAN/L2/L3/security tests pass on exact hardware+firmware identity.
- **L4 — Physical lifecycle:** boot, update, downgrade, power-loss and recovery pass.
- **L5 — Physical assurance:** hardware-backed fresh attestation and component-coverage report.
- **L6 — Independent assessment:** external reproduction of evidence bundle and negative tests.

Do not skip a gate by substituting simulation, a vendor assertion, or CI compile result.

## 10. References

- RFC 2544: https://www.rfc-editor.org/rfc/rfc2544.html
- RFC 2889: https://www.rfc-editor.org/rfc/rfc2889.html
- RFC 9411: https://www.rfc-editor.org/rfc/rfc9411.html
- NetSecOPEN methodology: https://netsecopen.org/
- DPDK DTS: https://doc.dpdk.org/dts/
- TRex: https://trex-tgn.cisco.com/
- OpenWrt Pro 8X device recipe: https://github.com/openwrt/openwrt/blob/main/target/linux/mediatek/image/filogic.mk
- OpenWrt DSA VLAN issue #25979: https://github.com/openwrt/openwrt/issues/25979
- OpenWrt DSA fix PR #26882: https://github.com/openwrt/openwrt/pull/26882
