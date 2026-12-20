
# Secure Network Appliance — Benchmark Protocol v0.2

**Status:** proposed protocol and preregistration template.  
**Parent:** SECURE_NETWORK_APPLIANCE_BENCHMARK_MANIFEST_V0_2.yaml  
**Purpose:** make results comparable to commercial network appliances and useful across routers, firewalls, switches, wireless APs and edge gateways.

## 1. Critical correction: benchmarks must be product-profile-specific

A single number called "router throughput" is not meaningful across devices with different interfaces, enabled services, packet mixes, security features, and traffic directions.

Each report must name a frozen product profile:

- **EDGE-ROUTER:** L2/L3, NAT, firewall ACLs, DHCP/DNS relay, IPv4/IPv6, VLAN and WireGuard.
- **SECURITY-GATEWAY:** firewall, application awareness, IPS/IDS, optional TLS decryption/inspection, malware/evasion tests and policy logging. Include only capabilities actually implemented.
- **L2-L3-SWITCH:** bridging, VLAN, LAG, routing, multicast, QoS, MAC/route table scale, buffering and failure recovery.
- **WIRELESS-AP:** association capacity, per-client and aggregate throughput, latency, airtime fairness, roaming, coexistence, security and multi-link behavior where supported.
- **MESH-EDGE:** multi-hop path quality, route convergence, partition behavior, store-and-forward, failover, backhaul contention and recovery.
- **DEVICE-ASSURANCE:** physical identity, measured boot, component coverage, update authorization, anti-rollback, recovery and evidence verification.

A profile does not inherit results from another profile. For example, a router result with IPS disabled cannot qualify a security-gateway IPS profile.

## 2. Standards-led test methodology

Use the methods according to their actual scope:

1. **RFC 9411** is the primary methodology for NGFW/NGIPS security-function performance, including traffic profiles, testbed controls, concurrent TCP connections, HTTPS connection establishment and inspected throughput.
2. **NetSecOPEN Methodology 1.1** is a useful extension of RFC 9411. It adds updated CVE, malware and evasion test coverage and should be version-pinned in any test that uses it.
3. **RFC 2544** supplies classic network-interconnect benchmarking methods for throughput, latency, frame loss and back-to-back testing. Use it as a forwarding sub-suite, not as a substitute for security-device testing.
4. **RFC 2889** supplies LAN-switching performance methods.
5. **RFC 9004** updates considerations for back-to-back measurements and should be consulted where applicable.
6. **DPDK Test Suite (DTS)** can provide NIC/driver/offload functional test plans and repeatable test orchestration.
7. **TRex** is a candidate stateful/stateless L3–L7 traffic generator; its version, profile and hardware capacity must be pinned.

Do not claim formal RFC 9411 or NetSecOPEN conformance just because a test runner uses some similar metrics. Record exact method sections and deviations. Formal certification requires the applicable programme and independent lab.

## 3. Required testbed preflight

Before every performance campaign:

- identify DUT SKU, PCB revision, silicon stepping, NIC/radio/PHY/switch part numbers and firmware;
- freeze bootloader, OS image, kernel, drivers, offload state, configuration and policy;
- verify the traffic generator and every intermediate switch can exceed the target offered load;
- run a generator-to-generator or DUT-bypass calibration and record baseline packet loss and latency;
- verify time synchronization for instruments where timestamps are used;
- freeze cabling, optics, transceiver, FEC, MTU, VLAN, route, queue and link configuration;
- record CPU governor/frequency, IRQ/RSS/queue placement, temperature, airflow and ambient conditions;
- ensure no unrelated host workloads or virtual-machine migration perturb the test;
- retain raw counters and traffic profiles, not only a rendered summary.

If the test generator or testbed is saturated, the result is invalid/incomparable, not a DUT pass.

## 4. Required performance campaign

### 4.1 Packet forwarding and switching

Measure:

- IPv4 and IPv6;
- TCP, UDP and supported L2 protocols;
- one flow and many independent 5-tuples;
- 64, 128, 256, 512, 1024, 1280 and 1518-byte frames;
- jumbo frames only where both endpoints and DUT support them;
- unidirectional and bidirectional traffic;
- IMIX and bursty traffic;
- VLAN, QinQ where supported, ACL, NAT, conntrack and multicast;
- MAC learning/table capacity, route scale, ARP/ND scale and churn;
- pause/PFC behavior only where the device/product profile claims support.

Report throughput in bit/s and packet/s, loss, p50/p95/p99/p99.9 latency, jitter, CPU, memory, queue occupancy and drops. Distinguish hardware-offloaded and software-forwarded paths.

### 4.1.1 Packet-rate normalization

For frame sizes measured from destination MAC through FCS, use on-wire bytes = frame_bytes + 20 (8-byte preamble/SFD plus 12-byte IFG), then theoretical pps = link_rate_bps / (8 × on_wire_bytes). Add 4 bytes for one 802.1Q tag and 8 bytes for QinQ. Reference values:

| Link | 64 B | 1518 B untagged | 1522 B 802.1Q | 1526 B QinQ |
|---|---:|---:|---:|---:|
| 10GbE | 14.881 Mpps | 812.744 kpps | 810.636 kpps | 808.538 kpps |
| 2.5GbE | 3.720 Mpps | 203.186 kpps | 202.659 kpps | 202.135 kpps |
| 1GbE | 1.488 Mpps | 81.274 kpps | 81.064 kpps | 80.854 kpps |

These are theoretical one-direction ceilings. Report achieved pps and Mbps separately for every port and direction; do not infer aggregate switch-fabric capacity from advertised port rates.

### 4.2 Firewall/security functions

For a security-gateway profile, independently report:

- raw forwarding baseline;
- stateful firewall throughput;
- concurrent connection capacity;
- TCP connections/s and UDP flow creation rate;
- HTTPS/TLS connections/s by cipher and key profile;
- inspected throughput and transaction rate;
- application identification accuracy and unknown classification;
- IPS/IDS throughput with signatures enabled;
- false positive and false negative outcomes for a frozen attack corpus;
- CVE, malware and evasion test outcomes when the relevant NetSecOPEN methodology is used;
- TLS decryption throughput only when the product explicitly implements TLS interception, with certificate, key, cipher and policy conditions documented;
- logging/telemetry overhead and queue loss under log pressure.

Never advertise peak firewall throughput from a configuration in which stateful inspection, IPS, application control or TLS inspection was disabled.

### 4.3 Latency, QoS and bufferbloat

Measure latency and jitter at 50%, 70%, 90% and maximum sustainable offered load; include p50/p95/p99/p99.9 and testbed baseline.

Measure:

- CAKE and fq_codel configurations separately;
- upload and download bottlenecks;
- mixed flows and flow fairness;
- latency-sensitive versus bulk traffic;
- queue starvation, buffer pressure, burst recovery and packet reordering.

Use a two-sided report: unloaded latency and loaded latency. A low unloaded p50 must not hide poor loaded p99.

Avoid one universal p99 target for all hardware. The required bound should be tied to a named profile, link speed, topology, queue configuration, and service objective. Preserve a matched software/hardware baseline and report the absolute and relative delta.

### 4.4 VPN and encrypted traffic

Measure WireGuard and any supported IPsec profile under a matched non-VPN baseline. Record:

- cipher/key profile and version;
- packet size and direction;
- CPU utilization and core distribution;
- throughput and packet rate;
- p50/p99 latency;
- handshake rate and peer scale;
- rekey behavior;
- packet loss during peer churn and failover;
- power and joules/GB.

Do not assume the cryptographic accelerator is used merely because it exists. Prove the active path from counters or trace evidence.

### 4.5 Wireless access point

Treat wireless as a separate test profile, not an extension of Ethernet line rate.

Measure:

- per-client and aggregate throughput;
- latency and jitter under multi-client contention;
- airtime fairness;
- coverage and throughput versus attenuation/distance;
- band steering and roaming behavior;
- association and authentication rate;
- WPA2/WPA3 mode and cipher profile;
- 802.11k/v/r behavior where implemented;
- multi-link operation when the AP and clients support it;
- co-channel and adjacent-channel interference;
- DFS/radar event handling where relevant;
- multi-client failure and AP restart recovery.

Record region, channel, bandwidth, transmit power, antenna orientation, client chipset/driver/firmware, client count and traffic pattern. Regulatory compliance and certification are separate from throughput.

### 4.6 Resilience and recovery

Exercise:

- WAN carrier loss and restore;
- upstream gateway loss;
- DNS/DHCP dependency loss;
- route peer loss and convergence;
- one power feed loss where dual power exists;
- thermal throttling and fan failure where applicable;
- management network loss;
- storage/flash fault;
- watchdog expiry;
- reboot during update stages;
- recovery image selection;
- owner-key rotation/revocation;
- component replacement and ownership transfer.

Report outage duration, affected flows, lost packets, service restoration, manual steps, recovery-path independence and retained evidence.

## 5. Security assurance campaign

Create a separate assurance corpus; do not blend its pass count with network throughput results.

Required negative classes include:

- invalid or substituted signer;
- wrong device identity;
- wrong attestation verifier;
- stale or replayed challenge;
- mismatched event log and PCR quote;
- missing component measurement;
- revoked reference value or endorsement;
- firmware rollback and freeze;
- incompatible mixed firmware versions;
- compromised or stale update metadata;
- update interrupted at every state transition;
- recovery slot or recovery key substitution;
- management-plane privilege escalation;
- debug-port lifecycle violation;
- evidence from a different board revision.

Use exact immutable fixtures and preserve expected reason codes. A malformed artifact that fails parsing does not count as proof that a valid-but-unacceptable downgrade or stale artifact is rejected for the intended policy reason.

Recommended campaign target: at least 300 positive cases and 3,000 hard negatives across the verifier/update contract. Require zero false acceptance in the frozen negative corpus and no more than 1% false rejection in the positive corpus. These are campaign acceptance targets, not a universal statistical guarantee or certification.

## 6. Energy and resource efficiency

Publish:

- idle watts;
- watts at each offered load;
- joules per GB successfully forwarded;
- joules per million packets;
- performance per watt with and without security features;
- fan power and thermal state;
- CPU, memory and hardware-offload utilization;
- power during boot, update, recovery and idle.

The primary unit of comparison should be **successfully delivered authorized traffic per joule**, accompanied by throughput, latency, loss and security results. Do not hide service failures inside an efficiency score.

## 7. Comparison to commercial products and SOTA

Use at least three comparator sets:

1. same hardware with a reference software baseline;
2. similar-port-count and similar-price open/commercial appliances;
3. relevant enterprise security gateways tested using RFC 9411 / NetSecOPEN methodology.

Compare only like-for-like enabled features and link topology.

The programme should maintain a Pareto frontier over:

- forwarding and inspected throughput;
- p99/p99.9 latency;
- concurrent session and connection rate;
- security coverage and false outcomes;
- energy consumption;
- availability and recovery;
- hardware component coverage / assurance evidence;
- price, repairability and lifecycle support.

Do not collapse these into one score until a deployment-specific utility function and its weights are declared. Publish every axis and every disabled feature.

A defensible improvement claim must be one of:

- equal features and workload with higher throughput or lower latency;
- equal service and performance with less energy;
- equal performance with stronger independently verified security and recovery;
- equivalent performance/security at lower lifecycle cost;
- greater feature coverage/repairability without losing defined service guarantees.

## 8. Proposed programme acceptance goals

These goals are not claims about the current boards.

### Router/edge profile

- achieve at least 95% of the measured platform line-rate ceiling on the 1518-byte routed baseline where the silicon/ports support it;
- publish small-packet packet rate and CPU scaling instead of extrapolating from large frames;
- no silent firewall/ACL/NAT bypass under load, route churn or reboot;
- identify hardware-offloaded and software paths explicitly.

### Security-gateway profile

- publish RFC 9411-compatible test results for every security function claimed;
- publish throughput, concurrent connection capacity, connection rate and HTTPS/TLS inspection outcomes independently;
- freeze and publish threat-corpus digests, signature versions, update dates and deviations;
- zero accepted malicious/invalid cases in the defined qualification corpus.

### Wireless profile

- publish multi-client aggregate and per-client performance under realistic interference;
- publish p99 latency and roaming interruption, not just PHY link rate;
- test WPA3 and feature interoperability against a declared client matrix;
- report regulatory domain and radio configuration.

### Assurance profile

- every required boot-chain and component measurement is either verified or explicitly marked as a gap;
- zero replay and cross-device acceptance in the frozen corpus;
- physical recovery is tested on the exact board/firmware combination;
- a green emulator result cannot satisfy a physical qualification gate.

### Efficiency and repairability

- report joules/GB at matched service levels;
- demonstrate restore-to-known-good after each tested update interruption;
- record exact replacement part/firmware compatibility;
- retain local operator recovery without vendor cloud dependency.

## 9. Result receipt

Each run must emit a machine-readable receipt containing:

- benchmark protocol version and exact sections used;
- profile ID and requirement digest;
- DUT serial/lot or privacy-safe pseudonymous identity, SKU, PCB revision and silicon stepping;
- every firmware/component identity;
- image, config, policy and SBOM digests;
- traffic generator, testbed calibration and topology;
- all knobs/feature states and any deviations;
- raw metric artifact digests;
- test start/end, ambient and device temperatures;
- sample counts, repetitions and uncertainty summaries;
- evidence class: simulated, emulated, physical measured, independently assessed;
- exact repository commit and toolchain identity;
- result state: pass, fail, invalid, incomparable, not exercised.

Missing required data is not a pass. A test skipped due to runner availability is not_exercised; a saturated traffic generator makes a performance result invalid or incomparable.

## 10. Existing tools to compose

- RFC 9411 and NetSecOPEN methodology for security appliances.
- RFC 2544 / 2889 / 9004 for their relevant forwarding/switching subtests.
- TRex for stateful/stateless traffic generation and client/server emulation.
- DPDK DTS for NIC/driver/offload functional testing.
- containerlab / KNE / FRR and Batfish through existing Luminous #1100 where appropriate.
- OpenConfig/gNMI for standard observations and telemetry.
- P4/P4Runtime only on hardware with a declared P4 architecture/compiler/runtime; P4 source is not inherently portable across targets.
- Linux eBPF/XDP only with verifier and kernel-version-specific qualification.

Do not write another generic packet generator, network emulator, or vendor configuration translator without a measured capability gap.

## 11. External source anchors

- RFC 9411: https://www.rfc-editor.org/rfc/rfc9411.html
- NetSecOPEN methodology versions 1.0 and 1.1: https://www.netsecopen.org/methodology/
- NetSecOPEN: https://www.netsecopen.org/
- RFC 2544: https://www.rfc-editor.org/rfc/rfc2544.html
- RFC 2889: https://www.rfc-editor.org/rfc/rfc2889.html
- RFC 9004: https://www.rfc-editor.org/rfc/rfc9004.html
- DPDK Test Suite: https://doc.dpdk.org/dts/test_plans/
- TRex: https://trex-tgn.cisco.com/
- OpenConfig gNMI: https://openconfig.net/rpc/
- P4 specifications: https://p4.org/specifications/
- Linux eBPF verifier: https://docs.ebpf.io/linux/concepts/verifier/

## 12. Board-specific DSA regression extension

The physical suite includes a regression for MxL862xx DSA switches: tagged customer VLANs must survive switch-port egress, and same-VLAN host-to-host ARP must work independently of router-local L3 reachability. Include VLANs with and without a router L3 interface; tagged/tagged, tagged/untagged and untagged/PVID permutations; cross-VLAN isolation; 802.1Q and 802.1ad single tags; 802.1Q-outer/802.1ad-inner QinQ where supported; runtime tag-protocol changes; LAG/member failover; and reboot persistence.

This is not redundant with a generic RFC 2889 throughput run. It tests forwarding semantics and isolation, not only frame rate. Use a passive TAP or validated mirror to observe actual wire tags; host captures can be affected by VLAN offload.

Regression source: [OpenWrt issue #25979](https://github.com/openwrt/openwrt/issues/25979) described the failure on BPI-R4 Pro 8X. The issue author later reported a physical 8X test of an earlier proposed patch variant for VLAN 70, tagged VLAN 50 and untagged LAN; that evidence does not qualify a later patch revision. [PR #26882](https://github.com/openwrt/openwrt/pull/26882) merged on 2026-11-25 a narrower management-tag fix; its final revision was built for a Pro 4E, and the PR described shared VLAN-aware/mixed-tag egress as separate follow-on work. Later discussion recorded 802.1Q-outer/802.1ad-inner QinQ egress still requiring physical regression. Do not call #26882 a blanket QinQ, tagged/untagged or LAG fix. Retest the exact current OpenWrt commit, DSA driver, board revision and switch firmware.

Use machine-readable SW-003, SW-004 and SW-005 in the v0.2 benchmark manifest and the detailed physical steps in SECURE_NETWORK_APPLIANCE_PHYSICAL_LAB_PROTOCOL_V0_1.md.

## 13. Status

This is a protocol definition and target-setting document. It contains no measured appliance performance, no independent certification, and no physical-security qualification. Every benchmark claim must be supported by retained raw artifacts tied to the exact tested hardware and software.
