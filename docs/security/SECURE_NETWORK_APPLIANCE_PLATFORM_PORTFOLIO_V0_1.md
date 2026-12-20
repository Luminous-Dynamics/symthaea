
# Secure Network Appliance — Platform Portfolio and Qualification Strategy v0.1

**Status:** candidate down-selection; no procurement or hardware qualification implied.  
**Parent:** SECURE_NETWORK_APPLIANCE_REFERENCE_ARCHITECTURE_V0_1.md

## 1. Decision: use a platform portfolio, not one universal board

The programme has three different research needs:

1. affordable network-software and recovery experiments;
2. higher-speed wired and wireless networking experiments;
3. physical measured-boot and device-attestation qualification.

No currently reviewed candidate is demonstrated to satisfy all three. Selecting one board and silently assuming it has the missing properties would produce misleading claims.

Use three separate platform profiles and later join the evidence through exact hardware identities and test receipts.

## 2. Candidate profiles

### Platform A — OpenWrt One / AP-24.XY

**Primary role:** accessible low-cost edge router and recovery platform.

Published hardware properties include:

- MediaTek MT7981B / Filogic 820;
- dual Cortex-A53 at 1.3 GHz;
- 1 GB DDR4;
- one 2.5GbE and one 1GbE Ethernet interface;
- Wi-Fi 6 radio;
- 256 MiB SPI NAND;
- 16 MiB SPI NOR used for a normally write-protected recovery bootloader;
- M.2 PCIe Gen 2 x1 expansion;
- USB, MikroBUS, serial console, JTAG/SWD, external watchdog, and RTC.

**What it is good for**

- OpenWrt porting and reproducible firmware builds;
- router/firewall functional tests at 1GbE/2.5GbE class;
- recovery selection and recovery-media procedures;
- dual-flash update interruption experiments;
- power-loss and watchdog behavior;
- repairability, debug lifecycle, and ownership procedures;
- Wi-Fi 6 interoperability and multi-client tests.

**What it does not establish**

- A hardware root of trust or TPM 2.0 quote provider;
- a complete measured-boot chain;
- secure measurement of Wi-Fi, Ethernet, switch, PHY or recovery firmware;
- resistance to invasive physical attacks;
- 10GbE forwarding or NGFW-class throughput.

The presence of a protected recovery bootloader is a useful recovery property; it is not proof that normal boot or every component is cryptographically authenticated.

**Qualification note:** inspect the exact shipped board revision, bootloader source/configuration, recovery NOR write-protect behavior, debug enable/disable lifecycle, and flash-update logic before promoting any recovery claim.

### Platform B — Banana Pi BPI-R4

**Primary role:** higher-performance open router development and wired/wireless data-plane experiments.

Published hardware properties include:

- MediaTek MT7988A / Filogic 880;
- quad-core Cortex-A73 at 1.8 GHz;
- 4 GB or 8 GB DDR4;
- 8 GB eMMC and 128 MiB SPI NAND;
- two 10GbE SFP interfaces in the published configuration;
- four 1GbE Ethernet ports;
- Wi-Fi 6 / Wi-Fi 7 expansion options;
- two PCIe 3.0 x2 mini-PCIe slots for wireless NICs;
- M.2 expansion for NVMe or cellular modules;
- USB 3.2.

The platform vendor advertises an overall 36 Gbit/s Wi-Fi 7 platform capability. This is a platform marketing/design figure, not measured throughput for a particular BPI-R4 configuration. Do not use it as an acceptance result.

### Higher-capacity variant — BPI-R4 Pro 8X / 4E

The BPI-R4 Pro family should be considered alongside the original R4 rather than treating all MT7988 boards as one hardware profile.

The manufacturer's published 8X configuration lists:
- MediaTek MT7988A / Filogic 880;
- 8 GB DDR4;
- 8 GB eMMC and 256 MB SPI NAND;
- one 10G SFP+ WAN and one 10G RJ45 WAN combo interface;
- one 10G SFP+ LAN and one 10G RJ45 LAN combo interface;
- four 2.5G RJ45 LAN ports;
- one 1G RJ45 LAN port and one 1G FPC LAN connector;
- two mini-PCIe slots for Wi-Fi NICs, two M.2 M-key NVMe slots, three M.2 B-key cellular slots, plus USB and GPIO expansion.

The 4E and 8X variants are distinct board configurations. Current upstream OpenWrt source contains device definitions for both BPI-R4 Pro 4E and BPI-R4 Pro 8X. This establishes that device support is represented in the current upstream source tree; it does not establish that every release image, PHY configuration, switch-firmware path, or feature works identically.

The Pro 8X exposes a component-supply-chain and driver-compatibility issue more nuanced than "firmware is unavailable": the MxL862xx switch firmware is a separate component with its own update lifecycle. By December 2026, fwupd 2.1.10 lists MxL862xx support, and the public LVFS/fwupd record for an 8X identifies an MxL86282 update with trusted-payload and trusted-metadata flags. The firmware remains proprietary, and a trusted update path does not establish measured boot, source transparency, runtime correctness, or the state of a particular board. Pin the exact metadata snapshot, component GUID, CAB and payload digests, installed version, driver compatibility, and rollback procedure.

A concrete dataplane defect demonstrates why component trust and network behavior must be qualified together: OpenWrt issue #25979 documented same-VLAN host-to-host ARP failure on MxL862xx DSA ports even though router-local VLAN reachability worked. The egress-tagging fix merged in OpenWrt PR #26882 on 2026-11-25; the merging PR records that full hardware regression of the final revision, including mixed-tag behavior, was still pending. This is a regression target, not evidence that all Pro 8X images are qualified.

**Qualification implication:** BPI-R4 Pro 8X remains the stronger high-port-count networking candidate, but MxL switch firmware, DSA driver/tagger, PHY firmware and combo-port configuration are all part of the DUT's functional and security boundary. Include every firmware digest and driver revision in each run identity. See [BPI-R4 Pro 8X boot and component trust audit](BPI_R4_PRO_8X_BOOT_AND_COMPONENT_TRUST_AUDIT_V0_1.md) and [physical lab protocol](SECURE_NETWORK_APPLIANCE_PHYSICAL_LAB_PROTOCOL_V0_1.md).

**What it is good for**

- 10GbE SFP routing and switching experiments;
- high-rate NAT, ACL, IPv4/IPv6 and VPN tests;
- multi-port and multi-flow tests;
- Wi-Fi 7 module interoperability and airtime measurements;
- hardware offload comparisons;
- energy and throughput-per-watt studies at higher network rates.

**Important boot-chain finding**

MediaTek's official U-Boot/ATF build documentation for the Filogic platform explicitly lists dual-FIP, dual-boot, secure boot, and image verification as features of its official U-Boot path. The MediaTek OpenWrt 25.12 user guide separately instructs builders to select that bootloader with the bootloader=1 build option. This is materially different from the OpenWrt community bootloader path, which the same guide describes as using a different recovery/boot-menu approach.

This means the BPI-R4 should be classified as **secure-boot-capable in a specific vendor bootloader configuration**, not as a board with no secure-boot path. It does not yet qualify as a physically secure-booted appliance.

The documentation does not, by itself, demonstrate:
- whether a particular retail board has secure-boot enforcement enabled in its immutable boot stage or fuse state;
- which signing keys are enrolled, where private keys are held, or how ownership/key rotation works;
- whether every boot stage and recovery path is authenticated under a hardware-protected trust anchor;
- anti-rollback enforcement and monotonic version state;
- measured boot, TPM/TEE quote generation, or remote-verifiable component measurements;
- secure update and downgrade resistance across all boot and recovery modes.

The MediaTek guide also warns that its bootloader and OpenWrt community bootloader have different flash/partition layouts, and that switching between them can damage the bootloader or render the board unbootable. Therefore a qualification must freeze the exact bootloader family, build revision, flash layout, board revision, and update procedure.

**What it does not establish**

- TPM 2.0 or externally verifiable hardware attestation;
- remote-verifiable measured boot across the SoC, bootloader, switch, PHY and radio;
- the production key-provisioning, fuse-lock, anti-rollback and lifecycle state of a retail board;
- published component-level firmware provenance for every device;
- independent production security qualification.

**Qualification note:** inspect the SoC boot ROM trust chain, MediaTek official BL2/ATF/U-Boot source and config, secure-boot key provisioning, fuse/OTP lock state, image-verification behavior, downgrade tests, recovery behavior, TrustZone/TEE capabilities, debug lifecycle, switch/PHY/Wi-Fi firmware path, and exact board/release provenance. Until independently tested, classify the secure-boot feature as vendor-documented capability, with enforcement and measurements unknown.

### Platform C — x86-64 multi-NIC appliance with physical TPM 2.0

**Primary role:** physical Linux TPM2/IMA, measured-boot, update and verifier qualification.

Minimum candidate requirements:

- physical TPM 2.0 with a documented manufacturer and firmware revision;
- UEFI Secure Boot support and an inspectable event-log acquisition path;
- working TPM device access from a maintained Linux kernel;
- at least two independent Ethernet interfaces, preferably 2.5GbE or faster;
- an upgradeable storage device and documented recovery path;
- serial or local console access;
- sufficient RAM and CPU for OpenWrt x86, a Linux router image, or a qualified firewall profile;
- documented thermal and power envelope.

**What it is good for**

- physical nonce-bound TPM quote tests;
- event-log replay and PCR verification;
- Linux IMA collection and TPM↔IMA provenance;
- physical key provisioning and rotation;
- update interruption and recovery;
- multiple independent traffic-generator profiles;
- comparison against commodity x86 firewall appliances.

**What it does not automatically establish**

- open firmware or a fully transparent boot chain;
- measurement of every NIC, onboard controller, storage device, firmware capsule or peripheral;
- resistance to firmware defects or malicious firmware;
- physical tamper resistance;
- trust in the host OS merely because a TPM quote validates.

A discrete TPM does not repair a weak or undocumented firmware chain. The exact board/UEFI/TPM configuration must be qualified as a unit.

## 3. Comparison matrix

| Property | OpenWrt One | BPI-R4 | x86 + TPM2 |
|---|---|---|---|
| Primary use | low-cost router / recovery | higher-speed router / AP | measured-state / security testbed |
| Ethernet class | 2.5G + 1G | 2 × 10G SFP + 4 × 1G | exact NIC dependent |
| Wireless | Wi-Fi 6 | Wi-Fi 6/7 modules | add-in radio dependent |
| Recovery architecture | dual flash / protected recovery NOR | to be audited by exact revision | board-specific |
| Physical TPM2 | not established by cited board spec | not established by cited board spec | required selection criterion |
| Measured boot | not established | not established | possible; must be physically demonstrated |
| Component attestation | not established | not established | NIC/platform coverage still needs work |
| Open hardware/software | OpenWrt community design and firmware support | public development board and OpenWrt ecosystem | varies by board and NIC |
| Best first contribution | recovery / low-end router profile | performance / radio profile | physical assurance profile |

Use three-valued evidence throughout: verified, not_supported, and unknown. Do not convert unmentioned vendor data into not_supported, or lack of a feature into proof of insecurity. Keep source and inspection provenance for each claim.

## 4. Platform down-selection method

Before buying or nominating a board, fill the following record with primary-source evidence:

- exact product SKU, PCB revision, component revision and serial/lot identity;
- SoC and immutable ROM description;
- boot ROM and first-stage firmware source availability;
- bootloader source, config and signing/verification flow;
- secure boot and measured boot support;
- TPM/secure-element model, firmware and key lifecycle;
- PCR/event-log format and ability to verify the quote;
- NIC, switch, PHY, radio and storage controller models;
- firmware source, update mechanism, authentication, rollback and recovery for each component;
- physical debug interfaces, production disablement and authorized service path;
- flash layout, write protection and recovery behavior;
- watchdog behavior and independent reset control;
- power, thermal and regulatory limits;
- kernel/driver support and maintenance status;
- licensing, BOM, replaceable components and supply continuity;
- independent test access and raw-data availability.

Every field must carry a source URL or inspection receipt, the source date, the exact hardware revision to which it applies, and an assurance status.

## 5. Recommended first-lab composition

A practical first laboratory can combine:

- OpenWrt One as the inexpensive recovery and edge baseline;
- BPI-R4 as the higher-rate wired/Wi-Fi platform;
- one x86 multi-NIC TPM2 platform as the physical attestation verifier target;
- a separate Linux traffic-generator host with sufficient NIC capacity;
- a managed switch or direct cabling arrangement whose own capacity does not bottleneck tests;
- a separate management/recovery network to avoid locking out the test operator.

Do not let the device under test act as its own independent traffic generator, verifier, time authority, or evidence archive.

## 6. When custom hardware becomes justified

Do not design a custom router SoC merely to obtain a product label or an attractive board diagram.

A custom board/carrier becomes justified only after the measured capability gaps are known:

- a secure root-of-trust interface missing from available network SoCs;
- no acceptable update/recovery architecture;
- inaccessible or unmeasured network components;
- insufficient hardware acceleration for a defined traffic profile;
- unacceptable watts/bit or latency under an explicit feature set;
- unacceptable repairability, component lifecycle or ownership constraints.

A custom integrated root of trust is a later possibility, not a prerequisite for the first qualified appliance.

## 7. External source anchors

- OpenWrt One official board documentation: https://docs.banana-pi.org/en/OpenWRT-One/BananaPi_OpenWRT-One
- OpenWrt One manufacturer information: https://www.banana-pi.com/en/bananapi-router/173.html
- BPI-R4 official hardware documentation: https://docs.banana-pi.org/en/BPI-R4/BananaPi_BPI-R4
- BPI-R4 Pro 8X / 4E official hardware documentation: https://docs.banana-pi.org/en/BPI-R4_Pro/BananaPi_BPI-R4_Pro
- Upstream OpenWrt BPI-R4 Pro 4E / 8X device definitions: https://github.com/openwrt/openwrt/blob/main/target/linux/mediatek/image/filogic.mk
- BPI-R4 Pro MXL switch firmware discussion: https://forum.banana-pi.org/t/bpi-r4-pro-mainline-openwrt/26162/198
- MediaTek BPI-R4 U-Boot/ATF flashing guide: https://github.com/mediatek/mtk-openwrt-feeds/blob/main/autobuild/unified/doc/Flash_BananaPi_BPI-R4.md
- MediaTek OpenWrt 25.12 platform/bootloader guide: https://github.com/mediatek/mtk-openwrt-feeds/blob/main/autobuild/unified/doc/MediaTek_OpenWrt_2512_User_Guide.md
- BPI-R4 getting started: https://docs.banana-pi.org/en/BPI-R4/GettingStarted_BPI-R4
- OpenTitan current availability and product information: https://lowrisc.org/opentitan/
- OpenTitan roadmap: https://opentitan.org/roadmap/
- Caliptra 1.0: https://www.opencompute.org/marketplace/it-infrastructure/caliptra-1-0/

## 8. Claims ceiling

This document is a candidate selection and qualification plan. It does not report procurement, physical inspection, measured throughput, TPM quote verification, Secure Boot qualification, physical power-loss testing, or security certification for any listed board.
