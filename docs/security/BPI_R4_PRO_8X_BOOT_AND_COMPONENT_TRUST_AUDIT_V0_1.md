# BPI-R4 Pro 8X — Boot-Chain and Component Trust Audit v0.1

**Status:** source-backed desk audit; physical qualification not performed.  
**Audit date:** 2026-12-20  
**Parent:** [Secure Network Appliance reference architecture](SECURE_NETWORK_APPLIANCE_REFERENCE_ARCHITECTURE_V0_1.md)  
**Related work:** [NET-HW-001 / issue #14643](https://github.com/Luminous-Dynamics/symthaea/issues/14643), [benchmark protocol v0.2](SECURE_NETWORK_APPLIANCE_BENCHMARK_PROTOCOL_V0_2.md)

## 1. Decision

Treat the BPI-R4 Pro 8X as a **high-port-count networking and switch-driver qualification candidate**, not as a qualified secure appliance.

Public evidence describes the hardware and upstream build path. It does not establish the state of a particular retail board's immutable boot root, key provisioning, secure-boot enforcement, measured boot, recovery protection, or every peripheral firmware component.

Keep these distinct:
- **Capability:** documentation/build configurations expose a feature.
- **Provisioning:** the exact device has intended keys, fuses, locks and policy.
- **Enforcement:** invalid or downgraded images are rejected by the device.
- **Measurement:** relevant state is represented in trustworthy, fresh measurements.
- **Appraisal:** an independent verifier checks measurements against versioned references and policy.

Only physical experiments on an exact board revision can promote the last four claims.

## 2. Board identity and dataplane shape

Banana Pi's published 8X specification lists a MediaTek MT7988A quad-core Cortex-A73, 8 GB DDR4, 8 GB eMMC, 256 MB SPI-NAND, two 10G SFP+/RJ45 combo pairs, four 2.5G RJ45 LAN ports, one 1G RJ45 LAN port and one 1G FPC LAN connector. Each SFP+/RJ45 pair is mutually exclusive. The vendor states that 8X port selection is automatic based on the connected interface; 4E uses a different U-Boot configuration path. The 1G FPC connector is not a standard external RJ45 interface and requires pinout/electrical qualification before use. Do not treat 8X and 4E as one benchmark identity.

These are vendor-published properties, not measured performance or secure-lifecycle evidence. Freeze the exact board label, PCB revision, SoC stepping, memory/storage configuration, PHYs, transceivers and firmware before comparison.

## 3. Boot chain: what public source actually establishes

Current upstream OpenWrt source defines BPI-R4 Pro 8X as a distinct Filogic device and builds separate boot artifacts:
- BL2 preloader images for eMMC, SD/MMC and SPI-NAND boot paths;
- BL31 + U-Boot FIP artifacts for those boot paths;
- an eMMC GPT artifact;
- recovery/initramfs and FIT-based system images.

The 8X recipe selects the MT7988 combined 4-bank DRAM configuration. The upstream U-Boot package recipe also defines board-specific 8X U-Boot configurations for eMMC, SD/MMC and SPI-NAND.

This is evidence of public build composition and boot-media variants. It does **not** prove that a production unit runs those exact artifacts, that a trusted key is anchored in immutable hardware, that secure boot is provisioned/enforced, or that recovery/update paths have equivalent authentication.

MediaTek's current MT7988 documentation describes a separate official U-Boot/ATF flow and advertises secure boot and image verification among features of that bootloader family. Its examples are for MT7988 reference platforms and BPI-R4; do not silently treat that as a board-specific 8X provisioning record. The guide also documents that MediaTek and OpenWrt bootloader families can have different partition/flash layouts. Mixing them without an exact tested procedure is a recovery risk.

### Boot-chain claims table

| Claim | Evidence available | Current state | What promotes it |
|---|---|---|---|
| MT7988A board identity | Vendor board specification | vendor-documented | Inspect SoC marking and board revision |
| BL2 / BL31 / U-Boot artifacts exist | Upstream OpenWrt recipes | source-observed | Rebuild from pinned source and compare deployed binary digests |
| MediaTek bootloader family supports secure boot / image verification | MediaTek MT7988 build guide | vendor-documented capability | Identify exact 8X bootloader, configuration, key hierarchy and immutable anchor |
| Secure boot is enabled on a retail 8X | No device-specific fuse/key receipt found | unknown | Read-only fuse/OTP and boot-state inspection plus invalid-image rejection |
| Measured boot / remote attestation on 8X | No exact physical quote/event-log path found | unknown | Fresh hardware-backed measurements and independent verification |
| Anti-rollback | No device-specific monotonic-state receipt found | unknown | Reject stale but correctly signed image; verify protected version floor |
| Recovery path authenticated | Public recovery images exist | unknown | Altered-image, interrupted-update and corrupted-primary-slot testing |

**Do not flash a different bootloader family during initial discovery.** First capture the running layout, exact versions, boot variables, partition table and verified recovery plan. Keep initial testing non-destructive until recovery is demonstrated on that exact board.

## 4. Component trust inventory

The trust boundary is larger than the main SoC:

1. SoC BootROM, BL2, BL31/TF-A, U-Boot and any TEE;
2. eMMC, SPI-NAND, SD boot media and recovery images;
3. Linux kernel, device tree, root filesystem, packages and configuration;
4. MxL862xx Ethernet switch firmware and DSA driver/tagger;
5. Ethernet PHY firmware and 10G combo-port path;
6. Wi-Fi radio firmware and wireless module, if populated;
7. WED/offload firmware and DMA/packet-acceleration path;
8. power-management, watchdog, EEPROM and board-controller devices;
9. UART/JTAG/debug paths and factory provisioning interfaces.

The current upstream OpenWrt image recipe for 8X adds an AEONsemi AS21xxx firmware package and board-specific PHY/SFP overlays. The shared Pro image recipe includes MxL862xx DSA support and MediaTek wireless/WED firmware packages. Each separate firmware-bearing component belongs in the run identity and evidence manifest.

### MxL862xx firmware: updated assessment

The switch firmware is not simply an undocumented binary that must be trusted because of its filename:

- Banana Pi publishes 1.0.85 firmware artifacts for the Pro family.
- fwupd 2.1.10 lists MaxLinear MxL862xx support.
- The public LVFS/fwupd device report for a BPI-R4 Pro 8X identifies an MxL86282 update with **Trusted payload** and **Trusted metadata** flags and a checksum.
- The firmware remains proprietary. Trusted update metadata does not make its source auditable, prove runtime correctness, or prove that a specific board's installed image matches that release.
- Earlier reports document checksum/rollback uncertainty; later reports show that a firmware update alone did not fix every DSA/VLAN behavior.

Qualification must use the official LVFS/fwupd trust path where supported, record the exact metadata snapshot, CAB and extracted payload digests, verify metadata/payload with the pinned trust database, identify the target component/GUID, capture installed version after reboot, and exercise rollback/recovery on a recoverable unit. A flashing command that reports bytes programmed is not a qualification result.

## 5. A concrete upstream networking regression to benchmark

OpenWrt issue #25979, filed 2026-10-18, documented failed host-to-host ARP between MxL862xx DSA user ports on tagged VLANs on a BPI-R4 Pro 8X, while each host could still reach the router's VLAN interface. The reported behavior remained after updating switch firmware from 1.0.70 to 1.0.85.

The investigation isolated an egress rule that could strip a customer VLAN tag from frames switched directly between user ports. OpenWrt PR #26882 merged a fix on 2026-11-25. The PR says its final revision was compiled for a BPI-R4 Pro 4E, while full hardware regression of that revision—including mixed-tag behavior—was still pending. Treat this as a regression target, not blanket qualification of every 8X firmware/driver combination.

### Required DSA regression matrix

| Test | Positive expectation | Negative/control expectation |
|---|---|---|
| Same-VLAN L2 reachability | Hosts on separate DSA ports resolve ARP and exchange frames | Router-local reachability alone is not a pass |
| Tagged customer VLAN | VID is preserved end-to-end on egress | No customer VID silently stripped or rewritten |
| Multiple tagged VLANs | Each VLAN forwards only to configured members | No cross-VLAN leakage |
| Untagged/PVID path | PVID traffic is untagged only where configured | Tagged VLANs are not emitted untagged |
| 802.1Q / 802.1ad | Declared stacked-tag behavior is preserved | No unintended inner/outer tag stripping |
| Port isolation | Same-VLAN hosts communicate only when policy permits | Isolation tests fail closed |
| Reboot persistence | Effective hardware VLAN rules match declarative config after reboot | Manual transient ASIC state is not accepted as durable |
| Firmware/driver pair | Exact firmware + driver combination passes all tests | A version label alone is insufficient |

Use a passive Ethernet TAP or validated mirror path to inspect actual wire tags. Host packet captures can be affected by NIC VLAN offload and are not alone definitive. Capture switch counters, DSA state, bridge FDB, VLAN tables, kernel logs and packet observations together.

## 6. Physical sample qualification requirements

### 6.1 Identity and provenance

- Photograph labels and PCB revision; keep serial number private in the local evidence archive.
- Record SoC stepping, DRAM configuration, storage part numbers and switch/PHY/radio IDs.
- Capture bootloader banner/version/environment, boot medium, partition map and image digests.
- Bind each run to exact OpenWrt commit, build config, kernel, device tree, driver, switch firmware, PHY firmware, radio firmware and package digests.
- Obtain build provenance for redistributable artifacts and vendor release metadata for proprietary artifacts.

### 6.2 Boot and recovery

- Map immutable BootROM to every mutable boot stage and fallback.
- Identify the trust anchor and exactly what it authenticates.
- Inspect secure-boot key enrollment and fuse/OTP state using documented read-only procedures.
- Test invalid, modified, wrong-key and stale-but-signed images on a recoverable development unit.
- Verify every boot medium and recovery path separately.
- Prove anti-rollback uses protected monotonic state, not a mutable userspace version file.
- Capture physical boot logs and, where available, a fresh nonce-bound quote plus replayable event log.
- Enumerate switch, PHY, Wi-Fi and recovery firmware outside that measurement chain.

### 6.3 Peripheral firmware lifecycle

- Pin LVFS metadata snapshot and fwupd version.
- Retain signed metadata, CAB digest, extracted payload digest, component GUID, version and release flags.
- Validate target identity before update.
- Test valid update, altered payload, wrong-device payload, downgrade, interrupted write and recovery.
- Confirm the running switch reports the expected firmware and the driver is compatible with its API.
- Verify a known-good rollback image and restoration method before upgrading.

### 6.4 No silent coverage promotion

Use the companion YAML states:

- **measured:** cryptographically represented in evidence tied to device and fresh challenge;
- **authenticated_not_measured:** signature/update chain demonstrated, but boot/runtime measurement absent;
- **observed_only:** version/log/ID observed without cryptographic binding;
- **vendor_documented:** only documented by a vendor/source;
- **unknown:** absent or inconclusive evidence;
- **not_supported:** hardware/protocol does not provide the property;
- **not_exercised:** test has not been run.

Do not collapse these to a percentage or "secure" badge. A high count of measured components cannot compensate for one critical unmeasured component that can rewrite forwarding behavior.

## 7. Candidate disposition

| Dimension | Assessment |
|---|---|
| High-rate wired dataplane research | promising candidate; measurement required |
| OpenWrt support | source-observed for distinct 8X target |
| Switch/PHY firmware provenance | partial; LVFS materially improves update verification |
| Secure-boot capability | documented in MediaTek bootloader family; exact 8X provisioning/enforcement unknown |
| Measured boot / remote attestation | unknown |
| VLAN/DSA behavior | upstream fix merged; exact 8X final-revision hardware regression still required |
| Recovery and rollback | unknown until physically exercised |
| Production security qualification | not qualified |

**Recommendation:** keep BPI-R4 Pro 8X in the candidate set for wired networking, DSA behavior, component firmware lifecycle and power/performance experiments. Use an x86 + physical TPM2 platform as the primary measured-boot testbed until 8X demonstrates hardware-backed measurements. Do not represent the 8X as a root-of-trust reference platform today.

## 8. Primary source record

- Banana Pi BPI-R4 Pro specification and firmware downloads: https://docs.banana-pi.org/en/BPI-R4_Pro/BananaPi_BPI-R4_Pro
- Upstream OpenWrt Pro device/image recipes: https://github.com/openwrt/openwrt/blob/main/target/linux/mediatek/image/filogic.mk
- Upstream OpenWrt MediaTek U-Boot recipes: https://github.com/openwrt/openwrt/blob/main/package/boot/uboot-mediatek/Makefile
- MediaTek OpenWrt 25.12 guide: https://github.com/mediatek/mtk-openwrt-feeds/blob/main/autobuild/unified/doc/MediaTek_OpenWrt_2512_User_Guide.md
- MediaTek BPI-R4 flashing guide: https://github.com/mediatek/mtk-openwrt-feeds/blob/main/autobuild/unified/doc/Flash_BananaPi_BPI-R4.md
- fwupd 2.1.10 release: https://github.com/fwupd/fwupd/releases/tag/2.1.10
- LVFS MaxLinear MxL862xx device: https://fwupd.org/lvfs/devices/com.maxlinear.mxl862xx.firmware
- Banana Pi / community MxL firmware discussion: https://forum.banana-pi.org/t/new-1-0-85-mxl-firmware/27876/4
- OpenWrt tagged-VLAN issue #25979: https://github.com/openwrt/openwrt/issues/25979
- OpenWrt DSA egress-tag fix PR #26882: https://github.com/openwrt/openwrt/pull/26882
- BPI MxL firmware/driver compatibility discussion: https://forum.banana-pi.org/t/bpi-r4-pro-maxlinear-switch-firmware-update/27023
- Reported 1.0.85 LAN-SFP autoneg/PCS issue: https://github.com/frank-w/BPI-Router-Linux/issues/215

## 9. Claims ceiling

This is a public-source desk audit. It does not report a BPI-R4 Pro 8X physically inspected by Luminous, measured boot, successful anti-rollback, verified recovery, measured throughput, a switch regression pass, or independent security assessment.
