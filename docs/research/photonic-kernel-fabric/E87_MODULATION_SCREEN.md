# PEK E87 addendum: modulation-ratio screen

**Status:** synthetic screening only; no physical retarder or event camera measured.

## Result

At the Event Ellipsometer reference operating point (source retarder omega = 30 pi rad/s, 33.3 ms frame), a 3-seed sweep tested camera/source speed ratios 3:1 through 7:1 on one diagonal depolarizer.

| Ratio | Mean events | Nonzero-subspace condition | Relative Mueller error |
|---:|---:|---:|---:|
| 3:1 | 322 | 1.82e6 | 8.61 |
| 4:1 | 399 | 1.04e15 | 11.66 |
| 5:1 | 509 | 8.17 | 1.41e-6 |
| 6:1 | 617 | 8.75 | 1.84e-6 |
| 7:1 | 726 | 9.30 | 2.12e-6 |

In this limited model, 3:1 and 4:1 leave the 16-parameter design nearly non-identifiable. Ratios 5:1–7:1 are well-conditioned; 5:1 generates fewer events with similar numerical reconstruction error. This is a hypothesis for a physical modulation-schedule sweep, not a universal optimum.

## Limitations

Only one diagonal depolarizer, one initial-angle pair, ideal waveplates and ideal event thresholds were tested. Motor jitter, encoder error, retardance dispersion, optical insertion loss, refractory effects, detector bandwidth, real-world materials and actuator energy are omitted. Event count is not an energy measurement.

See the machine-readable receipt `results/pek_e80_e87_event_mueller_cycle.json` and the full E80–E87 report.