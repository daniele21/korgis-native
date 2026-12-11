# P0 physical qualification — 2026-12-11

Source: private operator archives p0-suite-20261211-160046.zip, p0-cache6-20261211-163051.zip, p0-cache-sweep-20261211-165945.zip. Summary JSON files reopened; all seven campaigns completed, 16 canaries, 68 full runs; bitwise canary parity. Same 512 prompt, 256 teacher-forced tokens, no MTP. No formal release promotion.

| Comparison | Paired median decode ratio | Paired median estimated total-time ratio | Decision |
|---|---:|---:|---|
| Frozen DS4 vs consolidated | 1.023249 | .969899 | New exploratory reference; combined comparison only |
| 4 vs 2 GiB | 1.003929 | .993310 | Resource-efficiency candidate |
| 6 vs 2 GiB | .993383 | 1.004528 | No demonstrated throughput gain |
| 8 vs 2 GiB | .979506 | 1.014561 | Low-I/O diagnostic arm |
| 12 vs 2 GiB | .971708 | 1.001407 | No additional cache benefit on fixture |
| MoE Down static | 1.005435 | .992668 | Marginal; defer native promotion |
| MoE Down adaptive | 1.002464 | .997793 | Marginal; defer |
| GDN QKV/Z pair | 1.012082 | .987606 | Bounded candidate; regime confounding; deeper profiling |

Frozen reference mean 17.085 tok/s, consolidated 20.0933; 2/6 reference vs 0/6 candidate below 15. Paired median +2.325%, not +17.6% typical speedup. Single workload; no attribution to individual changes.

| Target GiB | Hits | Misses | Evictions | Logical pread bytes |
|---:|---:|---:|---:|---:|
| 2 | 61903 | 20017 | 19410 | 35419521024 |
| 4 | 74680 | 7240 | 5419 | 12810977280 |
| 6 | 77601 | 4319 | 1285 | 7642349568 |
| 8 | 77869 | 4051 | 288 | 7168131072 |
| 12 | 77869 | 4051 | 288 | 7168131072 |

Plateau at 8 GiB for this fixture, 79.76% fewer logical reads without better total decode. Logical reads are not physical SSD reads; CPU time is not wall time. Keep 2 GiB scientific control, 4 GiB resource candidate, 8 GiB low-I/O diagnostic. Do not select 12 GiB. Long decode, initial population and remaining evictions remain open. No default change.

Next: P0-5 producer-attributed Metal encoder diagnostics with matched observer controls at 2 and 8 GiB, then synchronization audit and hotspot-selected kernel/graph fusion. Existing stage-boundary counters cannot establish per-dispatch times within concurrent encoders, physical bandwidth, occupancy or tensor utilization. Preserve unknown/mixed attribution, distinguish raw summed durations from interval unions, compare against native timing and quantify observer effect before using hotspot rankings. No inserted GPU waits in the timed graph. Target 25 tok/s remains a research goal, not forecast.
