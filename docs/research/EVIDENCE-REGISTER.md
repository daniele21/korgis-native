# Evidence register — 2026-12-11

Labels: **observed** = physical measurements, **screened** = passed bounded exploratory gate, **negative** = tested hypothesis not supported, **open** = not yet qualified. None imply release promotion. Earlier Wave 0–3 results below are prior operator reports/analysis, not a fresh raw-archive audit; Wave 7–9 summary archives reopened for this checkpoint. Exact archive contents remain local.

| Area / wave | Evidence | Decision / limitation |
|---|---|---|
| 0–1 cache | 1 vs 2 GiB target: prefill 255.66 vs 172.96, decode 7.91 vs 10.79 tok/s; estimated 64-token completion 9.39 vs 8.89 s. Phase D 94->701 experts, canary parity. | Observed trade-off; keep phase cache candidate; re-evaluate at stable QoS and larger capacities. |
| 2–3A scheduling | spontaneous ~10–20 tok/s regimes; pulse/priority experiments not robust. | Open cause. |
| 3B bitmap | earlier report ~98.3% fewer scan entries, ~81.7% lower scan duration; unprofiled throughput 18.29 vs 20.61 tok/s, profiled gain not reproduced. | Screened local algorithm; paired speedup confounded. |
| [4B/C graph](2026-12-10-wave4bc-graph-resource-evidence.md) | 626754 trace events, zero drops; 256 positions x 240 outer stage spans; 20k wrapper waits. Fast ~12.65 s, slow ~22.45 s; observed GPU union ~10.33 vs 14.99 s. CPU/GPU concurrent copy logical rates -58.7%/-21.2%. | Observed, not physical bandwidth/saturation. Existing overlap ~50% fast pread. |
| [5 operators](2026-12-10-wave5d-regime-hc-moe.md) | Encoder canary GDN 34.87%, MoE 27.74%, output 10.97%; multi-GEMV ~60.26% of raw GPU duration. BF16 tune no material consistent gain for dominant shapes. MoE Mid no clear gain. MoE Down 17 masks, 170/170 total MoE parity checks, median 1.3346x static NR2/SG4 and 1.4012x NR4/SG8. HC reuse 0/3 parity. | Down candidate; reject broad NR tuning and HC until parity. Timing canary changes encoder boundaries; not native shares. |
| [6 policies](2026-12-10-wave6-m6-policy-qualification.md) | Native Down screening prepared, no completed evidence in supplied archives. | Open; qualify under stable four-worker regime. |
| [7 Recount](2026-12-11-wave7-recount-scheduling.md) | 30/30, 10 canaries, 20 full. Background workers paired ratio .84106; ~99.7% worker CPU on E. Coordinator normally Interactive. Recount paired ratio .999485. | Screened observer; negative control only. |
| [8 pool/GPU](2026-12-11-wave8-phase-pool-gpu.md) | 44/44, 12 canaries. Utility median paired decode 1.001747, prefill 1.001028; six pairs without observer. 9/4 vs 4/4 prefill 1.065663; vs 9/9 decode .982063. GPU observer ratio .997931. Spontaneous 11.9967 vs 19.8102 tok/s, same configuration; coordinator E ~99.23 vs .04%, worker E ~97.77 vs 21.51%, observed GPU union 55.25 vs 41.04 ms/token. | Utility screened; cap works; root cause open. |
| [9 causality/recovery](2026-12-11-wave9-regime-recovery.md) | 44/44, 12 canaries; four-worker coordinator Background ~12.02 vs 19.87 tok/s; both Background ~10.21; six-cap 19.83–19.98. Four spontaneous triggers in 16 x 1024 runs; both sham and both reduction events failed sustained recovery; 0/2 actual changes. | Negative for single-shot recovery; six-worker screening not proof of stability. |

## Physical evidence locator
Operator archives (not committed): korgis-m6-kernel-evidence.zip; korgis-native-resource-evidence.zip; korgis-m6-wave5-evidence.zip; korgis-m6-wave7-recount.zip (m6-recount-native-20261211-110630); korgis-m6-wave8-evidence.zip (m6-wave8-{pool,utility,gpu}-20261211-115612); korgis-m6-wave9-evidence.zip (m6-wave9-{cause,static,recovery}-20261211-123432). Wave 7–9 total 118 runs, 34 canaries, 84 full. All reported completed. Wave 9 1024-token cache workload matched within length; no full logits parity for all benchmark tokens. Raw files retained by operator. Source hashes are recorded in each summary; multiple binaries rebuilt from identical source hashes may differ. Model size/lineage checked by runner, full artifact digest not repeatedly reverified.

## Common baseline and measurement caveats
Cache D standard 256-token decode 61903 hits, 20017 misses, 19410 evictions, 35419521024 logical pread bytes (138.36 MB/token, decimal); 75.57% hits. A logical read is not a physical SSD transfer. Recount CPU times cumulative; GPU interval union not kernel occupancy; outside observed GPU intervals not proven idle. Regime-conditioned comparison descriptive, not primary A/B. Workload fixed, no global cache purge. All candidate decisions remain exploratory until formal parity/quality/integration gates close.

## P0 physical campaigns
[Physical P0 results and provenance](2026-12-11-p0-physical-results.md): all seven campaigns completed; 16 bitwise canaries and 68 full runs. Consolidated candidate +2.325% median paired decode vs frozen DS4, 0/6 slow vs 2/6; capacity 8/12 GiB identical logical reads and evictions, no throughput gain. Native Down and GDN fusion small gains, defer promotion. See linked table for exact paired outcomes and cache counters.

## P0-5 physical profiling
[Results and P0-6A protocol](P0-6A-GEMV-ROOFLINE.md): 4/4 bitwise canaries, 8/8 full benchmarks. 793520 encoder records in four profiled full runs. 2 GiB paired observer ratio .46656 (slow regime), 8 GiB .99849; two fast 8 GiB profiles raw durations ~38.73 ms/token, Multi GEMV ~26.18 ms (67.6%). Diagnostic encoder timing not native per-kernel or physical utilization.

## Decision backlog
P0-6A real-weight GEMV/reference-read comparison implemented, awaiting physical qualification; output head specialization, synchronization audit, hotspot-guided projection kernels, cache lifecycle and long decode remain open. P1 loader and process policy, output projection; P2 quantization/MTP with separate quality gates. See [P0 plan](P0-QUALIFICATION.md).

- [Persistent engine / warm HTTP pilot](QWEN4-PERSISTENT-ENGINE.md) — December 14 historical/native/context discriminator results and next local HTTP experiment (not qualified).
- [Native strict refusals and static discriminator](QWEN4-NATIVE-PHASE-POLICY.md#2026-12-17--two-strict-native-refusals-raw-evidence-and-static-discriminator) — reviewed December 17 archive; historical 16/16, native partial 6/6 and 1/1 hashes matched but both strict cold-grow canaries stopped on pressure 2, zero swap. Static diagnostic pending; no full native parity/performance qualification.
- [Static strict refusal and reduced-residency discriminator](QWEN4-NATIVE-PHASE-POLICY.md#2026-12-17--strict-static-refusal-and-reduced-residency-discriminator) — 9/9 emitted historical hashes match, pressure 2 and zero swap even without growth; source audit and bounded reduced-cache diagnostic, pending physical result.
- [Reduced-cache refusal, host-state comparison and attribution gate](QWEN4-NATIVE-PHASE-POLICY.md#2026-12-17--reduced-cache-refusal-host-state-comparison-and-attribution-gate) — 94 admitted experts, no decode/phase completion observed, strict pressure 2 and zero swap; capacity screen closed, host attribution pending.

## Next upstream research (2026-12-25)

[M6 upstream optimization plan](QWEN4-M6-UPSTREAM-OPTIMIZATION-PLAN.md): planned intake of exact NEON top-k, existing MTP qualification, SSD/Metal overlap and effective M6 dispatch audit; host attribution is the strict baseline blocker. Secondary replay/checkpoint and tokenizer research. Upstream third-party results are hypotheses, not Korgis-native/M6 evidence. No new physical results, quality pass or promotion recorded by this plan.

## Qwen4 M6 streaming comparison (2026-12-26)

[P0.1 report](QWEN4-M6-P01-STREAMING.md) · [Request measurements](QWEN4-M6-P01-STREAMING.csv) · [Runbook](QWEN4-M6-CROSS-RUNTIME.md) · [Hybrid proposal](QWEN4-M6-HYBRID.md)

KN-06/07/21/22. Matched 2 GiB expert budget, four requested readers and
701 effective slots. Strict probe 4/4, two mirrored rounds, 32 measured
requests. Pressure 1 throughout, no observed swap growth or swapouts.
Native used 3.34% less summed HTTP time with MTP on than upstream. Only
the eight JSON answers finished naturally. Timing, memory and output
hashes support further experiments. End-to-end quality and formal gates
remain open. Keep the earlier warning-override campaigns separate.
