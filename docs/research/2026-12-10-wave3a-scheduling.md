# Wave 3A — Worker QoS and bounded CPU activity

Date: 2026-12-10. Status: completed screening; no candidate promoted.
Companion: [phase-aware cache and M6 decode regimes](2026-12-10-phase-aware-cache-and-m6-decode.md).
Runner: [run-phase-cache-wave3a.py](../../scripts/run-phase-cache-wave3a.py), introduced at e809b9312fa3e2dcf532cbeb7d0054c17ee60340.

## Design and evidence provenance

Operator artifact: wave3a-20261210-130548/summary.json. Original phase-cache reference: phase-cache-20261210-104535. Apple M6 / 32 GiB, same Qwen4 model and fixture, arm D, prompt 512, chunk 128, context 2048, teacher-forced decode 256. Four 16-token parity canaries and 32 full runs; eight balanced four-arm blocks. Seed 20261210; orders 0132, 3021, 1203, 2310, 3021, 0132, 2310, 1203. No power telemetry. Same minimally instrumented candidate for every arm.

- E0: unchanged worker QoS, no pulse.
- E1: targeted worker QoS user initiated (25), no pulse.
- E2: unchanged worker QoS, one bounded register-only CPU pulse thread with user-initiated QoS, nominal 2 ms busy / 8 ms sleep.
- E3: both interventions.

Actual observed worker role in all 36 runs: nine pread-pool workers; no async-loader or fallback worker observed. All relevant workers reported baseline QoS 21 and requested/actual 25 in E1/E3, without errors. Pulse busy-window elapsed fraction ~15.03–15.24% across full pulse runs (not actual CPU residency or CPU-time fraction). Main thread unchanged; no affinity or driver intervention.

Candidate binary SHA256: c3720c1f867f7a18669145b817b22dd9bf0bef734f4b2243ce8e2ef211ecd76e.
Candidate source SHA256:
- ds4.c: ebe72608e7d36478267a10449c8f6c0893344ecc8b893b9dbb023d3bfcea6964
- ds4_metal.m: 3b34fc4fe029668341afb780dbca85649f6d47a972d5fb926cc0abbde7aefd8b
- ds4_bench.c: 35ad67fc8b2b659dc37f108cc913680fab91e355624d11f1777a8c34f1f3577a

## Results

Decode wall tok/s, by block (rounded):

| Block | E0 | E1 | E2 | E3 |
|---|---:|---:|---:|---:|
| 1 | 11.50 | 20.26 | 10.38 | 10.08 |
| 2 | 10.07 | 11.33 | 10.15 | 9.77 |
| 3 | 20.35 | 20.17 | 10.16 | 10.50 |
| 4 | 20.33 | 15.13 | 10.88 | 10.02 |
| 5 | 18.59 | 14.55 | 12.04 | 9.83 |
| 6 | 10.24 | 9.86 | 10.01 | 10.18 |
| 7 | 10.27 | 9.80 | 10.46 | 9.81 |
| 8 | 20.16 | 10.06 | 11.05 | 10.29 |

| Metric | E0 | E1 | E2 | E3 |
|---|---:|---:|---:|---:|
| Median | 15.044 | 12.942 | 10.417 | 10.052 |
| Mean | 15.189 | 13.895 | 10.639 | 10.062 |
| Minimum | 10.075 | 9.804 | 10.006 | 9.770 |
| Maximum | 20.353 | 20.255 | 12.040 | 10.502 |
| Runs >=18 | 4/8 | 2/8 | 0/8 | 0/8 |
| Runs >=20 | 3/8 | 2/8 | 0/8 | 0/8 |
| CV % (population) | 31.04 | 29.69 | 5.91 | 2.39 |
| Median prefill tok/s | 290.57 | 286.91 | 288.86 | 290.34 |
| Median native first step wall ms | 1828.76 | 1853.47 | 1840.06 | 1835.80 |

All four canaries passed bitwise parity. All 32 full runs: identical decode cache deltas (61903 hits, 20017 misses, 19410 evictions, 35419521024 logical pread bytes), zero swap growth, peak RSS <=6.791 GiB. Model full hash not reverified. Median process user/system CPU seconds: E0 3.075/18.235; E1 3.555/20.630; E2 8.66/25.165; E3 8.83/26.575. These include startup/prefill and pulse CPU time; not decode-only measurements.

Block-matched contrasts (tok/s, mean across 8 blocks; median in parentheses):
- E1-E0: -1.293 (-0.421); positive in 2/8.
- E2-E0: -4.550 (-3.834); positive in 2/8.
- E3-E0: -5.127 (-5.086); positive in 0/8.
- E3-E2-E1+E0: +0.716 (+0.538); variable sign, not evidence of a stable interaction.
- Descriptive factorial main effects (mean of within-block contrasts): worker QoS -0.935; pulse -4.192 tok/s.
- 6/16 runs without pulse >=18 tok/s vs 0/16 with pulse. Not independent Bernoulli trials; do not infer a definitive probability or p-value from pooling.

## Interpretation and decision

Neither intervention qualifies. QoS elevation of the active pread workers alone does not stabilize the fast regime; bounded CPU pulse is associated with consistently slow throughput, opposite the intended effect. Stability at a low throughput is not success. No evidence that boosting arbitrary CPU activity is a useful production solution. Keep D with no intervention. The prior Wave 2B hardware-state association remains valid, but this run has no frequency, thread residency or thermal data; cannot claim the pulse changed core placement or GPU frequency, or prove a DVFS causal mechanism. Pulse adds competition and process work. Single host, fixed workload, eight observations per arm, possible inter-run state/carryover.

Next: prioritize Wave 3B direct expert-to-slot indexing with eviction semantics preserved, followed by verified allocation reduction and synchronization work. Optional targeted telemetry replication (E0 vs pulse) only if it answers a concrete hardware question; do not promote pulse or QoS as defaults. Qualification remains 20 comparable runs, median >=20, min >=18, CV <10%, parity and zero swap growth. No engine production change or main merge.
