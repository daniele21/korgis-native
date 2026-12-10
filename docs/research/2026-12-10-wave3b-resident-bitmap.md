# Wave 3B — Ordered resident bitmap

Date: 2026-12-10. Status: completed screening; retain as experimental optimization candidate, not production-qualified.
Companion: [phase-aware cache and M6 decode regimes](2026-12-10-phase-aware-cache-and-m6-decode.md), [Wave 3A](2026-12-10-wave3a-scheduling.md).
Runner: [run-phase-cache-wave3b.py](../../scripts/run-phase-cache-wave3b.py), commits 8cd7f60dd6dcb5f2f4a74e153e0091a2250910ee and 6d180abf14d6e28cab769469f8b9a5d34740f98a.

## Design

Existing expert lookup is already direct by layer/expert. Victim enumeration scans an 80 x 512 entry universe, despite 94 prefill and 701 decode residents. Candidate B maintains a 5,120-byte ordered bitmap on install/clear, skipping invalid entries in the single, planned and batch reuse paths while preserving traversal order, hotness/LRU, protection and inflight eligibility. Other pruning paths unchanged. This is sparse enumeration, not O(1) eviction. A is original arm D. No QoS or pulse.

Source: operator-provided wave3b-20261210-144214/summary.json, parsed in full. 512 prompt, chunk 128, 256 teacher-forced decode tokens, same phase-cache reference. Four 16-token canaries, 8 unprofiled pairs and 4 separate profile pairs, 24 measured runs (6,144 decode tokens). Balanced order, seed 20261210. Original order AB AB BA BA BA AB BA AB; profile BA AB AB BA.

Binary SHA256:
- Original A c0ddf2e3fddb436f13c8764d786ac69b4856bc29a2f310dc3583d3d5f0b52b19
- Original B 2fb91bb0b4a3a981aeab98ea84d98ec27ac5621db3f3acc741ffc06bb8c4aee1
- Profile A 9629ad88772b6c1d4da95c4bb5727de3bebbfff0bcc74ab7e7fd0c950b95527b
- Profile B ce3606bd5cbc35ff19711184ee6f9d7ab90147ccb54ced714c47d25c8d4d91df

## Unprofiled performance

| Pair | A tok/s | B tok/s |
|---|---:|---:|
| 1 | 19.969 | 20.613 |
| 2 | 18.477 | 20.598 |
| 3 | 18.176 | 20.591 |
| 4 | 18.409 | 20.655 |
| 5 | 10.353 | 20.629 |
| 6 | 10.018 | 19.191 |
| 7 | 20.141 | 11.322 |
| 8 | 10.325 | 20.626 |

| Metric | A | B |
|---|---:|---:|
| Median tok/s | 18.293 | 20.605 |
| Mean tok/s | 15.734 | 19.278 |
| Minimum tok/s | 10.018 | 11.322 |
| Maximum tok/s | 20.141 | 20.655 |
| Runs >=18 | 5/8 | 7/8 |
| Runs >=20 | 1/8 | 6/8 |
| Runs <15 | 3/8 | 1/8 |
| Population CV % | 27.42 | 15.79 |
| Median prefill tok/s | 294.230 | 294.362 |
| Median first step wall ms | 1807.433 | 1802.762 |
| Median native end-to-end ms | 15743.822 | 14161.718 |

B wins 7/8; median paired speed ratio 1.12742; ratio of medians 1.12642. Pairs 5,6,8 move from slow to faster regime; pair 7 reverses. Within the four pairs in which both runs exceed 18 tok/s (1–4), paired ratios range 1.032–1.133; mixed regime time can remain within such runs. Not a causal estimate of hardware-state effects.

## Profiling and mechanism

| Metric (median per 256-token decode) | A | B |
|---|---:|---:|
| Examined entries | 350289920 | 5970671 |
| Reuse scan calls | 8552 | 8552 |
| Reuse scan ms | 883.771 | 161.977 |
| Load preparation ms | 1189.953 | 661.161 |
| Expert binding ms | 3355.400 | 3416.496 |
| GPU execution ms | 12092.234 | 13563.096 |
| Command-buffer waits | 20020 | 20020 |
| Decode tok/s | 15.989 | 15.070 |

Entries reduced 98.2955% (58.67x), identical in all four pairs; scan time median reduced 81.6721% (5.46x); load preparation median reduced 44.44%. Timing counters overlap; do not sum them. Prefill examined entries 4382720 vs 10045 (-99.77%). Counts refer to expert entries evaluated, not all bitmap words visited.

| Profile pair | A tok/s | B tok/s | A scan ms | B scan ms |
|---|---:|---:|---:|---:|
| 1 | 19.961 | 10.824 | 415.441 | 229.891 |
| 2 | 13.861 | 11.011 | 1160.812 | 230.673 |
| 3 | 18.117 | 19.130 | 606.730 | 94.063 |
| 4 | 10.141 | 20.612 | 2140.818 | 79.114 |

B wins 2/4 profiled pairs; median paired ratio 0.92515, median throughput -5.75%. Scan time improves in all pairs even with differing hardware regimes. Descriptive comparison of mostly fast A p1 vs fast B p4: scan 415.441 vs 79.114 ms, preparation 558.417 vs 325.598 ms, decode 19.961 vs 20.612 tok/s. All-slow A p4 vs B p1/p2: scan 2140.818 vs median 230.282 ms, decode 10.141 vs median 10.918 tok/s. These are post-hoc unmatched regime comparisons, not randomized effect estimates. B profile p3 still slows in final 32 tokens; B profile p1/p2 remain slow throughout. No hardware telemetry in this wave.

## Correctness

All four canaries bitwise pass (16 logits hashes and frontier array). All 14 candidate runs have successful resident membership audit at prefill and decode. All 10 profiled runs have identical ordered eviction hashes for equal length. Prefill hash 7409327208440709122; 256-token cumulative decode hash 3459089153294638618. Compact 64-bit trace hashes verify this fixture, not arbitrary traces. All 24 measured runs have the same prefill counters and decode deltas: 61903 hits, 20017 misses, 19410 evictions, 35419521024 logical pread bytes. No additional swap growth, no mlock failures; max measured RSS approximately 6.791 GiB (including canaries 6.800 GiB). Full model hash not reverified.

## Decision and next steps

Keep resident bitmap B as experimental baseline for subsequent structural optimizations: confirmed reduction of algorithmic work and scan time with favorable unprofiled throughput. Not qualified for main: minimum <18, CV >10%, 8 unprofiled trials rather than 20. Profile throughput does not establish a uniform end-to-end advantage; hardware regimes remain. No production code change.

Next Wave 3C: inspect the remaining preparation cost (approximately 0.23 s in fast B and 0.71 s in slow B after subtracting nested scan time, only if nesting confirmed in code). Measure allocations before choosing preallocation; preserve bitmap and original victim sequence. If allocation work is minor, move to synchronization reduction instead. Wave 4: ~78 command-buffer waits/token and 40 expert selection calls/token remain unchanged, so dependency-aware synchronization reduction is a larger potential lever. Final qualification requires 20 comparable unprofiled trials, median >=20, min >=18, CV <10%, parity and zero swap growth; broader prompt/context and server validation before main.
