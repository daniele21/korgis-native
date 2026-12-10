# Wave 3C — Targeted allocation and preparation profiling

Date: 2026-12-10. Status: completed diagnostic; no allocation optimization promoted.
Companions: [phase-aware cache and M6 decode regimes](2026-12-10-phase-aware-cache-and-m6-decode.md), [Wave 3B](2026-12-10-wave3b-resident-bitmap.md).
Runner: [run-phase-cache-wave3c.py](../../scripts/run-phase-cache-wave3c.py), commit 2ddf197ffab4c8e51a85548e406509e43208d351.

## Method and provenance

Operator-provided Wave 3C summary.json (full report supplied in chat); previous result directory wave3b-20261210-144214. Same Apple M6 / 32 GiB host, Qwen4-35B-A3B mixed GGUF, phase-aware arm D with ordered resident bitmap. Prompt 512, chunk 128, context 2048, teacher-forced decode 256. Two 16-token parity canaries, four balanced control/diagnostic pairs (AB BA BA AB), 2,048 measured tokens. No scheduling or allocation strategy change; diagnostic instrumentation only. No power telemetry.
Control binary SHA256 2fb91bb0b4a3a981aeab98ea84d98ec27ac5621db3f3acc741ffc06bb8c4aee1.
Diagnostic binary SHA256 166981258d250fb9bfb6ea652a0d6dc7a26978dc6f93ab903eaa02c1b86b74b6.
Diagnostic source SHA256: ds4_metal.m 3cbe3661ce772f67969524b1f13153650db79c98126162eeea597fc2823a0d0f; ds4_bench.c a270a9de792e9091fe22495ae58d219a4a698c5a2906c699e8277fbd1f95f9db.

Eight explicit allocation sites instrumented: six Metal buffer creation sites (explicit, slab, compact address, selected IDs, expert address, validator), and two batch heap sites (IDs malloc, tasks calloc). Cumulative snapshots at prefill, token 16 and decode end. Site timing is elapsed allocation call time, not free, ARC, driver allocation, downstream initialization, or page locking; it includes potential scheduler delays. Native timing counters overlap.

## Results

| Pair | Control tok/s | Diagnostic tok/s |
|---|---:|---:|
| 1 | 20.471 | 11.301 |
| 2 | 10.875 | 18.843 |
| 3 | 20.621 | 10.923 |
| 4 | 11.172 | 20.500 |
| Median | 15.821 | 15.072 |

Both groups have two runs >=18 tok/s and two below 15. The diagnostic build is not a speedup candidate. Profile pair 2 changes from fast to slow in its last 32 tokens; pair 4 stays fast. Pairs 1 and 3 remain slow. Different regimes dominate pair comparisons.

All four full diagnostic runs have identical allocation counts:
| Metric | First 16 | Remaining 240 | Full decode |
|---|---:|---:|---:|
| Metal calls | 22 | 0 | 22 |
| Slab calls | 1 | 0 | 1 |
| Expert address buffer calls | 21 | 0 | 21 |
| Heap calls | 1280 | 19200 | 20480 |
| IDs malloc calls | 640 | 9600 | 10240 |
| Tasks calloc calls | 640 | 9600 | 10240 |
| Requested bytes | 1074913280 | 11366400 | 1086279680 |
| Buffer reuse | 904 | 18506 | 19410 |
| Failures | 0 | 0 | 0 |
| Median measured allocation site ms | 0.437499 | 5.066500 | 5.553997 |
| Median mlock ms | 24.429501 | 0 | 24.429501 |

One new slab requested 1074069504 bytes; 21 address buffers requested 86016 bytes. Heap IDs requested 327680 bytes and tasks requested 11796480 bytes in full decode. These are cumulative requests, not simultaneous memory occupancy. The batch path is actually exercised at single-token decode: 40 IDs malloc and 40 task calloc calls per token. No monitored Metal allocations or page locks after token 16. Direct allocation elapsed time in steady decode for diagnostic pairs 1–4: 7.480, 2.753, 7.380, 1.822 ms, corresponding to 0.03485%, 0.02165%, 0.03369%, 0.01570% of steady wall time (median 0.02767%). Direct site time does not establish a bound on indirect allocator effects or unmeasured free/ARC costs.

## Remaining cost

Run-level groups: two slow (<15 tok/s) vs two faster (>=18 tok/s); one faster run has a late slow transition. Descriptive medians per 256-token decode:
| Counter ms | Slow | Faster |
|---|---:|---:|
| GPU execution | 16287.387 | 10557.338 |
| Command-buffer waits | 16362.031 | 10630.188 |
| Selected synchronization | 14623.962 | 8982.124 |
| Selected binding | 4736.137 | 1945.990 |
| Logical pread | 3520.889 | 1505.1445 |
| Load preparation | 936.518 | 347.902 |
| Buffer preparation | 297.156 | 117.054 |
| Reuse scan | 224.384 | 84.957 |
| Reuse clear | 24.511 | 10.941 |
| Task preparation | 1.498 | 0.881 |

Overlapping counters: do not sum them, or equate wait elapsed time to removable overhead. All full diagnostic runs have 20020 waits, 10240 selected calls, 8755 load calls, 8552 reuse scans. Readahead calls and batch reuse calls zero in this path. Preparation remains nonzero, but measured allocation site cost is negligible. The active path uses batched selected-address preparation, rather than assuming the alternate single-token helper is exercised.

## Correctness and decision

Two bitwise canaries pass; all ten runs pass resident index audit. All five diagnostic runs match Wave 3B ordered eviction hashes/scan counts at equal lengths. All eight full runs have identical cache deltas (61903 hits, 20017 misses, 19410 evictions, 35419521024 logical pread bytes), zero swap growth, no mlock failures; peak measured RSS 6.791 GiB. Model full hash not reverified. No production qualification.

Close Wave 3C as diagnostic. No general scratch preallocation campaign justified by measured direct allocation time. Keep Wave 3B bitmap baseline. Wave 4A: attribute command-buffer waits to concrete call sites and dependencies, distinguish required router readback, in-flight expert protection, other batch flushes and final output waits; determine which are actually removable or can be overlapped. Then isolate one graph/synchronization change with parity and cache trace gates. Do not remove waits blindly or claim GPU execution time is removable CPU overhead. Optional small-stack scratch fast path can be considered later for simplicity, with free/ARC and correctness independently checked. No main merge.
