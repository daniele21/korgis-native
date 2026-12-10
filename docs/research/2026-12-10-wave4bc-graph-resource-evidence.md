# Wave 4B/4C — M6 capability and graph trace evidence

Date: 2026-12-10. Status: completed capability probe and semantic trace screening; physical resource attribution still incomplete.

Source: operator supplied korgis-graph-evidence.zip, containing m6-capability-20261210-160342/summary.json, xctrace-templates.txt, graph-profile-20261210-160412/summary.json and five native TSV traces. Companion: [hardware-aware graph profiler](2026-12-10-hardware-aware-graph-profiler.md). Same Qwen4-35B-A3B mixed GGUF, phase-aware cache D, Wave 3B resident bitmap, 512 prompt, chunk 128, 256 teacher-forced decode, 2048 context.

## Capability probe

Apple M6, 32 GiB physical unified memory, recommended Metal working set 26,800,603,136 bytes (24.96 GiB; driver hint, not available memory). Zero swap growth, normal pressure. Public counter inventory: timestamp/GPUTimestamp only; stage boundary supported, dispatch/blit unsupported. xcrun reports unable to find xctrace; full Xcode selection/availability needs checking.

| Workload | Median | Range | n |
|---|---:|---:|---:|
| CPU copy 1 thread, logical GB/s | 116.963 | 83.041–123.422 | 9 |
| GPU copy, logical GB/s | 136.747 | 125.970–149.679 | 9 |
| GPU copy with CPU copy, logical GB/s | 107.743 | 100.038–110.739 | 9 |
| Concurrent CPU copy, logical GB/s | 48.263 | 44.671–49.749 | 9 |
| GPU FP32 FMA estimated GFLOP/s | 2097.579 | 1745.863–2282.736 | 9 |
| GPU FMA with CPU copy, estimated GFLOP/s | 2279.908 | 1745.922–2283.039 | 9 |
| CPU copy with GPU FMA, logical GB/s | 112.181 | 101.269–118.041 | 9 |
| Logical model pread GB/s | 3.946 | 3.742–4.318 | 3 |
| Empty CB submit + wait, microseconds | 12.042 | 8.792–33.458 | 72 |

GPU copy throughput decreases 21.2% and CPU copy 58.7% in concurrent copy test (ratio of medians); CPU copy with FMA decreases 4.1%. FMA median increases 8.7% with concurrency, not a causal speedup claim (overlapping ranges, power state uncontrolled). Logical copy bytes are not measured DRAM bytes; pread is not physical SSD traffic; FMA is synthetic, not tensor peak. These are workload-specific empirical references, not hard ceilings.

## Graph trace qualification

| Pair | Control tok/s | Trace tok/s |
|---|---:|---:|
| 1 | 12.225 | 20.239 |
| 2 | 20.335 | 20.245 |
| 3 | 11.023 | 11.151 |
| 4 | 18.955 | 11.670 |

Two bitwise canaries pass; all ten runs zero swap growth. Identical full-run cache workload: 61903 hits, 20017 misses, 19410 evictions, 35419521024 logical pread bytes. Diagnostic traces have matching ordered eviction hash and scan counts. 153693 events per full diagnostic trace, 11982 canary events, total 626754, zero drops. All 256 positions (512–767), 240 outer layer/stage spans per position, 40 layers. Each full trace contains 20019/20020 wrapper waits (99.995%); coverage is against this wrapper, not all GPU submissions. Diagnostic binary SHA256 d1eb9bd74e8e712a8298772bbcd2122ff9c0f554c90d83cd82ef7d8ba2f7feeb. No model full hash recheck. Profiling not performance optimization; two fast and two slow diagnostic runs.

## Recomputed native timeline

Parse raw TSV; convert Mach ticks using 125/3 ns per tick; validate GPU end <= host wait end +2 ms and positive monotonic GPU timestamps. Union GPU intervals and wrapper wait intervals before intersecting with window from first outer decode span start to last outer span end. Include all traced GPU intervals (prefill included if overlapping). No duplicated GPU timestamp pairs. No invalid clock relationship under this check. Outer host spans cover 99.53–99.81% of decode windows. GPU intervals may cover multiple kernels, include internal idle, and do not establish physical utilization. Unobserved intervals are not proven idle.

| Run | Decode window s | GPU CB union s | Outside observed CB s | Wrapper wait union s | Completed before wait (count / ms) |
|---|---:|---:|---:|---:|---:|
| p01 fast | 12.648809 | 10.333089 | 2.315720 | 10.392034 | 1174 / 0.019 |
| p02 fast | 12.645126 | 10.327988 | 2.317138 | 10.402601 | 1137 / 0.024 |
| p03 slow | 22.957070 | 15.617709 | 7.339361 | 15.672947 | 6171 / 0.651 |
| p04 slow | 21.936143 | 14.361984 | 7.574159 | 14.584047 | 7001 / 0.733 |

Fast group mean 12.647 s, observed GPU CB union 10.331 s (81.7%), outside 2.316 s (18.3%). Slow group mean 22.447 s, observed CB union 14.990 s (66.8%), outside 7.457 s (33.2%). Additional slow time 9.800 s: 4.659 s within observed CB intervals and 5.141 s outside (47.5% and 52.5% respectively). Descriptive grouping, two runs per group, not causal. Status-completed waits represent many calls but negligible direct wait elapsed; removing those alone unlikely to materially change throughput. Host/driver/bookkeeping overhead outside measured wait not included in that cost.

| Host span, mean group total ms / 256 tokens | Fast | Slow |
|---|---:|---:|
| MoE outer | 10694.17 | 19319.72 |
| Synchronize nested | 8744.26 | 13495.92 |
| Expert batch preparation nested | 1806.68 | 5057.42 |
| Pread tasks nested | 1427.69 | 3697.89 |
| Resident callback nested | 179.37 | 709.43 |
| Output drain outer | 1741.43 | 1993.49 |

Nested spans overlap; no summation. MoE CPU span includes preceding GPU work synchronized by routing (attention/GDN/HC etc), not isolated MoE GPU cost. Output drain includes pending graph work, not isolated logits projection. Per-stage GPU overlap is temporal, not producer attribution.

Pread caller interval overlapped observed GPU CB union: 50.07%, 49.40%, 44.52%, 41.70% for p01–p04. Mean total pread without observed CB overlap about 0.718 s fast and 2.104 s slow. Overlap is partial, existing resident expert GPU work already overlaps host loads; additional overlap is constrained by actual dependencies and contention. Median observed GPU inter-CB gap across full trace (includes prefill) 0.191, 0.191, 0.376, 0.361 ms. These are descriptive gaps, not necessarily avoidable. Steady-token (positions >=528) median outer-window latency 48.55,48.51,90.79,88.00 ms; GPU observed overlap median 40.16,40.14,61.59,60.76 ms.

## Next steps

1. Enable full Xcode command line selection and discover Instruments templates; capture validated diagnostic replay with semantic signposts plus Metal System Trace and scheduling where supported. Export TOC before assuming table/counter availability.
2. Add submission/encoder producer IDs and logical bytes/shape metadata, to disambiguate actual GPU node cost from consumer wait site. Collect counters in separate diagnostic cohort; avoid inserted barriers. Where counters unavailable, keep explicit nulls, use matched microbenchmarks and scheduling traces instead of fabricated saturation.
3. Prioritize exposed expert loading, submission gaps, and GPU execution cost jointly. Do not blindly remove completed waits or assume all unobserved CB time is recoverable. Consider cache capacity sweep with real host memory pressure/footprint, not the Metal recommendation as free RAM. Need Wave 4A results to confirm snapshot allocation path.
4. Only then change graph dependencies/overlap; matched correctness and unprofiled performance qualification before promotion. No engine changes or main merge in this analysis.
