# Korgis-native: phase-aware expert cache and Apple M6 decode regimes

**Research record — 2026-12-10.** Experimental branch only. Status: measurements complete, causal diagnosis and production qualification open.

## Executive summary

On the tested Apple M6 / 32 GiB host, Qwen4-35B-A3B reaches approximately 20.5 tokens/s in a fast decode regime, but the same controlled workload also runs at approximately 10 tokens/s. A phase-aware expert cache is implemented and has passed bitwise canaries. Moving cache expansion after the first decode step (arm D) is the selected experimental configuration, not a production-qualified optimization. The key finding is a strong association between decode speed, GPU operating frequency and system-wide CPU core activity. Main-thread QoS changes alone did not remove the slow regime. No causal mechanism or cross-engine advantage has been established.

## 1. Scope and reproducibility

- Model: Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf (mixed-format GGUF; not a claim that all weights are Q4_K).
- Host: Apple M6, 32 GiB unified memory; powermetrics reports Mac18,5, macOS build 26A434.
- Native backend: Metal, SSD expert streaming, Qwen-specific implementation, Metal 4 tensor API reported enabled.
- Main controlled workload: 512 prompt tokens, prefill chunk 128, 256 teacher-forced decode tokens; context 2048. Canary decode length 16. Early cache A/B used 64 decode tokens.
- Base source commit: bcead18b6733f7a18f88660a659490a7e6e1738c.
- Phase patch SHA-256: 40c77fc94e596ab589b18faedeb2b7b84cd67ab1e257a796136fe4a27778fe78.
- Reference ds4-bench SHA-256: c0ddf2e3fddb436f13c8764d786ac69b4856bc29a2f310dc3583d3d5f0b52b19.
- Fixture speed-bench/promessi_sposi.txt SHA-256: f53e0d80cb2d4492d24ebd63c7000c397b16ae70f9bf09b3763e5d8323ec209f.
- Reference phase-cache directory: phase-cache-20261210-104535 under the operator's korgis-native-results directory. Wave 2A: wave2-20261210-115028.
- Runners: [Wave 1](../../scripts/run-phase-cache-wave1.py), [Wave 2A](../../scripts/run-phase-cache-wave2.py), [Wave 2B](../../scripts/run-phase-cache-wave2b.py). Experimental implementation: [phase-aware patch](../../experiments/phase-aware-expert-cache.patch).
- Raw evidence: each runner's summary.json, per-case result.json/native.log and, for power runs, power-01 through power-04 powermetrics logs. The report summarizes operator-provided artifacts; raw model weights and logs are not committed here. Wave 1, Wave 2B and power summaries and concatenated hardware logs were re-opened during documentation. Early A/B and Wave 2A are transcribed from the earlier experiment record, not independently re-parsed in this documentation pass.

Measurements are native benchmark measurements, not HTTP end-to-end user latency. Throughput means wall-clock decode tokens/s unless otherwise specified. No forced OS-cache flush; existing swap was nonzero. No additional swap growth was observed in the reported completed runs. The full model hash was not reverified on subsequent runs.

## 2. Static cache A/B: phase-specific trade-off

Four alternating measurements (1, 2, 2, 1 GiB target); prompt 512, chunk 128, decode 64. Means across two runs per target.

| Metric | 1 GiB target | 2 GiB target |
|---|---:|---:|
| Prefill tok/s | 255.66 | 172.96 |
| Decode tok/s | 7.91 | 10.79 |
| Estimated native first-token time (s) | 2.12 | 3.10 |
| Estimated completion of 64 tokens (s) | 9.39 | 8.89 |

Larger target: +36.4% decode throughput, -32.3% prefill throughput. Times were estimated per run and averaged. Target budget is not necessarily actual resident cache bytes. Small sample and latent hardware regime confounding prevent generalizing the effect size. Motivation: allow different budgets per phase.

## 3. Phase-aware cache and Wave 1

Arm C expands before the first decode step; arm D expands after that step. Both use 94 effective prefill expert slots and 701 decode slots (approximately 1.16 GiB actual expert cache at the high setting). The phase plan reports approximately 5.41 GiB static weights, 0.40 GiB graph reserve, 0.84 GiB staging and 1.16 GiB expert cache; these are plan categories, not an additive measurement of all system memory.

Wave 1: 16 unprofiled and 8 profiled runs including conditioners, plus 2 parity canaries. The unprofiled observed subset is balanced by preceding arm (four observations per candidate).

| Metric | C | D |
|---|---:|---:|
| Observed original decode tok/s (all four) | 20.339, 10.283, 10.090, 18.266 | 20.446, 20.361, 18.681, 20.389 |
| Median tok/s | 14.27 | 20.38 |
| Minimum tok/s | 10.09 | 18.68 |
| Runs >15 tok/s | 2/4 | 4/4 |
| Decode hit rate (approx.) | 75.67% | 75.57% |
| Logical decode pread (GiB) | 32.85 | 32.99 |

D observed median +42.8%; not a causal estimate because hardware state is uncontrolled. Instrumented canary parity passed. Peak process RSS around 6.79 GiB, not total system memory. Profile runs show within-run slow/fast transitions. D is the reference arm for subsequent diagnostics.

## 4. Wave 2A: main-thread QoS screening

Same arm D, three parity canaries and 18 measurements (six per arm, balanced orders 012/120/201/210/021/102). A dynamic-library constructor requested and verified default (observed class 21), user-initiated (25) or interactive (33) QoS on the main thread.

| Metric | Default | User initiated | Interactive |
|---|---:|---:|---:|
| Decode values (tok/s) | 10.133,20.392,20.392,20.414,18.409,20.398 | 10.092,10.425,20.468,20.470,20.472,20.465 | 10.013,20.392,20.458,20.429,20.483,20.487 |
| Median tok/s | 20.392 | 20.466 | 20.443 |
| Minimum tok/s | 10.133 | 10.092 | 10.013 |
| Runs >15 tok/s | 5/6 | 4/6 | 5/6 |
| CV (reported) | 20.42% | 28.21% | 20.79% |

All measurements completed; bitwise canaries passed; zero swap growth. First four chronological measurements slow, next 14 above 18 tok/s; canaries before those slow measurements were faster, so a simple monotonic warmup explanation is inadequate. The experiment rejects main-thread QoS as a sufficient stabilization intervention under these conditions, not scheduling as a mechanism. Worker/driver placement was not measured.

## 5. Wave 2B: per-block CPU and Metal diagnostics

Eight alternating original/profile pairs, plus one instrumented 16-token parity canary. Original and profile builds kept distinct. Each 256-token profile yields sixteen 16-token blocks. Native timing, cumulative Metal counters and getrusage resource snapshots differenced per block. No QoS override.

| Metric | Original | Profile |
|---|---:|---:|
| Full measurements | 8 | 8 |
| Median decode tok/s | 17.875 | 18.916 |
| Runs >=20 tok/s | 4/8 | 3/8 |
| Runs <15 tok/s | 3/8 | 2/8 |

128 profile blocks: 36 slow (<14 tok/s), 90 fast (>=18 tok/s), 2 intermediate. Median slow 10.701 vs fast 20.508 tok/s. Three profile runs show a late transition near the last 32 tokens; two predominantly slow, three consistently fast. Instrumentation is diagnostic, not proof of speedup.

Median ms/token excluding each run's initial block (contains cache transition):

| Counter | Slow | Fast | Slow/fast |
|---|---:|---:|---:|
| CPU system | 71.50 | 18.67 | 3.83x |
| GPU execution | 61.94 | 39.27 | 1.58x |
| Expert synchronization | 54.86 | 33.43 | 1.64x |
| Expert binding | 26.70 | 7.45 | 3.58x |
| CPU user | 18.98 | 3.80 | 4.99x |
| Logical pread | 14.24 | 5.00 | 2.85x |
| Load preparation | 11.25 | 2.07 | 5.43x |
| Cache reuse scan | 8.46 | 1.61 | 5.25x |
| Metal driver | 2.32 | 0.98 | 2.37x |

Counters overlap (CPU and GPU can execute concurrently; nested measurements overlap). They cannot be summed or interpreted as guaranteed wall-clock savings. Block medians and run medians are different statistics.

Matched final block (tokens 241–256), profile runs 2 and 3: 1,265 wait calls, 640 selections, 561 loads and 561 scans in both; 9.99 versus 20.60 tok/s. GPU time 1,055.63 versus 627.14 ms; pread 225.52 versus 80.18 ms; preparation 189.99 versus 34.53 ms; reuse scans 143.01 versus 27.14 ms. Identical counts with radically different cost.

## 6. Wave 2B Power: hardware-state association

Separate four-run diagnostic experiment, same arm D, with system-wide powermetrics sampling (cpu_power,gpu_power, ~1 s intervals, 45 samples/run). Initial authentication failure was fixed by retaining the controlling TTY, preflighting sudo/sampler support before build and reauthorizing per run; only powermetrics is elevated. See commit 5b9dbf49ae2d02993e458c924a3b05c14784873c. Successful run: canary parity PASS, zero swap growth.

Alignment: parse each sample timestamp as timezone-aware local time, sample duration from header; let t be the printed whole-second endpoint, d its elapsed duration, lo/hi the first/last decode-block epoch timestamps in summary.json. Retain t-d >= lo and t+1s <= hi (conservative for second truncation). Match logs in power-01..04 order; use GPU Power from GPU usage section, not duplicate processor-section estimate. 180 samples total; 78 retained. Per-run medians:

| Metric | Power 01 | Power 02 | Power 03 | Power 04 |
|---|---:|---:|---:|---:|
| Decode tok/s | 10.547 | 10.283 | 20.347 | 10.053 |
| Retained samples | 22 | 22 | 10 | 24 |
| GPU active frequency MHz | 718 | 718 | 1683 | 721 |
| PS cluster active frequency MHz | 2173.5 | 2170 | 4304.5 | 2184 |
| E cluster active frequency MHz | 1061 | 1052 | 1068 | 1062 |
| GPU active residency % | 98.975 | 98.895 | 100 | 98.915 |
| GPU power reported mW | 1193.5 | 1182 | 5245 | 1202 |
| Sum E-core active residency, percentage points | 145.185 | 142.985 | 46.190 | 141.555 |
| Sum PS-core active residency, percentage points | 4.125 | 4.025 | 54.065 | 4.050 |

Median of the three slow run medians versus the one fast run: GPU 718 vs 1683 MHz (2.34x), PS cluster 2173.5 vs 4304.5 MHz (1.98x); E cluster approximately unchanged. Relative CPU activity estimated from sums of per-core residencies: ~97% E-core in slow state versus ~46% in fast state. Sums exceed 100 percentage points when more than one core is active. These are whole-system core activity, not direct thread placement. GPU active residency is near 99–100% in both regimes; it is not an occupancy or utilization-efficiency measurement. CPU Power reads zero throughout and is invalid for total energy estimates. GPU power is reported telemetry, not external power measurement.

Per 256 decode tokens, the four runs share 20,020 command-buffer waits (~78/token), 10,240 selection calls (40/token), 8,755 loads (~34/token), 61,903 hits, 20,017 misses, 19,410 evictions, 35,419,521,024 logical pread bytes (~32.99 GiB); hit rate 75.565%. Logical reads do not imply that bytes physically came from SSD. Prefill remains approximately 288–291 tok/s. The run-level sample size is four, not 78 independent replicates.

## 7. Evidence versus interpretation

**Observed:** dynamic cache works; 20+ tok/s is attainable; two regimes occur even within runs; identical operation counts can have different costs; main-thread QoS alone is insufficient; high decode throughput co-occurs with higher GPU/PS-cluster frequency and more PS-core activity; no additional swap observed; canary parity passes.

**Hypothesis:** fragmented CPU/GPU coordination, expert preparation and many synchronization points interact with macOS scheduling and dynamic voltage/frequency management. This may form a feedback loop. Causal direction, specific thread migration, thermal/power policy, driver effects and physical SSD activity remain unresolved. No forced-clock or busy-loop workaround is proposed for production.

## 8. Next experiments and release gates

1. Wave 3A: controlled scheduling intervention, distinguish worker QoS and bounded CPU-activity diagnostic arms; compare with unchanged D in balanced randomized order; use process/thread attribution where available. Hardware telemetry is separate from throughput qualification. Control activity is not a production solution.
2. Wave 3B: direct expert-to-slot indexing, preserve eviction order and cache contents; validate map consistency, resize behavior, deterministic canaries and cache accounting. Benchmark independently of 3A.
3. Wave 3C: inspect allocations and preallocate only verified decode-critical temporary structures; isolate effects.
4. Wave 4: reduce command-buffer synchronization and investigate batching/fusion and asynchronous loading with dependency correctness preserved.
5. Wave 5: profile and specialize M6 Metal kernels. Wave 6: model-aware quantization; evaluate quality and memory traffic.

Proposed final gate: 20 comparable unprofiled runs, median >=20 tok/s, minimum >=18 tok/s, all 20 >15 tok/s, CV <10%, bitwise canary parity, zero swap growth. Record all trials, not selected fast runs. Current configuration does not pass stability gate. Future 25–30 tok/s are aspirational research targets, not demonstrated results.

Before main merge also qualify multiple prompts, long context, free generation, quality, HTTP TTFT/streaming, concurrent sessions if relevant, full model identity and resource pressure. No claim of superiority over DwarfStar, MLX or llama.cpp without matched external comparisons.

## 9. Reproduction

From a checkout of this experimental branch on the designated Mac, with the original phase-cache result directory available:

```bash
cd "$HOME/Personal/korgis-native-phase-cache"
git fetch origin experiment/phase-aware-expert-cache
git switch --detach FETCH_HEAD
python3 scripts/run-phase-cache-wave2b.py --self-test
python3 scripts/run-phase-cache-wave2b.py \
  --previous "$HOME/Personal/korgis-native-results/phase-cache-20261210-104535" \
  --out "$HOME/Personal/korgis-native-results/wave2b-$(date +%Y%m%d-%H%M%S)" \
  --pairs 8 --quiet-host
# Optional separate telemetry experiment; interactive terminal required.
python3 scripts/run-phase-cache-wave2b.py \
  --previous "$HOME/Personal/korgis-native-results/phase-cache-20261210-104535" \
  --out "$HOME/Personal/korgis-native-results/wave2b-power-$(date +%Y%m%d-%H%M%S)" \
  --pairs 4 --power --quiet-host
```

Preserve summary.json, native logs, power logs, source and binary digests with each run. Keep artifacts outside the source checkout. This record changes no engine code and does not qualify or merge the experimental branch.
