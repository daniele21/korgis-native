# Project status — 2026-12-26

## Goal
A native Metal-first engine derived from DwarfStar, initially Qwen4-35B-A3B Q4_K routed / BF16-F32 dense, same GGUF, M6 Mac mini 32 GiB. Improve real inference throughput, latency, memory efficiency and stability while preserving model semantics. Suggested material optimization threshold in roadmap: 10% at target bottleneck or meaningful capacity benefit; no pre-approved absolute tok/s. Static2 remains the default. MTP is experimental.

## Current measured envelope
Physical Mac18,5: 2 Super, 4 Performance, 6 Efficiency CPU cores, 12 GPU cores, 32 GiB unified memory; 61.70 GiB serialized artifact (66,253,568,128 bytes). Reference pin bcead18b6733f7a18f88660a659490a7e6e1738c. Default research fixture 512 prompt, chunk 128, ctx allocation 2048, teacher-forced decode 256 or 1024, MTP disabled. Phase cache D: target 1 -> 2 GiB including staging, 94 -> 701 experts; 5.41 GiB statics + 0.40 graph + 0.84 staging + 1.16 cache = 7.81 GiB planned (not free RAM/RSS). Recent RSS ~6.79 GiB. Normal decode ~19.7–20.6 tok/s, slow spontaneous ~11–13. Prefill typically 250–285 tok/s. Four-worker Utility/Initiated six pairs, no slow full runs, Utility 20.005 vs 19.944 tok/s mean.

## What is established
- Phase-aware cache works on native runs; smaller prefill/larger decode cache trade-off observed. Exact end-to-end contribution confounded by regimes.
- Ordered resident bitmap drastically reduces scan work and preserves tested victim/bitwise behavior; end-to-end effect not cleanly isolated.
- Four explicit worker QoS configurations reduce CPU work and have promising stability. Utility passed six-pair noninferiority screening, not production promoted.
- Recount and observed GPU timing allow matched 16-token diagnostics. Coordinator Background reproduces ~12 tok/s; spontaneous event with requested high QoS shows coordinator and workers on Efficiency and longer GPU intervals. Root process policy/trigger remains unknown.
- MoE Down isolated bitwise microbenchmark ~1.33–1.40x; P0 native paired median +0.54% static and +0.25% adaptive, insufficient to promote. Most BF16 GEMV dispatch tuning and MoE Mid did not show material consistent improvement. HC reuse failed bitwise. GDN QKV/Z pair canary bitwise and launch count pass; +1.21% paired median, regime-confounded, deeper fusion open.
- Wave 9 recovery cap reductions 9->4 and 9->6 did not restore coordinator placement or sustained >=18 tok/s in two observed candidate events.

## What is not established
P0-1 same-workload frozen DS4 vs consolidated candidate completed: paired median +2.325% decode, -3.01% estimated total time; mean 17.085 vs 20.093 tok/s with two slow reference runs and none in candidate. This is bounded exploratory evidence, not a general or individual-patch speedup. No claim that early 8–11 to ~20 tok/s improvement is caused entirely by Korgis. No general quality, API/session/MTP parity, long-context or release qualification. No measured total SoC power, physical SSD byte attribution or GPU occupancy. QoS not physical affinity. Research source and documents are consolidated on main; no production/default activation. Formal KN-06–08/15/17–22 gates still open; exploratory physical research is not closure.

## Physical P0 results
All seven campaigns completed: 16 canaries, 68 full runs, bitwise canary parity. Cache sweep 2–12 GiB: 8/12 identical logical I/O (7.168 GB vs 35.420 GB at 2), no throughput improvement. 2 GiB scientific control, 4 GiB resource candidate, 8 GiB low-I/O diagnostic arm. No default change. See [physical results](research/2026-12-11-p0-physical-results.md).

## Persistent engine checkpoint (2026-12-17)
Strict loopback HTTP pilots completed in both policy orders: 20/20 requests, 10/10 cross-policy visible-text/count checks, no sampled pressure warnings or swap. Reverse full report verified one 94→701 cache growth retaining 94 experts, four workers, replay, arithmetic smoke and cleanup; forward compact summary only. Both policies reuse 496 prefix tokens on continuation; independent alternating prompts report zero reused tokens. Pooled descriptive 96-token decode 9.819 vs 11.620 tok/s (+18.34%), but summed request time 94.074 vs 94.600 s (+0.56%). Order effects and host compression confound causality. Static default remains; not full API/model/release qualification. [Evidence, provenance and next protocol](research/QWEN4-PERSISTENT-ENGINE.md#2026-12-17--strict-bidirectional-http-pilots).

## Cache-policy confirmation (2026-12-17)
Six balanced, deduplicated strict HTTP pairs, 60/60 requests, 30/30 cross-policy text/count checks; five full reports independently verified, one compact pilot. Pooled decode +10.33% (confirmation only +6.19%), cumulative request time -0.72%, initial A TTFT +23.85% (worse 6/6). Static default retained; cold-grow remains opt-in research candidate, narrow screening closed. Historical ~20 tok/s recovery is the next P0, with matched teacher-forced runs and separate host/verification telemetry. [Full confirmation](research/QWEN4-PERSISTENT-ENGINE.md#2026-12-17--confirmation-complete-cache-policy-decision).

## Operator evidence and next priorities
P0-5 physically completed: 4 bitwise canaries, 8 full runs. 2 GiB observer correlated with slow regime (~9.54 tok/s), 8 GiB diagnostic profiles ~19.38 tok/s. Multi GEMV 26.18 of 38.73 ms/token raw observed encoder duration (~67.6%); GDN recurrence stages ~.76 ms. P0-6A physically completed: 191 real matrices, 240 GPU measurements, all eight families BF16; major GDN projections and output head near logical read reference. No new quantization: see [same-weight consolidation](research/2026-12-11-same-weight-consolidation.md) for selected research profiles and dashboard.

[Current M6 priorities](research/QWEN4-M6-UPSTREAM-OPTIMIZATION-PLAN.md#6-m6-priorities-after-integration) start with strict control admission and a guarded HTTP comparison of the integrated MTP profile. Source review reproduced a telemetry gap with a synthetic session summary. The helper detects the line but leaves the verification and acceptance counts empty. Measure slow-regime incidence alongside HTTP latency. Follow up on missed prefixes or expert waits only when they materially affect the request.

[Evidence register](research/EVIDENCE-REGISTER.md) · [Index](INDEX.md) · [Formal execution board](EXECUTION.md)

## Main research consolidation (2026-12-25)

Main is the shared research/integration base, not an engine release. It retains the imported DwarfStar history, the materialized static2 profile and opt-in engine-lifetime cold-grow, all historical experiments and the Silicon Core brand kit. The native source/profile hashes and default settings have not changed in this consolidation. The frozen reference and historical branches remain available. No additional physical inference has been run for this checkpoint; latest committed evidence above is not a new benchmark result. See the [execution board](EXECUTION.md) for dependency status.

## P0-A/B/C/D/E integration checkpoint (2026-12-26)

Consolidated on `main` via `integration/qwen4-m6-p0-candidate` (base `f2be9f8`) with updated `profiles/qwen4/native-source.json` reflecting the three modified audited native files (`ds4.c`, `ds4.h`, `ds4_server.c`). `profiles/qwen4/m6-32gb-static2.json` remains byte-identical to `f2be9f8` (static 2 GiB, MTP off default). Frozen DS4 references (`807d81a`, `bcead18`) and research branches remain preserved.

- **P0-0 (host attribution, exploratory):** Dec 17 refusals correlated with elevated host occupancy (18.25 GiB anonymous / 19.65 GiB swap initially). After host cleanup, warning-override canary with `DS4_BENCH_DECODE_LOGITS_HASH=1` matched `16/16` bitwise against the Dec 17 reference (`regression-strict-20261217-151841`). Strict canary stopped early at pressure level 2 with zero swap delta.
- **P0-A (integrated, offline + S0):** Ported `#1422` AArch64 NEON 16-wide top-k skip (`DS4_CPU_DISABLE_NEON_TOPK=1` opt-out) and `#1469` NEON full-vocab `top_k<=0` + `min_p` path (`DS4_CPU_DISABLE_NEON_FULL_VOCAB=1` opt-out). Isolated fast-math microbench: `top_k=20` 8.61×, `penalty=1.5` 3.50×, `top_k=0 min_p=0.05` 8.56×; safe-math (`-fno-fast-math`): 9.11× / 3.52× / 9.01×. Exact scalar-vs-NEON parity in `tests/test_sampling.c`.
- **P0-B (integrated, opt-in research only):** Added `profiles/qwen4/m6-32gb-static2-mtp-research.json` and `scripts/qwen4_mtp_research.py`. Standalone exploratory CLI screen (2 GiB static2, ctx 4096) showed `+19.0%` to `+52.8%` decode across greedy/sampled prose, chat and code workloads with `EXACT_MATCH` outputs; adaptive 98,304 draft rows outperformed full head by `+6.3%` at identical acceptance (63.6%). Default profile keeps MTP off.
- **P0-C (excluded, `ITERATE`):** Diagnostic timing showed `pread` 57.5% + `sync` 34.0% on 32-token decode at 92.0% hit rate. The `#1489` v1 optimistic MoE Metal prototype achieved `16/16` canary parity and cut `sync_total` `-10.5%` / `bind_total` `-19.5%`, but regressed end-to-end throughput on 2 GiB cache (`-5.5%` strict ABBA, `-11.0%` to `-17.9%` MTP) because 87.5% of canary layer visits had a miss and the pre-batch wait disrupted existing resident-vs-I/O overlap. Preserved on its research branch; not merged to `main`. Design note `docs/research/QWEN4-P0C-OPTIMISTIC-MOE-DESIGN.md` retained.
- **P0-D (not promoted, neutral):** `DS4_METAL_PLAIN_MV_NR0=1` ABBA `512/64` measured `+0.81%` (6.785 → 6.840 tok/s, neutral).
- **P1-E (integrated, S0 verified):** Ported `#1410` (preserve healthy disk checkpoints on prefill cancellation), `#1471` (single-write KV checkpoint with `fseeko`/`ftello` header backfill), and `#1408` (llama-server compatible `timings` and `reasoning_tokens` on OpenAI endpoints). `ds4_server` unit tests pass.

All formal KN gates (`G0`–`G5`) remain **OPEN**. Combined HTTP qualification (MTP off vs on, `timings`/`reasoning_tokens`, prefix reuse, `#1410` cancel preservation) on a quiet M6 host and clean rebuild verification remain pending.
