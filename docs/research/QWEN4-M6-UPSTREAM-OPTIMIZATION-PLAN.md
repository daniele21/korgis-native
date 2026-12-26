# Qwen4 on M6: upstream optimization and qualification plan

**Updated 2026-12-26**

**State** · NEON, opt-in MTP tooling and selected server changes integrated. Strict HTTP qualification pending.

**Target:** Mac mini Mac18,5, Apple M6, 12 GPU cores, 32 GiB unified memory; single-session, local-only text inference
**Related tasks:** KN-06/07/08 (correctness, telemetry, baseline), KN-14/17/18 (memory and scheduling), KN-19 (Metal operators), KN-21 (MTP), KN-22 (combined evidence), KN-26 (managed API). Formal dependency and release gates remain in [EXECUTION.md](../EXECUTION.md).

**[Start with the ranked decisions](#6-m6-priorities-after-integration)** for the latest evidence, experimental order and cross-runtime comparison. Static2 remains the control with MTP off.

## 1. Objective and decision metric

Make Qwen4-35B-A3B useful and predictable on this particular 32 GiB Mac, without compromising model semantics, fitting the model by unsafe memory settings, or introducing a new quantization. The objective is not maximum isolated tokens/s. It is **minimum elapsed time to a correct, complete response at an admitted memory footprint**, including the cost of prompt ingestion, reasoning, output generation and repeated requests.

The primary deliverable is a qualified versioned static candidate, with evidence of a stable host envelope. Only then can individually qualified upstream improvements be combined. Preserve the existing science: same weights, same prompt tokens and same native arithmetic wherever the hypothesis permits. Keep Korgis as control plane, Korgis Native as execution engine, and MCB as the independent capability evaluator. No default change merely because a branch is merged into main.

| Dimension | What to optimize / inspect | Why it matters |
|---|---|---|
| TTFT | Time to first reasoning/content token; separate startup, tokenize, prefix reuse and prefill | Short interactive requests care about latency, not decode alone |
| Decode | All emitted tokens/s and ms/token, median/p95 per-step latency, long-run slow-regime frequency | Long reasoning/code responses dominate elapsed time |
| End-to-end | Request-to-final-response wall time, completion rate and correct-response latency | Faster stages may worsen another stage |
| Memory | Separate static residency, graph/context, staging and expert cache; process footprint, wired/compressor, pressure, swap, observed host headroom | Unified memory and reclaimable page cache are shared with the host |
| I/O | Read counts/bytes, service/wait/queue time, cache hits, eviction and where measurable device reads | Logical pread bytes are not physical SSD traffic |
| Correctness | Exact logits and RNG where appropriate; token/response parity, MTP verification, state/replay, quality and protocol | No throughput gain is valid if it silently changes the task |
| Reliability | Admission/refusal/timeout rate, cleanup, repeated request and cancellation behavior | The engine must coexist safely with operator workloads |

Publish Pareto comparisons (TTFT, decode, end-to-end, peak footprint and quality) rather than add percentages from unrelated experiments. An equivalent result that reduces memory/I/O or eliminates a correctness bug can be worthwhile even without a speedup.

## 2. Starting point: measured facts versus unknowns

Historical baseline as of 2026-12-25. For the integrated build, follow section 6.

The [status](../STATUS.md), [P0 physical results](2026-12-11-p0-physical-results.md), [same-weight consolidation](2026-12-11-same-weight-consolidation.md) and [persistent-engine study](QWEN4-PERSISTENT-ENGINE.md) are the reference, not new measurements in this document.

- Hardware: 32 GiB unified memory, Mac18,5; 2 Super, 4 Performance and 6 Efficiency CPU cores, 12 GPU cores. The exact Metal device name, macOS/SDK, supported feature probes, available working-set recommendation and actual host state must be recorded each campaign. Do not equate M6 with M5 Max or M1 Max memory bandwidth, GPU count or capacity for resident weights.
- Model: original Antirez mixed artifact, Q4_K routed experts; BF16/F32 dense/shared weights; 40 trunk layers + one predictor layer, 8 of 256 routed experts per layer. N-gram table is BF16 and disk-backed (38.15 GiB); never bring the whole table into RAM on this host.
- The [pinned profile](../../profiles/qwen4/m6-32gb-static2.json) identifies the model as 66,253,568,128 bytes, SHA-256 `9f4ec1d7a5d00d838ff14ba914076367dd5fa9e58bcb502d0b958de1673ba956`. This is the exact hash/size of the updated 61.70 GiB distribution from upstream, including the appended vision encoder. It is a manifest identity, not a fresh on-device digest. The old text-only distribution was 60.86 GiB. Keep the existing artifact immutable; compare its verified digest once in the reserved window, do not download another variant or hash it while serving.
- Frozen DS4 upstream: `807d81acad0eef16bf07fd2b15bc2c502b68e5e3`; frozen imported reference: `bcead18b6733f7a18f88660a659490a7e6e1738c`. Do not change these refs or reconstruct them from a current upstream branch.
- Control: materialized native static2 source and hash manifest, static 2 GiB target including staging (701 experts), four persistent Utility pread workers, prefill chunk 128, single session, context 4096/8192, MTP off. The research-only cold-grow profile starts at 1 GiB / 94 experts and grows to 2 GiB once; no populated shrink. Use the same control for successive ablations and a separate frozen-DS4 comparison for attribution.
- Historical normal teacher-forced decode ~19.7–20.6 tok/s, spontaneous slow regime ~11–13 tok/s. Historical prefill ~250–285 tok/s at the fixed 512-token fixture. These are not HTTP free-generation rates. Six paired historical runs gave +2.325% median decode and +17.6% mean (two slow reference trials); do not infer a general advantage.
- Larger expert caches: 8/12 GiB cut logical read volume from 35.420 GB to 7.168 GB on one fixture without a throughput gain. Capacity is not the primary optimization knob. Later strict HTTP confirmation gained +10.33% pooled long-output decode with cold-grow, but cumulative latency only -0.72% and first-request TTFT +23.85%; static remained default.
- In the P0-5 low-I/O profiling arm, multi-GEMV accounted for ~26.18 of 38.73 ms/token observed raw encoder duration (~67.6%). The real-weight P0-6A tests found dominant BF16 projections near the logical read reference. Therefore target synchronization, unnecessary reads and dispatch selection before another generic GEMV sweep. Encoder durations are not physical utilization; percentages overlap other timing scopes.
- Strict native canaries later refused pressure level 2 even at static 1 GiB and zero swap. The [December 17 attribution checkpoint](QWEN4-NATIVE-PHASE-POLICY.md#2026-12-17--reduced-cache-refusal-host-state-comparison-and-attribution-gate) closed repeated cache-size retries. At those events whole-host anonymous/compressor residency was substantially different from successful HTTP runs; attribution remains open. This is the first blocker for new physical performance claims.
- The v0.1 launcher intentionally uses fixed settings, strips inherited DS4/KN_PHASE environment overrides and checks the committed source/build identity. Native MTP code exists but the profile is off and the guarded launcher does not yet expose it. Future experimental profile/build manifests must explicitly record effective choices. Never edit an accepted source manifest just to get a mismatched binary to run.

### Why these opportunities now

The principal opportunities attack different costs: CPU sampling per token, amortizing expensive target-model reads across speculative tokens, overlapping expert read/compute critical paths, and avoiding suboptimal dispatch on a small M6 GPU. They therefore require separate instrumentation and A/B experiments, not an all-in upstream merge. Some upstream improvements already exist in the inherited base. First audit the exact code; do not duplicate them.

## 3. Upstream intake register (snapshot 2026-12-25)

Reviewed repository: [antirez/ds4](https://github.com/antirez/ds4). The recent main history inspected ends at `dd23541a2df726dae82fbba1cbb4fb233a6e5f02` (December 19); open pull requests include later submissions through December 23. A PR submission is not an upstream merge or independent M6 validation. Pin exact source revisions/diffs at implementation time; verify status then.

| Candidate and source | Upstream evidence / mechanism | Decision for this Mac |
|---|---|---|
| [#1422 NEON top-k](https://github.com/antirez/ds4/pull/1422) (open, tested revision `06621a29`) | AArch64 SIMD skips 16 logits at a time after the candidate list fills; preserves scalar insertion order and falls back on unordered comparisons. On M1 Max 32 GiB, 12 balanced pairs: 42.26 → 43.23 tok/s (+2.31%); isolated tuned sampler 377.2 → 25.8 µs per call, +3.12% decode. Another M5 Ultra sampler-only observation confirms applicability to that CPU path. | **P0-A.** Small exact change, direct ARM relevance; greedy benchmarks bypass it. |
| [Qwen4 MTP guide](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/docs/QWEN4_35B.md), [adaptive draft vocab bfa6ff3](https://github.com/antirez/ds4/commit/bfa6ff32), [sampled verification 434ac1d](https://github.com/antirez/ds4/commit/434ac1de), [#1393 experimental Metal evidence](https://github.com/antirez/ds4/pull/1393) | Predictor is embedded; adaptive draft vocabulary commonly 98,304 vs full target 248,320; target verifies sampled proposals. M5 Max resident: 69.2 → 79.3 tok/s on prose, 71 → 105 on one code workload. #1393 reported 22.6% less greedy decode time on a 64 GiB M1 Max. | **P0-B.** Existing path, first qualify SSD streaming and memory admission; do not assume speed/acceptance on 32 GiB. |
| [a804790 progressive gate/up](https://github.com/antirez/ds4/commit/a8047900c6aaab2ae37bde6c5902caadc8505bbe), [a6de644 early down prefix](https://github.com/antirez/ds4/commit/a6de644c81f8c8201d12e50b8794d181fef46c26), [f231d4e exercised test](https://github.com/antirez/ds4/commit/f231d4e36f862b2bfda9e628e276abc8859c27de) (main, V4.1) | Submit confirmed experts as soon as gate/up arrive; overlap down reads, preserve router summation order. M5 Max V4.1 IQ2 22.34 → 22.90 tok/s; MXFP4 16.93 → 17.50; additional 0.39/0.60 ms per token saved by early down. | **P0-C.** Adapt the scheduling principle, not the six-slot/384-expert V4.1 kernels. Qwen uses eight routed slots and Q4_K. |
| [#1328 Qwen streaming overlap](https://github.com/antirez/ds4/pull/1328) (open; Qwen3.8) | Early command-buffer commit + event handshake; tested Q2 on M4 Pro 48 GiB at 4K. Some Q4_K gate/up and MTP rows remain on ordinary path; handshake can allocate all cache slabs up front. | **P0-C.** Audit reusable early commit first; prohibit indiscriminate slab allocation, spinning or importing unsupported paths. |
| [#1184 M4 dispatch study](https://github.com/antirez/ds4/pull/1184), [#1402 resident Q8 M4 Max](https://github.com/antirez/ds4/pull/1402), [ea6a258 Q4 short prefill](https://github.com/antirez/ds4/commit/ea6a2584) | Device-gated specialization and grouped routed experts for short prefill. M4 study on Qwen3.8; Q8 PR only resident Q8 on M4 Max. Current native source already has M5/M6 capability predicates and M6-specific choices. | **P0-D.** Audit effective M6 routes; do not blindly widen device predicates or copy Q8/M4 schedules into streamed Q4. |
| [#1419 disk key correctness](https://github.com/antirez/ds4/pull/1419), [#1476 raw tool replay](https://github.com/antirez/ds4/pull/1476), [#1410 cancellation](https://github.com/antirez/ds4/pull/1410) (open) | Preserve the exact checkpoint/replayed bytes; avoid unnecessary re-prefill or deleting healthy state. #1419 reports exact switch-out restores 2/13 → 13/14 on M5 Max; #1476 found five misses from reserialized tool arguments on Spark. | **P1-E.** Separate correctness/lifecycle lane; meaningful for agents with long repeated prefixes. |
| [#1392 continued frontiers](https://github.com/antirez/ds4/pull/1392) (open) | Saves crossed checkpoint boundaries; Qwen4 prototype replay 17.75 → 5.10 s. Changes prefill chunk boundaries and can change floating-point results/greedy text. | P1-E follow-up, require separate quality gate; no silent bitwise-parity claim or adoption based on speed alone. |
| [#1493 BPE span / ASCII](https://github.com/antirez/ds4/pull/1493) (open) | Tokenizer-only Qwen4 code 8.55 → 2.47 ms on M5 Ultra; exact IDs reported. | **P1-F.** Low absolute request-time benefit, useful only if tokenizer measurement justifies it. |
| [0c0d8f8 vision loader](https://github.com/antirez/ds4/commit/0c0d8f8ad4ee6488451d198631e6508886c33e42), [68112aa artifact upgrade](https://github.com/antirez/ds4/commit/68112aaa8e8edefd8657d7f7a648c8f98666ed12), [ef68185 BF16 streaming](https://github.com/antirez/ds4/commit/ef68185081b07ca6cacd87ae3473dec665415165) (main) | Vision decoder maps encoder separately after n-gram table; starts encoder even for text. Full BF16 experts become streamable on Metal, but BF16 distribution is 105.91 GiB. | **Deferred.** Keep text-only path/current Q4 digest. Vision requires explicit opt-in and separate residency/quality gate; no BF16 routed artifact download or migration. |

The #1422 author's **464 → 826 prefill, 30.6 → 55.4 decode** on a 124,229-token prompt is a single tuned multi-change comparison with a 30 GiB GPU memory limit. It does not isolate the NEON patch, the remaining changes are not published as that PR, and the 30 GiB limit is not safe evidence for this host. Do not copy it or combine reported percentages. CUDA-only, ROCm-only, distributed, unrelated Mistral and V4.1-specific changes remain outside scope unless a separately evidenced common primitive is applicable.

## 4. Campaigns, hypotheses and implementation plans

These are the original experiment specifications. Check section 6 and the execution board before implementing any item.

### P0-0: recover strict baseline and host attribution (KN-07/08/17)

**Hypothesis:** the later pressure refusals and slow regimes are not explained by expert cache capacity alone; the host/process working set and CPU/GPU coordination must be accounted for before changing performance paths.

1. Offline: review the completed, refused and partial reports using the existing [phase-policy analysis](QWEN4-NATIVE-PHASE-POLICY.md). Compare identical units and phases. Identify data unavailable; do not reinterpret a host-wide compressor delta as model-owned memory.
2. On the Mac, only in a reserved window: read-only host/process/VM attribution before loading weights (normal pressure, swap baseline, memory footprint of relevant model/server processes, system anonymous/file-backed/wired/compressed counts, actual Metal working-set recommendation, running workload inventory). Record per-phase samples before hash, after F_NOCACHE digest, after load, prefill and decode. Use privacy-safe process categories in committed aggregates.
3. Reuse an existing verified build and immutable completed historical reference where compatible; run one strict static2 canary using `run-qwen4-regression-local.py`, followed by the standard 512/256 fixture only after canary success. Use existing worker audit and host telemetry. A representative HTTP smoke follows separately if native canary passes.
4. If warning/unknown pressure, swap growth or identity mismatch: stop, save partial evidence, review attribution; no automatic retry at 1 GiB, no --force, no critical grace, no process termination outside run ownership. Investigate descriptor-level expert-read no-cache only if attribution supports the hypothesis, as a distinct bounded experiment.
5. Compare startup, TTFT, decode, GPU interval union, worker policy/placement where observable, host memory, logical reads and cleanup. Restore the fast regime on identical workloads without excluding slow runs. A controller/QoS change requires a new causal experiment; prior Wave 9 recovery failed.

**Exit:** exact reference canary, safe completed strict runs and verified cleanup; enough balanced reference observations to determine noise/slow-regime rates. If still blocked, continue only offline lanes. Do not claim a new physical benchmark from current forced MCB results.

### P0-A: portable NEON top-k sampling (KN-06/19)

**Hypothesis:** scanning 248,320 logits with ARM SIMD reduces host sampling time without changing accepted IDs/probabilities/RNG. Strong cost/benefit for real sampled inference; not for greedy teacher forcing.

- Audit `sample_top_p_min_p` in ds4.c and `tests/test_sampling.c`; current static source uses scalar top-k insertion. Review upstream patch twice for NaNs/infinities, signed zero, ordering and fast-math behavior. Adapt minimal patch (including needed ARM include/compile guards) rather than merging unrelated source. Retain scalar path and an explicit, recorded switch for A/B; no non-ARM requirement.
- Add exact tests against scalar for ties at cutoff, late winners, 16-lane boundary/tail, NaN and +/-infinity, extreme temperatures, top-k 0/1/20/50/1024, min-p/top-p, varying vocab, seeds and presence-penalty-adjusted logits. Check selected ID and post-call RNG state, not just histogram. Run existing sampler tests in normal and safe-math builds; NEON itself must execute on ARM.
- Microbench saved/generated synthetic logit arrays (no private prompts), use same arrays and seeds, warm CPU caches and report distribution of sampler time. Also count executed SIMD skips and scalar fallbacks so a bypassed test cannot pass falsely.
- Physical: same fixed sampled HTTP profile, MTP off, same seed; chat (temperature 0.7, top-p 0.8, top-k 20, min-p 0, presence penalty 1.5) and thinking (1.0, 0.95, 20, 0, 0), neutral repetition penalty. See [model-card behavior in pinned DS4 guide](../../docs/upstream/DS4-README.md) and [Qwen sampling guide](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/docs/QWEN4_35B.md#sampling). Model/launcher effective values must be audited. Use identical input text, output budget, reasoning mode, seeds and full message/token hashes for matched arms. A greedy native run is a negative control, not the performance result.
- Measure sampler µs/call, calls/token, total sampled decode t/s, request latency, pressure, output hashes and RNG. Keep separate builds or a recorded switch in one binary; do not alter the published static manifest.

**Promotion:** exact IDs/RNG for scalar-equivalent cases, no changed protocol, strict memory safety. Proposed small-patch exception to the general +10% target: clear sampler speedup (target >=5x isolated) and reproducible >=2% sampled decode gain above measured noise, no material TTFT/end-to-end regression. Otherwise retain as research or reject. No unmeasured improvement claimed.

### P0-B: native MTP under streaming and constrained residency (KN-06/14/21)

**Hypothesis:** reusing target projections across verification rows may amortize dense BF16 weight reads (dominant cost) when the predictor accepts enough tokens. Extra predictor weights/context and expert loads may instead slow inference or trigger pressure.

- Audit Qwen graph predictor allocation, `qwen4_spec_depth`, `DS4_QWEN4_MTP_DRAFT_ROWS`, exact sampled verification, rollback, resets on new prompt, cache/staging admission, n-gram access. Confirm existing MTP support and build/CLI/server flags from exact binary --help. Do not assume ds4-bench supports speculative generation.
- Create a separate research profile with MTP on/off and explicit effective metadata/guarded launcher support. Preserve static2 baseline, model hash and default. Log draft/target depth, predictor rows, accepted/rejected per cycle, target verification time, discarded work, extra allocation/peak and read bytes. Fail closed if model/predictor cannot safely fit; no larger GPU limit.
- Reuse `tests/test_qwen4_mtp_policy.c`, `test_qwen4_mtp_limits.py`, `test_qwen4_mtp_prefill.c`, `test_qwen4_generation.c` and relevant kernel/session tests. Verify depth-2/3 and rejection/rollback cases, exact target-logit reference under teacher forcing where applicable, greedy continuations, sampled token/RNG behavior for fixed seed, cancellation, context overflow, prefix reuse, new turn reset. Distinguish exact target verification from floating-point path changes; record any unexplained sequence divergence and block promotion.
- Compare strict static2 off/on only after P0-0. Begin ctx 4096 with 512 prompt and 128 generated tokens; test short chat and code/Italian prose, then 256-token reasoning at ctx 8192 only if admitted. Same requested/effective cache and chunk; report additional predictor residency rather than hiding it.
- Screen the default adaptive policy first. Only if cost breakdown suggests draft vocab or depth is limiting, compare one controlled setting against adaptive (e.g. full draft vocabulary `DS4_QWEN4_MTP_DRAFT_ROWS=0` from verified implementation). No exhaustive search. Measure accepted first/second draft separately, effective emitted tokens per target cycle, ms per cycle, accepted tokens/s and end-to-end latency including draft prefill.
- Qualify real chat/low/high/xhigh reasoning modes via request semantics, not fabricated budget mapping; distinguish requested from effective effort and assess MCB quality after speed/parity gates. Track actual generated reasoning and answer tokens to avoid comparing different output lengths.

**Promotion:** correct verification/session behavior; no guard refusal on required profiles, no unexplained token/quality regression. Proposed target >=10% decode benefit and material end-to-end benefit on long reasoning/code (>=5% beyond noise) with no material short-chat regression or increased pressure. If only some workload wins, keep opt-in research, explicit profile/capability rather than global default. Record negative outcomes.

### P0-C: overlap expert reads with Metal execution (KN-14/17/18)

**Hypothesis:** earlier command submission and readiness-based expert work can remove a synchronization bubble on the exact routed Q4_K path. Savings may be small if dense GPU bandwidth, CPU placement or warm page cache dominate.

1. Map current flow from Qwen router selection in ds4.c into `ds4_gpu_qwen4_moe_stream_tensor` in ds4_metal.m and existing cache/pread pool, Metal shader dispatch in metal/qwen4.metal. Inspect selected-batch/direct-staging paths; previous source audit already found selected batch omits generic serial read-ahead. Map actual event ordering, buffer/arena lifetime, slot insertion and reduction order; annotate which waits are required.
2. Instrument one bounded 16-token replay on an already-admitted static2 control: command-buffer encode/commit/complete, router-ready, read start/end per gate/up/down, layer waits, GPU interval union, cache hits/misses, logical bytes and read duration. Instrumented run diagnoses, uninstrumented matched runs measure performance. Distinguish scheduler wait from SSD service; where not attributable, leave device bytes unknown.
3. Stage C1: adapt only the early-submit/overlap primitive from #1328 if current source lacks it. Preserve all barriers that protect addresses and cache entries. Never spin a core or allocate all slabs upfront. Keep fallback path and explicit toggle; validate event ordering and command failures.
4. Stage C2 only if C1 evidence shows a residual read bubble: model-specific ready masks for eight selected experts; submit gate/up only when both confirmed matrices are ready; down may progress along a contiguous router-order prefix with FP32 per-lane accumulation and same final reduction, if exact kernel equivalence can be proven. Use V4.1 commits as design references; no copying their six-slot Q2/IQ2/MXFP4 math. Keep shared expert, routed order, original Q4_K weight layout and result arithmetic.
5. Bound in-flight read tasks/staging to the existing admitted envelope (account extra scratch separately); protect slots until GPU completion, publish entries after all reads succeed, cancel/drain on error and preserve retry behavior. Avoid speculative extra reads until C1/C2 have evidence. For subsequent read-ahead experiment count unused bytes and budget.
6. Reuse `tests/test_qwen4_ssd_experts.c`, kernel/generation tests and existing failure injection. Test all resident, all missing, mixed and duplicate routes, early/late completion, short read/error, exhausted slots, cancellation, retry, repeated requests and eviction races; assert actual path runs. Require byte-exact vectors and full-vocabulary frontier/decode hashes at matched positions. No silent approximate router.
7. Native A/B at 512+256 with ctx 2048 historical fixture and matched ctx 4096 if applicable; keep cache 2 GiB/chunk128; same host state and same effective selected experts. Repeat another prompt/cache pattern after screen. Report wait reduction, overlap fraction and unprofiled end-to-end t/s, not just isolated kernel latency.

**Promotion:** exact semantic and cache/failure invariants; target >=10% reduction of critical-path wait or meaningful I/O/footprint advantage; demonstrate end-to-end improvement (or clear resource benefit without material latency regression). If event synchronization adds overhead or memory increases beyond guard, reject. Do not merge C2 until C1 outcome and reference retained.

### P0-D: M6-specific path detection and operator selection (KN-19)

**Hypothesis:** existing device gates or threadgroup geometry may not be optimal for a 12-core GPU; audit whether the *effective* route is correct before inventing kernels. Current Korgis code already recognizes M5/M6 (`ds4_gpu_device_is_m5_or_m6_apple_silicon`, Metal 4 feature probe), and several M6-specific choices exist. This is not a request to add a blanket M6 alias.

- Enumerate actual eligible operators and conditions in ds4_metal.m: Metal4/TensorOps capability probe, BF16 paired-row GEMV and multi-GEMV, Q4_K gate/up/down streamed MM/MV, packed/tail prefill, GDN projections/recurrent kernels, output head; track shapes, T=1 vs multi-row, dtype, residency, compile/dispatch path and reason for fallback. Identify M5-only vs M5/M6 vs legacy predicates; verify which reach this Qwen4 model. Check downstream kernel availability rather than just device strings.
- Prioritize paths with actual encoder/time contribution and inactive existing specialization. Reuse P0-5/P0-6A and operator microbench tooling; measure real shapes (e.g. 2048×8192 QKV, 2048×4096 Z projections, MoE 2048→512→2048 and vocabulary head). Record logical byte rate against sequential GPU read reference; do not infer DRAM physical bandwidth from bytes/time. The previous MoE Down isolated 1.33–1.40x was only ~0.54% native gain; do not repeat broad NR tuning or HC fusion without a new hypothesis.
- One dispatch change per arm; retain old implementation, use an explicit capability/shape predicate and A/B switch. Compare actually-available generic vs specialized pipeline using the same real weights, identical math mode, output buffer sentinels, matrix/input alignment, T=1/2/3 or prefill-tail sizes as appropriate; require parity and demonstrate selected route. Check pipeline compile and GPU errors. No assume TensorOps hardware acceleration only from the device name.
- Native confirmation on standard fixture and one longer prefill case; only then validate sampled HTTP. For each operator report share of observed time, theoretical maximum whole-model improvement (Amdahl bound using nonoverlapping estimate, not guaranteed gain), microbench speed, paired whole-request speed and memory.
- Consider a deeper graph/synchronization fusion only if evidence shows material avoidable bytes/launches and exactness remains feasible. No new quantization in P0.

**Promotion:** exact retained reference, material hotspot benefit and paired whole-engine evidence; reject isolated microbenchmark winners with no request-level gain unless there is a measured resource benefit. Avoid copying M4 Q8 or resident schedules to streamed Q4 by default.

### P1-E: server replay/checkpoint correctness (KN-06/14/26)

**Hypothesis:** for agent-style multi-turn use, avoiding an incorrect live/disk cache miss saves much more wall time than shaving a small percentage off single-token decode.

Audit whether the selected build already fixes each upstream issue before adapting a small patch. Separate #1419 protocol-specific checkpoint key, #1476 sampled raw tool-call text replay, #1410 healthy checkpoint preservation on interrupt. Test chat/Responses/Anthropic representations only where supported, multi-call reordered JSON keys, literal delimiters, earlier reasoning present/omitted, alternating conversations, cold restore, cancellation during prefill and cleanup. Check canonical history never substitutes stale state; true history edits must invalidate the correct prefix. Track exact restored frontier, newly prefilled tokens and time, reusable prefix, disk checkpoint bytes and eviction policy. An invalid cache reuse is a correctness failure even if faster.

Only after these changes are understood, assess #1392 crossed checkpoints with separate chunk/quality equivalence test; extra stores may consume SSD bandwidth, memory and disk space. Keep disk budgets bounded and opt-in. Test simple 3-5 turn synthetic transcripts first. End-to-end success is correct replay and less redundant prefill, not a higher native decode t/s. No physical test on a busy server.

### P1-F: tokenizer improvement (KN-06/07)

First measure existing tokenizer CPU time and fraction of request TTFT. If meaningful, adapt #1493 exact BPE ranges/ASCII splitter in isolated branch. Check identical token IDs, lengths, Unicode/mixed scripts, literal markers, empty/long text, tool rendering and byte prefixes. Compare repeated warm model-free timings; do not claim model prefill speedup. Defer if the absolute saved milliseconds are negligible. Vision and all-BF16 routed experts remain future separate feasibility studies.

## 5. Common experiment design and how to inspect results

### Controls and sequential physical runs

Use the smallest discriminating matrix; no Cartesian sweep or new CI farm. Every physical campaign runs in an exclusive host-wide slot, not just the repository lock. Existing MCB or Pausio work is not interrupted. Offline patch review, source audit and synthetic tests can proceed independently on non-overlapping files.

| Stage | Workload | Purpose |
|---|---|---|
| S0 (no model) | source identity, focused unit tests, compile/syntax, synthetic kernel/sampling where available | Provenance, correctness and execution-path evidence |
| S1 (strict canary) | 16 teacher-forced tokens, matched reference, existing guarded runner | Full-vocabulary logit hashes / failure before spending time |
| S2 (screen) | 512 prompt / 256 teacher-forced or generated tokens as appropriate; appropriate fixed ctx, chunk128, static2 | 2 balanced pairs (AB/BA), separate profiled diagnosis if needed |
| S3 (confirm finalist) | 6 balanced pairs total at primary fixture incl fresh confirmation; alternate order AB/BA; 128/512/2048 prompt and 64/256 output only selected discriminating arms fitting ctx | Median/spread, per-pair ratios, slow-regime and failure rates; no filtering |
| S4 (actual HTTP) | same deterministic transcript and model-card sampled chat + reasoning, short/long outputs; prefix reuse and cancellation; ctx4096 then8192 only after admission | Request latency, semantics, RNG/response, resource and lifecycle behavior |
| S5 (quality) | MCB version-pinned compact suite or deterministic subset and then same suite for selected finalists | Preserve task-level correctness/capabilities; not a substitute for kernel parity |

For screen and confirm count B versus A as independent paired server lifetimes/runs, not individual tokens as independent observations. A/A noise check if spread/regime changes; report all runs (including stopped/refused/slow). Each arm must have matching model SHA, source/binary hash, profile, context, prompt token IDs/hash, seed/sampler, effective flags, output budget, host state and cache condition. For one-factor experiments only the registered factor changes. Compare fresh process, warmed page cache, and reused-prefix modes separately. Do not purge global cache. If request output lengths differ, report real total elapsed, token counts, and separately matched teacher-forced/greedy comparison; never silently normalize away quality or reasoning length effects.

### Metrics and evidence contract

Record for every arm: run ID, KN task/candidate and parent commit, exact patch hash/upstream ref, macOS/SDK/device capabilities, native source manifest and executable hashes, immutable model SHA/size, command + resolved config, memory preflight/termination status, time references, prefill/first token/content/output/reasoning metrics, native and HTTP units, request counts, raw artifact locations, and limitations.

- Primary derived values: per-pair decode and end-to-end ratios, median and range/IQR, aggregate tokens/total time (not mean of ratios), p50/p95 step or request latency only where sample size makes it meaningful; report sample counts, all paired results, slow/run failure rates. Separate startup from inference and HTTP TTFT from native first-step time.
- For memory: never add RSS, physical footprint and Metal/unified counters together. Separate planned, effective and observed resident sizes. Check level-1 pressure and existing strict 64 MiB swap-growth guard. A forced/partial result cannot close a qualification gate, even if logits matched.
- For MTP: accepted first/second drafts, emitted tokens per target cycle, draft/verify cost, end-to-end impact, extra memory and output/quality. Do not use teacher-forced benchmark as MTP throughput.
- For CPU sampling: per-call µs and full request benefit with top-k active; greedy negative control. For I/O: per-phase bytes/waits and timing overlap, distinguish logical pread/cache hit from physical SSD. For Metal: effective kernel/dispatch, duration, observed union and exactness; unavailable occupancy/energy is null. For KV: actual frontier restored and prefilled tokens.
- Store raw CSV, hash/evidence, structured result/manifest, build log/stdout and partial reports under unique operator-local result directories. Use [result schema](../../benchmarks/result.schema.json) and existing report fields where possible, extend additively only when a necessary measured metric is missing. Commit only sanitized aggregate Markdown/JSON and provenance. No private prompts, model weights, raw sensitive trace or local absolute paths in git.

### MCB comparability and quality

MCB lives in a separate repository. Do not change its suite or historical results to fit the engine. Pin the suite identity (Advanced v1, or Advanced v2/Quick if actually implemented and versioned), task manifest, model card policy, seed, device/engine/profile and run ID. Compare only the same suite/fixture IDs and scoring policy; keep previous versions separate. Start with a small deterministic regression subset (arithmetic/logic/data handling/text/structured output and deterministic coding if the selected suite contains it); score with existing evaluator. No paid judge or new model download. Once a finalist passes strict local tests, run the predeclared compact full suite, report all failures, completion/accuracy and workload latency including thinking. Equal scores from few cases are not proof of quality equivalence; examine any changed answers with deterministic or registered tolerances.

An MCB run-group remains bound to its manifest and binary SHA. If rebuild changes the executable hash or effective runtime, create a separate identified run group/profile and rerun comparators; never overwrite a manifest, bypass identity or mix partial results from different binaries. Warning-override results remain labelled exploratory; a later strict run cannot retroactively qualify them.

### Stop / acceptance / promotion rule

- Correctness and safety are hard gates. Stop on unknown/critical or warning pressure, excess swap growth, timeout, model/slot/binary identity mismatch, failed cleanup, unexplained logit/RNG or protocol regression. Save evidence and investigate; do not bypass the guard.
- Provisional performance gate: material reproducible benefit on its declared target (normally >=10% or meaningful resource capacity/reliability benefit), no unexplained >5% regression in TTFT/end-to-end or memory beyond measured noise. Smaller separately justified exact changes such as P0-A have predeclared thresholds. Correctness fixes may be accepted for correctness without a speed claim.
- Status classifications: **PASS (bounded)**, **ITERATE**, **REJECT**, **BLOCKED**. Record scope, caveats, all results, and what next measurement could alter decision. Individually qualify, then test combined finalist versus static2 and frozen DS4 under matched safety/quality conditions. Benefits are not additive.
- Integrate research/code with a disabled/explicit experimental opt-in and pinned manifests as appropriate. Promote a runtime profile, MTP default or release only after formal gate review and owner approval.

## 6. M6 priorities after integration

**Decision date 2026-12-26.** Reviewed [main at 1e6fe9b](https://github.com/daniele21/korgis-native/tree/1e6fe9ba6a155563b3e00cd249e0dfd5d7462dad), [ten commits since consolidation](https://github.com/daniele21/korgis-native/compare/f2be9f87e742e913d5031e570e2364b5b9714836...1e6fe9ba6a155563b3e00cd249e0dfd5d7462dad). Sections 2–4 retain the original intake and hypotheses. This section supersedes their execution order. Evidence comes from the [integration checkpoint](../STATUS.md), [physical studies](EVIDENCE-REGISTER.md) and source inspection. No new M6 measurements here.

**First decision:** can the current binary finish a correct local request faster with its embedded predictor, while staying inside the same strict Mac memory envelope? Start with one active session and the existing Qwen4 weights. Evaluate long generation and short interactive use separately. For recurring prompts, measure latency across a sequence of turns. Usage frequency by workload is unknown, so keep results separate until there is a representative mix.

### 6.1 Ranked decisions

Order reflects observed whole-engine benefit, frequency of the affected operation, confidence, engineering cost and risk to correctness or memory. Rank 0 is a prerequisite. P1 experiments compete for the next physical slot according to the measured bottleneck. Offline preparation can proceed independently.

| Rank | Decision and tasks | Evidence on this M6 | Remaining cost / confidence | Trigger for the next investment |
|---|---|---|---|---|
| 0 · P0 | Establish a strict control and valid telemetry · KN-06/07/08/17 | Pressure 2 stopped a strict canary with zero swap growth. The override matched 16/16 hashes. | Small tooling change, high confidence in need | Admit the exact build, verify output and identify completed MTP work before timing. Stop on unsafe host state. |
| 1 · P0 | Qualify MTP over HTTP · KN-06/21/22 | Strongest positive signal. CLI decode +19.0% to +52.8% with matching outputs on tested cases. HTTP benefit unknown. | Medium, moderate confidence | Measure off/on first. Keep workload-specific opt-in if only long responses benefit. |
| 2 · P0 | Explain slow decode and memory peaks · KN-07/14/17/19 | Historical matched configuration fell from 19.81 to 12.00 tok/s. Lower worker caps failed to restore speed. | Small diagnostic, uncertain remedy | Collect alongside rank 1. Escalate ahead of tuning when instability or refusal prevents comparison. |
| 3 · P1 | Reuse more of repeated prompts · KN-06/14/26 | Live continuation already reused 496/521 tokens. Alternating independent requests reused zero. | Small screen, medium implementation | Prioritize for agents only if an actually shared prefix is being recomputed and dominates TTFT. |
| 4 · P1 | Hide the cost of missing experts · KN-14/18/19 | Optimistic v1 lost 5.5% in strict ABBA. Every MTP comparison went in the wrong direction. | High, conditional | Proceed only with a measured exposed wait on the winning rank 1 configuration. |
| 5 · P1 | Tune prompt chunk or cache admission · KN-16/17/18 | Cold-grow saved 0.72% summed HTTP time but added 23.85% to first TTFT. Larger caches cut read volume without speeding decode. | Low offline, low confidence in speed gain | Choose one experiment based on peak allocation, prefill time or costly repeat misses. |
| 6 · P2 | Broader kernel work, mapped experts, CPU expert compute, paged serving · KN-14/19/22/26 | Dispatch change +0.81%, MoE Down +0.54% static median. No evidence yet of a multi-session capacity bottleneck. | High, low confidence for this workload | Reopen with a real shape, wait or concurrency problem and an isolated parity test. |

**Why MTP first.** If the fraction of total request time spent in decode is `f` and decode throughput improves by `g`, the idealized time saving is `f × g / (1 + g)` at fixed output length and unchanged other costs. Applying the two CLI endpoints gives the following sensitivity analysis. These are illustrative scenarios, neither measured HTTP gains nor confidence bounds.

| Assumed decode share | At +19% throughput | At +52.8% throughput |
|---|---:|---:|
| 25% | 4.0% time saved | 8.6% |
| 50% | 8.0% | 17.3% |
| 80% | 12.8% | 27.6% |

Measure the actual share on the off arm and subtract any extra startup, prefill or verification overhead not already timed in decode. If first-token latency dominates, rank 3 or the prefill arm of rank 5 moves ahead of more predictor work.

### 6.2 What main already does and what to measure next

**Rank 0 · Make the comparison observable.** The [candidate manifest](../../profiles/qwen4/p0-candidate-source.json) includes `ds4_kvstore.c` and the sampler fixture beyond the ten files checked by [the engine manifest](../../profiles/qwen4/native-source.json). Check both, including the control profile against `f2be9f8`, before a clean Mac build. Keep the binary, host and effective flags attached to both arms.

- [The MTP helper](../../scripts/qwen4_mtp_research.py) resolves a dry run. [The warm HTTP runner](../../scripts/run-qwen4-warm-local.py) compares cache policies with greedy, thinking-disabled requests, rejects reasoning output and runs without a disk KV store. Neither currently provides the required guarded MTP comparison. Extend the runner in a separate mode with the existing lifecycle, model, memory, timeout and cleanup checks. Freeze cache policy on both arms.
- **Reproduced telemetry gap.** [The session teardown in ds4.c](https://github.com/daniele21/korgis-native/blob/1e6fe9ba6a155563b3e00cd249e0dfd5d7462dad/ds4.c#L77565-L77568) emits counts before their labels. Feeding the synthetic native-format line `ds4: Qwen4-35B-A3B mtp: 11 verify cycles, 7 first drafts accepted (63.6%)` to `parse_mtp_telemetry` yields `present=True` and two null counters. The current matcher expects label/value pairs. Add a regression expecting 11 and 7, cover missing, malformed and repeated summaries, and preserve the original format. Separate session totals from request deltas. First-draft accepts alone cannot establish second-draft acceptance or emitted tokens per cycle. Missing evidence stays unknown. If a session ends without a summary, record it as unverified.
- Capture the final streamed usage and timings, TTFT to reasoning and visible text separately, completion, reasoning and cached token counts, finish reason, cancellation and release of the process and port. Cross-check server timings with client elapsed time. Test reasoning separately from the no-thinking control. Keep exact output hashes per arm and count changed or truncated answers.
- On a quiet Mac, run the strict 16-token reference canary first. Preserve the existing level-1 pressure and swap-growth limits in section 5. If refused, save the phase and host state, then investigate rank 2. A warning override cannot qualify a result.

**Rank 1 · Qualify the integrated path before adding speculative methods.** The [profile](../../profiles/qwen4/m6-32gb-static2-mtp-research.json) and [server](../../ds4_server.c) support the experiment. Keep static2, 701 effective slots after staging within 2 GiB, four Utility workers, chunk 128, ctx 4096, one session and the same executable. A uses the default off path. B uses the helper's explicit server flags, adaptive draft vocabulary and auto depth. Confirm zero speculative work on A and positive verified cycles on eligible B requests. Capture effective mode, including any fallback. Test sampled requests in single-session mode. In [the Qwen4 cycle](https://github.com/daniele21/korgis-native/blob/1e6fe9ba6a155563b3e00cd249e0dfd5d7462dad/ds4.c#L78331-L78388) positive-temperature exact sampling forces depth 2. Greedy can use adaptive depth. A forced depth-3 sweep on exact sampled traffic would mislabel the result.

| Order | Paired workload | Question / decision |
|---|---|---|
| 1 | Fresh Italian chat, 128 input / up to 64 output, greedy | Does startup or TTFT erase the benefit? Report process startup separately. |
| 2 | Fixed code and Italian prose, 512 / up to 128, greedy then fixed-seed sampled | Does the CLI signal survive streaming and target verification? Make code the primary long-generation screen. |
| 3 | Same-prefix follow-up, divergent suffix, then independent prompt | Check exact response, cached tokens and predictor reset across turns. Use separate sessions for unrelated timing trials. |
| 4 | Cancel prefill with a healthy disk checkpoint, restart and replay, then cancel decode | Use an isolated run-owned disk store. Verify preservation, no cross-request state leak and cleanup. Keep these out of speed aggregates. |
| 5 | Finalist only, ctx 8192 if admitted, up to 256 generated tokens with reasoning | Check context headroom, time to complete a correct answer and the pinned MCB subset. |

Use two screening pairs in opposite orders, then six balanced pairs total on the primary finalist per section 5. Report refusal counts, every pair, medians, spread and pooled totals. Require parity and strict safety, at least 10% decode and 5% end-to-end benefit above noise on the target, with no unexplained regression over 5% on short-chat TTFT, elapsed time or footprint. Investigate outliers with all runs retained. Keep static2 off as fallback. A speed pass advances to quality review only.

Keep NEON enabled on both arms. The existing 3.5–9.1× sampler microbenchmarks concern a fraction of a token. If attribution is needed, disable one NEON path at a time with MTP fixed, a sampled fixture and a greedy negative control. The adaptive 98,304-row draft screen already beat the full head by 6.3% at the same reported acceptance. Reopen vocabulary tuning only when observed draft cost or multilingual rejection warrants it.

**Rank 2 · Separate host pressure from the slow decode regime.** These conditions can occur independently. In the [Wave 8 event reviewed in Wave 9](2026-12-11-wave9-regime-recovery.md), observed coordinator time on Efficiency cores and longer GPU intervals coincided in one spontaneous slow event. This does not establish a cause. Keep four workers and QoS fixed during rank 1.

1. Sample before verification, after hashing, after load, at prefill peak, first decode, sustained decode and shutdown. Record process physical footprint, host anonymous/wired/compressed memory, pressure and swap deltas, graph and staging reservations, and any available Metal allocation/working-set counters. Unified-memory counters overlap. [Apple's recommended working set](https://developer.apple.com/documentation/metal/mtldevice/recommendedmaxworkingsetsize) is advisory. [The graph estimator](../../ds4.c) already reserves predictor snapshots for an embedded predictor. Check incremental live allocations before adding a second MTP allowance.
2. On recurrence, use a short diagnostic with the same fixture to align 16-token timing windows, worker service/queue time, coordinator placement where available, GPU command interval union and read waits. Compare an observer-free replay to detect instrumentation overhead. Keep native teacher-forced and HTTP rates in separate series.
3. If pressure precedes launch, defer on the occupied host. If load creates a repeatable peak, identify the allocation lifetime. If prefill dominates, run the chunk experiment below. If misses line up with idle GPU time, move to rank 4. If the slow regime occurs at normal pressure with no exposed I/O, investigate host scheduling and dispatch gaps before changing worker counts. Do not treat QoS as affinity.

**Rank 3 · Recover expensive prefixes only where they are lost.** [The existing HTTP study](QWEN4-PERSISTENT-ENGINE.md) already shows 95.2% live prefix reuse on one continuation. [The integrated server changes](../SERVER.md) include checkpoint preservation on cancellation, single-write checkpointing and timing fields. First reproduce live reuse, then compare A→B→A with an identical system prefix, a branch in the middle and a restart with persisted state. Measure longest common token prefix, actual restored frontier, tokens reprocessed, bytes saved/written, restore latency and total time across turns. Use a fresh replay as correctness oracle. Zero reuse between unrelated prompts is expected.

If a material gap persists, compare a bounded checkpoint at a turn boundary versus one at a shared branch point. Restore full-attention KV, convolution/recurrent state and model-specific history at the same token position. Invalidate incompatible model, tokenizer/template or state versions. Cap checkpoint bytes and retain healthy copies on failed writes. Advance only for at least 10% lower repeated-turn time beyond noise with exact replay and acceptable first-turn cost. Otherwise keep live reuse.

**Rank 4 · Optimize mixed hits and misses.** [The v1 report](QWEN4-P0C-OPTIMISTIC-MOE-DESIGN.md) counted 560 of 640 layer visits with at least one miss in the canary. A separate timing sample reported a 92% expert hit rate. Different denominators and runs prevent deriving one from the other. The metric that matters is time waiting for the last required payload after useful resident work finishes. A lower cumulative sync counter can coexist with worse throughput.

- Trace router completion, resident submit, first read issued, gate/up ready, down ready, last required read, queue wait and final reduction. Compare normal decode and MTP verification rows separately. Use bounded diagnostics, then time without observers. A difference between summed encoder durations and wall time cannot identify recoverable idle time.
- [Current Metal implementation](https://github.com/daniele21/korgis-native/blob/1e6fe9ba6a155563b3e00cd249e0dfd5d7462dad/ds4_metal.m#L53654-L53983) already submits resident work while reading misses. The progressive gate/up callback requires lists and invokes a matrix kernel. Passing that callback unchanged for row decode would fail its precondition. First prototype a separate masked row implementation for T=1, then verify T=2/3 only when justified. Preserve shared-expert execution, slot order and identical reduction.
- If read submission is late, test a separate variant issuing selected reads into bounded staging before waiting to install slab contents. Charge the bytes to the same budget. Protect every in-flight reader, handle duplicate selections, partial reads, cancellation and errors, and drain before reuse. No cross-layer prediction in this test. Validate all-hit, mixed and all-miss fixtures plus 16 exact hashes. Require a reproducible engine-level gain under section 5. Drop a timing-only win. Keep optimistic v1 excluded.

**Rank 5 · Pick one resource experiment at a time.** For a prefill peak, compare 128 against 64 tokens per chunk on a 2,048-token prompt at ctx 4096 with explicit research settings. Chunk boundaries can change reduction order. Check logits against predeclared tolerances and require deterministic output parity. Record scratch peak, exact input, TTFT and total time. Try a larger chunk only when headroom and prompt cost justify it. Retain a smaller chunk for a newly admitted workload or a material peak reduction without unacceptable latency. Keep the existing default otherwise.

For recurrent expensive misses, first reproduce current victims offline. [Metal](../../ds4_metal.m) already tracks route frequency and decay, and the [resident bitmap](2026-12-10-wave3b-resident-bitmap.md) speeds enumeration. Compare the effective policy against a byte-bounded policy ranking reuse by measured uncovered reload cost. Split tuning and evaluation by whole requests, include Italian, code and chat, and use only preceding accesses for prediction. Track all-resident layer fraction, blocked time per token, wasted prefetched bytes and evictions. Attempt one bounded prefetch only if held-out results justify it. Validate in the engine before claiming savings. Keep the SSD-backed n-gram table separate. Its descriptor already uses `F_NOCACHE` on macOS, and the warm runner has a separate hash option. Neither establishes the right read policy for expert data.

### 6.3 Cross-runtime sources and boundaries

External projects suggest tests. Their reported speeds are not inputs to the ranking. Links below were reviewed on 2026-12-26. Pin exact revisions and review licenses before any code reuse.

| Source | Reusable idea for this engine | Boundary on the 32 GiB M6 |
|---|---|---|
| [DwarfStar](https://github.com/antirez/ds4/pull/1489) · ranks 1 and 4 | Verify existing Qwen4 MTP and use readiness of selected weights to overlap work. | V4.1 scheduling and cache residency differ. The local v1 regression outweighs a result on another model. |
| [vLLM Metal](https://docs.vllm.ai/projects/vllm-metal/en/stable/speculative_decoding/) · ranks 1 and 6 | Record eligibility, fallback and useful work per verification. Consider history-based proposals for repetitive code only if native MTP falls short. | The documented greedy restrictions differ from our exact sampled path. Single-session throughput does not justify a paged multi-request scheduler by itself. |
| [SGLang hybrid checkpoints](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hybrid_cache_checkpoints.mdx) · rank 3 | Place checkpoints where prefixes actually diverge and retain matching recurrent state. | Measure the bytes and restore cost of each extra frontier before introducing a tree. |
| [llama.cpp MoE cache](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md) · rank 4 | Use bounded read slots and consume ready data progressively. | Separate read completion from safe cache installation. Its direct-I/O platform table does not prove a macOS speedup. |
| [MLX LM](https://github.com/ml-explore/mlx-lm#long-prompts-and-generations) · ranks 2 and 5 | Treat chunk size as a prefill peak-memory control. | Keep token history intact. Rotating or quantized KV requires a separate quality study. |
| [MoE-Infinity](https://github.com/EfficientMoE/MoE-Infinity) · rank 5 | Evaluate activation traces by request and predict expensive misses on held-out data. | Respect the original router and cap speculative reads. CPU and Metal share memory bandwidth. |
| [Strata for Mac](https://github.com/annujk/strata/blob/main/docs/MAC.md) · rank 6 | Compare mapped expert views with bounded explicit staging on the same recorded access pattern. | Track faults, live footprint, read tails and GPU waits. A mapped view can still incur page faults and residency costs. |
| [Fiddler](https://arxiv.org/abs/2402.07033) · rank 6 | Time a cold expert on CPU concurrently with resident Metal work only if GPU idle time remains. | The [concurrent copy study](2026-12-10-wave4bc-graph-resource-evidence.md) found lower logical copy rates on both processors when active together. CPU also needs the weights. Require equivalent arithmetic, ordered reduction and a net benefit after contention. |

### 6.4 Decision record for each campaign

Return one row per workload and arm with build and artifact IDs, effective configuration, selection reason, attempted/completed/refused requests, parity results, startup, first token, first visible answer, total elapsed, decode, peak footprint, pressure and swap. Include the relevant diagnostic from ranks 1–5, each paired ratio and the decision from section 5. Keep unavailable metrics null. Publish sanitized findings in the [evidence register](EVIDENCE-REGISTER.md) and update the [execution board](../EXECUTION.md). Keep KN-22/26 and release gates separate from this prioritization.

## 7. Reproduction entry points and current limitations

The current main research tree contains the guarded static candidate and historical experiment runners. Read [operator runbook](../QWEN4-ENGINE-V0.1.md) and [existing strict native regression protocol](QWEN4-NATIVE-PHASE-POLICY.md) first. Use the following offline checks without a Mac or weights:

```bash
python3 scripts/qwen4_engine.py self-test
python3 scripts/qwen4_mtp_research.py --self-test
python3 scripts/serve-qwen4.py --self-test
python3 scripts/run-qwen4-regression-local.py --self-test
python3 scripts/run-qwen4-warm-local.py --self-test
PYTHONPATH=scripts python3 -c 'import qwen4_engine as e; print(e.source_manifest(e.ROOT))'
```

These checks cover helper behavior and pinned source identity. The MTP self-test needs local Git history containing `f2be9f8` and currently tests a label/value fixture. Section 6 documents the additional native-format test needed. Use `python3 scripts/qwen4_mtp_research.py dry-run server --help` to inspect research options. A dry run performs no inference. Build from a clean committed source into an isolated directory and retain matching manifests. Preserve the active server and any ongoing MCB run.

## 8. Decision log

- 2026-12-25: upstream intake completed; prioritize host attribution, small exact sampling optimization, MTP feasibility, scheduling and M6 route audit. Keep static2 default and no vision/MTP/new quantization activation. Explicitly defer all unrelated platform/model changes. No native optimization implemented or newly measured by this plan.
- 2026-12-26: consolidated `integration/qwen4-m6-p0-candidate` (base `f2be9f8`) onto `main` with updated `profiles/qwen4/native-source.json` (`ds4.c`, `ds4.h`, `ds4_server.c`). Integrated lanes: P0-A (`#1422`, `#1469`, S0 parity and 3.5–9.1× isolated speedup), P0-B (opt-in MTP research profile/helper; exploratory CLI screen +19.0%–+52.8% decode with `EXACT_MATCH`; default remains MTP off), and P1-E (`#1410`, `#1471`, `#1408`; unit tests PASS). Excluded lanes: P0-C v1 (`286e7d8`, `ITERATE` — 16/16 canary parity and lower `sync`/`bind`, but `-5.5%` ABBA and `-11.0%…-17.9%` MTP on 2 GiB due to 87.5% miss rate and pre-batch wait) and P0-D (`DS4_METAL_PLAIN_MV_NR0=1`, neutral `+0.81%`). `profiles/qwen4/m6-32gb-static2.json` remains byte-identical to `f2be9f8`. Next gate: clean build from updated `main` and combined HTTP qualification (MTP off vs on, `timings`/`reasoning_tokens`, prefix reuse, `#1410` cancel preservation) on a quiet M6 host; all formal KN gates remain OPEN.
- 2026-12-26: cross-runtime review at `1e6fe9b` prioritizes strict admission, observable MTP off/on and slow-regime attribution. Confirmed a synthetic native-summary parsing gap. No new physical results or default changes.
- Next: update this log with the exact base/head, evidence, status and decision for each P0 lane; update the execution board without marking formal gates closed on partial evidence.
