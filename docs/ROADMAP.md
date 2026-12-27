# Technical roadmap

Status: accepted technical direction / exploratory physical implementation in progress; formal qualification open  
Last updated: 2026-12-26
Scope: low-level, independently runnable Metal-first LLM inference engine. See [execution board](EXECUTION.md) for task status and dependencies. See [current project status](STATUS.md), [indexed research evidence](research/EVIDENCE-REGISTER.md), and [active P0 protocol](research/P0-QUALIFICATION.md) for experimental results and decisions. Current research priority and upstream intake: [M6 optimization plan](research/QWEN4-M6-UPSTREAM-OPTIMIZATION-PLAN.md). For Qwen4 placement, follow the [P0.1 physical comparison](research/QWEN4-M6-P01-STREAMING.md) and [Hybrid design](research/QWEN4-M6-HYBRID.md). The milestone gates below remain unchanged.

## 1. Product and research boundary

Korgis Native owns model semantics, native tensor operations, graph execution, storage, cache/residency, memory budget and inference telemetry. Korgis owns product APIs, model registry, UI and cross-runtime lifecycle/admission. MCB owns task-level quality evaluation. The standalone native CLI, benchmark and loopback HTTP server must work without Korgis. Keep the token hot path in C/Objective-C/Metal; Python is acceptable for tooling and experiment orchestration.

Initial support: Apple Silicon macOS, one physical GPU, single-session text inference, Qwen4-35B-A3B using Q4_K routed experts / original BF16/F32 non-routed weights and BF16 n-grams, exact DS4 artifact. Resident or streamed modes as supported by reference. Preserve optional MTP, but baseline with it disabled. No arbitrary GGUF compatibility, cloud fallback, CUDA/ROCm support promise, distributed inference, vision, agent runtime, custom quantization, or simultaneous redesign of the graph in v0.1. CPU reference operators and host-side processing are legitimate in a Metal-only product.

## 2. Source inheritance and reproducibility (M0)

Pin [DS4 807d81acad0eef16bf07fd2b15bc2c502b68e5e3](https://github.com/antirez/ds4/tree/807d81acad0eef16bf07fd2b15bc2c502b68e5e3) as candidate initial source; verify local ds4-qwen4 checkout, binary and model first. Record any mismatch and reproduce the working revision before adopting changes. Import full Git history via ordinary Git fetch/merge (no force-push or shallow copy that loses attribution); keep an immutable reference branch/tag to the exact upstream commit and import on a separate integration branch. Existing planning commits must survive. Preserve LICENSE, third-party notices, acknowledgments, model conversion provenance; verify additional bundled licenses and model license independently. Do not copy model weights, secrets, absolute host paths or benchmark prompts with private data. Upstream is the reference, not a silently changing dependency. Record revision, tree, compiler/SDK, build flags, executable hash and artifact hash in each report. Keep upstream updates explicit and separately benchmarked.

First deliverable: build original DS4 on Apple Silicon using its Makefile, preserve ds4 CLI/server/bench/eval and kernel tests. No source changes before initial parity except separately reviewed build-only fixes. Verify server options using actual --help (server does not necessarily accept CLI --nothink; use the supported request control). Select Metal explicitly when supported.

## 3. Physical baseline and acceptance (M1)

Target: existing 32 GiB Mac; record actual chip, macOS, GPU cores, memory, SSD and load. Reuse local Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf, read-only, with SHA-256 verified once before controlled runs. The pinned upstream text-only guide reports 60.86 GiB artifact, 38.15 GiB BF16 n-gram table, 22.71 GiB other weights. The inventoried profile instead identifies the updated 61.70 GiB artifact (same text weights plus appended BF16 vision encoder), which remains read-only and text-only in the current engine; see the M6 plan for the exact hash/provenance. This is serialized size, not memory footprint. 40 trunk layers + one MTP layer, 8/256 selected experts. Source: [DS4 Qwen4 guide](https://github.com/antirez/ds4/blob/807d81acad0eef16bf07fd2b15bc2c502b68e5e3/docs/QWEN4_35B.md).

Two separate comparisons:
1. Unchanged external upstream executable vs imported unmodified build: same artifact, template, exact prompt tokens, context, prefill chunk, effective cache, MTP off, sampler/seed, output length and host.
2. Candidate vs frozen imported baseline: same configuration and independently measured hardware evidence. Benchmark each semantic/performance change separately.

Quick smoke: ctx 2048; prompt lengths 128/512/1024, generation 64–128 (leave room for template and output); single request, repeated with same prompt and fresh sessions. Extended matrix after smoke: ctx 4096/8192, prompt lengths 128/512/2048/4096 where they fit, cache auto then 1/2/4/8/12 GiB only where admitted; separate MTP on/off, chunk sweep, resident vs SSD streaming if supported and safe. Use small discriminating factorial batches, not exhaustive cross-product. Cold process versus warmed OS page cache versus reused prefix are distinct; never call a new process a cold SSD test without proof. Do not purge global cache on shared Mac. Interleave baseline/candidate A-B-A-B (>=3 repeats, median and spread; >=5 for noisy tests). Retain failed/refused configurations.

Measure: startup/load, TTFT, prefill and decode t/s (separate), prompt/output/reasoning token counts, native kernel/IO timings, physical footprint and peak, host pressure/compression/swap deltas, GPU active time/bandwidth where observable, expert-cache effective bytes/hits/misses and logical file read bytes, physical storage counters if attributable, energy/token if reliable, cleanup. Missing metrics are unavailable, not zero. Do not sum overlapping unified-memory, RSS, footprint and Metal counters. Separate requested from effective cache; distinguish application cache hit from OS page-cache hit. Record baseline and all sample intervals. Do not claim physical SSD bytes from logical pread counts.

Correctness ladder: byte/quant/operator parity; logits against frozen DS4 for fixed teacher-forced positions, top-k and numeric tolerances pre-registered (exact hashes when applicable, no silent tolerance relaxation); tokenizer/template/greedy parity on deterministic prompts; state reuse, MTP verification, streaming cancellation and cleanup; MCB text and structured-output workloads (only claim supported capabilities). A single canary is not a suite. Reuse upstream Qwen4 tests/reference evidence, then extend. No parity claim for unsupported test configurations.

Proposed acceptance: no unexplained semantic regression; initial baseline import should retain at least 95% of median prefill and decode throughput at fixed workload, within measured noise; no material TTFT or memory regression (investigate >5% where above noise); no persistent swap growth, pressure warnings, leak or stale listener attributable to the run. Thresholds are provisional engineering gates, not measured claims. Optimization promotion requires a reproducible material gain (suggest >=10% on the target bottleneck or a meaningful memory-capacity improvement) without unacceptable regressions elsewhere; document Pareto trade-offs and justify exceptions before merging. MTP/quantized variants need separate quality evidence.

## 4. Metal-only qualification and decomposition (M2–M3)

First restrict supported build/entrypoints, not blindly delete code. DS4 core in ds4.c owns multiple intertwined model paths; ds4_metal.m owns device/command buffers, memory views and kernel dispatch; ds4_ssd.c/.h owns SSD mechanisms; ds4.h separates engine and session; ds4_server.c and kvstore own protocol/state. Makefile Metal link set includes distributed, TP, image, layer-pack and engram objects even when not needed at runtime. Audit direct/transitive references and shared Qwen graph before removing any. Keep CPU reference kernels and tokenizer/format behavior. Retain tests with removed-feature fixtures if needed for parity; document deleted functionality. Prefer small mechanically equivalent extracts and build-flag isolation to a rewrite. Build + parity gates at each integrated cut.

Target modules (not mandatory immediate paths): src/core (engine/session/sampling); src/models/qwen4 (validation, graph, model-specific state); src/metal (device, allocator, dispatch, .metal kernels); src/storage (GGUF/offsets/mmap/selected I/O); src/memory (residency, expert cache, context/scratch budgeting); src/scheduler (prefill/decode I/O-aware sequencing); src/server (protocol); include (small C API); tools (conversion); benchmarks; tests. Start with dependency map and interfaces proven by the existing Qwen path; only abstract shared behavior after a second model demonstrates reuse. Avoid generic graph DSL. Keep native code paths and layout fast; no Python per-token decisions.

Proposed architecture invariants: model weights immutable/read-only; engine owns model lifetime and device allocations, session owns KV/recurrent/logits; no reuse of in-flight buffers without completion/fence; bounded I/O/staging/cache; selected expert IDs and weights never modified by predictions; exact routing, errors surfaced, no fallback to another model. Budget includes mandatory resident, expert cache, context, scratch, staging and overhead, with reclaimable/file-backed residency reported separately; account unified memory once. No admission bypass or assumptions based on GGUF size. Qualify changes to budget policies against real measured pressure. Keep a safe host margin, fail closed for missing critical metrics, refuse unsafe configurations instead of forcing load.

## 5. Original research (M4)

Each experiment has a hypothesis, matched baseline, isolated change, correctness gate, report and decision (adopt / iterate / reject). Prefer profile-led bottleneck selection; do not assume faster than upstream.

- Cache policy: record anonymized routing IDs, compare LRU/LFU/hybrid/byte-weighted reload-cost policies offline; use training/test trace separation and actual SSD traffic validation. No private prompts in traces.
- Adaptive sizing: model-specific mandatory allocation envelope, context/working set, effective cache vs reclaimable OS page cache, pressure-aware budget selection at safe session boundaries. Dynamic resizing only when proven safe.
- I/O scheduling: selected ranges, coalescing, bounded async reads, double-buffer/prefetch and GPU overlap; verify unused speculative reads, wait times and buffer lifetime. Prefetch errors must affect latency, not logits.
- Metal performance: profile compute vs DRAM vs I/O stalls; optimize the largest measured hotspot (command buffer overhead, fusion, SIMD/tile, scratch reuse). Keep reference path and equivalence tests.
- Quantization: target high-frequency dense/output projections only after profiling, use independent calibration/quality split and exact GGUF lineage. An altered GGUF is a distinct profile; assess quality separately, not a pure engine A/B.
- MTP: acceptance rate, draft/verify cost, exact sampling behavior and task-specific gains. Test enabled only after baseline is stable.

### Qwen4 M6 placement decision (2026-12-26)

Use Native `static2` as the local placement control. Preserve the frozen
reference and the independent upstream comparison. P0.1 stayed at pressure
1 for both engines. The 3.34% reduction in total measured HTTP time with MTP
on varied by round. Only the JSON workload consistently finished. Keep the
fixed budgets for throughput and add short, validated natural-stop tasks
before drawing conclusions about time to a correct answer.

1. **P0.2** Establish A/A variation with identical inputs, token sequences
   and logical read counts. Investigate TTFT variation and the prose OFF/ON
   divergence separately. Keep both MTP states in all subsequent comparisons.
2. **P1.1** Prototype opt-in Qwen4 Metal access to all routed expert tensors
   of a fixed trunk prefix. Leave the draft layer streamed and keep 701 slots
   for remaining layers. Validate one direct layer before timing four.
   File-backed Metal views can fault under streaming. Measure that cost
   before considering dedicated copies. Treat 12–16 GiB as a planning range.
3. **P1.2** Consider overlap only for remaining exposed waits. Require a
   benefit in measured latency after accounting for the next barrier,
   startup and final drain. Retain the existing path if the gain disappears.

No new default, support claim, or change to the M1 acceptance criteria.

## 6. Expansion (M5–M6)

Select a second model using model quality, architectural proximity, RAM/SSD feasibility, license, reference logits and useful workload (a DS4-supported related MoE is the low-risk option, no choice pre-approved). Implement model-specific loader validation, conversion, tokenizer/template, graph, state and reference parity. Prove shared cache/storage/Metal code works for both rather than claiming universal compatibility. Target other Mac memory tiers only with representative hardware evidence. Android, CUDA, ROCm and distributed inference explicitly out of current scope.

After standalone native qualification, expose stable loopback OpenAI-compatible text/SSE and versioned identity/metrics; integrate as an explicit backend in Korgis, with tier-aware admission based on qualified bounds. Korgis must not price a whole disk-backed GGUF as mandatory resident or silently override safety. API parity, cancellation/cleanup and direct-vs-managed performance gates required before default or release activation.

## 7. Release and research discipline

Main is the shared research/integration base, not a release or a change of runtime defaults. Keep the frozen reference and isolated experimental branches. M0–M3 are parity-first; no performance rewrite hidden inside refactor. M4 is evidence-first optimization, M5 second-model generalization, M6 integration/release. Tag immutable reference and accepted candidates; no force-moving release refs. Maintain an upstream comparison path. Never advertise unsupported models or hardware. Exploratory artifacts and physical measurements exist; formal release qualification remains open. See [execution board](EXECUTION.md) for the DAG, parallel lanes and gates.
