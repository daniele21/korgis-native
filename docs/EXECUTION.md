# Execution board

Last updated: 2026-12-09  
Canonical technical scope: [ROADMAP.md](ROADMAP.md). This board owns task dependencies, readiness and execution status. IDs are permanent. Candidate source import verified; physical provenance and inference remain unqualified.

## Working model

State: READY (dependencies met), BLOCKED (dependency or explicit blocker), ACTIVE (owned branch/issue), REVIEW (evidence ready), DONE (acceptance and integration recorded), DEFERRED (not selected). Track one owner/agent per write scope, one branch per task or coherent task bundle; record exact base/head SHA, PR, evidence link and next action here. Role names below are work lanes, not assigned people. Use issues for discussion and reports; this board remains canonical for dependency/status decisions. Coordinator updates the board on integration; parallel workers do not overwrite it. A blocked task never becomes DONE because a diagnostic passed.

## Dependency and parallelization matrix

| ID | Task | Dependencies | Lane / write scope | Initial state | Exit evidence |
|---|---|---|---|---|---|
| KN-00 | Source import and provenance | — | source owner; Git history, upstream ref, licenses | REVIEW | Original upstream commit reachable; history/notices preserved; local revision confirmed; no model blobs; reproducible source tree |
| KN-01 | Audit DS4 dependency graph | — | architecture; read-only audit + docs/audit | REVIEW | Map Qwen graph, Metal, storage, server, transitive model/platform links and safe extraction boundaries |
| KN-02 | Define benchmark protocol & result schema | — | evidence; benchmarks tooling/design | REVIEW | Fixed manifest, A/B protocol, host guard criteria, raw metrics schema, aggregation, acceptance |
| KN-03 | Runner and build/test automation design | — | infra; scripts/CI design, no physical run | REVIEW | Trusted owner dispatch, isolated build dirs, run-owned lifecycle, resource lock, hosted vs physical lanes |
| KN-04 | Reference artifact and local environment inventory | — | artifact/host; read-only local manifest | REVIEW | Verified path supplied privately, GGUF hash/size/layout, current ds4 revision/hash, chip/OS/SSD, no download |
| KN-05 | Build unmodified imported DS4 | KN-00, KN-03 | build; upstream Makefile/CI adapter | REVIEW | Apple arm64 build, exact identities, CLI/server/bench/eval, available synthetic checks |
| KN-06 | Numerical and API parity harness | KN-00, KN-02 | correctness; tests/fixtures | BLOCKED | Reference logits/tokenizer/templates, deterministic sampling, session reuse, SSE and MTP off/on cases |
| KN-07 | Host telemetry and benchmark harness | KN-02, KN-03 | telemetry; bench tooling | BLOCKED | Peak footprint, pressure/swap, TTFT/prefill/decode, available SSD/GPU counters, cleanup; tested with fixtures |
| KN-08 | Physical reference and imported baseline campaign | KN-04, KN-05, KN-06, KN-07 | exclusive physical Mac | BLOCKED | Matched A/B runs, baseline parity report, raw artifacts, safe stop/release |
| KN-09 | Restrict Metal-only build/support surface | KN-01, KN-08 | build/entrypoints | BLOCKED | Non-Metal routes explicitly unsupported; native CPU reference retained; parity |
| KN-10 | Isolate unneeded distributed/agent/vision/platform paths | KN-09 | source owner; incremental shared core edits | BLOCKED | Dependency-safe removals/isolations, each build and parity pass |
| KN-11 | Extract storage and tensor access | KN-10 | storage; shared loader boundary | BLOCKED | File ranges, GGUF validation, mmap, selected I/O, byte parity |
| KN-12 | Extract Metal device/buffer/dispatch boundaries | KN-10 | Metal; device/kernel boundary | BLOCKED | Allocation ownership and kernel parity; no dispatch regression |
| KN-13 | Extract Qwen graph and engine/session boundary | KN-11, KN-12 | model/core; coordinated merge | BLOCKED | Qwen logits, sampling, state reuse; no algorithm changes |
| KN-14 | Extract memory/cache and execution scheduling | KN-13 | memory/scheduler | BLOCKED | Explicit tensor ownership, bounded cache/staging, fences and parity |
| KN-15 | Integrated refactor qualification | KN-14 | exclusive physical Mac | BLOCKED | Full M1 equivalence suite against immutable upstream; supported surface documented |
| KN-16 | Collect routing traces / cache simulator | KN-02, KN-08 | research; offline tooling | BLOCKED | Reproducible anonymized trace, baseline LRU and held-out comparisons |
| KN-17 | Adaptive cache and memory budget experiment | KN-15, KN-16 | memory | BLOCKED | Isolated candidate, safe budget, cache/SSD gain vs baseline, quality and pressure gates |
| KN-18 | Async I/O / prefetch experiment | KN-15, KN-16 | storage/scheduler | BLOCKED | Measured overlap vs waits, unused reads, no stale slots/logit changes |
| KN-19 | Metal hotspot profiling and optimization | KN-15 | Metal | BLOCKED | Measured hotspot, microbench and model-level A/B; preserve reference |
| KN-20 | Dense/output quantization feasibility | KN-08 | research/tools; no serving changes | BLOCKED | Separate format/calibration, matched quality comparison plan; candidate integration requires KN-15 |
| KN-21 | MTP efficiency experiment | KN-15 | model/sampling | BLOCKED | Acceptance, draft/verify cost, t/s and quality across workloads |
| KN-22 | Research integration and Pareto selection | KN-17, KN-18, KN-19, KN-20, KN-21 (each decision recorded, including reject/defer) | coordinator + exclusive physical Mac | BLOCKED | Isolated and combined ablation evidence; approved gains, no hidden regressions |
| KN-23 | Select second model & feasibility study | KN-08 | architecture; read-only study | BLOCKED | Explicit selection based on architecture, hardware, quality, license and reference |
| KN-24 | Implement/qualify second model | KN-15, KN-23 | model + shared infrastructure, exclusive benchmark | BLOCKED | Independent reference correctness; proven shared components; no universal claims |
| KN-25 | Korgis adapter contract design | KN-02 | integration; docs only | BLOCKED | API, identity, metrics, budget interface, explicit capability negotiation |
| KN-26 | Korgis integration and qualification | KN-15, KN-25 | integration; Korgis separate repo | BLOCKED | Matched direct/managed benchmark, tier-aware resource admission, lifecycle and SSE |
| KN-27 | Initial release decision | KN-15, KN-26 | release | BLOCKED | Explicit supported configurations, license/notices, evidence, immutable artifacts; KN-22/24 optional unless claimed |

## Execution DAG

```mermaid
flowchart TD
  A[KN-00 Import] --> F[KN-05 Build]
  B[KN-01 Audit] --> I[KN-09 Metal-only]
  C[KN-02 Protocol] --> G[KN-06 Correctness harness]
  C --> H[KN-07 Telemetry harness]
  D[KN-03 Infra] --> F
  D --> H
  E[KN-04 Inventory] --> P[KN-08 Physical baseline]
  A --> G
  F --> P
  G --> P
  H --> P
  P --> I
  I --> J[KN-10 Isolate]
  J --> K[KN-11 Storage]
  J --> L[KN-12 Metal]
  K --> M[KN-13 Qwen core]
  L --> M
  M --> N[KN-14 Memory scheduler]
  N --> O[KN-15 Refactor qualification]
  P --> Q[KN-16 Trace simulator]
  Q --> R[KN-17/18 Cache and IO]
  O --> R
  O --> S[KN-19/21 Metal and MTP]
  P --> T[KN-20 Quant feasibility]
  R --> U[KN-22 Research integration]
  S --> U
  T --> U
  P --> V[KN-23 Second model study]
  O --> W[KN-24 Second model]
  V --> W
  C --> X[KN-25 Adapter design]
  O --> Y[KN-26 Korgis integration]
  X --> Y
  Y --> Z[KN-27 Release]
  O --> Z
```

## Parallel execution waves

Wave 0 — start all five READY tasks independently. Source import is the only Git-history writer; audit and benchmark/infra design can read pinned upstream immediately; inventory is a read-only local action. Do not write to the same branch in parallel.

Wave 1 — after dependencies clear, build, correctness fixtures and telemetry tooling can run concurrently in isolated hosted jobs/worktrees; adapter design can begin after protocol. Merge in dependency order, then run one physical baseline campaign. Hosted macOS builds are not representative device evidence.

Wave 2 — use serial small cuts for shared DS4 core (Metal-only support, isolation). Once boundaries are mapped and agreed, storage and Metal extractions can develop in parallel on distinct files; if both touch ds4.c or ds4_metal.m, coordinate interface extraction first or serialize those edits. Merge and rerun full checks before graph extraction; memory/scheduler follows; physical parity is exclusive.

Wave 3 — trace simulation, quantization feasibility and model scouting can begin after baseline while refactoring proceeds. After refactor qualification, cache, I/O, Metal and MTP research may develop on independent branches. Cache and I/O scheduling share invariants: freeze interfaces, avoid concurrent edits to common cache/allocator files; if overlapping, sequence integration. Quantized candidate integration waits for stable reference. Candidate correctness/synthetic jobs parallel; physical A/B campaigns serial. Do not combine experiments until individual deltas are known.

Wave 4 — second model and Korgis integration may develop independently once their dependencies clear. Do not share production graph changes or mutate baseline. Integrate and qualify combined state sequentially on physical Mac. Release only explicitly claimed scope.

## Resource-aware scheduling rules

- Parallelize source audits, docs, isolated builds, CPU-only fixture tests, offline trace simulation and independent code work. Use isolated worktrees, unique build directories, separate ports and run IDs. Local CPU concurrency budget = max(1, available logical cores - 1), across jobs on the machine, not per job; reduce further for RAM/thermal pressure. Hosted independent jobs may parallelize; avoid unbounded matrix fan-out. Heavy quantization is not a lightweight CPU lane.
- One physical GPU/SSD/memory-intensive qualification job at a time across **all** repositories on the Mac. Multiple self-hosted runner instances are not independent hardware. Use the existing trusted local-runner-infra mechanism, with a host-wide exclusive resource lock and owner/repo/ref allowlist; verify these controls before dispatch. GitHub repository concurrency alone is not cross-repo locking. Do not run untrusted PR code on the local runner. No new runner access or remote command authority is granted by this plan.
- Reserve a quiet physical window; no concurrent builds, large hashing/weight conversion, other models or SSD-intensive work during a benchmark. A/B tests within one run should be sequential, keep same host and parameters, bounded timeouts, stop criteria, process cleanup. Avoid globally killing processes or purging user caches.
- Batch multiple discriminating test cases in one campaign rather than many tiny runs. Record refusals and move on; do not retry an identical failed setup without a hypothesis or corrected blocker. Optimize for fast learning, not maximum job count.
- Agent may autonomously advance READY work within the approved scope, but no bypass of hardware guard, credentials, destructive operations, unapproved model downloads, changed public release/default activation or claims without evidence. If physical access unavailable, continue ready offline tasks and record blocker.

## Gate status and handoff

| Gate | State | Required |
|---|---|---|
| G0 provenance | OPEN | KN-00, KN-04 |
| G1 baseline | OPEN | KN-05–08 |
| G2 Metal/refactor parity | OPEN | KN-09–15 |
| G3 original research | OPEN | KN-16–22 decisions |
| G4 second model | OPEN | KN-23–24 |
| G5 integration/release | OPEN | KN-25–27 |

At every PR or campaign record: task ID, hypothesis/scope, dependencies, exact base/head, artifacts/results, PASS/FAIL/BLOCKED, regressions, next ready work, and any changed gate. Attach evidence links; keep large raw artifacts outside Git. Only update DONE when checks actually ran at the exact candidate and review/integration requirements are met.

First coordination checkpoint: KN-00 through KN-04, then dispatch KN-05/06/07 as dependencies become ready. No need to wait for unrelated work. No implementation, benchmark or runner workflow has been executed by this planning commit.

## Wave 0 checkpoint — 2026-12-09
- KN-00: hosted import [run 48322189382](https://github.com/daniele21/korgis-native/actions/runs/48322189382) SUCCESS; exact upstream ref verified. Candidate merges planning parent fac51b08c112761c679056752ddeb3e971c8e931 with upstream 807d81acad0eef16bf07fd2b15bc2c502b68e5e3; byte-preserving overlay, original README archived. Independent recursive Git tree comparison: 3,528 upstream entries checked, zero SHA/mode mismatches; both trees untruncated. REVIEW until local checkout/binary/artifact lineage reconciled.
- KN-01: [initial audit](audit/DS4-DEPENDENCIES.md) REVIEW; expanded native symbol/call map pending.
- KN-02: [protocol](BENCHMARK-PROTOCOL.md) and [schema](../benchmarks/result.schema.json) REVIEW; correctness and harness implementation/validation still pending.
- KN-03: [runner design](RUNNER-DESIGN.md) REVIEW; korgis-native absent from central allowlist; no permission mutation, physical dispatch blocked. Hosted candidate build is preliminary only, independent of physical G0/G1.
- KN-04: [inventory](LOCAL-INVENTORY.md) script prepared; BLOCKED pending physical read-only evidence. No model downloaded.
- KN-05: preliminary hosted build workflow committed on integration branch (push event required; status must be verified); physical provenance/build qualification remains BLOCKED until dependencies clear. No code has been refactored.

## Operator inventory checkpoint — 2026-12-09
- [Inventory evidence](evidence/20261209-operator-inventory.json): Apple M6, 32 GiB, 12 logical cores, macOS 27.0.1, exact source pin and clean tracked checkout. Model SHA-256 captured (local artifact identity only); file 66,253,568,128 bytes = 61.70 GiB, not the 60.86 GiB in upstream documentation. Publisher hash not independently retrieved; do not infer equality or corruption. Existing server/bench binary hashes captured; source linkage not proven. KN-04 REVIEW pending layout and GPU/SSD characterization. Do not rehash entire GGUF just to compare size.
- Added header-only GGUF inspection and isolated local reference/candidate build scripts (not yet executed on Mac). Build is explicitly non-inference and may proceed as preliminary evidence while G0 remains open. Hosted run [48322910253](https://github.com/daniele21/korgis-native/actions/runs/48322910253) still queued when checked. No permission change or native edits.

## Physical build checkpoint — 2026-12-09
- [Operator header/build evidence](evidence/20261209-header-build.json): both reference and candidate 9f3c0462b8885789ac61c03416196ff271c504fd built all four native targets and passed --help on M6. 912 tensors, 123 Q4_K / 454 BF16 / 335 F32; all known spans validated. Trailing 902822016 bytes explain file-vs-payload size discrepancy arithmetically; content/provenance of tail unknown. KN-04 remains REVIEW (publisher/host characterization outstanding); KN-05 REVIEW (build evidence obtained, no runtime tests).
- Added preliminary manual A/B harness scripts/run-local-baseline.py: fixed prior build identities, exclusive operator lane, pressure/swap/timeout guard, diagnostic logits canary separate from teacher-forced throughput. This is a narrow exploratory campaign, not full KN-06/07/08 qualification. Full API/MCB, telemetry and cache evidence remain open. No source changes and no merge.

## Host preflight repair — 2026-12-09
- Operator baseline attempt stopped at host preflight: unrecognized swap counter. No model loaded and no numerical/performance results. Cause: text parser required K/M/G/T suffix; actual local output not supplied. Replace with Darwin xsw_usage binary byte counters first, validated textual fallback, diagnostic raw output on failure. Preserve normal-pressure and 64 MiB swap-growth guards; never assume missing counters equal zero. Add offline parser/guard self-tests, live --host-check, and preflight failure summary. No native build changes; reuse exact binaries. KN-08 remains unqualified pending physical rerun.

## Physical memory-pressure blocker — 2026-12-09
- Operator run at harness 7397c6cd731b133c8ff437c3b93288991d79b7ce: 7/7 parser tests PASS; binary swap read succeeded. Initial pressure 1, swap used 27,580,104,704 bytes; failure pressure 2, swap 28,550,692,864 bytes (+970,588,160 bytes). First case did not complete; no inference result or performance claim. High initial swap is not proof of active paging by itself. Preserve prior native log; do not retry unchanged auto-cache profile.
- Source inspection (ds4.c:73990–74087 at upstream pin): Qwen SSD budget min(7/8 physical host memory, Metal recommended working set), not live available RAM; fixed static + graph + routed staging + 2 GiB overhead. Explicit byte target includes prefill staging. Hypothesis: host contention plus automatic cache sizing; not proven until native startup log and matched smaller-budget measurements. Proposed 2 GiB target / chunk 128 initial profile, both arms identical, with no safety relaxation. Normal pressure and 64 MiB swap-growth gates unchanged. Add 10s host stability check, exact cache expert count and rounded native allocation logs, failed-case log tail and offending sample, plus canary-only option and tests. No native changes, no rebuild. Future KN-17 should distinguish physical capacity from live host headroom and quantify tradeoffs.

## Auto-cache startup evidence — 2026-12-09
- Operator-provided native log confirms Apple M6 Metal 4 tensor API, BF16 n-grams disk-only (38.15 GiB), static locked 5.41 GiB, graph reserve 1.72 GiB, staging 0.84 GiB, 9,095 expert slots (14.99 GiB), planned total 22.96 GiB, ctx/prefill cap 2048. Prefill at 512 completed and decode hashes for steps 0–2 were emitted before the supervisor stopped on pressure 2 and +970,588,160 bytes swap. This is partial execution evidence, not full numerical parity, throughput, or measured resident footprint. The 2 GiB explicit cache target includes staging; expected persistent cache approximately 1.16 GiB before slot rounding and other limits. Keep current 2 GiB / chunk 128 profile for first controlled A/B, then test larger targets (4/8/12 GiB as admitted) without changing workload or relaxing pressure guards. No new native change or physical execution in this checkpoint.

## Central physical baseline attempt — 2026-12-10
- Exact harness f2875494d7ab60c7da22ef62f18a6ca85177d48f, owner-scoped central job 48426437717. Host and binary identity checks passed, 9 parser/guard tests passed. Target 2 GiB and chunk 128 yielded 5.41 GiB static, 0.40 GiB graph reserve, 0.84 GiB staging and 701 cached experts (1.16 GiB); 7.81 GiB planned versus 22.96 GiB auto. Initial swap 19,155,386,368 B; pressure warning and 19,456,327,680 B swap (+300,941,312 B) after about 2 seconds. Zero completed cases; no throughput/parity claims. Strict supervisor stopped; private report artifact upload succeeded. No retry with same profile while headroom unresolved. One-shot inference workflow removed from central main; read-only host telemetry requested, no process termination or reboot. KN-08 blocked by host conditions; KN-17 hypothesis remains open.

## Exploratory M6 kernel research checkpoint — 2026-12-10
- KN-19 exploratory lane (formal dependency gate remains BLOCKED): owner Metal research lane, branch `experiment/phase-aware-expert-cache`, source pin `bcead18b6733f7a18f88660a659490a7e6e1738c`, Wave 3B bitmap reference. [Regime/HC/MoE protocol](research/2026-12-10-wave5d-regime-hc-moe.md) records independent experiments, identity, bitwise gates and next physical commands. Implementation commits `7ffe362`, `d3993f8`, `65117a5`, `4cd6255`, `f66c6f3`. Physical compile/self-tests and paired measurements pending; no performance promotion, production change or gate closure.

## Wave 6 M6 policy checkpoint — 2026-12-10
- KN-19 exploratory lane, same owner/branch and frozen base. [Wave 6 protocol](research/2026-12-10-wave6-m6-policy-qualification.md): Wave 5 isolated Down speedup, HC parity refusal, regime correlation and sampler limitations reviewed. Worker/QoS, static/adaptive Down, lighter telemetry with corrected alignment, and HC numerical diagnostics published (`cf8d785`, `41abdcbe`, `1a4066b`). Native self-tests/builds and physical paired results pending. Formal gates unchanged; no production promotion.

## Wave 7 Recount scheduling checkpoint — 2026-12-11
- KN-19 exploratory lane, same owner/branch/frozen base. [Wave 7 protocol](research/2026-12-11-wave7-recount-scheduling.md): role-aware native Recount snapshots, observer A/B, fixed four-worker coordinator and worker QoS isolation, negative control, parser/native preflight. Physical qualification pending (`620d262`, `c8c886b`). No default promotion or formal gate closure; adaptive scheduling deferred until evidence.

## Wave 8 phase-aware worker pool checkpoint — 2026-12-11
- KN-19 exploratory lane, same owner/branch/frozen base. Wave 7 completed 30 runs, exact 10 canaries; observer overhead negligible in two pairs, Background slowed decode ~15.9%, Utility not yet qualified. [Wave 8 protocol](research/2026-12-11-wave8-phase-pool-gpu.md) implements persistent nine-thread pool with separate phase active caps, six-pair unsampled Utility check and joint Recount/existing GPU wait timestamp blocks (`fc6a20d`, `f41e9a1`, `d65a6b4`, `f731894`). Source identity pinned to Wave 7 operator evidence. Physical compile/parity/performance pending; no default activation or formal gate closure. Expert-loading redesign and combined GPU policy remain gated on evidence.

## Wave 9 regime recovery checkpoint — 2026-12-11
- KN-19 exploratory lane, same owner/branch/frozen base. Wave 8 completed 44 runs; Utility four-worker noninferiority screen passed, phase-aware cap works but no decode advantage, one spontaneous ~12 tok/s event with both coordinator and worker Efficiency residency and increased observed GPU time. [Wave 9 protocol](research/2026-12-11-wave9-regime-recovery.md): coordinator Background controls, six-worker cap, 1024-token natural regime recovery vs sham with forced transition parity canaries (`0764a3c`, `e6e7bcf`, `128eb7e`). Portable C detector test passed, retrospective detector triggers only slow run at token 48 among 20 sampled full Wave 8 runs. Native build, parity, physical measurements and recovery efficacy pending. No main merge or default activation; formal gates unchanged.
