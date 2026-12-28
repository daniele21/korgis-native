# Execution board

Last updated: 2026-12-28
Canonical technical scope: [ROADMAP.md](ROADMAP.md). This board owns task dependencies, readiness and execution status. IDs are permanent. Candidate source import and exploratory physical inference verified; formal provenance, full baseline and release qualification remain open.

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

## Current exploratory research lanes (2026-12-11)

The following December 11 lanes are historical checkpoints; see the December 25 active plan below. The chronological checkpoints have moved to [EXECUTION-HISTORY.md](EXECUTION-HISTORY.md); no historical evidence removed. See [current status](STATUS.md), [evidence register](research/EVIDENCE-REGISTER.md), and [P0 qualification](research/P0-QUALIFICATION.md).

| Priority | Task association | Owner / scope | State |
|---|---|---|---|
| P0-1 | KN-08 / KN-22 | evidence lane: frozen reference vs consolidated | ACTIVE exploratory; runner published, native results pending |
| P0-2 | KN-17 | memory lane: guarded capacity escalation | ACTIVE exploratory; first 2 vs 4 GiB |
| P0-3 | KN-19 | Metal lane: MoE Down isolated/native | ACTIVE exploratory; microbench gate, paired native run pending |
| P0-4 | KN-19 | graph lane: GDN QKV/gate paired projection | ACTIVE exploratory; exact-shape source candidate, native compile/parity pending |
| P1 | KN-18 / KN-19 | loading and task-level scheduling | DEFERRED behind P0; independent diagnostics possible |
| P2 | KN-20 / KN-21 | quantization and MTP | DEFERRED pending separate quality protocol |

All lanes on experiment/phase-aware-expert-cache, frozen base bcead18b6733f7a18f88660a659490a7e6e1738c. Build/run in isolated directories and serialize physical host use. P0 implementation commits 11c7422, 4d37130, dd7dbbb. Formal task dependency states above unchanged; these are bounded research activities, not gate closure. No production merge or default promotion. Wave 7–9 completed 118 physical runs, 34 canaries. Wave 9 recovery 0/2 actual changes; no continued controller tuning as P0. Read the protocol before running and record failures, not just successes.

## Qwen4 HTTP capability lane (2026-12-13)

KN-06/07/08 exploratory, branch `experiment/qwen4-http-capability`, base `7ca5feb34bdb9b0899ff05fd86fe70f8c92c96fa`. Owner: HTTP capability research (isolated launcher/docs; no frozen-source edits). Static 2 GiB bitmap + four Utility workers; [protocol](research/QWEN4-HTTP-CAPABILITY.md). Physical build, identity, free-generation and pressure gates pending. Phase-D per-request lifecycle remains blocked on a safe shrink/retention design. Formal gate states unchanged.


2026-12-13 follow-up (KN-06/07/08): operator pilot confirmed HTTP identity but stopped on pressure level 2 before a valid benchmark result. Explicit `--force` permits advisory pressure/swap breaches only in this research launcher; critical/unknown pressure and native admission remain enforced. Hypothesis: the prior stop was caused by the research threshold rather than a native failure. Exit criteria: complete synthetic HTTP response and retain memory observations; no performance/memory qualification from forced runs. Formal gates unchanged; physical rerun pending.

## Qwen4 v0.1 integration — 2026-12-13

KN-06/08/13/14/15/17/22 ACTIVE integration candidate, branch `integration/qwen4-engine-v0.1`, base `437dc200dacfd4883db70c0dcede6f956f193f84`. Scope: one-time exact source materialization, static profile, separate reusable build and server. Physical tests and phase-D HTTP lifecycle pending; formal gates unchanged. [Runbook](QWEN4-ENGINE-V0.1.md). No main/default promotion.

2026-12-13 integration checkpoint: offline run 49095282054 PASS; first physical run 49095473235 refused busy host ds4-server before build. Native source materialized and published by hosted run 49096048908 at 3503e37418943afd360a7971e22c88c0735f27ed. No source patches at runtime. Physical build/qualification remains pending; no main promotion.

## Qwen4 phase-aware native execution — 2026-12-13

KN-13/14/17 ACTIVE exploratory, owner native cache integration, branch `experiment/qwen4-native-phase-policy`, base `3d9f827faed40abd193804c6cc1eed338afe4a01`. Static integration remains the reference. [Design and gates](research/QWEN4-NATIVE-PHASE-POLICY.md). Static physical run 49096136781 deferred: ds4-server busy. No main/default promotion. Physical qualification pending.

Phase-policy source commit 87fb9970f369cd4044ea45205d4b6ff1099a49ae, hosted offline run 49097228515 PASS. Native hooks committed; no populated cache shrink. Metal and model parity remain open.

2026-12-14 P0 direct-terminal recovery (KN-08/17/22): native build and real-model 16-step bitwise canary PASS; 49314680391 exploratory ABBA completed under pressure warning and shared CI, not performance qualified. Owner requests physical execution outside CI. Active task scope: direct terminal orchestration and evidence only, no native source changes; strict three-pair baseline at ctx4096 with host/worker evidence and bounded runs. Historical ~20 tok/s ctx2048 not a matched baseline. [Protocol](research/QWEN4-NATIVE-PHASE-POLICY.md). Await direct Mac report; formal gates open.

2026-12-14 follow-up KN-08/17/22: direct operator report 8/8 complete, bitwise parity PASS, four-worker Utility audits PASS, median paired decode +11.93% under warning override but no consistent end-to-end gain; static remains default. Active discriminator campaign: historical consolidated phase-D 2048 vs native cold-grow 2048 vs native cold-grow 4096, one model SHA256 per campaign, file-identity guards, 3 canaries/9 timing runs; local only. Existing native code and profile untouched. No release gate closed. [Protocol](research/QWEN4-NATIVE-PHASE-POLICY.md).

2026-12-14 local discriminator interrupted on historical canary with pressure 4, no completed cases. Owner-authorized bounded critical observation added to regression launcher only, explicit extra switch and one episode per campaign, max 10 s or 1 GiB additional swap; normal guards and native admission unchanged otherwise. Await physical report. Not qualification.

2026-12-14 KN-06/08/17/22: discriminator 12/12 complete, no critical episode; integration/context paired total ratios 1.006406/1.001020, no systematic large penalty observed. Historical fast regime not recovered. Active next lane: local persistent HTTP pilot static vs cold-grow with five sequential requests per server lifetime, actual prefix usage and free-generation text parity, guarded startup/cleanup. Existing build reused, no native edits. [Protocol and evidence](research/QWEN4-PERSISTENT-ENGINE.md). Host recovery remains separate. Physical pilot pending; no gate closed.

2026-12-15 KN-06/08/17/22: persistent HTTP pilot b8e836e stopped during static startup pressure 4, zero requests. Next local pilot uses per-descriptor F_NOCACHE model verification (exact hash), separate hash/startup VM evidence, optional bounded startup critical window only with explicit force/grace. No runtime source edits or default promotion. [Protocol](research/QWEN4-PERSISTENT-ENGINE.md).

2026-12-17 KN-06/08/17/22: strict warm HTTP pilots completed 20/20 total, 10/10 cross-policy text/count parity, level-1 pressure and zero swap. Full reverse report verified worker/cache transitions, 6/6 arithmetic smokes and server/port cleanup; forward compact summary only. Pooled descriptive long-output decode +18.34%, cumulative latency +0.56%; startup and first-prefill order effects, whole-host compression remain. Static default retained. Next: four additional balanced strict pilots and matched historical/native/context discriminator under normal pressure; no native edits, no release closure. [Reviewed evidence and provenance](research/QWEN4-PERSISTENT-ENGINE.md#2026-12-17--strict-bidirectional-http-pilots).

2026-12-17 KN-06/08/17/22: balanced confirmation complete, six deduplicated policy pairs, 60/60 HTTP requests and 30/30 text/count checks, strict normal sampled pressure and zero swap. Five full reports + one compact forward pilot. Pooled decode +10.33% (confirmation only +6.19%), cumulative request time -0.72%, first A TTFT +23.85% (worse all six). Close narrow policy screening; static default, cold-grow opt-in. Next active P0: strict historical/native/context discriminator, F_NOCACHE model digest, separate hash telemetry, no force/grace; physical Mac operator gate open. [Evidence](research/QWEN4-PERSISTENT-ENGINE.md#2026-12-17--confirmation-complete-cache-policy-decision). No formal gate closure.

2026-12-17 KN-08/17/22: strict discriminator stopped in native-2048 canary on pressure 2, swap 0; historical-2048 canary completed, reconstructed candidate, hash phase level 1. Operator compact summary only. New diagnostic scope on same branch: native-2048-only canary using validated completed historical reference report and exact bitwise hashes; no historical rebuild/run, no force/grace, full timing campaign not resumed. [Protocol](research/QWEN4-NATIVE-PHASE-POLICY.md#2026-12-17--strict-discriminator-refusal-and-isolated-native-canary). Offline self-test PASS; physical pending.

2026-12-17 KN-08/17/22: raw archive reviewed; isolated native cold-grow 2048 also stopped at pressure 2 / zero swap, after first decode hash; both failed native logs observed growth 94→701 and matched all emitted historical decode hashes (6/6 and 1/1; full native parity not established). F_NOCACHE phase normal in both. Whole-host wired/compressor occupancy increased, causality unproven. Active next P0 on `experiment/qwen4-native-phase-policy` (base `851ea5348c77e3698e40568519f0f586084bd283`): same isolated native canary with explicit static cache policy, strict only, exact reference and unchanged native build. No rebuild or timing run; no source/default promotion. Offline launcher and actual reference checks PASS; physical pending. [Raw evidence analysis and protocol](research/QWEN4-NATIVE-PHASE-POLICY.md#2026-12-17--two-strict-native-refusals-raw-evidence-and-static-discriminator). Formal tasks/gates unchanged.

2026-12-17 KN-08/17/22: isolated static 2048 also stopped at pressure 2, zero swap after 9 emitted decode hashes (9/9 historical match). No growth necessary; isolated wired deltas +6.935/+6.921 GiB cold-grow/static, compressor occupied +5.266/+5.485 GiB, whole-host only. Source audit: locked static/expert memory, buffered runtime expert pread vs isolated n-gram/hash no-cache descriptors. Next P0 on `experiment/qwen4-native-phase-policy` (base `6e38327f481a111443b03a4468cf19bec547a500`): one isolated strict static 1 GiB target / expected 94 experts, phase cache stats and partial observation saved even on guard stop; no rebuild/native edit, no timing qualification. Offline tests, mocked strict stop/partial report, and actual reference/pasted prefix checks PASS. If warning recurs, stop capacity retries and investigate read-ahead/live memory attribution. [Evidence and source audit](research/QWEN4-NATIVE-PHASE-POLICY.md#2026-12-17--strict-static-refusal-and-reduced-residency-discriminator). Formal tasks/gates unchanged.

2026-12-17 KN-08/17/22: reduced-cache isolated static 1 GiB admitted 94 experts with four-worker audit PASS but stopped at pressure 2, zero swap before observed decode/phase completion. Wired +5.799 GiB (about 1.12 GiB below static 2 GiB) while occupied compressor +5.290 GiB; no expert pread volume captured. Stop capacity retries. Source audit: Qwen4 selects direct staging if unique experts exceed capacity; selected-batch path already omits serial read-ahead, so generic read-ahead OFF is not a discriminating prefill intervention. Retrospective full HTTP evidence: seven of eight successful arms started with 3.39–4.64 GiB anonymous occupancy vs ~14.92–16.92 GiB for three isolated stopped canaries; distinct workloads and host regimes, not causality. Active next P0 on `experiment/qwen4-native-phase-policy` (base `e37747c2146230bad546c89f270972621ba2bac1`): read-only host process/VM attribution before more inference; consider live phase attribution and dedicated expert-read no-cache experiment only after review. No native/source/default promotion or timing campaign. [Evidence and next gate](research/QWEN4-NATIVE-PHASE-POLICY.md#2026-12-17--reduced-cache-refusal-host-state-comparison-and-attribution-gate). Formal gates unchanged.
## Documentation and identity lane

| ID | Owner / branch | State | Scope and exit evidence |
|---|---|---|---|
| KN-BRAND-01 | Documentation / `feature/kn-brand-kit` | REVIEW | [PR #2](https://github.com/daniele21/korgis-native/pull/2): Silicon Core brand kit, README entry point, evidence and conceptual architecture SVGs. Base research commit `7ca5feb34bdb9b0899ff05fd86fe70f8c92c96fa`. No engine changes; no physical inference qualification required. Verify links, SVG validity, consistency with reviewed P0 results and GitHub rendering before integration. No technical gate closure. |

## December 25 main consolidation and active optimization plan

Integration lane `integration/qwen4-main-consolidation`: latest phase-policy base `79e6107b1349eec7ac0754521d4a014970b77636` (includes v0.1, HTTP, phase/cache research, import and foundation); independently merged brand head `e8c5d8790060ab80b365eab8e5303d2502d3f844`. Resolve README/status links and retain all December 17 evidence. Consolidate research source into main, not a release/default promotion; retain upstream pin and frozen baseline. No physical qualification is implied. The source/profile identity and working defaults must stay unchanged. Review of KN-BRAND-01 static assets is part of consolidation; full GitHub visual review remains separate.

## December 26 cross-runtime priorities

Documentation owner · coordinator on `docs/m6-cross-runtime-priorities`, reviewed base `1e6fe9ba6a155563b3e00cd249e0dfd5d7462dad`. [Ranked decisions and experiments](research/QWEN4-M6-UPSTREAM-OPTIMIZATION-PLAN.md#6-m6-priorities-after-integration) cover KN-06/07/08/14/16–19/21/22/26. Source inspection and a synthetic MTP summary reproduction completed. No native changes or new physical qualification.

[Detailed M6 upstream optimization plan](research/QWEN4-M6-UPSTREAM-OPTIMIZATION-PLAN.md) is the canonical active research specification. The states below concern bounded exploratory lanes; existing formal KN task dependencies and gates above remain open/unmodified.

| Lane | KN association | State | Write scope / next action |
|---|---|---|---|
| P0-0 host attribution | KN-07/08/17 | EXPLORATORY DONE; strict baseline OPEN | Elevated host occupancy correlated with Dec 17 refusals; warning-override canary 16/16 bitwise vs Dec 17 ref; strict canary stopped at pressure 2 (swap 0). Re-run strict on quiet host |
| P0-A NEON sampling | KN-06/19 | INTEGRATED (S0 verified); physical pending | `#1422` + `#1469` merged on `main` (opt-outs retained); `test_sampling` fast/safe-math PASS (8.6–9.1× top-k/full-vocab, 3.5× penalty). Combined sampled HTTP pending |
| P0-B MTP profile | KN-06/14/21 | INTEGRATED opt-in; default OFF | Research profile/helper merged; exploratory CLI screen +19.0%–+52.8% decode with `EXACT_MATCH`. Combined HTTP off/on qualification pending |
| P0-C streamed overlap | KN-14/17/18 | ITERATE (v1 excluded) | Design doc merged; v1 (`286e7d8`) 16/16 parity but `-5.5%` ABBA / `-11.0%…-17.9%` MTP on 2 GiB (87.5% of canary layer visits had a miss). Preserved on research branch; next redesign needs overlap without pre-batch drain |
| P0-D M6 path audit | KN-19 | NEUTRAL (not promoted) | `DS4_METAL_PLAIN_MV_NR0=1` ABBA `512/64` +0.81% (neutral); existing M5/M6 predicates retained |
| P1-E session/server | KN-06/14/26 | INTEGRATED (S0 verified); HTTP pending | `#1410` + `#1471` + `#1408` merged; `ds4-server` unit tests PASS. Combined HTTP replay/cancel/timings check pending |
| P1-F tokenizer | KN-06/07 | DEFERRED | Measure CPU tokenization fraction first |
| MTP telemetry and guarded HTTP comparison | KN-06/07/21 | MERGED + SCREENED (strict) | Merged `experiment/qwen4-m6-mtp-observability` (`ea65616`) with per-request `kn-req-metrics` (triple snapshot, `extra_batch_hits`, split `snapshot_save`/`rollback`/`replay`), timestamp-safe parser, C->Python E2E test, A/A spread gate, parity/completeness split, and `adaptive-full`/`three-way` runner. |
| Combined candidate | KN-22/26 | SCREENED (strict); MCB OPEN | Strict canary `16/16` bitwise + byte-identical frontier PASS (`pressure=[1]`, `swap_delta=0`). Strict HTTP MTP `off` vs `on` ABBA (`28/28`, A/A `1.011x`): `+17.4%`–`+77.0%` decode, `-9.9%`–`-38.7%` total time, `normal_regime`, `pressure=[1]`, `swap_delta=0`. Strict `adaptive` vs `full` ABBA (`16/16`): keep `adaptive`. Pending: full-completion/MCB quality, `prose-it-greedy` tie-break check, prefix/cancel HTTP checks, `chunk 64/128/256` + PLE prefetch. |
| Conditional follow-ups | KN-14/16/17/18/19 | Evidence dependent | Prioritize lost shared prefixes or exposed expert waits according to measured request cost. Select one memory experiment if peak or reload cost warrants it. |

Do not dispatch inference while another MCB/server job occupies the Mac. Use existing guarded launchers, unique manifests and exact binary identity; a forced warning-override campaign cannot close strict qualification. No new experiments have been implemented or executed by the plan itself.

Consolidation review checks (Linux, model-free): ten native source manifest hashes verified, cache-policy C fixture passed, engine/HTTP/phase/regression/warm/P0 runner self-tests passed, Python syntax checks passed, C core syntax with and without DS4_NO_GPU passed, local documentation links/anchors and nine SVGs validated. No native Metal compilation, physical Mac test or new MCB run; no formal gate closed. Existing static2 source and profiles unchanged; no new CI workflows.

## Cross-runtime HTTP benchmark on M6 (2026-12-26)

KN-06/07/21/22 exploratory lane · REVIEW · owner: benchmark coordinator on
`experiment/qwen4-m6-cross-runtime`, base `f4c39fd4d3078f526fdddeecca50b3d494cad833`.
Scope: standalone local runner, fixtures and runbook. No change to inference,
static2 defaults or the frozen DwarfStar baseline. Test whether resident experts
reduce the measured gap vs llama.cpp on matched greedy HTTP workloads, with
and without verified MTP. Compare current upstream separately. Exit requires
identified binaries, no hidden fallback, memory admission, paired evidence
and separate review of truncation and output differences. The matched streaming comparison is pending.

[Local runbook](research/QWEN4-M6-CROSS-RUNTIME.md) and runner `6f672cc`.
The eight offline tests at `29c8081` passed, including 64 simulated SSE
requests with the optional static2 control, interruption on pressure 2,
binary drift and MTP activation checks. Existing HTTP, MTP parser and engine
profile self-tests passed. The operator subsequently built all three binaries on the M6 at
`3956785`. Strict resident attempts stopped at pressure 2. Two exploratory
screens with warning overrides reached critical pressure 4. Do not count
those as qualification or repeat forced resident loads.

### P0.1 · Matched upstream streaming control

Compare `dwarfstar_static2` and `static2` on this branch before changing
expert placement. Use the runbook above. Same GGUF, chunk 128, 2 GiB
staging plus cache budget, 701 effective slots and four requested pread
threads. Record upstream vision and native worker differences separately.
Use both MTP states. Evaluate the paired decode time saved per token,
complete-response latency, stability and pressure. Stop at pressure 2 or
higher or swap growth over 64 MiB. No override or resident profiles in P0.1.

Ten offline tests passed including the 32-request streaming screen and the
80-request full matrix with synthetic subprocess servers. HTTP, MTP and
profile self-tests passed.

**Physical P0.1 completed (strict, 2026-12-26, `19fe11a`):** `probe` `4/4` and
`screen --rounds 2` `8/8` (`32` measured requests, `cached=0`, `pressure=[1]`,
`swap_delta=0.00 MiB`, `Swapouts=0.00 GiB`) passed with `701` slots, `0.84 GiB`
staging, `1.16 GiB` cache and `4` requested pread threads. Native skipped the
`0.84 GiB` vision encoder (`Peak RSS 6967–7053 MiB` vs DwarfStar `7790–7912 MiB`,
startup `0.32–0.33 s` vs `0.65–0.66 s`). Output hashes matched bitwise between
`static2` and `dwarfstar_static2` across all four workloads (both MTP off/on);
both engines shared the same `prose-it-greedy` off/on tie-break diff.
With MTP off, `static2/dwarfstar_static2` decode ratios were `1.11x` (`chat-it-short`),
`1.13x` (`code-long-greedy`), `1.04x` (`prose-it-greedy`) and `0.97x` (`json-structured`,
`2/2` complete). With MTP on (`494` first accepted on both; `613` measured / `614` incl. warmup),
`static2_on/dwarfstar_static2_on` beat upstream on all four medians: `1.01x` (`+0.78 ms/t`),
`1.03x` (`+1.78 ms/t`), `1.08x` (`+5.24 ms/t`) and `1.05x` (`+3.28 ms/t`, `2/2` complete).
Stability: `static2` had zero spread warnings (`1.000–1.077x`); `dwarfstar_static2_off`
had two minor flags (`1.109x` chat, `1.122x` prose). Decision per P0.1 matrix:
within the `±5%` band on MTP-on with `-0.84 GiB` RAM advantage and no regressions ->
proceed to hybrid partial-layer residency (`--ssd-streaming-full-layers N` support on
Qwen4 Metal, currently rejected by `ds4.c`) and slow-regime attribution.

**KN-17/19/22 hybrid direct screen (exploratory, 2026-12-26, `62fa0cc`, branch `experiment/qwen4-hybrid-direct`):**
Opt-in `--ssd-streaming-full-layers N` on Qwen4 Metal SSD now runs routed experts of trunk
layers `[0,N)` in place on resident kernels, admitted additively over the unchanged static2
cache (701 slots). Strict `screen --rounds 2` `12/12` (`48` requests, `pressure=[1]`, swap `+0`):
text hashes identical to `static2` for every workload/mode/round. MTP-on medians
(chat/code/prose/JSON): `static2` `14.24/15.90/13.72/16.37`, `hybrid4` (+1.69 GiB)
`17.60/20.56/16.06/19.06`, `hybrid8` (+3.38 GiB) `18.22/22.02/15.75/17.68 tok/s`.
Twelve runner instability warnings (two rounds only); coding-on direction holds in every round.
CLI smoke: direct bytes become wired (system wired +1.57/+3.2 GiB at N=4/8), so admission
counts them as fixed. New `DS4_KN_LAYER_COST` map: static2 MTP-on spends `44.6 ms` per verify
cycle of CPU work with the GPU idle; costliest layers L14, L18, L13, L39, L22, L12, L0.
Not qualification. Next: four-round confirmation incl. `hybrid12`, then miss-aware layer
selection on held-out calibration prompts. [Details](research/QWEN4-HYBRID-DIRECT.md).

**KN-17/19/22 Quick Discovery Smart4 (exploratory, 2026-12-27, `d8013fd`):** 12/12 requests in
206 s, pressure 1, identical text. Calibration chose L0/L13/L18/L39. Smart4 vs Hybrid4 code −10.3%,
JSON +11.2%; Hybrid8 best (code 21.88, JSON 20.68 tok/s median). Streamed per-cycle `rest` was
unchanged by the selection (34.26 vs 34.24 ms): cost is a fixed ~1 ms per streamed layer, not
layer-specific. Decision: stop cost-ranked selection; next reduce the fixed per-layer streamed
overhead. [Details](research/QWEN4-QUICK-DISCOVERY.md#first-m6-run-2026-12-27-d8013fd-exploratory).

**KN-17/19/22 hybrid direct four-round confirmation (exploratory, 2026-12-27, `c6a9137`):**
Rounds 1–3 complete (`18` arms, `72` requests, pressure 1, identical text across profiles);
round 4 stopped on a single pressure-2 sample at `hybrid8_on` with user apps active.
Medians rounds 1–3, MTP on (chat/code/prose/JSON): `static2` `13.00/16.58/14.06/14.91`,
`hybrid4` `16.34/19.34/16.46/18.27`, `hybrid8` `19.65/20.41/18.01/21.71 tok/s`; per-round
paired `hybrid8_on/static2_on` medians `1.51/1.26/1.18/1.46`. MTP off also improves
(`1.19–1.56x`). `hybrid12` (+5.06 GiB wired) stopped at pressure 2 in probe warmup: not
admissible on this host. Planned-memory log now includes direct bytes. Next ready (offline):
miss-aware layer set at equal bytes with held-out calibration prompts; wired sampling in the
runner. [Details](research/QWEN4-HYBRID-DIRECT.md).

**Prior exploratory cross-runtime findings (2026-12-26, `3956785`, NOT qualification):**
With `warning_override_exploratory` (level 2 allowed, level 4 still aborts),
`probe` completed `8/8` (`native_on 41.53`, `dwarfstar_on 39.97`, `llama_on 31.96`,
`native_off 25.38`, `llama_off 24.97`, `dwarfstar_off 22.81`, `static2_on 17.64`,
`static2_off 12.91 tok/s`). In Round 1 of the exploratory screen (`24` requests,
`cached=0`), `native_on` beat `llama_on` on all four workloads: `31.36 vs 30.12`
(`chat-it-short`), `40.70 vs 36.85` (`code-long-greedy`), `33.84 vs 29.82`
(`prose-it-greedy`) and `39.36 vs 37.05` (`json-structured`, `97` vs `102` tok, both
valid/complete). Round 2 was not completed for resident arms because `dwarfstar_off`
(R1) and `native_on` (R2) hit `pressure_level == 4` (critical) aborts.
Per-request `kn-req-metrics` showed MTP saves nearly the same time per token in
`native` (`-17.6 ms/t`) and `static2` (`-15.9 ms/t`) on `code-long-greedy`; the
gap is the `~44.7 ms/t` streaming overhead not amortized by MTP.

### KN-17/19/22 · Quick Discovery (2026-12-27)

Exploratory owner Codex, branch `experiment/qwen4-quick-discovery`, base
`1b97cd71383fbb177bc3497717c6ab32c6ca0ffb`. Keep formal gates open.
Hypothesis: four cost-ranked trunk layers approach hybrid8 (within 5% on
both workloads) at the direct byte count of hybrid4. Freeze selection on
separate calibration prompts. Stop on memory, MTP, placement or parity
failure. Cap local build and paired discovery together at 25 minutes.

[Runbook and evidence](research/QWEN4-QUICK-DISCOVERY.md). Offline PASS
for six discovery tests, eleven cross-runtime tests, native selector fixture,
C syntax, manifest, engine and HTTP self-tests. Next step is an exclusive
physical run on the M6. No Metal build, hardware result or default change.

### KN-17/19/22 · Qwen4 entry drain overlap

Quick Discovery integrated at `d4cc390591265cf7095f0b20774a88b5e17a5078`.
Both screens completed, 24/24 requests. Smart4 did not reproduce its JSON
gain. Stop layer ranking. Hybrid8 remains experimental.
Owner Codex on `experiment/qwen4-drain-overlap`, same base. Offline experiment
only. Hypothesis: preparing private address tables during router execution
reduces total streamed decode time. Preserve full completion before readback
and mutation. Compare identical Hybrid4 arms. Require equal output and
effective budgets, pressure 1, and positive paired throughput on both cases
before follow-up. No default activation or physical dispatch.

[Entry drain protocol](research/QWEN4-DRAIN-OVERLAP.md). Offline PASS for
2 host-control checks, 9 Quick Discovery tests and 11 cross-runtime tests.
M6 ABBA completed. No speedup observed. Keep overlap disabled by default.

## KN-28 · External dense discovery (2026-12-26)

ACTIVE · Codex · `experiment/qwen38-dense-discovery` from `80d4920e69971705ecd4dd3ddd628cbd4b6e8c4d`.
Independent operator tooling using KN-02/03 conventions. No native model support,
Qwen4 changes, formal gate changes or runner dispatch. Hypothesis: an external
Qwen3.8 27B backend or policy can improve paired decode by at least 25% or
reduce replay TTFT on one M6. Exit: guarded, resumable two-prompt screen,
offline tests and operator instructions. Confirm promising signals separately.

[Runbook](research/QWEN38-DENSE-DISCOVERY.md) · Eight model-free tests pass
on Linux with Python 3.12 including all eight simulated arms. Next step:
operator screen on the physical Mac. No measured M6 result or promotion yet.

## Historical plan at 19fe11a (superseded by the experiments above)

### Hybrid design · 2026-12-26

KN-06/07/21/22 · REVIEW · owner: benchmark coordinator on
`experiment/qwen4-m6-hybrid` from `19fe11afc23e4e2f5092d6f37a511922deab593d`.
Scope: paired P0.1 evidence, roadmap, execution ordering and Qwen4 Metal
design only. Hypothesis: directly binding routed tensors for a fixed subset
of trunk layers can reduce streaming waits under pressure 1. Exit this design
step with a checked baseline, explicit mapping, budget and parity tests,
a bounded canary and rejection criteria. No change to native defaults.

[Hybrid design](research/QWEN4-M6-HYBRID.md) at `2cee07b`. Strict P0.1
used DwarfStar `3386db40` and Native `19fe11a`. Four probes and 32 measured
requests completed at pressure 1, with no observed swap growth or swapouts.
All 16 cross-engine text pairs matched within MTP mode. With MTP on, Native
used 3.34% less summed HTTP time, ranging from 6.10% in round 1 to 0.55% in
round 2. Chat and code decode changed direction. Only JSON finished
naturally. Track the JSON OFF slowdown and the code ON time to first token.

| Task | State | Next action and exit |
|---|---|---|
| P0.2 repeatability | READY | Reproduce the same workload with fixed output and record logical bytes, timing, TTFT and pressure. Investigate max/min over 1.10. Suspend timing above 1.20. Add natural-stop controls and inspect the first Italian prose divergence. |
| P1.1 offline placement | READY | Build the immutable Qwen4 span and admission plan with zero-layer parity, checked arithmetic and rejection tests. Keep the GLM path separate. |
| P1.1 physical canary | BLOCKED | Requires the offline checks, graph dispatch and an exclusive M6. Verify N=1 in both MTP states before N=4 timing. Timing additionally requires stable P0.2 controls. |
| P1.2 overlap | DEFERRED | Reopen only when P1.1 identifies an exposed wait and preserves correctness. |

Only documentation and sanitized measurements changed on this design branch.
The runtime still rejects positive Qwen4 full-layer counts. No Hybrid
performance result, release qualification or activation is implied.

## KN-06/07/19 · Qwen4 HTTP startup selection · 2026-12-28

Owner Codex, feature/qwen4-auto-m6 from bbad5e92867c4a306fe6b7796dcf01db536a7575.
Hypothesis: a one-time placement decision can use measured headroom to choose
Hybrid8/4 or Static2 without changing the model or the reference benchmarks.
Exit requires verified placement, strict guards, MTP counters and equal greedy
outputs vs Static2. Physical M6 validation pending. No release promotion.

Offline Linux checks: 18 tests passed via python3 -m unittest discover -s tests
-p 'test_qwen4_auto.py' and the cross-runtime suite (7 + 11). Launcher self-test
passed. Synthetic loopback covered all three placements. See the
[validation runbook](QWEN4-ENGINE-V0.1.md#http-placement-and-validation).

## KN-06/07/19/22 · Maximum resident HTTP default · 2026-12-28

Codex, PR #5, feature/qwen4-auto-m6 from 3ed33b5ae77ea9b7ca1076cffe66230edacab825.
Speed-first user decision supersedes automatic streaming placement. Keep
Auto and the three explicit streaming profiles opt-in. Test whether resident
MTP retains the round-one lead over llama.cpp over two mirrored rounds.
Linux unittest discovery passed 20 tests including default loopback startup,
bounded pressure and mirrored scheduling.
[Physical screen](research/2026-12-28-maximum-vs-llama-cpp-m6.md) completed at 4b680db. Maximum led 7/8 paired comparisons, mean decode +4.34%. HTTP default accepted for research. Repeat with more rounds and independent answer scoring before a general performance or quality claim.
