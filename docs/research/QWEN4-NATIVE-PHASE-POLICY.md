# Qwen4 phase-aware native execution — cold-grow candidate

KN-13/14/17 exploratory; static integration base `3d9f827faed40abd193804c6cc1eed338afe4a01`. No HTTP-specific phase logic; native engine owns the policy. Hypothesis: the demonstrated cold 1→2 GiB schedule can be used via native session and raw greedy generation, without evicting warm experts. Default remains static.

- Opt in at engine open with `DS4_KN_QWEN4_CACHE_POLICY=cold-grow` (unset or static is reference). Metal Qwen4 SSD streaming, full admitted 701-expert capacity, pinned staging, one live session, MTP/vision/TP/distributed off. Native admission stays at high budget.
- Engine state PENDING → LOW (first graph allocated; empty resident/slab gate and synchronization) → HIGH (first successful native decode evaluation; synchronizes before growth). No shrink on repeated prompt/session, cancellation, or session release. An answer stopping before a decode evaluation remains LOW. Engine close resets lifetime.
- Existing native benchmark manual phase flags rejected in automatic mode. A refused transition is sticky FAILED, no silent fallback. Underlying Metal primitive unchanged.
- Hooks cover ordinary session sync/eval (CLI, HTTP, teacher-forced benchmark) and existing direct greedy API. Serialized ownership required; no concurrency support or pressure-driven resizing. Greedy session argmax uses ordinary Qwen eval in opt-in mode; qualify parity. Growing after first completed evaluation is graph-equivalent to growing before next step, but timing attribution can differ.
- Use existing build and append `--cache-policy cold-grow` to `run cli`, `run bench` or `scripts/serve-qwen4.py`. Manifest includes selected policy and observed native transitions. Direct clients set environment before engine open.

## Acceptance
1. C state-machine test off, initial, repeated prefill, warm retention, failure, illegal transition. Python audit exact capacity and sequence.
2. Build all three Metal binaries. Static vs automatic matched teacher-forced logits, identical model, fixed 512/256, 4096 context, then varied lengths. Separate first-eval timing from transition cost.
3. Free generation, raw greedy and native session parity, repeated HTTP requests and prefix reuse, cancellation/EOS before growth, engine restart, second live-session rejection, no duplicate initial/grow. Strict normal pressure, no simultaneous workloads, no model download.
4. Quantify paired TTFT, decode t/s, total latency, logical I/O, cache occupancy, pressure, failures. Retain warm experts unless further evidence justifies a separate shrink experiment. Keep static default; no main promotion before review.

## Implementation checkpoint

Native source commit `87fb9970f369cd4044ea45205d4b6ff1099a49ae`; [hosted publication/test run 49097228515](https://github.com/daniele21/korgis-native/actions/runs/49097228515) PASS: C policy state machine, Python helper tests, exact source hashes. These are not a native Metal compile or inference qualification. Temporary source-publishing workflow and edit recipe retired after publication. No patching at build or runtime.

## Direct Mac terminal validation (no CI runner)

The owner requested direct terminal execution rather than a self-hosted GitHub Actions job. Use `scripts/run-qwen4-phase-local.py --model ... --build-dir ... --out ...` from the exact phase-policy source branch. This launcher rejects GitHub Actions, verifies the existing native build and model, runs the matched bitwise canaries and then the ABBA benchmark. `--canary-only` skips the timing arms. `--force` permits pressure warnings and swap growth only; critical/unknown pressure, native memory admission, model identity, the repository inference lock and native allocation errors remain enforced. No host-wide process termination or resource changes. The operator must stop other model inference before starting. Output is local, with a consolidated report.json; timing remains exploratory, not a physical performance qualification. No worker-count gate. Prior Mac build passed in run 49168692155; model parity is not yet established.

## Physical exploratory evidence — 2026-12-14

[Run 49314680391](https://github.com/daniele21/local-runner-infra/actions/runs/49314680391) completed on the physical M6 from source `a0051ba09e01de8b356e84cd41571b422e139673`, reusing the verified Metal build from run 49168692155. Both 512-prompt/16-decode teacher-forced canaries matched all 16 decode hashes and frontier logits SHA-256 `15ebe4ec961346cdfb2f682ec624d6ba05ae4421709e01a54040cbb61c8b21de`. All three cold-grow executions observed initial 94 slots capacity with zero resident/allocated slots, then 701 capacity with 94 retained resident/allocated slots. All static executions had no transitions. Four ABBA timing cases (512 prompt, 256 decode, ctx allocation 4096):

| Arm | Prefill tok/s | Decode tok/s | First eval ms | Steady decode tok/s |
|---|---:|---:|---:|---:|
| p1 static | 72.61 | 14.03 | 104.261 | 14.05 |
| p1 cold-grow | 59.61 | 12.96 | 123.361 | 12.99 |
| p2 cold-grow | 74.58 | 13.24 | 89.712 | 13.25 |
| p2 static | 65.10 | 13.04 | 141.955 | 13.08 |

Exploratory only: memory pressure warning observed, peak swap 22013083648 bytes (~20.50 GiB), peak concurrent CI workers 2. Means 68.855 vs 67.095 prefill, 13.535 vs 13.10 decode; no performance promotion. The engine-lifetime transition and bounded teacher-forced bitwise canary are verified on real model; HTTP/free-generation/session reuse and strict normal-pressure timing remain open. Owner requested future physical execution directly from the Mac terminal, not the central CI job. Do not equate that change of launch context with a guaranteed increase in physical memory; measure host conditions.

## P0 direct-terminal baseline recovery

Use the same verified source/binary/model, 512 prompt, 256 teacher-forced decode, 4096 allocated context, four Utility workers, chunk 128. Default **strict** memory policy; 16-token parity canaries precede three interleaved pairs (AB/BA/AB, optional up to five). Capture pre/post host state, memory pressure/swap/load samples even when preflight refuses, actual initial worker QoS audit when logged, effective cache plan, per-case metrics, paired ratios and median. The historical ~20 tok/s result used ctx allocation 2048 and different host conditions; comparison is indicative until a matched historical reference campaign. No automatic release or performance promotion, even when strict runs complete. If pressure is abnormal before starting, retain refusal and inspect host load; do not silently retry with override. Explicit --force remains exploratory. No global memory cleanup. Run locally, never from Actions. Next physical gate: native free generation and repeated-session/prefix reuse after baseline recovery.

## Direct terminal P0 report and discriminating regression campaign

Operator report from launcher `6f73b0a4dc389ed5a675057680cbaf191e8b0839` and native build `a0051ba09e01de8b356e84cd41571b422e139673`: both canaries and six timing cases completed using warning override. All eight worker audits passed, all four automatic arms grew 94→701 retaining 94 slots, bitwise frontier/decode parity passed. Static/cold-grow median prefill 90.90/66.65 tok/s, median decode 11.60/14.37 tok/s, median paired decode ratio 1.119258. Paired total-time results mixed; mean estimated 26.03/26.25 s. Whole-host swap ~19.05→19.61 GiB, pressure levels 1 and 2, high compressor activity. No thermal warnings recorded. Direct terminal alone did not recover historical ~20 tok/s. No default promotion.

New local-only `scripts/run-qwen4-regression-local.py`: three arms historical P0 consolidated 2048 (benchmark-managed phase D), current native cold-grow 2048, current native cold-grow 4096. Three rotated blocks, one exact 16-step canary per arm, 512/256 timing fixture, same four Utility workers, same 94→701 capacity. Historical arm reconstructs using the existing P0 builder with Wave8 hash guards, or reuses the actual historical binary from an explicit completed `--historical-summary` after receipt verification. Do not equate rebuilt binary to original historical binary. All canaries must match the known frontier hash and each other; no timing comparisons on mismatch. The current 2048 context is diagnostic only, no supported-profile change. Verify the GGUF SHA256 once under the cooperative lock and recheck device/inode/size/mtime/ctime before/after each case; requires read-only operator model discipline, not protection against malicious concurrent writes. Host VM counter deltas, time -l peak memory, pressure and swap sampled; physical IO attribution and effective scheduling still unavailable. Strict default, optional warning-only override exploratory, critical pressure always stops. Do not run via Actions. P0-C strict host recovery remains a separate condition, not inferred from swap occupancy alone. No native edits.

## Opt-in bounded critical-pressure observation (2026-12-14)

The first direct discriminator attempt stopped during historical-2048 canary, after successful historical source reconstruction and exact single model digest, at host pressure 4. No canary completed. The owner explicitly requested observing whether that critical condition can resolve without immediate abort. Local regression launcher only: `--force --critical-grace-seconds 10` allows one sampled critical episode while an already-launched native child is running, maximum 10 seconds and less than 1 GiB additional swap during that episode; second episode, unknown observations, critical preflight/hash/post-run, native errors and existing timeout still stop. All events are recorded to report.json and host journal. The ordinary force/strict behavior remains unchanged without this extra switch. Best-effort monitoring cannot guarantee recovery or responsiveness if macOS stalls or terminates a process; save unrelated work first. Not performance qualified; no change to native admission, source, model or release defaults. This is a deliberately bounded exploratory override requested by the operator, not the physical qualification lane.

## Discriminator outcome and next lane

The direct historical/native/context campaign completed 12/12, 3/3 exact teacher-forced canaries, no critical episodes despite enabled grace. Integration paired decode +0.657%, estimated total +0.641%; context estimated total +0.102%. Both old and new builds remain ~11–12 tok/s mean; host interference remains a hypothesis, not a causal finding. See [persistent engine pilot](QWEN4-PERSISTENT-ENGINE.md) for precise evidence and next protocol. Static default retained; no formal gate closed.

## 2026-12-17 — strict historical regime discriminator

KN-08/17/22, same three-arm 512-prompt/256-teacher-forced fixture and three rotated blocks, exact 2048 historical and native 2048/4096 arms. Prior discriminator under override did not isolate an integration/context regression; subsequent six strict HTTP policy pairs showed no material total improvement and initial TTFT tradeoff. Historical 20.09 tok/s is a prior measured regime, not an absolute requirement or a comparable HTTP measurement.

Next operator run uses the existing regression launcher, now with per-descriptor F_NOCACHE model SHA verification by default (explicit `--hash-mode buffered` for historical control), separate hash host snapshots/VM deltas/pressure/swap and failure evidence. No global cache purge, no changes to native kernels, sampling or cache/admission. Hash read remains exactly validated and fails closed if F_NOCACHE fails. Run without --force or critical grace, in an exclusive direct-terminal slot. Reuse the actual historical P0 candidate receipt with `--historical-summary` if retained; otherwise label the reconstruction explicitly. Compare all nine timing cases and three exact canaries, worker/effective-cache and host observations. If old and new builds are consistently slow, investigate scheduling/I/O/runtime regime, not unmeasured integration regression; if matched historical recovers and native does not, profile the isolated integration difference. Formal gates remain open.

Offline validation of launcher change: Python compile, --help, --self-test PASS (including default/explicit hash mode, mocked F_NOCACHE fail-closed and unknown sample handling); no Mac build/inference executed.

## 2026-12-17 — strict discriminator refusal and isolated native canary

Operator compact report: `status=stopped`, `stage=canary-native-2048`, pressure warning 2, swap 0; `canary-historical-2048` was the sole completed case. Historical candidate reconstructed; no matching original P0 summary found at the searched location. F_NOCACHE hash phase pressure [1], swap start/peak 0. No completed native canary or timing arms; no diagnosis of native crash, semantic mismatch or integration regression. Exact prior report contents/build identity not independently reviewed here; the next launcher validates the local receipt before inference.

Hypothesis: residual host state from rebuilding/running historical first may contribute to the warning during the second canary; a native-only fresh process without preceding historical build/run discriminates a strictly reproducible native-2048 admission/pressure problem from a between-case effect (not a proof of causal attribution).

Use `scripts/run-qwen4-regression-local.py --native-canary-reference-report <stopped-regression-report.json> --model <exact-GGUF> --build-dir <verified-native-build> --out <new-directory> --hash-mode nocache`. No `--force` or grace, no historical compilation/canary or timing loop. Reference must be a strict historical 16-step completed case with exact known frontier hash, valid sixteen decode hashes, matching current native build/fixture, verified model identity, historical receipt, memory/worker/effective-cache audit. Reverify model digest and metadata as usual; compare all sixteen hashes and frontier exactly. Report scope `native-2048-canary-only`, success `strict_canary_complete_review_required`; this is not a full three-arm campaign or performance qualification. If warning recurs, retain stopped evidence and examine failed native log/host boundaries instead of forcing. If isolated case completes, review parity and resource measurements before resuming the balanced timing experiment. No native edits or default change.

Offline validation: Python compile, --help, --self-test PASS including malformed/incompatible reference rejection and decode-hash mismatch. F_NOCACHE physical path and native canary pending on operator Mac.

## 2026-12-17 — two strict native refusals, raw evidence and static discriminator

KN-08/17/22; reviewed operator archive `native-pressure-diagnostic-20261217-161145.zip` (SHA-256 `de0a3f5c101642784c8d202ec8a493612efd2c23589e8612592df76d71ec5bc8`, raw evidence retained outside Git). Both reports identify native build `a0051ba09e01de8b356e84cd41571b422e139673`, ds4-bench SHA-256 `8840b3f79cacb1bf5114cec27dca3096259d32eb83acb0bf05b7d5255b328eba`, 66,253,568,128-byte GGUF SHA-256 `9f4ec1d7a5d00d838ff14ba914076367dd5fa9e58bcb502d0b958de1673ba956`, and fixture SHA-256 `f53e0d80cb2d4492d24ebd63c7000c397b16ae70f9bf09b3763e5d8323ec209f`. Historical reconstructed binary SHA-256 `d88f289e61476354e43255be904f0eb06519a9bf3f106a6370765346637350a6` (not original historical binary). First campaign launcher `3db7ebb61810beaeb8299e5ac1623b4c7a176fd5`; isolated launcher `851ea5348c77e3698e40568519f0f586084bd283`.

| Case (512 prompt, 16 teacher-forced decode, ctx 2048) | Observed decode hashes matching historical | Sampled pressure | Swap peak | Outcome |
|---|---:|---|---:|---|
| Historical, first campaign | 16/16 | 1 | 0 | Completed, 96.49 prefill / 15.86 decode tok/s |
| Native cold-grow, first campaign | 6/6 emitted, 10 missing | 1, 2 | 0 | Strict guard stopped after step 5 |
| Native cold-grow, isolated | 1/1 emitted, 15 missing | 1, 2 | 0 | Strict guard stopped after step 0 |

Both F_NOCACHE digest phases completed at pressure 1, zero swap and zero new logical compression bytes. The isolated reference receipt and emitted hash prefixes were independently validated against the uploaded reports. Logs show both native refusals followed successful initialization, four Utility workers, admitted 701 experts, initial capacity 94 and growth to 701 with only 94 allocated/resident slots at transition. Historical run logged the same budget and manual growth after the first decode hash; native logs growth before first decode hash (native engine transition before benchmark hash logging). Both native growth audits passed on the partial logs; full frontier + 16-step native parity remains unverified in these stopped runs. No native OOM, allocation failure or hash mismatch observed. The historical canary is too short to compare to the historical ~20 tok/s 256-token regime.

All three logs report 5.41 GiB locked static weights, 1.16 GiB admitted expert cache, 0.84 GiB staging and 7.81 GiB planned total; context buffers 413.77 MiB. Isolated native host VM boundaries before child launch versus immediately after guard cleanup (16 KiB pages):

| Host-wide observation | Before | After | Change |
|---|---:|---:|---:|
| Wired pages (GiB) | 2.688 | 9.623 | +6.935 |
| Compressor occupied pages (GiB) | 5.620 | 10.886 | +5.266 |
| Cumulative logical compression (GiB) | — | — | +12.106 |
| Cumulative logical page-ins (GiB) | — | — | +12.766 |
| Swap bytes | 0 | 0 | 0 |

These are whole-host observations, not process/Metal allocations, and must not be added together or to the native memory plan. End snapshots immediately follow cleanup, not sustained residency. Historical completed run also had 11.80 decimal GB cumulative logical compression and 22.9996 GB prefill / 2.6737 GB decode logical preads (not physical SSD bytes). Isolating the native case did not remove the warning, so a preceding historical build/run is not necessary for the refusal. Growth/early-decode timing is an association, not proof of cause; host starting state, working-set and I/O differ and no native leak has been established.

Next single-variable diagnostic: reuse the same native binary, reference receipt, model, fixture, 2048 allocation, four Utility workers, 16 teacher-forced tokens, F_NOCACHE and strict guard; change the native cache policy to static from startup, retaining the admitted 701-expert capacity. Run only one isolated case:

```sh
python3 scripts/run-qwen4-regression-local.py \
  --model <exact-GGUF> --build-dir <verified-build> --out <new-directory> \
  --native-canary-reference-report <regression-strict-20261217-151841/report.json> \
  --native-canary-policy static --hash-mode nocache
```

The launcher records policy in report/config/result, verifies absence of native cache transitions for static and exact historical frontier/decode parity. Existing cold-grow default for this diagnostic and all three-arm comparison semantics unchanged. Static cannot be selected outside the isolated mode, which rejects force/grace. No new native source or rebuild. Exit: strict completion, 16/16 hashes plus frontier and worker/cache audits; or retain guard refusal, partial log and host boundaries. A static pass supports further investigation of lifecycle/working-set differences (not conclusive causality); static refusal indicates the warning is not specific to the grow transition and shifts priority to context/host/streaming attribution before more policy tuning. No repeated identical failure, force, global cleanup, or release promotion. Offline validation: compile/help/self-test PASS; real uploaded reference validation and both partial hash-prefix/growth audits PASS. Physical static result pending.

## 2026-12-17 — strict static refusal and reduced-residency discriminator

KN-08/17/22. Operator pasted compact report, native log and complete VM boundaries for isolated static 2048 canary (launcher protocol introduced at `6e38327f481a111443b03a4468cf19bec547a500`; full run identity receipt not supplied in this exchange). Policy static explicitly reported, hash phase pressure [1] and zero swap; runtime guard stopped on pressure 2, swap 0, load average 2.806/1.965/2.186. No cache transitions logged, 701 admitted experts, four Utility workers, same 7.81 GiB planned / 413.77 MiB context buffers. Steps 0–8 (9 hashes) independently matched the prior completed historical reference bit for bit; no full 16-step or frontier qualification. Static refusal demonstrates dynamic growth is **not necessary** for the warning. No proof of a leak or native allocation failure.

Host-wide 16 KiB VM counters, before launch vs immediately after guard cleanup:

| Metric | Isolated cold-grow | Isolated static |
|---|---:|---:|
| Wired before → after (GiB) | 2.688 → 9.623 | 2.448 → 9.369 |
| Wired delta (GiB) | +6.935 | +6.921 |
| Compressor occupied before → after (GiB) | 5.620 → 10.886 | 5.384 → 10.869 |
| Compressor occupied delta (GiB) | +5.266 | +5.485 |
| Logical compression delta (GiB) | +12.106 | +11.867 |
| Logical page-ins delta (GiB) | +12.766 | +12.600 |
| Swap | 0 | 0 |

Static file-backed pages +0.756 GiB, purgeable pages 0.447 GiB → approximately zero. The near-identical wired growth is comparable in scale to the admitted locked static weights (5.41 GiB) plus expert cache (1.16 GiB); it is not attribution and includes system/driver effects. Instantaneous after-cleanup VM state is not a lasting leak test; high initial compressor occupancy and substantial whole-host compression during both runs are evidence that process budget alone cannot qualify host headroom. Logical page-ins/compression are not physical SSD traffic; do not sum overlapping metrics.

### Source inspection (native build a0051ba09...)

- [Model open](https://github.com/daniele21/korgis-native/blob/a0051ba09e01de8b356e84cd41571b422e139673/ds4.c#L3130-L3174): main GGUF opened read-only, file-backed shared Metal mapping. [N-gram open](https://github.com/daniele21/korgis-native/blob/a0051ba09e01de8b356e84cd41571b422e139673/ds4.c#L2971-L2994) uses a separate descriptor with Darwin F_NOCACHE and F_RDAHEAD disabled. The launcher's F_NOCACHE hash read does not change either runtime descriptor.
- [Main model fd bound to GPU](https://github.com/daniele21/korgis-native/blob/a0051ba09e01de8b356e84cd41571b422e139673/ds4.c#L75265); [expert reads](https://github.com/daniele21/korgis-native/blob/a0051ba09e01de8b356e84cd41571b422e139673/ds4_metal.m#L13876-L13911) use ordinary pread and [explicit read-ahead advice](https://github.com/daniele21/korgis-native/blob/a0051ba09e01de8b356e84cd41571b422e139673/ds4_metal.m#L13715-L13755) is enabled by default where that path is used. It is not demonstrated to cause the warning.
- [Admission](https://github.com/daniele21/korgis-native/blob/a0051ba09e01de8b356e84cd41571b422e139673/ds4.c#L74037-L74103) uses total host RAM and recommended Metal working-set cap, reserves graph/staging/runtime, fits experts; not a current-host-occupancy admission model. [Locked static weights](https://github.com/daniele21/korgis-native/blob/a0051ba09e01de8b356e84cd41571b422e139673/ds4.c#L75151-L75204), [locked expert slots](https://github.com/daniele21/korgis-native/blob/a0051ba09e01de8b356e84cd41571b422e139673/ds4_metal.m#L14481-L14513). Do not remove locks/admission to pass the guard.
- [Existing benchmark phase counters](https://github.com/daniele21/korgis-native/blob/a0051ba09e01de8b356e84cd41571b422e139673/ds4_bench.c#L791) can be requested with KN_PHASE_CACHE_METRICS even when manual phase switching is disabled. Counters report cumulative logical reads/cache occupancy and mlock failures; prefill snapshot is outside the measured prefill timer and available before decode stops.

Next **one** safe isolated diagnostic: static target 1 GiB (expected admitted 94 experts, approximately 0.16 GiB persistent expert cache plus unchanged 0.84 GiB staging, vs 701 experts/1.16 GiB persistent cache). Expected planned reduction ~1 GiB, not a measured physical reduction. Keep original native binary, model, fixture, context 2048, 512/16 teacher-forced, workers, read-ahead, sampling, F_NOCACHE model verification and strict host guard unchanged. Static cache target is the changed workload parameter; enable existing phase counters for observability. Reduced expert cache can increase logical reads and thrashing; this is a memory diagnostic, not a performance candidate.

`--native-canary-reference-report <completed-historical-containing-report> --native-canary-policy static --native-canary-cache-gib 1 --hash-mode nocache`. No force or grace, no historical re-run or build. Launcher verifies expected admission, phase stats and worker/cache audits on completion, and preserves a separate `native_canary_observation` (emitted hashes/prefix match, phase cache stats, host memory/VM boundaries and logical VM deltas) even if stopped; never counts a partial case as completed. Both default 2 GiB and full three-arm comparison semantics retained. Formal gates remain open. No native changes or supported profile change.

Decision criteria: if strictly completed, 16/16 hashes plus frontier and phase/worker audits; compare observed VM and prefill logical reads to historical and prior failures. If warning recurs even at reduced capacity, stop capacity retries and investigate runtime read-ahead/file-cache behavior and live host/process memory attribution; do not infer those causes solely from host boundaries. No new performance claims or timing campaign. Offline Python compile/help/self-test PASS; prior uploaded historical reference validation, pasted static prefix 9/9, and mocked strict refusal preserving partial report PASS. Physical outcome pending.

## 2026-12-17 — reduced-cache refusal, host-state comparison and attribution gate

KN-08/17/22. Operator pasted compact report from reduced-cache diagnostic introduced at `e37747c2146230bad546c89f270972621ba2bac1` (full run receipt/native binary hash not independently reverified in this exchange). Target 1 GiB, admission 94 experts, 0.15 GiB persistent expert cache, 5.41 GiB static, 0.40 GiB graph, 0.84 GiB staging. Worker audit PASS (four Utility workers). Strict guard stopped at pressure 2, swap 0, load average 2.530/2.456/2.303, no decode hashes and no phase-completion stats. Prefill completion was not observed; precise position unknown. No logical expert pread volume available; host Pageins are not equivalent to expert preads. No parity failure or native allocation failure established.

| Isolated diagnostic | Static 2 GiB | Cold-grow 2 GiB | Static 1 GiB |
|---|---:|---:|---:|
| Admitted experts | 701 | 701 | 94 |
| Decode hashes observed | 9 | 1 | 0 |
| Wired delta (GiB) | +6.921 | +6.935 | +5.799 |
| Compressor occupied delta (GiB) | +5.485 | +5.266 | +5.290 |
| Cumulative logical compression delta (GiB) | +11.867 | +12.106 | +10.455 |
| Cumulative logical page-ins delta (GiB) | +12.600 | +12.766 | +8.151 |
| Final pressure / swap | 2 / 0 | 2 / 0 | 2 / 0 |

Reduced-cache host boundaries in GiB: wired 2.438→8.237, occupied compressor 6.163→11.453, anonymous 14.917→4.090, free 1.455→0.193, file-backed 6.259→7.259, purgeable 0.210→approximately zero. Wired growth is ~1.12 GiB smaller than static 2 GiB, while compression remains substantial. These are aggregate host snapshots, taken immediately after guard cleanup, not additive per-process memory or equal-duration matched results. Lower admitted residency did not avoid the warning. No further capacity retries.

### Refined source audit

At [Qwen4 routed MoE dispatch](https://github.com/daniele21/korgis-native/blob/a0051ba09e01de8b356e84cd41571b422e139673/ds4_metal.m#L53949-L53989), unique experts fitting the cache use the selected-batch path; otherwise Qwen4 uses [direct selected/full-layer staging reads](https://github.com/daniele21/korgis-native/blob/a0051ba09e01de8b356e84cd41571b422e139673/ds4_metal.m#L53535-L53635). A 94-expert limit can therefore also change the prefill dispatch path (actual per-layer unique counts unavailable in the stopped run). This is not a pure physical allocation-only ablation. The [selected-batch loader explicitly omits serial read-ahead](https://github.com/daniele21/korgis-native/blob/a0051ba09e01de8b356e84cd41571b422e139673/ds4_metal.m#L18252-L18255); direct staging also calls the pread pool without that advice. Both still use buffered expert pread. Do not schedule a generic disable-read-ahead flag alone as if it were proven to change this Qwen4 path. Native descriptor-level no-cache would be a separate source/build experiment, requiring exact model/fixture parity and review; no such change yet.

### Retrospective comparison with successful HTTP runs

Reopened four balanced full reports from `warm-confirm-20261217-143628-evidence.zip` (8 arms, all pressure [1], zero swap; HTTP ctx4096/487–494 token independent prompts, not the teacher-forced benchmark). Host occupancy from their arm boundaries:

- First successful static arm began at anonymous 13.65 GiB / compressor 6.26 GiB, after startup at 11.51/6.61 GiB, and ended at 4.21/9.86 GiB.
- The other seven successful arms began with anonymous 3.39–4.64 GiB and occupied compressor 9.36–10.00 GiB. Most thus started after substantial earlier compression.
- The three isolated failed benchmark cases began with anonymous about 16.13, 16.92 and 14.92 GiB (cold-grow, static, reduced static respectively). They ended immediately after cleanup with much smaller anonymous occupancy and larger compressor occupancy.

This is an observational host-state/workload difference, not a causal threshold or a matched comparison. One successful HTTP arm also started with substantial anonymous occupancy. Sampling cadence, prompt/graph behavior, process lifecycle and elapsed time differ. More compressed occupancy is not inherently better; do not intentionally force system compression to reproduce a state. Identify which processes account for starting memory before attempting another model run.

### Next active P0: read-only host attribution before any inference

Run on the quiet Mac without model load, compilation, large hash, cache purge or process termination. Capture pressure and swap, VM counters, process memory inventory (top physical memory/footprint indicator and RSS as available, no arguments or secrets), and a second sample after ~10 seconds. Example:

```sh
for KN_SAMPLE in 1 2; do
  date
  sysctl -n kern.memorystatus_vm_pressure_level
  sysctl vm.swapusage
  vm_stat
  top -l 1 -n 15 -o mem -stats pid,command,mem
  ps -ax -o pid=,rss=,comm= | sort -k2 -nr | head -15
  if [ "$KN_SAMPLE" = 1 ]; then sleep 10; fi
done
```

Per-process footprint/RSS may overlap, and not all wired/Metal/compressor pages are attributable to a process. Do not sum them to reconstruct host totals. Operator may redact private process names. If a substantial competing workload is identified, negotiate a quiet window rather than terminate anything automatically. If no identifiable competitor or unexplained retention, next define live phase/host attribution and a separately built opt-in dedicated expert-read F_NOCACHE descriptor experiment, not a generic readahead flip; preserve model identity, mmap/Metal path, locks/admission, strict guard, historical hashes, and existing baseline. No new physical run, no native/build edits, no release/default or formal gate closure at this checkpoint.
