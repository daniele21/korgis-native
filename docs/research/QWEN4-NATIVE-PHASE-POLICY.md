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
