# Contributor and agent instructions

Read [docs/ROADMAP.md](docs/ROADMAP.md) and [docs/EXECUTION.md](docs/EXECUTION.md) before changing this repository. This is a low-level Apple Silicon inference engine, not the existing Korgis Python control plane. Qwen4 first; preserve the DwarfStar reference.

## Start and coordination

1. Select the highest-priority READY task from the execution board. Check its dependencies, current owner, base ref and overlapping write scope. Record ownership/branch in the board or linked issue. Start independent tasks in parallel; do not make a blocked task stop unrelated READY work.
2. Use a task-specific branch/worktree from the accepted integration base. Separate functional changes, mechanical refactors and optimizations. Do not edit the same files in competing branches without coordinating interfaces. Never force-push or rewrite upstream history, tags or main. Preserve planning docs when importing upstream. The coordinator owns integration and status updates.
3. Before implementation, define a bounded hypothesis and exit criteria. Reuse existing DS4 code/tests instead of rebuilding them. Keep upstream reference executable and model artifact unchanged. Inspect actual upstream flags; do not assume CLI/server option parity.
4. Run relevant synthetic/hosted tests early and in parallel. Run physical Mac inference/performance qualification in an exclusive host-wide lane (GPU, RAM and SSD shared across repos and runner instances). Apply the global CPU budget max(1, available logical cores - 1) to concurrent local builds/tests, adjusted for pressure. Use trusted runner allowlists and run-owned resources only; never let untrusted PRs execute on the local Mac. No forced unsafe memory configurations or global process/cache cleanup.
5. On failure, identify root cause, collect exact evidence and run the next discriminating experiment. Do not repeat unchanged failing configurations. Keep moving on independent work. If physical access is unavailable, state the blocker and continue offline work.
6. Every PR or campaign references KN task IDs and records exact revision, model/build identity, commands, results, regression analysis, evidence and next ready work. Mark DONE only after actual required checks and integration. Keep docs/EXECUTION.md current and update ROADMAP.md only for changed technical decisions.

## Technical invariants

- Metal/Apple Silicon is the supported compute target; CPU reference and host operations remain valid. No CUDA/ROCm/distributed/model-support promise beyond the qualified scope.
- Maintain separate engine and session ownership; no stale cache slot, in-flight staging reuse, hidden routing or numerical approximation without explicit validation.
- Treat GGUF disk bytes, mandatory residency, expert cache, context, compute, staging and reclaimable page cache separately. Do not double count unified memory. Missing data is unknown; never claim an unmeasured improvement or bypass admission.
- Keep per-token execution native. Preserve reference graph and exact sampling, tokenizer and template semantics. Add model-specific fast paths, not a general graph framework.
- Retain DS4 MIT license, attribution, original source history and additional required notices. Verify model license independently. Do not commit weights, local paths, private prompts, credentials, or raw sensitive traces.
- Default server boundary is private loopback. No exposure or automatic model/backend fallback. Do not introduce cloud dependencies.
- Prefer readable, small changes backed by reference parity. Keep the old implementation available for A/B until qualified. Pin builds and artifacts; do not overwrite accepted evidence.

## Evidence and release

A hosted build or synthetic test does not qualify performance on physical Apple Silicon. Keep correctness, throughput, memory safety and MCB quality evidence distinct. Follow the roadmap's paired baseline methodology. Record requested and effective config and cold/warm conditions. Report refusals, unavailable metrics and limitations explicitly. Never claim a model or release is supported before its gates clear. Release/default activation requires explicit review. Main is the shared research/integration base, not a qualified release. Use the existing guarded [engine runbook](docs/QWEN4-ENGINE-V0.1.md) and [active M6 plan](docs/research/QWEN4-M6-UPSTREAM-OPTIMIZATION-PLAN.md). Preserve formal gates and the frozen DwarfStar reference.
