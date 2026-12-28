# Documentation index

Updated 2026-12-28. This index is the entry point; the technical roadmap and execution board remain canonical for scope and formal gates.

| Document | Purpose |
|---|---|
| [Qwen3.8 dense discovery](research/QWEN38-DENSE-DISCOVERY.md) | KN-28 quick local comparison of external backends, drafts, quantization and cache policies |
| [M6 ranked experiments](research/QWEN4-M6-UPSTREAM-OPTIMIZATION-PLAN.md#6-m6-priorities-after-integration) | Integrated features, cross-runtime ideas, cost, evidence and decision criteria |
| [M6 upstream optimization plan (2026-12-26)](research/QWEN4-M6-UPSTREAM-OPTIMIZATION-PLAN.md) | Current priorities, upstream candidates, research design and gates |
| [Current status](STATUS.md) | Objective, actual performance, qualification and limitations |
| [Evidence register](research/EVIDENCE-REGISTER.md) | Findings by subsystem, measured outcomes, negative results, provenance |
| [Physical P0 results](research/2026-12-11-p0-physical-results.md) | Reviewed matched P0 results and 2–12 GiB capacity sweep |
| [Same-weight consolidation](research/2026-12-11-same-weight-consolidation.md) | Selected research configurations, physical P0-6A results and dashboard |
| [P0-6A GEMV roofline](research/P0-6A-GEMV-ROOFLINE.md) | Reviewed P0-5 hotspots and real-weight bandwidth reference |
| [P0-5 operator profile](research/P0-5-OPERATOR-PROFILE.md) | Producer-attributed Metal encoder diagnostics and review gates |
| [P0 campaign](research/P0-QUALIFICATION.md) | Historical experiments, reproducible commands, decision gates |
| [Technical roadmap](ROADMAP.md) | Scope, architecture, release criteria |
| [Execution board](EXECUTION.md) | Formal dependency and gate status; active exploratory lanes |
| [Benchmark protocol](BENCHMARK-PROTOCOL.md) | Measurement and parity methodology |
| [Runner design](RUNNER-DESIGN.md) | Exclusive physical execution |
| [Dependency audit](audit/DS4-DEPENDENCIES.md) | Source boundaries |
| [Historical execution checkpoints](EXECUTION-HISTORY.md) | Preserved chronological checkpoint log |

## Research by topic

- [Maximum vs llama.cpp on M6, 28 December 2026](research/2026-12-28-maximum-vs-llama-cpp-m6.md) · HTTP default, two mirrored rounds and 16 measurements.
- [Graph and hardware evidence, Wave 4](research/2026-12-10-wave4bc-graph-resource-evidence.md)
- [Resource profiling, hardware/graph design](research/2026-12-10-hardware-aware-graph-profiler.md)
- [Regime, HC and MoE experiments, Wave 5](research/2026-12-10-wave5d-regime-hc-moe.md)
- [Kernel and worker policy screening, Wave 6](research/2026-12-10-wave6-m6-policy-qualification.md)
- [Recount and scheduling, Wave 7](research/2026-12-11-wave7-recount-scheduling.md)
- [Phase pool and GPU correlation, Wave 8](research/2026-12-11-wave8-phase-pool-gpu.md)
- [Causality and recovery, Wave 9](research/2026-12-11-wave9-regime-recovery.md)

For each new experiment record its source/binary identity, configuration, workload, parity, raw evidence location, paired outcome and review decision. Keep private raw logs out of Git. Do not equate protocol implementation, canary parity, microbenchmark gains, whole-model gains, or release acceptance.

- [Qwen4 HTTP capability research](research/QWEN4-HTTP-CAPABILITY.md) — guarded static-cache serving candidate; phase-D HTTP lifecycle pending.

- [Qwen4 engine v0.1 integration](QWEN4-ENGINE-V0.1.md) — selected static profile, one-time source materialization, reusable build, qualification gates.

- [Qwen4 phase-aware native execution](research/QWEN4-NATIVE-PHASE-POLICY.md) — opt-in engine-lifetime cold grow, independent of HTTP.

- [Persistent HTTP engine](research/QWEN4-PERSISTENT-ENGINE.md) — strict bidirectional cache-policy confirmation and limits.
- [Silicon Core brand kit](../brand/README.md) — visual identity and evidence figures.
