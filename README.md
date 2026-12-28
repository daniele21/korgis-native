<p align="center">
  <img src="brand/logo.svg" alt="Korgis Native Silicon Core" width="116" height="116">
</p>

<h1 align="center">Korgis Native</h1>

<p align="center"><strong>Local inference. Built for Apple Silicon.</strong></p>

<p align="center">
  A hardware-aware, Metal-first inference engine exploring how far local AI can go<br>
  when model execution, memory and compute are optimized together.
</p>

<p align="center">
  <code>Apple Silicon</code> · <code>Metal</code> · <code>C / Objective-C</code> · <code>Research prototype</code>
</p>

<p align="center">
  <a href="#why-korgis-native">Why Native?</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#performance-evidence">Benchmarks</a> ·
  <a href="#build-and-reproduce">Reproduce</a> ·
  <a href="docs/INDEX.md">Documentation</a>
</p>

## Qwen4 on M6 · Maximum vs llama.cpp

The Qwen4 HTTP launcher now defaults to **Maximum** (resident Metal, MTP on, 4096 context). With the same GGUF on a 32 GiB Mac mini M6, Korgis Native averaged **35.10 vs 33.64 tok/s** across eight requests per engine (+4.34%). It led in seven of eight comparisons across two mirrored rounds. Outputs differed across engines and three workloads reached their token limits. This measures generation speed only.

[Results and per-request data](docs/research/2026-12-28-maximum-vs-llama-cpp-m6.md) · [Launch and reproduce](docs/QWEN4-ENGINE-V0.1.md)

Use `--profile memory` for Static2, `balanced` or `performance` for hybrid streaming, or `auto` for memory-based selection. CLI and bench retain Static2.

### Earlier comparison with DwarfStar

![Matched physical decode comparison: DwarfStar 17.09 tok/s mean, Korgis Native 20.09 tok/s mean, +2.32% paired median, two slow reference trials versus none in the candidate.](docs/figures/readme-performance.svg)

On a physical **Apple M6 Mac mini with 32 GiB unified memory**, six matched pairs on Qwen4-35B-A3B produced **20.09 vs 17.09 tok/s mean decode throughput** (+17.6%), with a **+2.32% median paired gain**. Two of six reference trials fell below 15 tok/s; none of the six candidate trials did.

This is a fixed, teacher-forced workload using the same mixed Q4_K/BF16/F32 GGUF, not a general speedup or quality claim. The two slow reference trials contribute to the mean difference. The paired median is the more conservative comparison.

> **Project status:** active physical research. Production qualification and Korgis control-plane integration remain open.

[Physical results](docs/research/2026-12-11-p0-physical-results.md) · [Current status](docs/STATUS.md) · [M6 optimization plan](docs/research/QWEN4-M6-UPSTREAM-OPTIMIZATION-PLAN.md) · [Research dashboard source](https://github.com/daniele21/experiments/tree/feature/qwen4-native-evidence/experiments/local-inference-efficiency/web)

## Why Korgis Native?

Running a model locally is not just a question of fitting its weights in memory. It is an execution problem: which tensors must be resident, which experts can be loaded on demand, how the CPU and GPU coordinate work, and where the model graph spends time.

Korgis Native starts from [DwarfStar (DS4)](https://github.com/antirez/ds4), retaining its reference execution path and model artifact. The goal is to investigate hardware-specific optimizations on selected models, rather than build another universal GGUF runtime.

| Project | Question it answers | Responsibility |
| --- | --- | --- |
| [Korgis](https://github.com/daniele21/korgis) | How can applications use local AI? | Serving, APIs, routing, model registry and lifecycle |
| **Korgis Native** | How can local models execute more efficiently? | Model graphs, Metal kernels, tensor residency, memory and scheduling |

Native is independently runnable research. Its integration into Korgis Server is not yet qualified. DwarfStar is the upstream foundation and frozen experimental reference, not a competing product to replace.

## Architecture

![Conceptual research architecture: model execution graph above memory, compute and graph optimization lanes, targeting Apple Silicon CPU, unified memory, GPU and SSD-backed weights.](docs/figures/readme-architecture.svg)

The diagram shows the research responsibilities, not a claim that every planned subsystem is already a separately implemented module.

| Design principle | Research focus |
| --- | --- |
| **Memory-aware** | Distinguish mandatory residency, expert cache, context, staging and storage. Adapt cache allocation to prefill and decode. |
| **Compute-aware** | Study CPU worker policy, CPU/GPU coordination and Metal operator costs on the physical machine. |
| **Graph-aware** | Profile the real model execution path; specialize selected operators only where evidence justifies the change. |
| **Correctness first** | Preserve model semantics and the frozen reference. Require bounded parity before evaluating performance. |

Keep the hot path native in C, Objective-C and Metal; use Python for research tooling. Prefer exact, model-specific changes over broad abstractions or another quantization step.

<details>
<summary>Explore implementation and model boundaries</summary>

- [Technical roadmap](docs/ROADMAP.md)
- [DS4 dependency audit](docs/audit/DS4-DEPENDENCIES.md)
- [Graph and hardware profiling](docs/research/2026-12-10-hardware-aware-graph-profiler.md)
- [Same-weight research configurations](docs/research/2026-12-11-same-weight-consolidation.md)

</details>

## Performance evidence

### Frozen DwarfStar vs consolidated candidate

| Metric | Frozen DS4 | Korgis Native | Observed change |
| --- | ---: | ---: | ---: |
| Mean decode throughput | 17.09 tok/s | 20.09 tok/s | +17.6% |
| Trials below 15 tok/s | 2/6 | 0/6 | 2 fewer |
| Median paired decode ratio | — | — | **+2.32%** |
| Median paired estimated inference time | — | — | −3.01% |

The consolidated candidate combines a phase-aware cache (1 → 2 GiB target, including staging), ordered resident bitmap and four persistent Utility workers. The frozen reference uses its default workers and static 2 GiB target. The combined experiment does not isolate individual-patch contributions.

<details>
<summary>Measurement setup and evidence limits</summary>

| Parameter | Value |
| --- | --- |
| Device | Mac mini, Mac18,5, Apple M6, 32 GiB unified memory |
| Model | Qwen4-35B-A3B, Q4_K routed experts / original BF16-F32 dense tensors |
| Serialized artifact | 61.70 GiB (not resident memory) |
| Prompt / decode | 512 / 256 teacher-forced tokens |
| Prefill chunk / context allocation | 128 / 2048 |
| MTP | Disabled |
| Comparison | Six balanced pairs; two canaries; no GPU or Recount observer |
| Reference | Frozen DS4 `bcead18b6733f7a18f88660a659490a7e6e1738c` |

Estimated inference time is prefill plus decode duration, not process startup or HTTP latency. All pairs are retained. Bitwise canaries screen bounded changes; they do not prove full model quality or API/session parity.

See [P0 methodology](docs/research/P0-QUALIFICATION.md) and [reviewed physical results](docs/research/2026-12-11-p0-physical-results.md).

</details>

### What we learned

| Experiment | Observation | Research decision |
| --- | --- | --- |
| Expert cache capacity | 4 GiB vs 2 GiB: about 64% fewer logical expert-read bytes; +0.39% paired median decode | Keep as resource-efficiency candidate, not a speedup |
| Larger cache | 8 GiB: about 80% fewer logical reads vs 2 GiB, without a throughput gain; 12 GiB adds no benefit on this fixture | Use 8 GiB for low-I/O diagnostics; retain 2 GiB control |
| Worker scheduling | Slow execution correlated with Efficiency-core placement and longer observed GPU intervals | Investigate process-policy instability; QoS is not affinity |
| MoE Down specialization | ~1.33–1.40× isolated kernel gain; +0.54% paired median decode for static variant | Do not promote on microbenchmark evidence alone |
| GDN projection fusion | +1.21% paired median decode, with regime confounding | Keep experimental; investigate deeper graph costs |
| BF16 projection profiling | 191 real matrices, 240 GPU measurements; major projections near their logical read reference | Prioritize synchronization and graph bottlenecks over generic GEMV tuning |

Across P0-1 through P0-5: **20 bitwise canaries and 76 full physical runs**. P0-6A is a separate isolated GPU experiment. Logical read bytes are not measured SSD transfers, and observed encoder durations are not physical GPU utilization.

[Evidence register](docs/research/EVIDENCE-REGISTER.md) · [P0-6A consolidation](docs/research/2026-12-11-same-weight-consolidation.md)

## Supported scope

| Area | Current research boundary |
| --- | --- |
| Platform | Apple Silicon macOS, Metal-first; physical evidence on M6 |
| Model | Selected Qwen4-35B-A3B artifact; no additional quantization |
| Workload | Fixed native text inference fixtures; single-session target |
| Other models, long context, MTP and general quality | Not qualified |
| Stable server APIs, production defaults, Korgis integration | Open qualification gates |

No cloud fallback, CUDA/ROCm support promise, universal model compatibility or production readiness is implied.

## Build and reproduce

This is a research checkout, not a one-command installer. Model weights and private raw experiment archives are not included. Research builds are generated in isolated directories from a pinned DS4 reference.

Start with main and the existing model-free runner and engine checks:

```bash
git clone https://github.com/daniele21/korgis-native.git
cd korgis-native
python3 scripts/qwen4_engine.py self-test
python3 scripts/run-m6-p0.py --self-test
```

The self-tests check runner logic and source identity; they do not execute or qualify model inference. See the [v0.1 static engine runbook](docs/QWEN4-ENGINE-V0.1.md) for guarded build, CLI and loopback HTTP usage. A physical benchmark requires an Apple Silicon Mac, the exact local model artifact, a matching prior evidence/build directory, and the host preflight described in the protocol.

<details>
<summary>Reproduce the six-pair baseline experiment</summary>

First prepare the required Wave 3B evidence and model identity according to the [P0 protocol](docs/research/P0-QUALIFICATION.md). Run from the checkout, setting the two local paths to actual operator directories:

```bash
export KN_PREVIOUS="/path/to/completed-wave3b-evidence"
export KN_ROOT="/path/to/local-results"

python3 scripts/run-m6-p0.py \
  --mode baseline \
  --previous "$KN_PREVIOUS" \
  --out "$KN_ROOT/p0-baseline-$(date +%Y%m%d-%H%M%S)" \
  --pairs 6 --quiet-host
```

The runner validates source and fixture identity, builds the reference, checks canary parity and measures sequential matched runs. Do not bypass identity, memory-pressure, swap or exclusive-host guards. Retain all runs, including slow or stopped ones.

For cache sweeps, operator experiments and required evidence exports, follow the full [P0 campaign instructions](docs/research/P0-QUALIFICATION.md). For the underlying DS4 build, consult the [upstream README](docs/upstream/DS4-README.md). Full independent reproduction requires the appropriate local prerequisites; the reviewed aggregates are committed, raw operator traces remain private.

</details>

## Roadmap

The [ranked M6 experiments](docs/research/QWEN4-M6-UPSTREAM-OPTIMIZATION-PLAN.md#6-m6-priorities-after-integration) reflect the integrated NEON sampler, opt-in MTP profile and server changes.

1. Establish a strict baseline and verify native MTP counters on a quiet host.
2. Compare MTP off/on over HTTP with cache policy and sampling implementation held constant. Track peak memory and slow decode episodes.
3. Test prefix replay and cancellation. Measure redundant prefill and exposed expert-read waits before choosing the next optimization.
4. Review correctness, quality, API and integration evidence before promoting defaults.

Read the [detailed M6 upstream optimization plan](docs/research/QWEN4-M6-UPSTREAM-OPTIMIZATION-PLAN.md) for candidate commits and PRs, design hypotheses, measurements, safety gates and decision criteria.

These are planned research steps, not delivery commitments or throughput forecasts. The [technical roadmap](docs/ROADMAP.md) and [execution board](docs/EXECUTION.md) remain canonical.

## Documentation and contributing

| Start here | For |
| --- | --- |
| [Documentation index](docs/INDEX.md) | All technical documentation |
| [Current status](docs/STATUS.md) | Established results and open limits |
| [Research evidence register](docs/research/EVIDENCE-REGISTER.md) | Findings, negative results and provenance |
| [M6 optimization plan](docs/research/QWEN4-M6-UPSTREAM-OPTIMIZATION-PLAN.md) | Upstream intake, current priorities, experimental design |
| [P0 protocol](docs/research/P0-QUALIFICATION.md) | Historical reproducible experiments |
| [Static engine runbook](docs/QWEN4-ENGINE-V0.1.md) | Guarded static2 build and serve |
| [Benchmark protocol](docs/BENCHMARK-PROTOCOL.md) | Measurement and parity methodology |
| [Contributor instructions](AGENTS.md) | Branching, host safety and review rules |
| [Brand kit](brand/README.md) | Visual assets and identity |

Contributions should start with a bounded hypothesis and a reference-preserving test. Record exact model/build identity, all paired results and limitations. A negative result that rules out an optimization is useful research.

## Credits and license

Korgis Native is derived from [DwarfStar / DS4](https://github.com/antirez/ds4), by the DS4 authors including Antirez. The original implementation, model-specific work and reference behavior are the foundation for this research. See the [original DS4 README](docs/upstream/DS4-README.md).

The repository retains the upstream [MIT license](LICENSE) and copyright notices for the DS4, ggml and DeepSeek authors. Model weights have separate licensing and are not distributed here. Formal provenance review remains open; see the [source inheritance roadmap](docs/ROADMAP.md#2-source-inheritance-and-reproducibility-m0).

---

<p align="center"><strong>Optimize the execution. Preserve the model. Measure the result.</strong></p>
