# Korgis Native

**Local inference. Built for Apple Silicon.**

A planned low-level, Metal-first inference engine for selected local AI models, derived from [DwarfStar (DS4)](https://github.com/antirez/ds4). The first target is Qwen4-35B-A3B on a 32 GiB Apple Silicon Mac, using the existing Antirez routed Q4_K/BF16 GGUF.

**Status: planning only.** No inference implementation, benchmark result or model-support claim is established by this repository yet.

## Mission

Own the native execution path: model graphs, Metal kernels, tensor residency, SSD-backed weights, caching, scheduling and measurable efficiency. Prefer a small set of deliberately selected models to universal GGUF compatibility. Korgis Native must run independently of [Korgis](https://github.com/daniele21/korgis), which remains the control plane. Reuse upstream code before optimizing; preserve correctness and establish measured improvements before claiming them.

## Start here

- [Technical roadmap and decision gates](docs/ROADMAP.md)
- [Live execution board and dependency graph](docs/EXECUTION.md)
- [Contributor/agent operating rules](AGENTS.md)

## Provenance

Planned initial source: [DS4 commit 807d81a](https://github.com/antirez/ds4/tree/807d81acad0eef16bf07fd2b15bc2c502b68e5e3). Verify it against the working local build before importing. DS4 is MIT-licensed and credits GGML and DeepSeek; retain the complete original license, notices and history, and review bundled component and model licenses separately. No weights or local private paths belong in Git.

The initial goal is parity with an unchanged upstream baseline, not an unmeasured speedup.
