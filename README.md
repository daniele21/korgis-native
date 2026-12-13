# Korgis Native

**Local inference. Built for Apple Silicon.**

A planned low-level, Metal-first inference engine for selected local AI models, derived from [DwarfStar (DS4)](https://github.com/antirez/ds4). The first target is Qwen4-35B-A3B on a 32 GiB Apple Silicon Mac, using the existing Antirez routed Q4_K/BF16 GGUF.

**Status: physical M6 research in progress; not release-qualified.** Qwen4 teacher-forced inference demonstrated at ~20 tok/s in the normal regime. Isolated cache, scheduling and kernel experiments have physical evidence; conclusive end-to-end speedup vs unmodified DwarfStar and general quality qualification remain open. No production default promotion.

## Mission

Own the native execution path: model graphs, Metal kernels, tensor residency, SSD-backed weights, caching, scheduling and measurable efficiency. Prefer a small set of deliberately selected models to universal GGUF compatibility. Korgis Native must run independently of [Korgis](https://github.com/daniele21/korgis), which remains the control plane. Reuse upstream code before optimizing; preserve correctness and establish measured improvements before claiming them.

## Qwen4 engine v0.1 integration candidate

See [build and serve instructions](docs/QWEN4-ENGINE-V0.1.md). Static 2 GiB integration profile; source materialization and physical qualification pending. No main/default promotion.

## Start here

- [Documentation index](docs/INDEX.md) — start here
- [Current project status](docs/STATUS.md)
- [Research evidence register](docs/research/EVIDENCE-REGISTER.md)
- [Active P0 campaigns](docs/research/P0-QUALIFICATION.md)

- [Technical roadmap and decision gates](docs/ROADMAP.md)
- [Live execution board and dependency graph](docs/EXECUTION.md)
- [Contributor/agent operating rules](AGENTS.md)

## Upstream reference

[Original DS4 README](docs/upstream/DS4-README.md). Frozen native source is retained for baseline comparison; research builds are generated in isolated directories.

## Provenance

Planned initial source: [DS4 commit 807d81a](https://github.com/antirez/ds4/tree/807d81acad0eef16bf07fd2b15bc2c502b68e5e3). Verify it against the working local build before importing. DS4 is MIT-licensed and credits GGML and DeepSeek; retain the complete original license, notices and history, and review bundled component and model licenses separately. No weights or local private paths belong in Git.

The initial goal is parity with an unchanged upstream baseline, not an unmeasured speedup.
