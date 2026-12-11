# Project status — 2026-12-11

## Goal
A native Metal-first engine derived from DwarfStar, initially Qwen4-35B-A3B Q4_K routed / BF16-F32 dense, same GGUF, M6 Mac mini 32 GiB. Improve real inference throughput, latency, memory efficiency and stability while preserving model semantics. Suggested material optimization threshold in roadmap: 10% at target bottleneck or meaningful capacity benefit; no pre-approved absolute tok/s. No new quantization, MTP or second-model claim.

## Current measured envelope
Physical Mac18,5: 2 Super, 4 Performance, 6 Efficiency CPU cores, 12 GPU cores, 32 GiB unified memory; 61.70 GiB serialized artifact (66,253,568,128 bytes). Reference pin bcead18b6733f7a18f88660a659490a7e6e1738c. Default research fixture 512 prompt, chunk 128, ctx allocation 2048, teacher-forced decode 256 or 1024, MTP disabled. Phase cache D: target 1 -> 2 GiB including staging, 94 -> 701 experts; 5.41 GiB statics + 0.40 graph + 0.84 staging + 1.16 cache = 7.81 GiB planned (not free RAM/RSS). Recent RSS ~6.79 GiB. Normal decode ~19.7–20.6 tok/s, slow spontaneous ~11–13. Prefill typically 250–285 tok/s. Four-worker Utility/Initiated six pairs, no slow full runs, Utility 20.005 vs 19.944 tok/s mean.

## What is established
- Phase-aware cache works on native runs; smaller prefill/larger decode cache trade-off observed. Exact end-to-end contribution confounded by regimes.
- Ordered resident bitmap drastically reduces scan work and preserves tested victim/bitwise behavior; end-to-end effect not cleanly isolated.
- Four explicit worker QoS configurations reduce CPU work and have promising stability. Utility passed six-pair noninferiority screening, not production promoted.
- Recount and observed GPU timing allow matched 16-token diagnostics. Coordinator Background reproduces ~12 tok/s; spontaneous event with requested high QoS shows coordinator and workers on Efficiency and longer GPU intervals. Root process policy/trigger remains unknown.
- MoE Down isolated bitwise microbenchmark ~1.33–1.40x; not yet demonstrated model-level speedup. Most BF16 GEMV dispatch tuning and MoE Mid did not show material consistent improvement. HC reuse failed bitwise. GDN structural fusion open.
- Wave 9 recovery cap reductions 9->4 and 9->6 did not restore coordinator placement or sustained >=18 tok/s in two observed candidate events.

## What is not established
No conclusive same-workload end-to-end speedup vs unmodified frozen DwarfStar. No claim that early 8–11 to ~20 tok/s improvement is caused entirely by Korgis. No general quality, API/session/MTP parity, long-context or release qualification. No measured total SoC power, physical SSD byte attribution or GPU occupancy. QoS not physical affinity. No main merge/default activation. Formal KN-06–08/15/17–22 gates still open; exploratory physical research is not closure.

## Next priorities
[P0 campaign](research/P0-QUALIFICATION.md): paired reference vs consolidated candidate; capacity sweep; native MoE Down specialization; GDN projection fusion. Stop spending the whole lane on scheduling; retain role/GPU telemetry in controlled comparisons and investigate task policy separately. Proposed milestones 22 then 25 tok/s against ~20 fast regime, 30 aspirational only. The first target is evidence, not a speed claim.

[Evidence register](research/EVIDENCE-REGISTER.md) · [Index](INDEX.md) · [Formal execution board](EXECUTION.md)
