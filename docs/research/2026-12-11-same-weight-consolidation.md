# Same-weight research consolidation — 2026-12-11

Decision: no additional quantization. Preserve the existing mixed GGUF (Q4_K routed experts, BF16/F32 dense tensors). Keep the frozen DwarfStar reference and experimental Korgis build distinct. No change to production defaults, model weights, or main branch.

## Research configurations

| Profile | Cache target (prefill → decode) | Worker policy | Purpose |
|---|---|---|---|
| Reference candidate | 1 → 2 GiB | Four persistent Utility workers, ordered bitmap | Scientific control for further exact optimizations |
| Resource candidate | 1 → 4 GiB | Same | Lower logical I/O; no material speedup established |
| Diagnostic | 1 → 8 GiB | Same | Reduced I/O for producer-attributed GPU profiling |

All retain original Multi GEMV, GDN projections and MoE Down; no automatic enablement of the experimental fusion or specialized Down kernels. Prompt chunk 128, fixed 512-token input / 256 teacher-forced decode / 2048 allocated context, MTP disabled. These are bounded research configurations, not a production policy.

P0-1: frozen DS4 mean 17.085 tok/s versus consolidated 20.09333; median paired decode ratio 1.02324868, two slow reference trials (<15 tok/s) vs zero consolidated, six pairs. Combined treatment; no individual-patch attribution. P0-2: 4 GiB paired ratio 1.003929, 6/8/12 GiB regressions, 8/12 identical logical expert reads and evictions. Keep 2 GiB as control. P0-3 static/adaptive and P0-4 small, insufficient to promote.

## P0-6A physical evidence

Archive: p0-6a-suite-20261211-174439.zip, SHA256 b939f9cfbb057cc83615d6bcf592be4090ea41ee37f250e58e303a85776161b1. All eight groups completed, 191 real matrices, 240 GPU measurements, repeated bitwise results, CPU dot checks and checksum pass. Actual projection types all BF16.

| Projection | K × N | Matrices | GEMV logical GB/s | Read reference logical GB/s |
|---|---|---:|---:|---:|
| GDN QKV | 2048 × 8192 | 30 | 155.44 | 158.22 |
| GDN Z | 2048 × 4096 | 30 | 148.57 | 150.60 |
| GDN Out | 4096 × 2048 | 30 | 152.21 | 153.64 |
| Attention Q | 2048 × 8192 | 10 | 152.22 | 148.31 |
| Attention Out | 4096 × 2048 | 10 | 70.18 | 71.02 |
| HC Attention Down | 8192 × 256 | 40 | 80.44 | 76.34 |
| HC FFN Down | 8192 × 256 | 40 | 72.69 | 59.03 |
| Output head | 2048 × 248320 | 1 | 160.27 | 161.73 |

Largest selected rotation per group; output head repeated single matrix. Logical rates, not DRAM counters. Major GDN and output-head projections near the read reference; do not infer a hard physical ceiling. No evidence that more generic BF16 geometry tuning is a high-return lane. No further quantization or compressed weight format is authorized at this stage.

## Next steps

Document and present existing evidence in the experiments repository. Keep future same-weight work bounded: unprofiled combined reference confirmation across prompt/decode lengths; audit synchronization and cache population; investigate process-policy instability. No 25 tok/s claim, no release promotion. Dashboard must distinguish P0 paired native results, earlier waves (different fixtures), and isolated diagnostic timings.

Dashboard branch: https://github.com/daniele21/experiments/tree/feature/qwen4-native-evidence/experiments/local-inference-efficiency/web
