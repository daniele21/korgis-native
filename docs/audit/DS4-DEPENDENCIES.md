# KN-01 — Native source dependency audit (initial)
Reference: antirez/ds4@807d81acad0eef16bf07fd2b15bc2c502b68e5e3. Evidence: pinned Makefile, ds4.h, ds4_ssd.h, ds4_bench.c, ds4_server.c header, recursive source tree, QWEN4_35B.md, METAL.md, SSD_STREAMING.md. This is a source inventory and extraction-boundary map, not a complete call-graph/link proof.

## Observed dependency boundaries

| Area | Source | Current coupling | Safe first step |
|---|---|---|---|
| Public boundary | ds4.h | opaque engine/session; engine options also contain TP, distributed, image and memory placement fields | retain API; separate supported capability contract from implementation |
| Core | ds4.c (4,097,954 bytes) | many model paths in a single translation unit | do not split before symbol/call map and physical baseline |
| GPU | ds4_metal.m (2,579,607 bytes), metal/*.metal, ds4_gpu.h, ds4_metal_device.h | shared dispatch/quantization and hardware-specific kernels | retain exact compiler flags and shader paths; inventory command-buffer lifetime |
| SSD | ds4_ssd.c/.h | parsing, budget/slot planning and memory lock helper; header exposes model target/effective cache | keep; locate actual reads, cache maps and evictions in core/Metal before extraction |
| Qwen | ds4.c, Metal kernels, ds4_qwen4_unicode.inc, conversion tools | Qwen4 35B uses existing Qwen GPU graph; shared Qwen model support must not be blindly removed | whitelist supported artifact at boundary after parity, not delete graph branches |
| Serving | ds4_server.c, ds4_kvstore.c/.h, rax.c | client threads queue jobs; coordinator serializes bounded prefill and batches decode; server includes distributed/TP headers | retain loopback single-session protocol and state/cancellation semantics |
| CLI/bench/eval | ds4_cli.c, ds4_bench.c, ds4_eval.c | share core; bench has frontier logits and CSV | keep original binaries for parity and existing test tooling |
| Optional | ds4_distributed.c, ds4_tp.c, ds4_image.c, ds4_layer_pack.c, ds4_engram.c | Makefile links all in Metal CORE_OBJS | not proven removable; use compile/link dependency proof before deletion |

Metal CORE_OBJS at pin: ds4.o ds4_image.o ds4_distributed.o ds4_tp.o ds4_ssd.o ds4_metal.o ds4_layer_pack.o ds4_engram.o. CLI/server/bench/eval/agent all link this shared core. License notices include LICENSE, licenses/Apache-2.0.txt, third_party/iris/LICENSE and cuda/mmq/VENDOR.md. Keep all notices during import.

## Qwen path and data
Qwen4 35B: 40 trunk layers + MTP, 8 of 256 routed experts, BF16 n-gram rows loaded selectively by default. Q4_K artifact retains non-routed weights at original precision. SSD mode uses bounded expert cache; effective budget can differ from requested; avoid evicting always-hot weights. Do not assume V4.1 Metal next-layer speculative lookahead applies to Qwen: the upstream SSD guide describes it for V4.1 specifically.

## Concrete dependency-proof follow-up
Once source is imported, generate include/symbol map from actual compile commands (clang dependency files, nm undefined/defined symbols, preprocessor conditions) and enumerate Qwen dispatch/loader/model identification, cache fill, n-gram read, session sync/eval and Metal buffer lifetime call sites. Record precise source locations and shared branches, and verify every proposed removal with link tests. Keep CPU reference. KN-01 remains REVIEW until this expanded map is integrated; no deletions authorized by this audit.
