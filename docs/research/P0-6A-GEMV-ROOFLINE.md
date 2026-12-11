# P0-5 physical results and P0-6A — real-weight GEMV roofline

## Reviewed P0-5 evidence (2026-12-11)
Archive p0-5-suite-20261211-172130.zip; runner commit 024a6d19797f189ca344c5b93a245025ab4dc64c. 4/4 bitwise canaries, 8/8 full benchmarks; max swap growth 6.625 MiB. Four full profiled runs contain 793520 encoder records, attributed duration fraction 1.0; matched observed wait union fractions above .99999997 (rounded to 100%, not total GPU coverage).

| Capacity | Control tok/s | Profiled tok/s | Paired median ratio |
|---|---|---|---|
| 2 GiB | 20.36, 20.54 | 9.75, 9.33 | .4665579 |
| 8 GiB | 18.60, 20.28 | 19.36, 19.39 | .9984873 |

2 GiB profiler runs coincide with E-core placement and slow regime; no causal claim. Keep all pairs; 8 GiB fast profiles form a diagnostic hotspot ranking, not native per-kernel timings. Mean raw duration sum 38.72646 ms/token; Multi GEMV 26.18389 ms/token (67.61%), MoE Mid 4.24475, HC Gate Mix 3.26105, MoE Down 2.32868. GDN QKV/Z 9.79796, GDN Out projection 3.65064, output stage 6.52791. GDN front, scan, out norm together ~.76 ms; direct optimization priority lower. P0-5 encoder boundary and callback overhead, no measured DRAM or occupancy.

## P0-6A design
Runner scripts/run-m6-p0-6a.py. Reuse pinned standalone multi-GEMV export (Wave 5C extraction), real GGUF slices loaded read-only from the exact previous model path; no weight files copied into results. Inspect directory and match packed QKV/Z and HC down views to pinned qwen4_bind_pair; require 30 GDN, 10 attention and 40 HC trunk layers, output head 248320 rows. Validate actual format, row size, bounds and homogeneity; refuse unsupported shape/type. BF16/F16/F32/Q4_K only. Actual type and bytes to be determined physically, not guessed from kernel name.

Eight cohorts: GDN QKV, Z, Out; attention Q and Out (single projection only, no mixed K/V/indexer multi-output); HC attention and FFN down; output head. Each process allocates at most 2 GiB of weight payload plus small activation/output buffers; all selected real layer matrices when budget permits, otherwise deterministic subset. No simultaneous GPU campaigns. Existing quiet-host lock, pressure/swap guards and timeout. Real weights, synthetic activation. Before measurement every matrix must pass repeat bitwise full output, independent double-accumulated CPU dot at 16 sampled rows, and modular sum of all words for the read-reference kernel. No model quality claim.

Compare original T1 GEMV (8 output rows per group, 128 threads) with a read-only vectorized full-footprint reference with small SIMD checksum output. Both arms explicit warmup, paired AB/BA four rounds, same matrix rotation and repetition count. Single dispatch, repeated same matrix, four distinct matrices and full selected pool where distinct; unique output head has one matrix only. Cache residency not measured or forced. CB duration includes dispatch overhead; report host wall separately. Logical GB/s = stored weight bytes / time; logical GFLOP/s = 2KN / time. These are empirical reference rates, not physical bandwidth or a true roofline ceiling. Compare rates as hypothesis generation; do not infer ALU utilization from the ratio. No tuning variant or quantization in this campaign. Next P0-6B design candidate based on measured output head type and gap to read reference; GDN projection specialization follows. Synchronization audit remains separate.

## Run
```bash
cd "$HOME/Personal/korgis-native"
git switch experiment/phase-aware-expert-cache
git pull --ff-only
bash scripts/run-m6-p0-6a-suite.sh
```
One timestamped ZIP on normal completion or managed failure. Includes tensor-inventory.json, per-group config/result/native logs/host samples, summary, build and self-test logs; excludes model payloads and executables. Native compilation, self-tests and physical qualification pending; no default/main change or new speedup asserted.
