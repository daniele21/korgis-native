# KN-02 — Baseline protocol v1
No physical performance claim. Reference and candidate must use the exact same model SHA-256, tokenized workload, backend, context, effective cache, prefill settings, MTP state and host. Follow ROADMAP acceptance and safety gates.

## Native capability verified in pinned ds4_bench.c
Flags: --metal, -m, --prompt-file or --chat-prompt-file, --ctx-start, --ctx-max, --ctx-alloc, --step-incr, --gen-tokens, --csv, --dump-frontier-logits-dir, --ssd-streaming, --ssd-streaming-cache-experts (count or e.g. 2GB), --prefill-chunk, --teacher-forced-decode. ctx-alloc must exceed ctx-max + gen-tokens. No assumption that bench accepts --mtp; separate CLI/server test after baseline. Bench CSV columns:
ctx_tokens,prefill_tokens,prefill_tps,gen_tokens,gen_tps,gen_first_ms,gen_steady_tokens,gen_steady_tps,kvcache_bytes
gen_first_ms is native first-generation latency, not end-to-end HTTP TTFT. Sequential frontier reuse is different from fresh-session prefill.

## Campaign matrix
Use a deterministic public text fixture with >=1024 tokens (not private chats). Fresh process per case; record actual warm/cold state. Fixed ctx allocation 2048, frontier 128, 512, 1024, generation 64, automatic SSD cache, default prefill chunk, no speculative decode. For each frontier do A/B/A/B/A/B (three repeats, alternate starting order across cases); raw CSV, stderr, logits and external measurements. One frontier per process. Correctness first, then compare median and spread. Warm page cache is not guaranteed cold/warm disk; record measurements. Do not purge global cache. Native command template (not dispatched):
```bash
./ds4-bench --metal -m "$MODEL" --ssd-streaming \
  --prompt-file "$FIXTURE" --ctx-start 512 --ctx-max 512 \
  --ctx-alloc 2048 --gen-tokens 64 --csv "$OUT/native.csv" \
  --dump-frontier-logits-dir "$OUT/logits"
```
Create output directory beforehand. No forcing memory guard. Verify exact --help and available flags on both builds. Ensure prompt token length and recorded frontier agree; reject mismatches. Run only on exclusive physical host after KN-03/04/05/06/07.

Follow-up sequential campaign only after safe smoke: auto vs admitted 1/2/4/8/12 GiB cache, ctx 4096/8192, chunk sweep, MTP separately, measured bottleneck targeted. Do not form an exhaustive Cartesian product. Record refused cases. No resident run if mandatory allocations do not fit. HTTP TTFT measured from request send to first content (separate reasoning if present); stream cancellation and cleanup separate. MCB exact revision, suite, task scores and model profile; a single canary is not complete qualification.

## Results
Use benchmarks/result.schema.json. Record identity, configuration, per-run outcome, metrics and evidence references; missing measurement = null. Native metrics and physical host measurements separate. External supervisor must sample process footprint/host pressure/swap, check preflight admission and stop on elevated pressure, persistent swap growth, unavailable critical counters, timeout or failed cleanup. Do not add process footprint to Metal buffer bytes. No performance pass without actual metrics, matching workload, adequate repeats and correctness.
