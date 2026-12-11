# P0 qualification — 2026-12-11

Scope: KN-08/17/19/22 exploratory lanes. [Current status](../STATUS.md) · [Evidence register](EVIDENCE-REGISTER.md) · [Execution board](../EXECUTION.md).
Runner: [scripts/run-m6-p0.py](../../scripts/run-m6-p0.py). Frozen DS4 bcead18b6733f7a18f88660a659490a7e6e1738c; source identity of qualified Wave 8 required. Same GGUF/fixture, 512 prompt, chunk 128, ctx alloc 2048, 256 teacher-forced tokens, no MTP, same Mac18,5. 16-token reference logits/frontier canaries before each comparison. Host-exclusive lock, normal pressure and 64 MiB swap growth guard, no cache purge or memory-policy override. All pairs retained. No claim of production-ready engine or benchmark gain from implementation alone.

## P0-1 — frozen reference versus consolidated
Hypothesis: phase D + resident bitmap + four explicit Utility workers improves latency, throughput or stability vs unmodified frozen DS4. Rebuild unmodified source from Git archive, not an external publisher executable. Reference uses default workers and static target 2 GiB. Candidate uses 94->701 phase D, same high target, four physical/active Utility workers, default coordinator. No Recount or GPU observer in either arm. Native CSV common metrics, pair ratios, minimum/slow count; estimated first-token wall = prefill duration + first-step time, estimated inference = prefill duration + decode duration (not startup/HTTP). Candidate also has measured phase metrics. Six balanced pairs by default. Combined comparison, not attribution of individual effects. Follow-up ablation of phase D, bitmap and QoS separately is required for attribution. If reference and candidate run in different regimes, report all pairs without post-hoc filtering; baseline cannot provide private cluster telemetry, separately profile if needed.

## P0-2 — capacity
Same Wave 8 candidate, four Utility workers, phase D, 1 GiB prefill target unchanged. Compare target 2 vs 4 GiB first, then 6/8/12 one step at a time only after review. Target includes staging; slots derived from exact 1,769,472 bytes/expert and 905,969,664 bytes staging. Requested slots: 94 (1), 701 (2), 1915 (4), 3128 (6), 4342 (8), 6769 (12). Native effective cache admission authoritative; refuse capped or failed capacity, pressure, swap or mlock. Larger targets need completed immediately smaller campaign via --prior-cache; operator still must review host headroom and improvement. This is not a guarantee of available RAM. Compare hit rate, logical pread bytes, first token, end-to-end, tail and peak footprint. Cache deltas intentionally differ across targets; exact same-budget repeats and total routing lookup count verified. Standard prefill workload fixed. No physical SSD claims.

## P0-3 — MoE Down
Require completed local isolated MoE microbenchmark directory and exact generated shader identity/17-mask parity+speedup gate. Reuse earlier specialization of function constants and threadgroup dimensions, now with same four Utility workers in both arms. Decode phase only, addressed T=1, K512, N2048, routed Q4_K/shared BF16; M6. Static NR2/SG4 vs original; adaptive NR2/SG4 below five active slots and NR4/SG8 otherwise vs original. Confirm actual geometry and both adaptive branches in full runs. Canary may exercise only one. Compare all pairs, then unsampled finalist confirmation. No other kernel change.

## P0-4 — GDN
First bounded graph fusion: combine existing independent BF16 QKV 2048x8192 and Z gate 2048x4096 projections for T=1, non-MTP, decode only. Existing multi-GEMV host dispatch accepts two outputs. Generic upstream multi-output shader would lose the paired-row path, so add exact shape/type branch using the same qwen4_bf16_rows<true> helper and aligned row mapping. Original one-output branch unchanged; no new weight layout, intermediate state, recurrence or arithmetic algorithm. Require 30 paired launches/token and zero in control; abort on mismatch, exact reference hashes. Saves one dispatch per linear layer/token (~30); does not reduce weight bytes. This is an initial dispatch fusion; deeper GDN front/scan/out fusion, bandwidth reduction and layout tuning require separate profiling and parity. It may show little or no speedup; do not claim a GDN-wide speedup.

## Physical commands
Run from the existing checkout. Use separate invocations so an experiment refusal does not block unrelated safe work; if pressure or swap guard trips, stop all physical work until normal conditions return. No sudo or Xcode. No simultaneous GPU campaigns.

```bash
cd "$HOME/Personal/korgis-native"
git switch experiment/phase-aware-expert-cache
git pull --ff-only
python3 scripts/run-m6-p0.py --self-test
KN_ROOT="$HOME/Personal/korgis-native-results"
KN_PREVIOUS="$KN_ROOT/wave3b-20261210-144214"
KN_MOE="$KN_ROOT/m6-operator-moe-20261210-210507"
```

```bash
python3 scripts/run-m6-p0.py --mode baseline --previous "$KN_PREVIOUS" --out "$KN_ROOT/p0-baseline-$(date +%Y%m%d-%H%M%S)" --pairs 6 --quiet-host
python3 scripts/run-m6-p0.py --mode cache --target 4 --previous "$KN_PREVIOUS" --out "$KN_ROOT/p0-cache4-$(date +%Y%m%d-%H%M%S)" --pairs 4 --quiet-host
python3 scripts/run-m6-p0.py --mode down --microbench "$KN_MOE" --previous "$KN_PREVIOUS" --out "$KN_ROOT/p0-down-$(date +%Y%m%d-%H%M%S)" --pairs 4 --quiet-host
python3 scripts/run-m6-p0.py --mode gdn --previous "$KN_PREVIOUS" --out "$KN_ROOT/p0-gdn-$(date +%Y%m%d-%H%M%S)" --pairs 4 --quiet-host
```

Baseline 2 canaries/12 full; cache 2/8; Down 4/16; GDN 2/8. All but baseline sample Recount and observed GPU intervals by default, matched within same build; --unsampled for finalist. No new GPU waits. Native GPU intervals are not occupancy or direct frequency. Recount identifies registered roles, not all thread work. Six-pair finalist and broader workload/quality validation required before promotion. Proposed ~22/25 tok/s milestones are goals, not predictions.

After reviewing successful cache4, use --target 6 --prior-cache "$KN_ROOT/<completed p0-cache4 directory>" with a new out path; same progression 6->8->12. Do not select solely on size or hit rate.

## Evidence export
Keep summary.json, result.json, config.json, native.log, native.csv, build.log, probe.log, probe-build.log, host-samples.json, recount.json, gpu-blocks.json for each run. Include stopped reports. Do not commit raw logs, weights, private prompts, frontier vectors, build dirs, or absolute host paths. Report archive via private conversation.

## State
Implementation published on exploratory branch, commits 11c7422, 4d37130, dd7dbbb. Source anchors and exact BF16 row mapping inspected; cache arithmetic checked offline. Physical campaigns completed on operator Mac; [reviewed P0 results](2026-12-11-p0-physical-results.md) record measured gains and limitations. No formal gate closure or main merge. [P0-5 protocol](P0-5-OPERATOR-PROFILE.md) is the next diagnostic lane.
