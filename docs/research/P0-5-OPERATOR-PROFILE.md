# P0-5 — producer-attributed Metal encoder profiling

Status: physical campaign completed, 4 bitwise canaries and 8 full benchmarks. See [reviewed results and P0-6A](P0-6A-GEMV-ROOFLINE.md). No default changes. [Physical P0 results](2026-12-11-p0-physical-results.md) · [Runner](../../scripts/run-m6-p0-5.py).

## Protocol
- Same frozen DS4 source plus exact qualified P0 cache8 candidate hashes, fixture, 512 prompt/chunk128/ctx2048, 256 teacher-forced tokens, no MTP; 1 GiB prefill, 2 or 8 GiB decode, four Utility workers.
- Same build and Recount/Wave8 completed-CB observer in A and B. B enables upstream Metal encoder stage-boundary timestamps, now decode-only and tagged with producer position, layer and graph stage. A does not enable the encoder observer.
- Four 16-token reference logits/frontier canaries first; two balanced A/B pairs at each capacity by default (eight full runs). Alternate cache order, sequential exclusive host lock. Same prior cache8 workload per capacity. Retain all pairs, no post-hoc slow-run removal. Guard pressure, swap growth and cache budget using existing P0 machinery.
- No new GPU waits in the timed graph. Existing encoder diagnostic splits serial passes and registers completion callbacks; callback drain only at report dump. Timing and execution perturbations must be measured, not assumed negligible.

## Output and review gates
Each B run: encoder-timeline.tsv (B/E upstream rows, S producer tags), operator-profile.json (stage and kernel-group ranking, first dispatch geometry, per-16-token blocks, raw duration and union, per-stage layer coverage, matched observed CB union coverage); all runs: native metrics, Recount, GPU blocks, host samples, exact workloads and source/binary identity. Stop on missing token coverage, invalid encoder timestamps, incomplete callbacks, workload or parity failures. Partial layer coverage and unknown/mixed passes reported, not assigned to a convenient stage. A completed run does not imply full GPU coverage.

Review attribution fraction, stage-layer and observed-CB coverage first; rank only measured groups. Raw encoder shares not exclusive wall shares. The profiler may miss owned command buffers and multiple kernels may share one encoder. No fabricated per-dispatch timings, physical DRAM/SSD traffic, ALU occupancy or saturation. If coverage is poor, improve producer IDs/owned buffer instrumentation before tuning. If overhead is material, use profile for hypotheses only and confirm via isolated kernel and unprofiled full-model comparisons.

## Run
One-command operator wrapper: `bash scripts/run-m6-p0-5-suite.sh` after checkout and pull. Defaults to two pairs per capacity, requires a clean working tree, and creates a single timestamped evidence ZIP on normal completion or handled failure. Equivalent direct runner invocation:
```bash
cd "$HOME/Personal/korgis-native"
git switch experiment/phase-aware-expert-cache
git pull --ff-only
python3 scripts/run-m6-p0-5.py --self-test
KN_ROOT="$HOME/Personal/korgis-native-results"
caffeinate -i python3 -u scripts/run-m6-p0-5.py \
  --previous "$KN_ROOT/wave3b-20261210-144214" \
  --cache8 "$KN_ROOT/p0-cache-sweep-20261211-165945/cache8" \
  --out "$KN_ROOT/p0-5-$(date +%Y%m%d-%H%M%S)" --pairs 2 --quiet-host
```
Export summary, per-run JSON/CSV/log/TSV, build/probe logs; omit binaries, model, source copies and logits. Stop on physical guard refusal. No sudo/Xcode required; existing Metal timestamp support is a prerequisite. P0-6 synchronization audit and P0-7 hotspot-guided fusion remain planned, not implemented.
