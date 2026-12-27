# Qwen4 entry drain overlap

KN-17/19/22 · Exploratory follow-up to [Quick Discovery](QWEN4-QUICK-DISCOVERY.md).
Base `d4cc390591265cf7095f0b20774a88b5e17a5078`. Default overlap is off.

## Hypothesis

The two Smart4 screens did not reproduce a benefit from ranking layers.
The previous entry timer includes real GPU computation, so its entire
duration cannot be treated as wasted time. Test whether some CPU work
can run while the submitted command buffer completes.

For a short streamed row batch (1–3 tokens with a live batch containing work)
the candidate prepares three new zeroed Metal address tables after commit
and before waiting for pending and current commands. For 256 experts this
is 6 KiB of logical table data per eligible invocation. Allocation overhead
and physical residency are separate. All three are local to the invocation.
No routed IDs are read, no expert addresses are installed and no existing
GPU resources are reused before the usual completion checks. Failures still
join pending and owned commands. A split dispatch retains the tables in the
existing transient pool through completion. A full hit may leave the tables
unused. That extra work can make the candidate slower.

## Physical screen protocol

Run only on the free, inventoried M6. Use the same GGUF and prerequisites as
Quick Discovery. No other engines, no pressure override, no cache purge.
The checkout precedes the 25-minute budget. The budget includes native
compilation, digest verification, warmups, measurement and cleanup.

```bash
(
  set -e
  cd "$HOME/Personal/korgis-native"
  git fetch origin experiment/qwen4-drain-overlap
  D="$HOME/Personal/korgis-native-results/drain-$(date +%Y%m%d-%H%M%S)"
  mkdir -p "$HOME/Personal/korgis-native-results"
  mkdir "$D"
  git worktree add --detach "$D/work" FETCH_HEAD
  cd "$D/work"
  git rev-parse HEAD
  echo "$D"
  caffeinate -i python3 -u scripts/run-qwen4-quick-discovery.py --drain-ab --out "$D/run"
)
```

Monitor after the runner starts in a second terminal.

```bash
D=$(ls -dt "$HOME/Personal/korgis-native-results"/drain-20* | head -n 1)
python3 "$D/work/scripts/run-qwen4-quick-discovery.py" --watch --out "$D/run"
```

Both arms use one build, Hybrid4 L0–3, MTP on, 701 expert slots, identical
worker policy and greedy prompts. There is no layer calibration. The runner
launches control, overlap, overlap, control with one warmup per process.
Only the overlap processes receive `DS4_KN_QWEN4_DRAIN_OVERLAP=1`.
Eight measured requests cover code (256 tokens) and JSON (128 tokens).
The monitor reads partial data. Stopped campaigns retain diagnostics and
do not produce a ranking.

## Review

- Check `summary.md` and `summary.json` for both paired gains, TTFT, total
  latency, memory and finish reasons. Capped code is a throughput sample.
  The runner rejects different text, token counts, invalid JSON, pressure
  above 1, swap growth over 64 MiB or missing activation evidence.
- Drain metrics cover the server lifetime including warmup. Wait covers
  pending and owned command completion on eligible calls, including any
  preceding work. Setup is speculative allocation and zeroing time. Both
  are part of entry. Entry, rest and wall are weighted by streamed layer
  calls in the existing short bucket (up to 4 tokens, including MTP).
  Wall equals entry plus rest. Never add wait and setup to wall.
- Inspect consumed/prepared to quantify wasted allocations. A lower wait
  alone is insufficient. Continue only if both workloads gain on paired
  median decode, at least one by 5% or more, streamed wall per call drops
  on both pairs, and parity and memory checks hold. Conflicting rounds
  need confirmation. Two rounds cannot qualify a default.
- If wall does not fall, inspect duplicate selected-ID readback and host
  preparation before attempting more invasive scheduling changes.

## Offline evidence

```bash
python3 tests/test_qwen4_drain.py -v
python3 tests/test_qwen4_quick_discovery.py -v
python3 tests/test_qwen4_cross_runtime.py -v
python3 scripts/qwen4_engine.py self-test
python3 scripts/run-qwen4-mtp-http-local.py --self-test
```

Linux checks passed for 22 tests plus engine and HTTP self-tests. Host
dispatch and completion order use C spies, including preparation, pending
and owned failure cases. Synthetic HTTP servers exercise activation,
pressure stops, output checks and timeout. Isolated Objective-C fragments
were syntax checked with Clang ARC using test declarations. These offline checks alone cannot establish throughput.

## Physical result on the Mac mini M6, 32 GiB

The forced Hybrid4 ABBA run (run2-forced) completed eight requests in
155.4 seconds. All 300 pressure samples were normal with no swapouts.
Mean wait per call fell from 1,477 to 1,467 microseconds, while total
streamed time per call increased from 2,880 to 2,925 microseconds.
Paired decode changes were -0.5% for code and -7.1% for JSON.
This small screen provides no evidence of an end-to-end benefit.
Keep the experiment opt-in and stop this line of tuning.
