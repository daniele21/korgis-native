# Qwen4 Quick Discovery on Mac mini M6

KN-17/19/22 · Exploratory local screen. Compare Smart4 with Hybrid4 at
equal direct bytes, then measure its gap to Hybrid8. Keep the 701-slot
static cache, four utility workers, chunk 128, context 4096, greedy HTTP,
MTP enabled and thinking disabled. No changes to the frozen reference or
default layer policy.

## Run on a quiet M6 with 32 GiB

Stop other inference jobs. Use the existing Qwen4 routed Q4_K / BF16 GGUF,
an arm64 terminal, Git, Python 3 and the Apple build tools. Keep port 18195
free. The build uses only the native server. It takes a fresh Git archive
and compiles locally. There are no upstream downloads in the runner.

```bash
(
  set -e
  cd "$HOME/Personal/korgis-native"
  git fetch origin experiment/qwen4-quick-discovery
  D="$HOME/Personal/korgis-native-results/quick-$(date +%Y%m%d-%H%M%S)"
  mkdir -p "$HOME/Personal/korgis-native-results"
  mkdir "$D"
  git worktree add --detach "$D/work" FETCH_HEAD
  cd "$D/work"
  echo "$D"
  caffeinate -i python3 -u scripts/run-qwen4-quick-discovery.py --out "$D/run"
)
```

The runner starts its 1,500 s monotonic budget before preflight, build,
GGUF verification, calibration and measurements. Git checkout precedes
the timer. The supervisor reserves the last eight seconds for stopping
its own worker group and saving the report. An interrupted or timed-out
campaign keeps per-request checkpoints and produces no ranking.
Exit codes include 124 for timeout and 130 for interruption.

For a separate read-only monitor in another terminal, run after startup.

```bash
D=$(ls -dt "$HOME/Personal/korgis-native-results"/quick-20* | head -n 1)
python3 "$D/work/scripts/run-qwen4-quick-discovery.py" --out "$D/run" --watch
```

The monitor reads the selected campaign every two seconds. Ctrl-C in the
monitor stops only the monitor. Ctrl-C in the launch terminal interrupts the
campaign. The monitor displays the last sampled memory values. See
`run/build.log` while compiling, `run/report.json` for local diagnostics and
`run/summary.md` plus `run/summary.json` for the shareable results.
Each invocation requires a new output directory. Optional flags include
`--cases coding`, `--cases json`, `--coding-tokens 256`, `--json-tokens 128`,
`--port 18195` and `--model /path/to/identical.gguf`.

## Protocol

1. Check host, exclusive lock, model hash with F_NOCACHE, source manifest,
   executable digest, cache plan, actual worker pool, MTP and Metal.
   Pressure must remain 1. Stop if swap grows by more than 64 MiB from
   pre-build baseline. Wired memory is sampled system-wide every ~2 s while
   guards run. It overlaps with process RSS. Neither equals direct bytes.
2. Run static2 on two held-out prompts of up to 96 tokens each. Rank L0–39
   by cumulative streamed decode (wall minus entry sync) per call, including
   warmup, breaking ties by ascending ID. This is a CPU timing proxy including
   lookup and staging. L40 stays streamed. Freeze the four IDs before evaluation.
3. Execute Hybrid4, Smart4, Hybrid8 and the reverse order, each in a new
   process with an eight-token warmup, no page-cache purge. The first and last
   use prefix placement. Smart4 passes four unique trunk IDs through
   `DS4_KN_QWEN4_DIRECT_IDS` alongside `--ssd-streaming-full-layers 4`.
   Confirm the mask at startup and the streamed layer set at shutdown.
4. Default measurements are six pairs of code (256 tokens) and JSON (128)
   for 12 requests, up to 2,304 measured tokens. Warmups and calibration
   are additional. Require equal output hashes, input counts, cache counts,
   finish reasons and output lengths per workload. Require complete
   schema-valid JSON. Capped code measures decode only.
5. Review both paired ratios. A Smart4 median within 5% of or faster than
   Hybrid8 on both workloads merits confirmation. A gain of at least 10%
   over Hybrid4 is a second signal. Review spread and conflicts before any
   follow-up. If calibration selected the prefix, interpret as A/A. Two rounds
   do not qualify a release, memory capacity or application correctness.

## Offline evidence

```bash
python3 tests/test_qwen4_quick_discovery.py -v
python3 tests/test_qwen4_cross_runtime.py -v
python3 scripts/qwen4_engine.py self-test
python3 scripts/run-qwen4-mtp-http-local.py --self-test
```

Linux checks passed for the C selection fixture, complete SSE matrix with
simulated servers, memory refusal retaining partial results, missing costs,
parity and byte mismatch rejection, timeout including a TERM-resistant child,
and existing cross-runtime controls. The Mac build and measurements remain open.

## First M6 run (2026-12-27, `d8013fd`, exploratory)

`complete_review_required`, 12/12 requests in 205.9 s including build,
pressure 1 in every arm. Host was not quiet (browser, IDE and language
server open; system swap ~4.6 GiB before start). Output hashes, lengths and
input counts identical across Hybrid4, Smart4 and Hybrid8; JSON complete and
valid. Peak system wired: Hybrid4/Smart4 11.2–11.3 GiB, Hybrid8 12.8 GiB.

Calibration (two 96-token prompts, static2, MTP on) selected **L0, L13,
L18, L39**. Per-cycle `rest` costs were flat: top ten layers 1.87–1.46 ms.

| Case | Hybrid4 | Smart4 | Hybrid8 | Smart4 vs 4 (R1 / R2) | Smart4 vs 8 (R1 / R2) |
|---|---:|---:|---:|---|---|
| code 256 | 18.81 / 18.18 | 17.87 / 15.34 | 20.69 / 23.07 | −5.0% / −15.6% | −13.6% / −33.5% |
| JSON 128 | 18.86 / 17.26 | 21.04 / 19.11 | 20.30 / 21.06 | +11.6% / +10.8% | +3.6% / −9.2% |

Layer cost logs explain the split. With Smart4 the total streamed `rest`
per verify cycle stayed equal to Hybrid4 (34.26 vs 34.24 ms in round 1):
once L13/L18/L39 became direct, L1–L3 rose to the top of the cost list.
Hybrid8 lowered it to 28.7 ms. The streamed cost is mostly a fixed
per-layer overhead (entry drain, router readback, encode, about 1 ms per
layer per cycle) with only a small miss-dependent part, so *how many* layers
stream matters much more than *which*.

**Decision (pre-registered thresholds).** Coding −10.3% vs Hybrid4 → red;
JSON +11.2% vs Hybrid4 is not supported by the cost mechanism and coding
contradicts it. Do not pursue cost-ranked layer selection further. Next:
reduce the fixed per-layer streamed overhead (drain/readback/encode) so
that every streamed layer gets cheaper, then revisit the memory/speed curve.

## Repeat run (2026-12-27, `403f12b`, same code, same non-quiet host)

`complete_review_required`, 12/12 requests in 200.5 s, pressure 1, identical
text. Calibration selected **L0, L13, L14, L18** (first run: L0, L13, L18,
L39); top eight costs 1.67–1.33 ms, so the ranking is not stable.

| Case | Hybrid4 | Smart4 | Hybrid8 | Smart4 vs 4 (R1 / R2) |
|---|---:|---:|---:|---|
| code 256 | 18.24 | 17.91 | 21.56 | +7.3% / −10.6% |
| JSON 128 | 19.41 | 17.56 | 20.66 | −3.9% / −15.3% |

The first run's JSON gain did not reproduce. Across both runs Hybrid8 is
best and Smart4 is not better than Hybrid4. Decision confirmed: stop
cost-ranked selection; reduce the fixed per-layer streamed overhead next.
