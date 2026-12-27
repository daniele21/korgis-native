# KN-28 · Qwen3.8 27B quick discovery

This is a screening tool for external servers on Apple Silicon. It changes no
DS4 weights, engine code or serving defaults. An observation worth repeating
is a gain of at least 25% on both short cases, a workload-specific improvement,
or a material reduction in memory or replay latency. Results are exploratory.

## First run

Use an idle Mac, native arm64 Python 3.9+ and a recent Metal llama-server.
Stop other inference jobs normally. Use the repository root in each terminal.
The runner only uses local files. The plan reads headers and checks CLI help
without starting inference. A ready entry still needs a successful runtime probe.

```bash
D="$HOME/Personal/korgis-native-results/dense-$(date +%Y%m%d-%H%M%S)"
python3 scripts/run-dense-discovery.py --plan &&
caffeinate -i python3 scripts/run-dense-discovery.py --out "$D"
```

The runner finds `Qwen3.8-27B-UD-Q4_K_M.gguf` in
`~/Personal/korgis-dense` or the LM Studio models directory. For llama-server
the order is an explicit override, the KN cross-runtime build in
`~/Personal/korgis-native-results/cross-runtime-build/llama.cpp/build/bin`,
PATH, LM Studio backends and Homebrew. Inspect the printed paths.
Use `--llama-server /path/to/llama-server` or `LLAMA_SERVER_BIN` to select
a particular build. Keep the same overrides on resume. Other path options are
`--q4`, `--q3`, `--mtp`, `--dflash`, `--splash` and `--splash-draft`.
Use a fresh output directory to change a completed comparison.

To select a subset append e.g. `--only ngram,mtp,dflash`. Baseline is always
included. Each arm gets a fresh server on an ephemeral loopback port and one
unscored eight-token warmup. The screen uses temperature zero, thinking off,
one slot, a 10240-token context, the same synthetic user messages and no
concurrent inference. Q4 is the default target. Long prompts are calibrated
with the baseline tokenizer. Record actual counts instead of assuming exact lengths.

| Arm | Change | Measurements |
|---|---|---|
| baseline | llama.cpp, FP16 KV, speculation off | Python, Italian, long |
| ngram | ngram-simple | Python, Italian |
| mtp | local Q4_0 MTP draft, up to 2 | Python, Italian |
| dflash | local DFlash-2 GGUF, up to 7 | Python, Italian |
| splash | local Splash with its own BF16 draft directory | Python, Italian |
| q3 | UD-Q3_K_XL, speculation off | Python, Italian |
| kv8 | K and V in Q8_0 | Python, Italian, long |
| prefix | prompt caching enabled | long, identical replay |

A full screen has 18 measured requests. Short prompts target about 512 tokens.
Long probes target 8192. Output is capped at 128 tokens, or 32 for prefix.
Compare the two long decode rows for KV impact and the prefix pair for TTFT.
A fresh server does not imply a cold OS file cache.

## Optional inputs

Only run downloads for missing inputs you want to test, outside a timed run.
The following commands use uv and the public Hugging Face CLI. Use the same
asset directory for every run. Do not replace files while a run is in progress.

```bash
A="$HOME/Personal/korgis-dense"
mkdir -p "$A"
uvx --from huggingface_hub hf download unsloth/Qwen3.8-27B-GGUF \
  MTP/mtp-Qwen3.8-27B-Q4_0.gguf --local-dir "$A"
uvx --from huggingface_hub hf download incoai/Qwen3.8-27B-DFlash2-GGUF \
  Qwen3.8-27B-DFlash2-Q4_K_M.gguf --local-dir "$A"
```

For Splash, use its CLI and the separate BF16 draft. The GGUF draft above
only serves the llama.cpp arm. Review the [upstream instructions](https://github.com/incoai/splash).

```bash
brew install incoai/tap/splash
uvx --from huggingface_hub hf download incoai/Qwen3.8-27B-DFlash2 \
  --local-dir "$HOME/Personal/korgis-dense/Qwen3.8-27B-DFlash2"
```

The optional Q3 comparison requires another large model file.

```bash
uvx --from huggingface_hub hf download unsloth/Qwen3.8-27B-GGUF \
  Qwen3.8-27B-UD-Q3_K_XL.gguf --local-dir "$HOME/Personal/korgis-dense"
```

## Control and evidence

Use the same D printed by the run, including in another terminal. Each line
below is an independent action. Ctrl+C in watch exits the monitor only.

```bash
python3 scripts/run-dense-discovery.py --out "$D" --watch
python3 scripts/run-dense-discovery.py --out "$D" --status
python3 scripts/run-dense-discovery.py --out "$D" --stop
python3 scripts/run-dense-discovery.py --out "$D" --resume
```

Resume preserves completed arms, retains prior attempts in history and repeats
incomplete arms from warmup. Use it after fixing the reported blocker. It checks
revision, runner, platform, binary hash, file metadata and GGUF header hashes.
This avoids a full model read. Verify full weight hashes before qualification.
The shared KN lock and busy checks exclude common competing processes. The
operator still needs to reserve the Mac across other tools and repositories.
Non-normal pressure, unreadable host metrics and swap growth over 64 MiB from
session start stop the campaign. Only run-owned server groups are terminated.

- `summary.txt` updates after each stage. The ratio is the median of matched
  short-case client decode ratios. The confirm label requires both to clear
  1.25x. Different token counts or short outputs suppress the combined ratio.
  Inspect individual rows and output differences before promoting any finding.
- `report.json` includes the revision, commands, actual counts, timing data,
  output previews and hashes, finish reasons and health samples summarized per
  arm. Client decode uses (tokens - 1) divided by first-to-last content span.
  Chunked streaming can bias the estimate. Use wall time and server rates too.
  PP comes from server counters. Missing values remain unknown.
- The memory column measures the largest observed RSS of a single process in
  the server group, sampled roughly twice a second. It excludes other processes
  and can miss peaks. It cannot measure physical Metal allocations.
- `draft unverified` means at least one request lacks positive draft evidence.
  It can indicate zero proposals, absent counters or an unsupported backend.
  Keep measured runtime performance separate from attribution to speculation.
  A logged mean accepted length includes the target token. The runner subtracts
  one to report draft tokens per cycle. Prefix reuse requires a positive cache
  count. Splash controls its template, internal precision and cache policy.
  Treat that row as a whole-runtime comparison.
- A length finish is expected. The runner rejects broken streams, empty text
  and unexpected reasoning. It does not evaluate answer quality. Inspect the
  preview and verify finalists in MCB with full completions.
- Each attempt has a separate local server log. Review results before sharing
  as they include local paths. Exit 0 allows optional skips, 1 indicates a stop
  or setup error and 2 can indicate a failed optional arm or invalid CLI.

## Model-free regression checks

```bash
python3 -m unittest discover -s tests -p test_dense_discovery.py -v
```

The fixtures launch a local HTTP subprocess. They exercise accounting, refusal
and resume behavior without loading weights or validating Metal performance.
