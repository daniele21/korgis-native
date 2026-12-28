# Qwen4 engine v0.1 — integration candidate

KN-06/08/13/14/15/17/22. Base `437dc200dacfd4883db70c0dcede6f956f193f84`. Maximum is the HTTP research default. [M6 comparison with llama.cpp](research/2026-12-28-maximum-vs-llama-cpp-m6.md). The materialized candidate and subsequent experimental policy are consolidated on main. Preserve reference and research branches.

## Selected runtime
- Same 61.70 GiB Qwen4 GGUF, Metal on Mac18,5 / 32 GiB. Static2 control has MTP disabled.
- Streaming profiles only: ordered resident bitmap, four persistent Utility workers, chunk 128, static 2 GiB cache including staging (701 experts).
- The default HTTP launcher selects placement once at startup. CLI and bench remain Static2. Engine-lifetime cold-grow is an explicit research-only opt-in in the current profile; no populated shrink. Safe per-request shrink/retention is a separate task.
- No MoE Down/GDN candidate, no new quantization, no controller, no cache 4–12 GiB default.
- Source is materialized once, then committed; builds archive that committed source. Serving consumes a prebuilt, hash-checked binary and never applies patches.

## HTTP placement and validation

The HTTP default is `maximum`: Metal, resident mapped weights without explicit
expert streaming, MTP exact sampling, MTP prefill off, chunk 128, context 4096.
Use --ctx 8192 explicitly for longer prompts. No automatic downgrade.
Warnings and existing swap do not block maximum. During each live server one
transient critical episode is observed for up to 10 seconds, with a 1 GiB
swap growth limit during that episode. A repeat, a sustained critical level,
unknown readings or critical pressure before launch stop the run. The OS may
terminate the process earlier. Native admission remains active.

Compare the two resident engines with the same observation policy.
Use a fresh build directory and the inventoried model.

```bash
python3 scripts/run-qwen4-cross-runtime.py prepare --llama-server "$LLAMA_SERVER" --build-dir "$KN_BUILD"
python3 scripts/run-qwen4-cross-runtime.py screen --maximum --rounds 2 --build-dir "$KN_BUILD" --model "$KN_MODEL" --out "$KN_OUT"
```

This compares llama_on and native_on in mirrored order. Inspect summary.md
and summary.json for completion, medians, cache counts and actual MTP activity.
Only --maximum changes the cross-runtime policy. CLI and bench stay unchanged.

### Optional streaming profiles

Choose `--profile auto` to select among streaming profiles. After artifact verification,
estimate available bytes from vm_stat as free plus the smaller of inactive
and file-backed pages. This is a heuristic, not a reservation. The page
categories can include anonymous memory. Native admission remains authoritative.

| Profile | Direct layers | MTP | Auto threshold at 4096 / 8192 |
|---|---:|---|---|
| performance | 8 | exact sampling, prefill off | 15 / 16 GiB |
| balanced | 4 | exact sampling, prefill off | 13 / 14 GiB |
| memory | 0 | off | otherwise |

Thresholds are provisional. The prior Hybrid screen used context 4096.
Auto chooses memory for existing swap, missing estimates, cold-grow or
research warning override. Explicit hybrid requires strict static policy.
An explicit profile bypasses the estimate only. A strict guard breach or
rejected placement stops the process. There is no live resizing or retry.
See selection and placement_audit in manifest.json. The top-level profile
is the underlying Static2 build identity.

On an exclusive M6 with KN_MODEL and a fresh KN_OUT outside the checkout:

```bash
python3 scripts/validate-qwen4-auto.py --model "$KN_MODEL" --out "$KN_OUT" --quiet-host
```

The 1500 second deadline includes the clean build and two launches on ports
18281 and 18282, first memory then auto. Each gets the same three greedy requests.
Inspect report.json and each arm's manifest.json, requests.json, server.log
and host-samples.json. pass_hybrid requires equal token counts and visible
text hashes, native placement and worker audits and MTP cycle evidence.
pass_static_only checks the conservative path alone. This is a startup
screen, not a paired speed, long-context or quality qualification.

## Operator steps
The source materialization was committed at `3503e37418943afd360a7971e22c88c0735f27ed` by [one-shot publication](https://github.com/daniele21/korgis-native/actions/runs/49096048908), after offline validation [49095282054](https://github.com/daniele21/korgis-native/actions/runs/49095282054). No runtime patching or prepare is required. The first M6 validation [49095473235](https://github.com/daniele21/local-runner-infra/actions/runs/49095473235) stopped before materialization because ds4-server was already active. Never stop another process to obtain a benchmark slot.

```bash
cd "$HOME/Personal/korgis-native"
git fetch origin
git switch main
git pull --ff-only
python3 scripts/qwen4_engine.py self-test
```

```bash
KN_BUILD="$HOME/Personal/korgis-native-results/engine-v01-$(date +%Y%m%d-%H%M%S)"
python3 scripts/qwen4_engine.py build --out "$KN_BUILD"
python3 scripts/serve-qwen4.py --self-test
python3 scripts/serve-qwen4.py --build-dir "$KN_BUILD" --model "$KN_MODEL" \
  --out "$HOME/Personal/korgis-native-results/engine-http-$(date +%Y%m%d-%H%M%S)" \
  --ctx 4096 --quiet-host
```

Set KN_MODEL to the previously inventoried local GGUF. No download. Explicit `--force` is exploratory warning override only, not a qualified profile; critical/unknown pressure still stops. Use the existing MCB endpoint at localhost:8081. The binaries ds4, ds4-server and ds4-bench share native core objects; benchmark and CLI invocation parity still require separate testing. No model-specific graph extraction yet.

## Shared CLI and benchmark smoke
After shutting down the HTTP server, the same built native binaries can be launched with the exact same static profile (guarded, deterministic greedy CLI, teacher-forced benchmark). The prompt file must be local and long enough for the benchmark frontier plus requested generation tokens.

```bash
KN_PROMPT="$HOME/Personal/korgis-native/speed-bench/promessi_sposi.txt"
KN_SHORT="$HOME/Personal/korgis-native-results/engine-smoke-prompt.txt"
printf 'What is 2 + 2? Answer briefly.\n' > "$KN_SHORT"
python3 scripts/qwen4_engine.py run cli --build-dir "$KN_BUILD" --model "$KN_MODEL" \
  --prompt-file "$KN_SHORT" --ctx 4096 --tokens 64 --quiet-host \
  --out "$HOME/Personal/korgis-native-results/engine-cli-$(date +%Y%m%d-%H%M%S)"
python3 scripts/qwen4_engine.py run bench --build-dir "$KN_BUILD" --model "$KN_MODEL" \
  --prompt-file "$KN_PROMPT" --ctx 4096 --frontier 512 --tokens 256 --quiet-host \
  --out "$HOME/Personal/korgis-native-results/engine-bench-$(date +%Y%m%d-%H%M%S)"
```

For CLI use a short prompt file that fits the allocated context, rather than the full benchmark fixture. Build, CLI, benchmark and HTTP share the cooperative repository lock. Operator must still confirm no other repo inference or large build. Run logs may contain prompt/output; keep them private.

## Acceptance and gates
1. Clean materialization, source identity, Mac build/help for all three binaries, retain build manifest.
2. Free-generation reference parity with matched sampling, all thinking modes, repeated requests, context 4096/8192, truncation and cleanup; retain HTTP and worker audit.
3. Exclusive physical comparison versus frozen DS4 and existing static launcher; report TTFT, decode, I/O, memory, slow regime count, every failed run. Forced runs cannot close strict qualification.
4. Phase-D per-request lifecycle: design quiescence and retention/shrink, test repeated requests and exact parity before promotion. No blind patch reuse.
5. Extract model-specific/runtime boundaries incrementally after static baseline, then integrate only after gate review. main is the research integration base; release/default activation remains a separate review.

For new research campaigns, see the [M6 upstream optimization plan](research/QWEN4-M6-UPSTREAM-OPTIMIZATION-PLAN.md). Static2 remains the control; no new MTP or NEON support is implied by these instructions. Retain the exact pre-existing build/manifest if a benchmark is still running.
