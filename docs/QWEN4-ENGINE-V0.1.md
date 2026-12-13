# Qwen4 engine v0.1 — integration candidate

KN-06/08/13/14/15/17/22. Base `437dc200dacfd4883db70c0dcede6f956f193f84`. No production default or release promotion. Preserve research branches and main.

## Selected runtime
- Same 61.70 GiB Qwen4 GGUF, Metal on Mac18,5 / 32 GiB, no MTP.
- Ordered resident bitmap, four persistent Utility workers, chunk 128, static 2 GiB cache including staging (701 experts).
- Static serving is deliberately not the phase-D benchmark: phase D remains restricted to its original one-frontier benchmark. Safe per-request shrink/retention is a separate task.
- No MoE Down/GDN candidate, no new quantization, no controller, no cache 4–12 GiB default.
- Source is materialized once, then committed; builds archive that committed source. Serving consumes a prebuilt, hash-checked binary and never applies patches.

## Operator steps
Run from the existing repository. The direct-source materialization commit is pending; the helper verifies frozen source and exact experimental patch before writing five tracked files. Review diff and commit before building.

```bash
cd "$HOME/Personal/korgis-native"
git fetch origin
git switch integration/qwen4-engine-v0.1
git pull --ff-only
python3 scripts/qwen4_engine.py self-test
python3 scripts/qwen4_engine.py prepare
git diff --stat
git diff --check
git add ds4.c ds4.h ds4_gpu.h ds4_metal.m ds4_bench.c profiles/qwen4/native-source.json
git commit -m "KN-13/14/17: materialize selected Qwen4 engine sources"
git push origin integration/qwen4-engine-v0.1
```

If prepare reports a mismatch, stop and retain the output; do not disable its source gate. If already materialized/committed, skip prepare.

```bash
KN_BUILD="$HOME/Personal/korgis-native-results/engine-v01-$(date +%Y%m%d-%H%M%S)"
python3 scripts/qwen4_engine.py build --out "$KN_BUILD"
python3 scripts/serve-qwen4.py --self-test
python3 scripts/serve-qwen4.py --build-dir "$KN_BUILD" --model "$KN_MODEL" \
  --out "$HOME/Personal/korgis-native-results/engine-http-$(date +%Y%m%d-%H%M%S)" \
  --ctx 8192 --quiet-host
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
5. Extract model-specific/runtime boundaries incrementally after static baseline, then integrate only after gate review. main remains untouched.
