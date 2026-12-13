# Qwen4 HTTP capability research — KN-06/07/08

Branch: experiment/qwen4-http-capability. Base research head: 7ca5feb34bdb9b0899ff05fd86fe70f8c92c96fa.
Hypothesis: the exact ordered resident bitmap and explicit four Utility persistent
workers can serve the same Qwen4 artifact through the inherited single-session HTTP
server with normal pressure and valid final answers. This is a new research
profile, not a release or the previously timed phase-D configuration.

## Run

On Mac18,5, with every other inference server/build stopped and a quiet host:

```bash
cd "$HOME/Personal/korgis-native"
git switch experiment/qwen4-http-capability
git pull --ff-only
python3 scripts/serve-qwen4-research.py --self-test
# Set KN_MODEL to the exact local artifact from your prior native inventory.
python3 scripts/serve-qwen4-research.py --model "$KN_MODEL" \
  --out "$HOME/Personal/korgis-native-results/http-static2-$(date +%Y%m%d-%H%M%S)" \
  --ctx 8192 --quiet-host
```

The launcher builds a new isolated frozen source tree and verifies the 66,253,568,128
byte artifact against the previously inventoried SHA256. It rejects a different
artifact rather than using the older MCB registry checksum. Private loopback only;
one session; MTP disabled by omission; chunk 128; static 2 GiB cache including
staging. It waits for the expected aliases and 701 experts, monitors normal
pressure/64 MiB swap growth, writes a local manifest, and stops only the owned
process group. Ctrl-C closes the server. No global process killing, downloads,
or global cache purge. The local lock is not a host-wide cross-repo lock.
### Explicit warning override (exploratory only)

Append `--force` to the launch command to continue on Darwin pressure level 2
and swap growth above 64 MiB, including preflight. The launcher still samples
pressure/swap, emits `KN_HTTP_MEMORY_OVERRIDE` on warning changes, and records
`memory_policy: warning_override`, initial host counters and sample warnings.
Critical/unknown pressure, unreadable counters, native allocation/worker failure,
identity, exclusive inference checks and bounded lifetime remain enforced. This
only changes the launcher stop policy, not the native allocation configuration.
Forced runs are exploratory and cannot satisfy normal-pressure performance or
memory qualification gates. Keep their run IDs separate.

For the frozen reference arm use --profile reference with a different output path;
keep the results separate from the candidate arm.

## Why static cache first?

The phase-D patch lowers the cache ceiling **only before any resident slots exist**,
then grows monotonically; subsequent HTTP requests can reuse resident experts.
Wave 8 pool init and phase transition are in ds4-bench.c, and recount hooks have
bench-owned symbols. Copying that generated build into ds4-server without
server-specific lifecycle changes is not equivalent and can fail. The candidate
reuses the bitmap and worker patch without bench-only phase instrumentation.
Do not label its HTTP performance as P0 phase-D. A follow-up must define safe
per-request cache shrink/retention, quiescent transitions and session-boundary
audits, with an explicit reference-vs-candidate free-generation gate.

## Acceptance

1. Build/help/alias checks and correct identity.
2. Same public synthetic prompts through chat and reasoner aliases; record finish
   reason, separate reasoning and final content. Effort low/medium/high is native
   prompt conditioning, not an enforced reasoning-token budget.
3. Compare same-weight reference/static2 free generation under identical sampling
   and prompts, including repeated requests and truncation, before any speed claim.
4. Save manifest, server.log, host-samples.json, MCB raw/evaluation/report and exact
   commit IDs. Worker QoS audit occurs on shutdown; missing audit is not a pass.
5. Formal KN gates remain OPEN; no release promotion.

The operator's 2026-12-13 pilot reported a successful build/HTTP identity check but stopped at pressure level 2 (809631744 bytes swap occupied). No completed inference or pressure qualification was established. The warning override is a follow-up diagnostic change, not a qualified serving configuration.
