# Qwen4 phase-aware native execution — cold-grow candidate

KN-13/14/17 exploratory; static integration base `3d9f827faed40abd193804c6cc1eed338afe4a01`. No HTTP-specific phase logic; native engine owns the policy. Hypothesis: the demonstrated cold 1→2 GiB schedule can be used via native session and raw greedy generation, without evicting warm experts. Default remains static.

- Opt in at engine open with `DS4_KN_QWEN4_CACHE_POLICY=cold-grow` (unset or static is reference). Metal Qwen4 SSD streaming, full admitted 701-expert capacity, pinned staging, one live session, MTP/vision/TP/distributed off. Native admission stays at high budget.
- Engine state PENDING → LOW (first graph allocated; empty resident/slab gate and synchronization) → HIGH (first successful native decode evaluation; synchronizes before growth). No shrink on repeated prompt/session, cancellation, or session release. An answer stopping before a decode evaluation remains LOW. Engine close resets lifetime.
- Existing native benchmark manual phase flags rejected in automatic mode. A refused transition is sticky FAILED, no silent fallback. Underlying Metal primitive unchanged.
- Hooks cover ordinary session sync/eval (CLI, HTTP, teacher-forced benchmark) and existing direct greedy API. Serialized ownership required; no concurrency support or pressure-driven resizing. Greedy session argmax uses ordinary Qwen eval in opt-in mode; qualify parity. Growing after first completed evaluation is graph-equivalent to growing before next step, but timing attribution can differ.
- Use existing build and append `--cache-policy cold-grow` to `run cli`, `run bench` or `scripts/serve-qwen4.py`. Manifest includes selected policy and observed native transitions. Direct clients set environment before engine open.

## Acceptance
1. C state-machine test off, initial, repeated prefill, warm retention, failure, illegal transition. Python audit exact capacity and sequence.
2. Build all three Metal binaries. Static vs automatic matched teacher-forced logits, identical model, fixed 512/256, 4096 context, then varied lengths. Separate first-eval timing from transition cost.
3. Free generation, raw greedy and native session parity, repeated HTTP requests and prefix reuse, cancellation/EOS before growth, engine restart, second live-session rejection, no duplicate initial/grow. Strict normal pressure, no simultaneous workloads, no model download.
4. Quantify paired TTFT, decode t/s, total latency, logical I/O, cache occupancy, pressure, failures. Retain warm experts unless further evidence justifies a separate shrink experiment. Keep static default; no main promotion before review.
