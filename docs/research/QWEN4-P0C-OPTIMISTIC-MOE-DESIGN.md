# P0-C Design: Optimistic MoE Decode for Qwen4-35B-A3B on M6 (`#1489` Adaptation)

**Date:** 2026-12-25
**Status** · v1 tested on a research branch and excluded from main. Sections 1–5 preserve the original design. See section 6 for measured results and the [updated priorities](QWEN4-M6-UPSTREAM-OPTIMIZATION-PLAN.md#6-m6-priorities-after-integration) for the next experiment.

**KN tasks:** KN-14 / KN-18 (synergy with KN-21 / P0-B MTP)
**Upstream references:** [antirez/ds4#1489](https://github.com/antirez/ds4/pull/1489) (V4.1 SSD decode behind router), [antirez/ds4#1425](https://github.com/antirez/ds4/pull/1425) (V4.1 DSpark verification without per-layer host drain)
**Control base:** `f2be9f8` (`qwen4-m6-32gb-static2`)

---

## 1. Root Cause & Measured Evidence

In `ds4_gpu_qwen4_moe_stream_tensor()` (`ds4_metal.m:53904`), every MoE layer performs a full `ds4_gpu_synchronize()` before reading the router's `selected` expert IDs back to the host. A single-row trunk pass has 40 such synchronization points. Actual blocking time and the number of verified tokens per pass vary.

Measured evidence on Mac18,5 (Apple M6, 12 GPU cores, 32 GiB):
- **P0-5 (`19.38 tok/s` = `51.6 ms/token`, 8 GiB diagnostic arm):** observed Metal encoder durations sum to `38.73 ms/token`, giving an arithmetic difference of ~12.9 ms/token. Overlapping intervals and measurement scopes prevent attributing that difference to idle time or recoverable waits.
- **P0-2 (cache capacity sweep, 2 → 8 GiB):** logical `pread` volume dropped **79.76%** (`35.42 GB` → `7.17 GB`), yet teacher-forced decode throughput showed **no speedup** (`0.980x` paired median ratio). This motivates measuring exposed waits independently of read volume.

Current state of `ds4_metal.m`:
- `qwen4_stream_mid_before_read()` (`ds4_metal.m:53654`) **already** overlaps resident experts with missing-expert `pread` in both prefill and decode (`n_tokens <= 3`).
- `qwen4_stream_missing_gate_up_ready()` (`ds4_metal.m:53770`) **already exists**, but line `53953` passes `mm ? qwen4_stream_missing_gate_up_ready : NULL`, disabling progressive `gate/up` → `down` overlap during decode (`!mm`).
- Line `53904` still drains the entire GPU queue before checking which experts are resident.

---

## 2. Exact Metal Shader Delta (`metal/qwen4.metal`)

When `qwen4_expert_addresses` (function constant `906`) is enabled, Qwen4 MoE kernels already read routed expert weights through 64-bit GPU address tables (`gate_addrs`, `up_addrs`, `down_addrs`) via `qwen4_expert_base()` (`metal/qwen4.metal:2734`).

In the optimistic pass, non-resident experts have table entry `0`. Add a null-address guard **only** when `qwen4_expert_addresses` is true (zero overhead on resident specializations):

| Kernel | Location | Behavior on `addr == 0` |
|---|---|---|
| `kernel_qwen4_moe_mid` | `metal/qwen4.metal:3052` | If `!shared && (!gb || !ub)`: write `0.0f` to `mid` (or skip when masked fallback guarantees overwrite) and return. |
| `kernel_qwen4_moe_mid_q4k` | `metal/qwen4.metal:3284` | Same guard on `gb`/`ub`; preserves `shared` (`slot == args.n_slots`) and exact Q4_K dot product for resident experts. |
| `kernel_qwen4_moe_down` | `metal/qwen4.metal:3516` | If `!shared && !db`: skip write (slot overwritten by masked missing pass) or write `0.0f` and return. |
| `kernel_qwen4_moe_down_reduce` | `metal/qwen4.metal:3530` | If an optimistic slot is `0`, do **not** run fused reduce when any slot is missing; keep separate `part` write so the masked missing pass produces exact slots before the existing router-order reduction runs. |

**Semantic invariant:** Never alter shared expert execution, routed slot order, Q4_K dequantization, or FP32 reduction order.

---

## 3. Exact Host / Metal Command Sequence (`ds4_metal.m`)

Adapt `#1489`'s slab residency tracking (`g_stream_expert_cache_nonslab_entries` + `ds4_gpu_stream_expert_use_slabs`) to `ds4_gpu_qwen4_moe_stream_tensor()`:

1. **Precondition guard** (fall back to existing synchronous path if false):
   - `!mm` (decode or MTP verify, `n_tokens <= 3`)
   - `cache_class && budget != 0`
   - `g_stream_expert_cache_nonslab_entries == 0`
   - `getenv("DS4_METAL_DISABLE_QWEN4_OPTIMISTIC_MOE") == NULL`
2. **Behind the router (same command buffer, zero drain):**
   - Signal a reusable `MTLEvent` immediately after the Qwen4 router writes `selected`.
   - Encode optimistic unmasked `moe_mid` + `moe_down` reading the layer's live address tables (`gate_addrs`, `up_addrs`, `down_addrs`) and calling `[enc useResource:slab usage:MTLResourceUsageRead]` for every active cache slab (`ds4_gpu_stream_expert_use_slabs`).
   - Flush/commit the command buffer without waiting for completion.
3. **Host event wait & residency check:**
   - Wait on the `MTLEvent` (router output ready — **not** full MoE CB completion).
   - Read `selected` (`n_tokens * 8` IDs) from shared memory and inspect the layer's cache entries.
4. **Two outcomes:**
   - **Fast path (all unique experts resident):** mark those entries in-flight against the optimistic command buffer and return immediately. Zero host round-trip bubble, zero extra dispatch.
   - **Mixed / miss path (≥1 expert missing):**
     1. Load missing experts via the 4 persistent Utility `pread` workers (and test enabling `qwen4_stream_missing_gate_up_ready` on `!mm` so missing `gate/up` run while `down` loads).
     2. Order missing-slot dispatch after the optimistic pass (same queue ordering preserves slot writes without corrupting resident outputs) using existing `slot_mask` for only the missing slots.
     3. Wait for optimistic pass completion before mutating/evicting any slab slot replaced by the newly loaded experts.
     4. Run the existing exact FP32 router-order reduction over `part`.

**MTP synergy (`#1425` pattern):** Under P0-B (`T = 2` or `3` verification rows), 41 layers × `T` routes amplify both the host round-trip cost and the cache-miss rate. Running optimistic resident experts behind the router while loading missing experts (plus decode `missing_gate_up_ready`) attacks both simultaneously.

---

## 4. Memory & Eviction Invariants

- **No upfront slab explosion:** reuse the existing admitted `2 GiB` (`701` experts) slab pool; do **not** allocate extra cache slabs for optimistic dispatch.
- **No dangling GPU reads:** slab buffers are only freed/overwritten after command-buffer completion; cache entries read by the optimistic pass remain protected from eviction until that CB completes.
- **Explicit rollback:** `DS4_METAL_DISABLE_QWEN4_OPTIMISTIC_MOE=1` restores the unmodified synchronous path at runtime for clean A/B comparison and fault isolation.
- **Failure handling:** on read error, short read, or cancellation, drain the in-flight optimistic CB (`ds4_gpu_synchronize()`) before releasing staging or returning an error.

---

## 5. Staged Qualification Plan

| Stage | Action | Gate / Exit Criteria |
|---|---|---|
| **Pre-gate** | 16-token replay with `DS4_METAL_STREAMING_EXPERT_TIMING_SUMMARY=1` on an admitted diagnostic arm after P0-0. Pass explicitly via the research harness. | Compare sync, copy and load against the event timeline. Identify waits on the critical path. |
| **C0 (separate toggle)** | Prototype masked row dispatch for decode. The existing `qwen4_stream_missing_gate_up_ready` requires `p->lists` and a matrix kernel. | Independent A/B against control (isolate progressive `gate/up` benefit before adding optimistic dispatch). |
| **S0 (synthetic)** | Extend `tests/test_qwen4_ssd_experts.c` (all-resident, all-missing, mixed, duplicate routes, null-address skip, error drain, eviction race) | Byte-exact output vectors; verify optimistic fast path and fallback path actually executed. |
| **S1 (strict canary)** | 16-token teacher-forced bitwise canary via `run-qwen4-regression-local.py` | Full-vocabulary logit hashes match `static2` reference bit-for-bit; normal pressure, zero swap growth. |
| **S2 / S3 (paired A/B)** | 2 screen pairs → 6 balanced AB/BA pairs (`512/256` fixture, `ctx 4096`, `static2`), **MTP off** and **MTP on** separately | Target ≥10% reduction in critical-path wait or clear decode/end-to-end gain; no memory/pressure regression; retain `DS4_METAL_DISABLE_QWEN4_OPTIMISTIC_MOE=1` until promoted. |

---

## 6. Measured v1 Outcome (2026-12-25, branch `experiment/p0c-optimistic-moe` @ `286e7d8`)

**Decision: `ITERATE` (excluded from `integration/qwen4-m6-p0-candidate`).** Correctness was exact on every gate, but the v1 implementation regressed decode throughput on the `static2` 2 GiB (701-expert) profile because `87.5%` of layers missed and v1 waited for the optimistic command buffer before starting `pread`.

- **Gate S1 (16-token bitwise canary, `promessi_sposi.txt` `512/16`, `ctx-alloc 2048`):**
  - `REF_vs_DEC17: 16/16`, `OPT_vs_REF: 16/16`, `OPT_vs_DEC17: 16/16`
  - Exercised layers: `640` total (`80` all-resident fast-path hits = `12.5%`, `560` miss path = `87.5%`).
- **Gate S2a (`32`-token timing diagnostic, `STREAMING_EXPERT_TIMING_SUMMARY=1`):**
  - `sync_total`: `3,883.9 → 3,475.7 ms` (`-10.5%`), `bind_total`: `6,797.9 → 5,472.5 ms` (`-19.5%`), `wall_sec`: `13.20 → 11.15 s` (`-15.5%`), `gen_tps`: `12.21 → 10.85 t/s` (`-11.1%`).
- **Gate S2b (ABBA `512/64`, strict `pressure=1, swap=0`):**
  - Control (disabled): `12.67`, `11.46 t/s` (mean `12.07 t/s`, prefill mean `69.45 t/s`).
  - Optimistic v1: `12.46`, `10.35 t/s` (mean `11.41 t/s`, prefill mean `72.57 t/s`, **`-5.5%`** decode).
- **Gate S2c (MTP × P0-C, `ctx 4096`, `128` tokens, `EXACT_MATCH` text parity across all 4 pairs):**
  - `prose_it` greedy: `11.70 → 9.60 t/s` (`-17.9%`, `pressure=1, swap=0`).
  - `code_c` greedy: `10.98 → 9.48 t/s` (`-13.7%`, `pressure=2`).
  - `prose_it` sampled: `11.55 → 9.58 t/s` (`-17.1%`, `pressure=1, swap=0`).
  - `code_c` sampled: `11.77 → 10.47 t/s` (`-11.0%`, `pressure=1, swap=0`).

**Root cause & next discriminating experiments:** On 2 GiB cache, calling `ds4_gpu_wait_pending_command_buffers()` *before* launching `pread` destroys the resident-vs-I/O overlap that `qwen4_stream_mid_before_read()` already provides in the control path. Revisit only with evidence of a material exposed wait. Test bounded temporary staging before slab installation separately from progressive row dispatch. Measure all-resident layer frequency before considering larger caches. Existing capacity screens found no speed gain from size alone.
