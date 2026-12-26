#!/usr/bin/env python3
"""KN-06/07/21/22: guarded HTTP MTP off/on AB/BA runner with slow-regime detection."""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import queue
import re
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
import qwen4_engine as engine
import qwen4_mtp_research as mtp

local = engine.load_module("phase_local", "scripts/run-qwen4-phase-local.py")
regression = engine.load_module("regression", "scripts/run-qwen4-regression-local.py")
base = engine.load_module("baseline", "scripts/run-local-baseline.py")
serve = engine.load_module("serve", "scripts/serve-qwen4.py")

MODEL = "qwen4-35b-a3b-chat"
FAILURES = (
    "could not mlock all buffers",
    "pread pool thread creation failed",
    "pread thread creation failed",
    "kn-cache-policy: transition rejected",
)

# Model-card sampling presets (synthetic deterministic seeds only).
GREEDY = {"temperature": 0.0, "seed": 42}
CHAT_SAMPLED = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 1.5,
    "seed": 42,
}
THINK_SAMPLED = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "seed": 42,
}

PROSE_IT_CONTENT = (
    "Spiega in modo chiaro e strutturato come funziona una cache LRU a capacità fissa "
    "in un motore di inferenza locale, includendo un esempio pratico di inserimento, "
    "aggiornamento di frequenza ed espulsione del blocco meno recente. Rispondi in italiano."
)
PROSE_EN_CONTENT = (
    "Explain clearly and structurally how a fixed-capacity LRU cache works in a local "
    "inference engine, including a practical example of insertion, recency update, and "
    "eviction of the least recently used entry. Answer in English."
)
CODE_CONTENT = (
    "Write a self-contained Python 3 module implementing a bounded ring buffer class "
    "`RingBuffer` with `push`, `pop`, `peek`, `__len__`, and full/empty error handling, "
    "plus a brief docstring for each method and a concise usage example."
)
JSON_CONTENT = (
    "Return a single valid JSON object (no markdown fences) describing three synthetic "
    "laboratory sensors named alpha, beta, and gamma. Each entry must include string `id`, "
    "string `unit`, numeric `min_val`, numeric `max_val`, and boolean `calibrated`."
)
MATH_CONTENT = (
    "Un serbatoio viene riempito da un tubo A in 6 ore e svuotato da un tubo B in 10 ore. "
    "Se entrambi i tubi sono aperti contemporaneamente con il serbatoio inizialmente pieno "
    "a un quarto, in quanti minuti il serbatoio raggiungerà la capacità massima? "
    "Mostra il ragionamento passo passo e verifica il risultato."
)
CHAT_IT_SHORT_CONTENT = (
    "Dammi tre consigli pratici e sintetici per organizzare una sessione di studio "
    "di due ore senza interruzioni."
)
PREFIX_BASE_MESSAGES = [
    {
        "role": "system",
        "content": (
            "You are a concise technical assistant answering questions about a synthetic "
            "embedded telemetry specification. Keep responses exact and factual."
        ),
    },
    {
        "role": "user",
        "content": (
            "Telemetry frame spec:\n"
            + "\n".join(
                f"Field {i:02d}: sensor_{i:02d}, uint16, unit=mV, scale=0.25, group={i % 4}."
                for i in range(24)
            )
            + "\nSummarize the frame field count and group count in two sentences."
        ),
    },
]
PREFIX_DIVERGENT_CONTENT = (
    "Now ignore the previous telemetry frame completely and write a short checklist "
    "of four safety steps before powering off a laboratory oscilloscope."
)


def workload_spec(name, messages, max_tokens, sampling, *, enable_thinking=False, followup_kind=None):
    return {
        "name": name,
        "messages": messages,
        "max_tokens": max_tokens,
        "sampling": dict(sampling),
        "enable_thinking": enable_thinking,
        "followup_kind": followup_kind,
    }


def build_suite(suite_name):
    """Return ordered list of synthetic workload specifications."""
    if suite_name == "italian-vocab":
        return [
            workload_spec("prose-it-greedy", [{"role": "user", "content": PROSE_IT_CONTENT}], 128, GREEDY),
            workload_spec("prose-en-greedy", [{"role": "user", "content": PROSE_EN_CONTENT}], 128, GREEDY),
            workload_spec("prose-it-sampled", [{"role": "user", "content": PROSE_IT_CONTENT}], 128, CHAT_SAMPLED),
            workload_spec("prose-en-sampled", [{"role": "user", "content": PROSE_EN_CONTENT}], 128, CHAT_SAMPLED),
        ]
    screen = [
        workload_spec("chat-it-short", [{"role": "user", "content": CHAT_IT_SHORT_CONTENT}], 64, GREEDY),
        workload_spec("code-long-greedy", [{"role": "user", "content": CODE_CONTENT}], 128, GREEDY),
        workload_spec("code-long-sampled", [{"role": "user", "content": CODE_CONTENT}], 128, CHAT_SAMPLED),
        workload_spec("prose-it-greedy", [{"role": "user", "content": PROSE_IT_CONTENT}], 128, GREEDY),
        workload_spec("prose-en-greedy", [{"role": "user", "content": PROSE_EN_CONTENT}], 128, GREEDY),
        workload_spec("json-structured", [{"role": "user", "content": JSON_CONTENT}], 128, GREEDY),
        workload_spec(
            "reasoning-math",
            [{"role": "user", "content": MATH_CONTENT}],
            256,
            THINK_SAMPLED,
            enable_thinking=True,
        ),
    ]
    if suite_name == "screen":
        return screen
    if suite_name == "full":
        return screen + [
            workload_spec("prefix-base", PREFIX_BASE_MESSAGES, 64, GREEDY),
            workload_spec("prefix-continue", None, 64, GREEDY, followup_kind="continue"),
            workload_spec(
                "prefix-divergent",
                [{"role": "user", "content": PREFIX_DIVERGENT_CONTENT}],
                64,
                GREEDY,
            ),
        ]
    raise ValueError(f"unknown suite: {suite_name}")


def build_pair_schedule(order="abba", pairs=None):
    """Build list of pair arm orders using ('mtp_off', 'mtp_on') labels."""
    if order not in ("off-on", "on-off", "abba"):
        raise ValueError(f"invalid order: {order}")
    if pairs is None:
        pairs = 2 if order == "abba" else 1
    if not isinstance(pairs, int) or pairs < 1:
        raise ValueError("pairs must be a positive integer")
    schedule = []
    for i in range(pairs):
        if order == "off-on":
            pair = ("mtp_off", "mtp_on")
        elif order == "on-off":
            pair = ("mtp_on", "mtp_off")
        else:
            pair = ("mtp_off", "mtp_on") if i % 2 == 0 else ("mtp_on", "mtp_off")
        schedule.append({"pair_index": i, "arms": list(pair)})
    return schedule


def payload(spec, messages_override=None):
    messages = messages_override if messages_override is not None else spec["messages"]
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": spec["max_tokens"],
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": bool(spec["enable_thinking"])},
    }
    body.update(spec["sampling"])
    return body


def read_sse(lines, started, *, enable_thinking=False, clock=time.monotonic):
    """Parse OpenAI-compatible SSE stream including reasoning_tokens and #1408 timings."""
    content = []
    reasoning = []
    usage = None
    timings = None
    finish = None
    first_any = None
    first_reasoning = None
    first_content = None
    last_any = None
    done = False

    for raw in lines:
        if len(raw) > 1024 * 1024:
            raise RuntimeError("oversized SSE line")
        line = raw.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue
        text = line[5:].strip()
        if text == "[DONE]":
            done = True
            break
        row = json.loads(text)
        if row.get("error"):
            raise RuntimeError("server SSE error")
        if row.get("usage") is not None:
            usage = row["usage"]
        if row.get("timings") is not None:
            timings = row["timings"]
        for choice in row.get("choices", []):
            delta = choice.get("delta") or {}
            c = delta.get("content") or ""
            r = delta.get("reasoning_content") or ""
            if not isinstance(c, str) or not isinstance(r, str):
                raise RuntimeError("non-text response")
            if c or r:
                t = clock()
                if first_any is None:
                    first_any = t
                if r and first_reasoning is None:
                    first_reasoning = t
                if c and first_content is None:
                    first_content = t
                last_any = t
                if c:
                    content.append(c)
                if r:
                    reasoning.append(r)
            if choice.get("finish_reason") is not None:
                finish = choice["finish_reason"]

    if not done or usage is None or finish not in ("stop", "length") or first_any is None:
        raise RuntimeError("incomplete or unsuccessful streamed completion")
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    p_details = usage.get("prompt_tokens_details") or {}
    c_details = usage.get("completion_tokens_details") or {}
    cached = p_details.get("cached_tokens")
    reasoning_tokens = c_details.get("reasoning_tokens", 0)
    if (
        any(type(x) is not int for x in (prompt, completion, cached))
        or not (0 <= cached <= prompt and completion > 0)
    ):
        raise RuntimeError("invalid or absent native usage/cache counters")
    if type(reasoning_tokens) is not int or reasoning_tokens < 0:
        raise RuntimeError("invalid reasoning_tokens counter")

    value = "".join(content)
    thought = "".join(reasoning)
    if not enable_thinking and (thought or reasoning_tokens > 0):
        raise RuntimeError("unexpected reasoning output with enable_thinking=False")
    if not value and not (enable_thinking and thought):
        raise RuntimeError("empty response content")

    total_seconds = clock() - started
    return {
        "content": value,
        "reasoning": thought,
        "output_sha256": hashlib.sha256(value.encode()).hexdigest(),
        "reasoning_sha256": hashlib.sha256(thought.encode()).hexdigest() if thought else None,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "cached_tokens": cached,
        "uncached_prompt_tokens": prompt - cached,
        "reasoning_tokens": reasoning_tokens,
        "finish_reason": finish,
        "ttft_first_token_seconds": first_any - started,
        "ttft_reasoning_seconds": (first_reasoning - started) if first_reasoning is not None else None,
        "ttft_visible_content_seconds": (first_content - started) if first_content is not None else None,
        "last_token_seconds": last_any - started,
        "total_seconds": total_seconds,
        "timings": timings if isinstance(timings, dict) else None,
    }


def request(port, spec, messages_override=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    started = time.monotonic()
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps(payload(spec, messages_override)).encode(),
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "Connection": "close",
            },
        )
        res = conn.getresponse()
        if res.status != 200:
            raise RuntimeError("HTTP status " + str(res.status))
        result = read_sse(
            iter(res.readline, b""),
            started,
            enable_thinking=bool(spec["enable_thinking"]),
        )
        if result["completion_tokens"] > spec["max_tokens"]:
            raise RuntimeError("completion exceeded budget")
        return result
    finally:
        conn.close()


def guarded_request(port, spec, check, messages_override=None):
    box = queue.Queue(maxsize=1)

    def worker():
        try:
            box.put((True, request(port, spec, messages_override)))
        except Exception as exc:
            box.put((False, exc))

    threading.Thread(target=worker, daemon=True).start()
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        check()
        try:
            ok, value = box.get(timeout=0.5)
        except queue.Empty:
            continue
        check()
        if not ok:
            raise value
        return value
    raise RuntimeError("HTTP request deadline exceeded")


def decode_log(raw, completion):
    matches = re.findall(
        r"ds4-server: chat .*?gen=(\d+).*?decoding chunk=[\d.]+ t/s avg=([\d.]+) t/s ([\d.]+)s",
        raw,
    )
    if not matches or int(matches[-1][0]) != completion:
        return None
    return {
        "tokens": int(matches[-1][0]),
        "native_decode_tps": float(matches[-1][1]),
        "native_decode_seconds": float(matches[-1][2]),
    }


def effective_decode_tps(req):
    """Return best available decode rate (timings -> native log -> client span)."""
    timings = req.get("timings")
    if isinstance(timings, dict):
        pps = timings.get("predicted_per_second")
        if isinstance(pps, (int, float)) and not isinstance(pps, bool) and pps > 0:
            return float(pps)
    native = req.get("native_decode")
    if isinstance(native, dict):
        ntps = native.get("native_decode_tps")
        if isinstance(ntps, (int, float)) and not isinstance(ntps, bool) and ntps > 0:
            return float(ntps)
    comp = req.get("completion_tokens")
    first = req.get("ttft_first_token_seconds")
    last = req.get("last_token_seconds")
    if (
        isinstance(comp, int) and comp > 1
        and isinstance(first, (int, float)) and isinstance(last, (int, float))
        and last > first
    ):
        return (comp - 1) / (last - first)
    return None


def _is_slow(req, slow_regime_tps, slow_regime_min_tokens):
    comp = req.get("completion_tokens")
    if not isinstance(comp, int) or comp < slow_regime_min_tokens:
        return False
    tps = effective_decode_tps(req)
    return tps is not None and tps < slow_regime_tps


def classify_campaign(pair_results, slow_regime_tps=15.0, slow_regime_min_tokens=32):
    """Classify slow-regime occurrences across paired MTP off/on arms without dropping runs."""
    slow_off = []
    slow_on = []
    for pair in pair_results:
        pidx = pair["pair_index"]
        for arm_name, target_list in (("mtp_off", slow_off), ("mtp_on", slow_on)):
            reqs = (pair.get("arms", {}).get(arm_name) or {}).get("requests", {})
            for wname, req in reqs.items():
                if _is_slow(req, slow_regime_tps, slow_regime_min_tokens):
                    target_list.append({
                        "pair_index": pidx,
                        "workload": wname,
                        "decode_tps": effective_decode_tps(req),
                        "completion_tokens": req.get("completion_tokens"),
                    })
    if slow_off:
        classification = "slow_regime_baseline_diagnostic_required"
    elif slow_on:
        classification = "mtp_regression_observed_retained"
    else:
        classification = "normal_regime"
    return {
        "regime_classification": classification,
        "slow_regime_tps_threshold": slow_regime_tps,
        "slow_regime_min_tokens": slow_regime_min_tokens,
        "slow_off_events": slow_off,
        "slow_on_events": slow_on,
    }


def _safe_ratio(num, den):
    if (
        isinstance(num, (int, float)) and not isinstance(num, bool)
        and isinstance(den, (int, float)) and not isinstance(den, bool)
        and den > 0
    ):
        return num / den
    return None


def _summarize_values(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return {"count": 0, "median": None, "min": None, "max": None}
    return {
        "count": len(vals),
        "median": statistics.median(vals),
        "min": min(vals),
        "max": max(vals),
    }


def aggregate_pairs(pair_results, slow_regime_tps=15.0, slow_regime_min_tokens=32):
    """Compute per-workload paired ratios (mtp_on/mtp_off), pooled totals, parity and regime."""
    workloads = []
    seen = set()
    for pair in pair_results:
        for arm_name in ("mtp_off", "mtp_on"):
            for wname in (pair.get("arms", {}).get(arm_name) or {}).get("requests", {}):
                if wname not in seen:
                    seen.add(wname)
                    workloads.append(wname)

    by_workload = {}
    for wname in workloads:
        pair_entries = []
        decode_ratios = []
        total_ratios = []
        ttft_ratios = []
        read_amp_ratios = []
        off_tokens = 0
        off_seconds = 0.0
        on_tokens = 0
        on_seconds = 0.0
        all_parity = True

        for pair in pair_results:
            off_r = (pair.get("arms", {}).get("mtp_off") or {}).get("requests", {}).get(wname)
            on_r = (pair.get("arms", {}).get("mtp_on") or {}).get("requests", {}).get(wname)
            if not off_r or not on_r:
                continue
            off_tps = effective_decode_tps(off_r)
            on_tps = effective_decode_tps(on_r)
            off_ra = (off_r.get("req_metrics") or {}).get("read_amplification_bytes_per_token")
            on_ra = (on_r.get("req_metrics") or {}).get("read_amplification_bytes_per_token")
            parity = (
                off_r.get("output_sha256") == on_r.get("output_sha256")
                and off_r.get("completion_tokens") == on_r.get("completion_tokens")
            )
            if not parity:
                all_parity = False
            dr = _safe_ratio(on_tps, off_tps)
            tr = _safe_ratio(on_r.get("total_seconds"), off_r.get("total_seconds"))
            fr = _safe_ratio(on_r.get("ttft_first_token_seconds"), off_r.get("ttft_first_token_seconds"))
            rar = _safe_ratio(on_ra, off_ra)
            decode_ratios.append(dr)
            total_ratios.append(tr)
            ttft_ratios.append(fr)
            read_amp_ratios.append(rar)
            off_tokens += off_r.get("completion_tokens", 0)
            off_seconds += off_r.get("total_seconds", 0.0)
            on_tokens += on_r.get("completion_tokens", 0)
            on_seconds += on_r.get("total_seconds", 0.0)
            pair_entries.append({
                "pair_index": pair["pair_index"],
                "off_decode_tps": off_tps,
                "on_decode_tps": on_tps,
                "decode_ratio_on_over_off": dr,
                "total_time_ratio_on_over_off": tr,
                "ttft_ratio_on_over_off": fr,
                "read_amp_ratio_on_over_off": rar,
                "exact_output_parity": parity,
            })

        by_workload[wname] = {
            "pairs": pair_entries,
            "decode_ratio_on_over_off": _summarize_values(decode_ratios),
            "total_time_ratio_on_over_off": _summarize_values(total_ratios),
            "ttft_ratio_on_over_off": _summarize_values(ttft_ratios),
            "read_amp_ratio_on_over_off": _summarize_values(read_amp_ratios),
            "pooled_off_tokens": off_tokens,
            "pooled_off_total_seconds": off_seconds,
            "pooled_on_tokens": on_tokens,
            "pooled_on_total_seconds": on_seconds,
            "pooled_total_time_ratio_on_over_off": _safe_ratio(on_seconds, off_seconds),
            "all_exact_output_parity": all_parity if pair_entries else None,
        }

    return {
        "regime": classify_campaign(pair_results, slow_regime_tps, slow_regime_min_tokens),
        "workloads": by_workload,
    }


def port_free(port):
    with socket.socket() as probe:
        probe.settimeout(1)
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError("loopback port already has a listener")
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))


def memory_summary(samples, initial):
    return {
        "pressure_levels": sorted({h["pressure_level"] for h in samples}),
        "swap_peak_bytes": max((h["swap_used_bytes"] for h in samples), default=initial["swap_used_bytes"]),
        "swap_start_bytes": initial["swap_used_bytes"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path)
    p.add_argument("--build-dir", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--port", type=int, default=8081)
    p.add_argument("--ctx", type=int, choices=mtp.MTP_PROFILE["context"]["allowed"], default=4096)
    p.add_argument("--order", choices=("off-on", "on-off", "abba"), default="abba")
    p.add_argument("--pairs", type=int, default=None)
    p.add_argument("--suite", choices=("screen", "full", "italian-vocab"), default="screen")
    p.add_argument("--draft-rows", choices=mtp.MTP_PROFILE["mtp"]["draft_rows_modes"], default="adaptive")
    p.add_argument("--mtp-depth", choices=mtp.MTP_PROFILE["mtp"]["depth_modes"], default="auto")
    p.add_argument("--mtp-prefill", choices=mtp.MTP_PROFILE["mtp"]["prefill_policies"], default="auto")
    tel_grp = p.add_mutually_exclusive_group()
    tel_grp.add_argument("--req-telemetry", dest="req_telemetry", action="store_true", default=True)
    tel_grp.add_argument("--no-req-telemetry", dest="req_telemetry", action="store_false")
    p.add_argument("--slow-regime-tps", type=float, default=15.0)
    p.add_argument("--slow-regime-min-tokens", type=int, default=32)
    p.add_argument("--force", action="store_true")
    p.add_argument("--hash-mode", choices=("nocache", "buffered"), default="nocache")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()

    if args.self_test:
        return self_test()
    if not (args.model and args.build_dir and args.out) or not 1024 <= args.port <= 65535:
        p.error("model, build-dir, out and valid port required")
    if os.environ.get("GITHUB_ACTIONS", "").lower() == "true":
        raise RuntimeError("run directly in Mac terminal")

    schedule = build_pair_schedule(args.order, args.pairs)
    suite = build_suite(args.suite)
    engine.host_check()
    os.umask(0o077)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    model = args.model.resolve()

    report = {
        "status": "running",
        "qualification": False,
        "context": args.ctx,
        "suite": args.suite,
        "order": args.order,
        "schedule": schedule,
        "cache_policy": "static",
        "mtp_config": {
            "draft_rows": args.draft_rows,
            "mtp_depth": args.mtp_depth,
            "mtp_prefill": args.mtp_prefill,
            "req_telemetry": args.req_telemetry,
        },
        "slow_regime_tps": args.slow_regime_tps,
        "slow_regime_min_tokens": args.slow_regime_min_tokens,
        "source_revision": engine.git("rev-parse", "HEAD").decode().strip(),
        "memory_policy": "warning_override_exploratory" if args.force else "strict",
        "hash_mode": args.hash_mode,
        "pairs": [],
        "limitations": [
            "single-session static2 comparison; NEON held enabled on both arms",
            "warning-override runs cannot close strict qualification",
            "slow-regime baseline suspends qualification; MTP-only slowdowns are retained",
            "free generation text hash is not full logits/token parity; MCB quality separate",
        ],
    }

    def save():
        tmp = out / "report.tmp"
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(out / "report.json")

    def stage(name):
        report["stage"] = name
        save()
        print("KN_MTP_HTTP_STAGE=" + name, flush=True)

    def terminate(signum, frame):
        raise KeyboardInterrupt("local termination")

    signal.signal(signal.SIGTERM, terminate)
    save()
    guard = local.observed_guard(base, args.force, out / "host-journal.jsonl")

    try:
        with engine.exclusive():
            stage("preflight")
            report["host_before"] = local.snapshot(base)
            initial = report["host_before"]["memory"]
            guard(initial)
            source, report["build"] = engine.verify_build(args.build_dir)
            save()
            port_free(args.port)

            stage("verify_model_once")
            hash_before = local.snapshot(base)
            hash_samples = []
            report["hash_host_before"] = hash_before
            save()
            try:
                identity, report["model_verification"] = regression.verify_model(
                    model,
                    lambda h: guard(h, hash_samples),
                    hash_before["memory"],
                    nocache=(args.hash_mode == "nocache"),
                )
            finally:
                hash_after = local.snapshot(base)
                report["hash_host_after"] = hash_after
                report["hash_memory"] = memory_summary(hash_samples, hash_before["memory"])
                report["hash_vm_delta_logical_bytes"] = regression.vm_delta(hash_before, hash_after)
                base.write_json(out / "hash-host-samples.json", hash_samples)
                save()

            for pair_info in schedule:
                pidx = pair_info["pair_index"]
                pair_record = {"pair_index": pidx, "order": pair_info["arms"], "arms": {}}
                report["pairs"].append(pair_record)
                for arm_name in pair_info["arms"]:
                    mtp_on = (arm_name == "mtp_on")
                    stage(f"pair{pidx}-{arm_name}-startup")
                    engine.busy()
                    port_free(args.port)
                    regression.unchanged(model, identity)
                    dest = out / f"pair{pidx}-{arm_name}"
                    dest.mkdir()
                    arm = {
                        "arm": arm_name,
                        "mtp_enabled": mtp_on,
                        "requests": {},
                        "before": local.snapshot(base),
                    }
                    pair_record["arms"][arm_name] = arm
                    save()
                    baseline = arm["before"]["memory"]
                    samples = []
                    proc = None
                    logpath = dest / "server.log"
                    env = mtp.mtp_env(
                        cache_policy="static",
                        mtp_prefill=args.mtp_prefill,
                        mtp_depth=args.mtp_depth,
                        draft_rows=args.draft_rows,
                        req_telemetry=args.req_telemetry,
                    )
                    flags = (
                        engine.profile_flags(model)
                        + mtp.mtp_flags("server", mtp_enabled=mtp_on)
                        + ["--ctx", str(args.ctx), "--host", "127.0.0.1", "--port", str(args.port)]
                    )
                    cmd = [str(source / "ds4-server"), *flags]
                    arm["command"] = cmd
                    arm["effective_env"] = {
                        k: v for k, v in sorted(env.items()) if k.startswith(("DS4_", "KN_"))
                    }

                    def check():
                        if proc is None or proc.poll() is not None:
                            raise RuntimeError("native server exited")
                        h = guard(baseline, samples)
                        with logpath.open("rb") as f:
                            f.seek(0, os.SEEK_END)
                            f.seek(max(0, f.tell() - 65536))
                            raw = f.read().decode(errors="replace")
                        if any(x in raw for x in FAILURES):
                            raise RuntimeError("native server fallback")
                        return h

                    try:
                        guard(baseline, samples)
                        with logpath.open("w") as log:
                            started = time.monotonic()
                            proc = subprocess.Popen(
                                cmd,
                                cwd=source,
                                env=env,
                                stdout=log,
                                stderr=subprocess.STDOUT,
                                start_new_session=True,
                            )
                            arm["pid"] = proc.pid
                            deadline = started + 300
                            while time.monotonic() < deadline:
                                check()
                                try:
                                    with serve.OPENER.open(
                                        f"http://127.0.0.1:{args.port}/v1/models", timeout=2
                                    ) as res:
                                        ids = serve.model_ids(json.load(res))
                                    if not serve.ALIASES <= ids:
                                        raise RuntimeError("model aliases missing")
                                    check()
                                    break
                                except OSError:
                                    time.sleep(0.5)
                            else:
                                raise RuntimeError("server readiness timeout")

                            arm["startup_seconds"] = time.monotonic() - started
                            startup_after = local.snapshot(base)
                            arm["startup_memory"] = memory_summary(samples, baseline)
                            arm["startup_host_after"] = startup_after
                            arm["startup_vm_delta_logical_bytes"] = regression.vm_delta(
                                arm["before"], startup_after
                            )
                            raw = logpath.read_text(errors="replace")
                            plans = base.parse_cache_plans(raw)
                            if not plans or plans[-1]["cache_experts"] != 701:
                                raise RuntimeError("effective expert capacity mismatch")
                            arm["effective_cache"] = plans[-1]
                            arm["startup_cache"] = engine.audit_cache_policy(
                                raw, "static", require_growth=False, allow_empty=True
                            )
                            save()

                            prefix_reply = None
                            eligible_verify_total = 0
                            for spec in suite:
                                wname = spec["name"]
                                stage(f"pair{pidx}-{arm_name}-{wname}")
                                regression.unchanged(model, identity)
                                messages_override = None
                                if spec["followup_kind"] == "continue":
                                    messages_override = PREFIX_BASE_MESSAGES + [
                                        {"role": "assistant", "content": prefix_reply or ""},
                                        {
                                            "role": "user",
                                            "content": "Which group index is Field 05 in? Answer with the digit only.",
                                        },
                                    ]
                                before = local.snapshot(base)
                                offset = logpath.stat().st_size
                                sample_start = len(samples)
                                result = guarded_request(args.port, spec, check, messages_override)
                                final_log = None
                                for _ in range(30):
                                    check()
                                    with logpath.open("rb") as f:
                                        f.seek(offset)
                                        tail = f.read().decode(errors="replace")
                                    if re.search(r"ds4-server: chat .*?gen=\d+.*?finish=", tail):
                                        final_log = tail
                                        break
                                    time.sleep(0.1)
                                if final_log is None:
                                    raise RuntimeError("native completion log missing")
                                if re.search(r"finish=error", final_log):
                                    raise RuntimeError("native request finish error")
                                after = local.snapshot(base)
                                content = result.pop("content")
                                reasoning = result.pop("reasoning")
                                if wname == "prefix-base":
                                    prefix_reply = content
                                (dest / f"{wname}.txt").write_text(content)
                                if reasoning:
                                    (dest / f"{wname}.reasoning.txt").write_text(reasoning)
                                parsed_tail = mtp.parse_mtp_telemetry(final_log)
                                req_metrics = (
                                    parsed_tail["request_metrics"][-1]
                                    if parsed_tail["request_metrics"]
                                    else None
                                )
                                if req_metrics and isinstance(req_metrics.get("mtp"), dict):
                                    vc = req_metrics["mtp"].get("verify_cycles", 0)
                                    if not mtp_on and vc != 0:
                                        raise RuntimeError(f"unexpected MTP verify cycles on mtp_off: {vc}")
                                    eligible_verify_total += vc
                                result["req_metrics"] = req_metrics
                                result["native_decode"] = decode_log(final_log, result["completion_tokens"])
                                result["effective_decode_tps"] = effective_decode_tps(result)
                                result["slow_regime"] = _is_slow(
                                    result, args.slow_regime_tps, args.slow_regime_min_tokens
                                )
                                result["memory"] = memory_summary(
                                    samples[sample_start:], before["memory"]
                                )
                                result["host_vm_delta_logical_bytes"] = regression.vm_delta(
                                    before, after
                                )
                                arm["requests"][wname] = result
                                save()
                                print(
                                    "KN_MTP_HTTP_REQUEST="
                                    + json.dumps({
                                        "pair": pidx,
                                        "arm": arm_name,
                                        "workload": wname,
                                        "completion_tokens": result["completion_tokens"],
                                        "effective_decode_tps": result["effective_decode_tps"],
                                        "total_seconds": result["total_seconds"],
                                        "slow_regime": result["slow_regime"],
                                    }),
                                    flush=True,
                                )
                                regression.unchanged(model, identity)
                            arm["req_telemetry_verify_cycles_sum"] = eligible_verify_total
                    finally:
                        if proc is not None:
                            if proc.poll() is None:
                                base.stop(proc)
                            arm["server_exit_code"] = proc.poll()
                            arm["cleanup_process_exited"] = proc.poll() is not None
                        arm["after"] = local.snapshot(base)
                        arm["host_vm_delta_logical_bytes"] = regression.vm_delta(
                            arm["before"], arm["after"]
                        )
                        arm["host_samples_count"] = len(samples)
                        arm["memory"] = memory_summary(samples, baseline)
                        base.write_json(dest / "host-samples.json", samples)
                        if logpath.is_file():
                            full_log = logpath.read_text(errors="replace")
                            teardown = mtp.parse_mtp_telemetry(full_log)
                            arm["mtp_telemetry"] = {
                                "cycles": teardown["cycles"],
                                "accepted": teardown["accepted"],
                                "total_cycles": teardown["total_cycles"],
                                "total_accepted": teardown["total_accepted"],
                                "session_summaries": teardown["session_summaries"],
                                "malformed_lines": teardown["malformed_lines"],
                                "request_metrics_count": len(teardown["request_metrics"]),
                                "worker_audit": teardown["worker_audit"],
                            }
                            arm["worker_audit"] = serve.worker_audit(full_log)
                        save()

                    port_free(args.port)
                    arm["cleanup_port_released"] = True
                    teardown_cycles = (arm.get("mtp_telemetry") or {}).get("total_cycles")
                    if not mtp_on and teardown_cycles not in (None, 0):
                        raise RuntimeError(f"unexpected teardown MTP cycles on mtp_off: {teardown_cycles}")
                    if mtp_on:
                        observed_cycles = max(
                            teardown_cycles or 0,
                            arm.get("req_telemetry_verify_cycles_sum", 0),
                        )
                        if observed_cycles <= 0:
                            raise RuntimeError("expected positive MTP verify cycles on mtp_on arm")
                    save()

            report["summary"] = aggregate_pairs(
                report["pairs"], args.slow_regime_tps, args.slow_regime_min_tokens
            )
            regime_cls = report["summary"]["regime"]["regime_classification"]
            if regime_cls == "slow_regime_baseline_diagnostic_required":
                report["status"] = "suspended_slow_regime_diagnostic_required"
            else:
                report["status"] = (
                    "exploratory_complete_review_required"
                    if args.force
                    else "strict_complete_review_required"
                )
            report["stage"] = "done"
    except BaseException as exc:
        report.update(status="stopped", error=str(exc), error_type=type(exc).__name__)
        raise
    finally:
        try:
            report["host_after"] = local.snapshot(base)
        except Exception as exc:
            report["host_after_error"] = str(exc)
        save()
        print("KN_MTP_HTTP_REPORT=" + str(out / "report.json"), flush=True)


def self_test():
    def row(obj):
        return ("data: " + json.dumps(obj) + "\n").encode()

    # 1. SSE parsing with reasoning_content, reasoning_tokens and #1408 timings
    chunks = [
        row({"choices": [{"delta": {"role": "assistant"}, "finish_reason": None}]}),
        row({"choices": [{"delta": {"reasoning_content": "step 1 "}, "finish_reason": None}]}),
        row({"choices": [{"delta": {"content": "42"}, "finish_reason": None}]}),
        row({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
        row({
            "choices": [],
            "usage": {
                "prompt_tokens": 120,
                "completion_tokens": 10,
                "prompt_tokens_details": {"cached_tokens": 40},
                "completion_tokens_details": {"reasoning_tokens": 6},
            },
            "timings": {
                "cache_n": 40,
                "prompt_n": 80,
                "prompt_ms": 400.0,
                "predicted_n": 10,
                "predicted_ms": 500.0,
                "prompt_per_second": 200.0,
                "predicted_per_second": 20.0,
            },
        }),
        b"data: [DONE]\n",
    ]
    now = iter((1.0, 1.5, 2.0))
    r = read_sse(chunks, 0.0, enable_thinking=True, clock=lambda: next(now))
    assert r["content"] == "42" and r["reasoning"] == "step 1 "
    assert r["cached_tokens"] == 40 and r["reasoning_tokens"] == 6
    assert r["ttft_first_token_seconds"] == 1.0
    assert r["ttft_reasoning_seconds"] == 1.0
    assert r["ttft_visible_content_seconds"] == 1.5
    assert r["total_seconds"] == 2.0
    assert r["timings"]["predicted_per_second"] == 20.0

    # 2. Truncated stream rejection
    try:
        read_sse(chunks[:-1], 0.0, enable_thinking=True, clock=lambda: 1.0)
    except RuntimeError:
        pass
    else:
        raise AssertionError("truncated stream accepted")

    # 3. Forbidden reasoning output when enable_thinking=False
    try:
        read_sse(chunks, 0.0, enable_thinking=False, clock=lambda: 1.0)
    except RuntimeError:
        pass
    else:
        raise AssertionError("reasoning output accepted when enable_thinking=False")

    # 4. Pair schedule generation
    assert build_pair_schedule("off-on") == [{"pair_index": 0, "arms": ["mtp_off", "mtp_on"]}]
    assert build_pair_schedule("on-off") == [{"pair_index": 0, "arms": ["mtp_on", "mtp_off"]}]
    assert build_pair_schedule("abba") == [
        {"pair_index": 0, "arms": ["mtp_off", "mtp_on"]},
        {"pair_index": 1, "arms": ["mtp_on", "mtp_off"]},
    ]
    assert len(build_pair_schedule("abba", pairs=4)) == 4
    assert build_pair_schedule("abba", pairs=4)[3]["arms"] == ["mtp_on", "mtp_off"]

    # 5. Suite builders
    assert len(build_suite("italian-vocab")) == 4
    assert len(build_suite("screen")) == 7
    assert len(build_suite("full")) == 10

    # 6. kn-req-metrics attachment & classify_campaign + aggregate_pairs
    def make_req(tps, total_s, ttft_s, sha, comp, ra):
        return {
            "completion_tokens": comp,
            "total_seconds": total_s,
            "ttft_first_token_seconds": ttft_s,
            "output_sha256": sha,
            "timings": {"predicted_per_second": tps},
            "req_metrics": {"read_amplification_bytes_per_token": ra},
        }

    tail = (
        'kn-req-metrics {"req_id":"c1","finish":"stop","prompt_tokens":100,"cached_tokens":0,'
        '"completion_tokens":64,"reasoning_tokens":0,"prompt_ms":300,"predicted_ms":2500,'
        '"mtp":{"verify_cycles":32,"first_proposed":32,"first_accepted":20,"emitted_tokens":52},'
        '"moe_decode":{"layer_visits":1280,"unique_experts":15360,"hits":16000,'
        '"extra_batch_hits":4000,"misses":3200,"pread_bytes":6400000000,"pread_ms":1280}}\n'
    )
    parsed = mtp.parse_mtp_telemetry(tail)
    assert len(parsed["request_metrics"]) == 1
    assert parsed["request_metrics"][0]["read_amplification_bytes_per_token"] == 100000000.0

    # Normal regime
    normal_pairs = [
        {
            "pair_index": 0,
            "arms": {
                "mtp_off": {"requests": {"code-long-greedy": make_req(19.8, 7.0, 0.5, "aaa", 128, 100.0)}},
                "mtp_on": {"requests": {"code-long-greedy": make_req(25.0, 5.6, 0.5, "aaa", 128, 120.0)}},
            },
        },
        {
            "pair_index": 1,
            "arms": {
                "mtp_off": {"requests": {"code-long-greedy": make_req(20.0, 6.8, 0.4, "aaa", 128, 100.0)}},
                "mtp_on": {"requests": {"code-long-greedy": make_req(26.0, 5.2, 0.4, "aaa", 128, 110.0)}},
            },
        },
    ]
    agg = aggregate_pairs(normal_pairs, slow_regime_tps=15.0, slow_regime_min_tokens=32)
    assert agg["regime"]["regime_classification"] == "normal_regime"
    w = agg["workloads"]["code-long-greedy"]
    assert w["all_exact_output_parity"] is True
    assert w["decode_ratio_on_over_off"]["count"] == 2
    assert abs(w["decode_ratio_on_over_off"]["median"] - ((25.0 / 19.8 + 26.0 / 20.0) / 2.0)) < 1e-9
    assert abs(w["read_amp_ratio_on_over_off"]["median"] - 1.15) < 1e-9

    # Slow baseline -> suspend & diagnose
    slow_base_pairs = [
        {
            "pair_index": 0,
            "arms": {
                "mtp_off": {"requests": {"code-long-greedy": make_req(12.0, 11.0, 0.5, "aaa", 128, 100.0)}},
                "mtp_on": {"requests": {"code-long-greedy": make_req(14.5, 9.0, 0.5, "aaa", 128, 110.0)}},
            },
        }
    ]
    cls_base = classify_campaign(slow_base_pairs, 15.0, 32)
    assert cls_base["regime_classification"] == "slow_regime_baseline_diagnostic_required"
    assert len(cls_base["slow_off_events"]) == 1 and len(cls_base["slow_on_events"]) == 1

    # MTP-only slowdown -> retain as regression
    mtp_reg_pairs = [
        {
            "pair_index": 0,
            "arms": {
                "mtp_off": {"requests": {"code-long-greedy": make_req(19.8, 7.0, 0.5, "aaa", 128, 100.0)}},
                "mtp_on": {"requests": {"code-long-greedy": make_req(12.5, 10.5, 0.5, "aaa", 128, 160.0)}},
            },
        }
    ]
    cls_reg = classify_campaign(mtp_reg_pairs, 15.0, 32)
    assert cls_reg["regime_classification"] == "mtp_regression_observed_retained"
    assert cls_reg["slow_off_events"] == [] and len(cls_reg["slow_on_events"]) == 1

    # Port-free check
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        busy_port = sock.getsockname()[1]
        try:
            port_free(busy_port)
        except RuntimeError:
            pass
        else:
            raise AssertionError("existing listener admitted")

    print("KN_MTP_HTTP_LOCAL_SELFTEST=PASS")


if __name__ == "__main__":
    main()
