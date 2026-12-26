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


def arm_config(arm_name, default_draft_rows="adaptive"):
    """Resolve (mtp_enabled, draft_rows) for an arm identifier."""
    if arm_name == "mtp_off":
        return {"mtp_enabled": False, "draft_rows": default_draft_rows}
    if arm_name == "mtp_on":
        return {"mtp_enabled": True, "draft_rows": default_draft_rows}
    if arm_name == "mtp_adaptive":
        return {"mtp_enabled": True, "draft_rows": "adaptive"}
    if arm_name == "mtp_full":
        return {"mtp_enabled": True, "draft_rows": "full"}
    raise ValueError(f"unknown arm name: {arm_name}")


def compare_roles(compare="off-on"):
    """Return (control_arm, candidate_arms) for a comparison mode."""
    if compare == "off-on":
        return "mtp_off", ("mtp_on",)
    if compare == "adaptive-full":
        return "mtp_adaptive", ("mtp_full",)
    if compare == "three-way":
        return "mtp_off", ("mtp_adaptive", "mtp_full")
    raise ValueError(f"invalid compare mode: {compare}")


_THREE_WAY_PERMS = (
    ("mtp_off", "mtp_adaptive", "mtp_full"),
    ("mtp_full", "mtp_adaptive", "mtp_off"),
    ("mtp_adaptive", "mtp_full", "mtp_off"),
    ("mtp_off", "mtp_full", "mtp_adaptive"),
    ("mtp_full", "mtp_off", "mtp_adaptive"),
    ("mtp_adaptive", "mtp_off", "mtp_full"),
)


def build_pair_schedule(order="abba", pairs=None, compare="off-on"):
    """Build list of pair arm orders for off-on, adaptive-full, or three-way comparison."""
    if order not in ("off-on", "on-off", "abba"):
        raise ValueError(f"invalid order: {order}")
    control_arm, candidate_arms = compare_roles(compare)
    forward = (control_arm, *candidate_arms)
    reverse = tuple(reversed(forward))
    if pairs is None:
        pairs = 2 if order == "abba" else 1
    if not isinstance(pairs, int) or pairs < 1:
        raise ValueError("pairs must be a positive integer")
    schedule = []
    for i in range(pairs):
        if order == "off-on":
            pair = forward
        elif order == "on-off":
            pair = reverse
        elif compare == "three-way":
            pair = _THREE_WAY_PERMS[i % len(_THREE_WAY_PERMS)]
        else:
            pair = forward if i % 2 == 0 else reverse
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
    response_id = None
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
        rid = row.get("id")
        if response_id is None and isinstance(rid, str) and rid:
            response_id = rid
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
    has_visible = bool(value.strip())
    return {
        "response_id": response_id,
        "content": value,
        "reasoning": thought,
        "has_visible_content": has_visible,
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


_REQUIRED_MTP_INT_KEYS = (
    "verify_cycles",
    "plain_cycles",
    "first_proposed",
    "first_accepted",
    "emitted_tokens",
)
_REQUIRED_MOE_INT_KEYS = (
    "layer_visits",
    "unique_experts",
    "hits",
    "extra_batch_hits",
    "misses",
    "pread_bytes",
)


def _is_nonneg_int(val):
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def _is_nonneg_number(val):
    return isinstance(val, (int, float)) and not isinstance(val, bool) and val >= 0


def extract_validated_req_metrics(
    final_log,
    response_id,
    *,
    require_telemetry,
    expected_completion_tokens=None,
    expected_reasoning_tokens=None,
):
    """Parse and optionally enforce exactly one matching kn-req-metrics record and invariants."""
    parsed = mtp.parse_mtp_telemetry(final_log)
    if require_telemetry:
        if parsed["malformed_lines"]:
            raise RuntimeError("malformed kn-req-metrics line: " + parsed["malformed_lines"][0])
        if len(parsed["request_metrics"]) != 1:
            raise RuntimeError(
                f"expected exactly 1 kn-req-metrics record, got {len(parsed['request_metrics'])}"
            )
        rm = parsed["request_metrics"][0]
        if response_id and rm.get("req_id") != response_id:
            raise RuntimeError(f"req_id mismatch: log={rm.get('req_id')} sse={response_id}")
        mtp_d = rm.get("mtp")
        moe_d = rm.get("moe_decode")
        if not isinstance(mtp_d, dict) or not isinstance(moe_d, dict):
            raise RuntimeError("kn-req-metrics missing required mtp or moe_decode section")
        for key in _REQUIRED_MTP_INT_KEYS:
            if not _is_nonneg_int(mtp_d.get(key)):
                raise RuntimeError(f"kn-req-metrics missing or invalid mtp.{key}")
        for key in _REQUIRED_MOE_INT_KEYS:
            if not _is_nonneg_int(moe_d.get(key)):
                raise RuntimeError(f"kn-req-metrics missing or invalid moe_decode.{key}")
        if not _is_nonneg_number(moe_d.get("pread_ms")):
            raise RuntimeError("kn-req-metrics missing or invalid moe_decode.pread_ms")
        if mtp_d["first_accepted"] > mtp_d["first_proposed"]:
            raise RuntimeError("telemetry invariant violated: first_accepted > first_proposed")
        if "second_accepted" in mtp_d and "second_proposed" in mtp_d:
            if mtp_d["second_accepted"] > mtp_d["second_proposed"]:
                raise RuntimeError("telemetry invariant violated: second_accepted > second_proposed")
        if "depth2_cycles" in mtp_d and "depth3_cycles" in mtp_d:
            if mtp_d["verify_cycles"] != mtp_d["depth2_cycles"] + mtp_d["depth3_cycles"]:
                raise RuntimeError("telemetry invariant violated: verify_cycles != depth2_cycles + depth3_cycles")
        if moe_d["extra_batch_hits"] > moe_d["hits"]:
            raise RuntimeError("telemetry invariant violated: extra_batch_hits > hits")
        rm_comp = rm.get("completion_tokens")
        rm_reas = rm.get("reasoning_tokens", 0)
        if isinstance(rm_comp, int) and isinstance(rm_reas, int) and rm_reas > rm_comp:
            raise RuntimeError("telemetry invariant violated: reasoning_tokens > completion_tokens")
        if expected_completion_tokens is not None and rm_comp != expected_completion_tokens:
            raise RuntimeError(
                f"completion_tokens mismatch: log={rm_comp} sse={expected_completion_tokens}"
            )
        if expected_reasoning_tokens is not None and rm.get("reasoning_tokens") != expected_reasoning_tokens:
            raise RuntimeError(
                f"reasoning_tokens mismatch: log={rm.get('reasoning_tokens')} sse={expected_reasoning_tokens}"
            )
        return rm
    return parsed["request_metrics"][-1] if parsed["request_metrics"] else None


def is_answer_complete(req, enable_thinking):
    """Return True only when visible content is present and generation stopped cleanly."""
    _ = enable_thinking
    return bool(req.get("has_visible_content")) and req.get("finish_reason") == "stop"


def _is_number(val):
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def validate_workload_answer(wname, content):
    """Deterministic task validators for structured JSON and math workloads."""
    if wname == "json-structured":
        raw = content.strip()
        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, ValueError) as exc:
            return {"checked": True, "pass": False, "reason": f"invalid JSON: {exc}"}
        required_ids = {"alpha", "beta", "gamma"}
        entries = []
        if isinstance(data, list):
            entries = data
        elif isinstance(data, dict):
            if required_ids <= set(data.keys()) and all(isinstance(data[k], dict) for k in required_ids):
                entries = [data[k] for k in sorted(required_ids)]
            else:
                for val in data.values():
                    if isinstance(val, list):
                        entries = val
                        break
        found = {}
        for item in entries:
            if not isinstance(item, dict):
                continue
            sid = item.get("id")
            if isinstance(sid, str):
                found[sid] = item
        missing = sorted(required_ids - set(found.keys()))
        if missing:
            return {"checked": True, "pass": False, "reason": f"missing sensor ids: {missing}"}
        for sid in sorted(required_ids):
            item = found[sid]
            if not (
                isinstance(item.get("id"), str)
                and isinstance(item.get("unit"), str)
                and _is_number(item.get("min_val"))
                and _is_number(item.get("max_val"))
                and isinstance(item.get("calibrated"), bool)
            ):
                return {"checked": True, "pass": False, "reason": f"invalid schema for sensor {sid}"}
        return {"checked": True, "pass": True, "reason": None}
    if wname == "reasoning-math":
        if not content.strip():
            return {"checked": True, "pass": False, "reason": "empty visible answer"}
        final_lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
        tail_segment = final_lines[-1] if final_lines else content.strip()
        tail_sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", tail_segment) if s.strip()]
        conclusion = tail_sentences[-1] if tail_sentences else tail_segment
        minute_matches = re.findall(r"\b(\d+(?:[.,]\d+)?)\s*minut", conclusion, re.IGNORECASE)
        if minute_matches:
            extracted = minute_matches[-1]
        else:
            all_nums = re.findall(r"\b(\d+(?:[.,]\d+)?)\b", conclusion)
            extracted = all_nums[-1] if all_nums else None
        if extracted != "675":
            return {
                "checked": True,
                "pass": False,
                "reason": f"expected final answer 675 minutes, extracted {extracted!r}",
            }
        return {"checked": True, "pass": True, "reason": None}
    return {"checked": False, "pass": None, "reason": None}


def evaluate_pair_parity(ctrl_r, cand_r):
    """Separate computational parity, visible content presence, completeness, and task validity."""
    visible_output_parity = ctrl_r.get("output_sha256") == cand_r.get("output_sha256")
    reasoning_parity = ctrl_r.get("reasoning_sha256") == cand_r.get("reasoning_sha256")
    completion_parity = ctrl_r.get("completion_tokens") == cand_r.get("completion_tokens")
    finish_reason_parity = ctrl_r.get("finish_reason") == cand_r.get("finish_reason")
    computational_parity = (
        visible_output_parity
        and reasoning_parity
        and completion_parity
        and finish_reason_parity
    )
    both_have_visible_content = (
        bool(ctrl_r.get("has_visible_content")) and bool(cand_r.get("has_visible_content"))
    )
    answer_complete = bool(ctrl_r.get("answer_complete")) and bool(cand_r.get("answer_complete"))
    c_val = ctrl_r.get("task_validation") or {}
    t_val = cand_r.get("task_validation") or {}
    if c_val.get("checked") or t_val.get("checked"):
        task_valid = bool(c_val.get("pass")) and bool(t_val.get("pass"))
    else:
        task_valid = None
    exact_output_parity = computational_parity and answer_complete
    return {
        "visible_output_parity": visible_output_parity,
        "reasoning_parity": reasoning_parity,
        "completion_parity": completion_parity,
        "finish_reason_parity": finish_reason_parity,
        "computational_parity": computational_parity,
        "both_have_visible_content": both_have_visible_content,
        "answer_complete": answer_complete,
        "task_valid": task_valid,
        "exact_output_parity": exact_output_parity,
    }


def evaluate_calibration_spread(tps_values, *, ok_max=1.10, confirm_max=1.20):
    """Evaluate A/A calibration stability (max/min) and return proceed/confirm_third/suspend."""
    vals = [float(v) for v in tps_values if _is_number(v) and v > 0]
    if len(vals) < 2:
        return {
            "decision": "insufficient",
            "spread_ratio": None,
            "baseline_tps": max(vals) if vals else None,
            "median_tps": statistics.median(vals) if vals else None,
        }
    spread = max(vals) / min(vals)
    if spread <= ok_max:
        decision = "proceed"
    elif len(vals) == 2 and spread <= confirm_max:
        decision = "confirm_third"
    elif spread <= confirm_max:
        decision = "proceed"
    else:
        decision = "suspend"
    return {
        "decision": decision,
        "spread_ratio": spread,
        "baseline_tps": max(vals),
        "median_tps": statistics.median(vals),
    }


def _is_slow(req, slow_regime_tps, slow_regime_min_tokens):
    comp = req.get("completion_tokens")
    if not isinstance(comp, int) or comp < slow_regime_min_tokens:
        return False
    tps = effective_decode_tps(req)
    return tps is not None and slow_regime_tps is not None and tps <= slow_regime_tps


def _compute_baseline_tps(pair_results, control_arm, slow_regime_min_tokens, baseline_tps_by_workload=None):
    """Build order-symmetric per-workload reference t/s using max observed control throughput."""
    refs = {}
    if baseline_tps_by_workload:
        for k, v in baseline_tps_by_workload.items():
            if _is_number(v) and v > 0:
                refs[k] = float(v)
    for pair in pair_results:
        reqs = (pair.get("arms", {}).get(control_arm) or {}).get("requests", {})
        for wname, req in reqs.items():
            comp = req.get("completion_tokens")
            if not isinstance(comp, int) or comp < slow_regime_min_tokens:
                continue
            tps = effective_decode_tps(req)
            if tps is not None and tps > 0:
                prev = refs.get(wname)
                if prev is None or tps > prev:
                    refs[wname] = tps
    return refs


def _slow_threshold_for(wname, refs, slow_regime_ratio, slow_regime_tps):
    """Combine relative threshold (ratio * baseline) and optional absolute floor."""
    thresholds = []
    if slow_regime_ratio is not None and wname in refs:
        thresholds.append(slow_regime_ratio * refs[wname])
    if slow_regime_tps is not None:
        thresholds.append(slow_regime_tps)
    return max(thresholds) if thresholds else None


def classify_campaign(
    pair_results,
    *,
    control_arm="mtp_off",
    candidate_arms=("mtp_on",),
    slow_regime_ratio=0.75,
    slow_regime_tps=None,
    slow_regime_min_tokens=32,
    baseline_tps_by_workload=None,
):
    """Classify slow-regime occurrences using relative baseline threshold without dropping runs."""
    refs = _compute_baseline_tps(
        pair_results, control_arm, slow_regime_min_tokens, baseline_tps_by_workload
    )
    slow_control = []
    slow_candidates = []
    for pair in pair_results:
        pidx = pair["pair_index"]
        ctrl_reqs = (pair.get("arms", {}).get(control_arm) or {}).get("requests", {})
        for wname, req in ctrl_reqs.items():
            thr = _slow_threshold_for(wname, refs, slow_regime_ratio, slow_regime_tps)
            if _is_slow(req, thr, slow_regime_min_tokens):
                slow_control.append({
                    "pair_index": pidx,
                    "arm": control_arm,
                    "workload": wname,
                    "decode_tps": effective_decode_tps(req),
                    "threshold_tps": thr,
                    "baseline_tps": refs.get(wname),
                    "completion_tokens": req.get("completion_tokens"),
                })
        for cand_arm in candidate_arms:
            cand_reqs = (pair.get("arms", {}).get(cand_arm) or {}).get("requests", {})
            for wname, req in cand_reqs.items():
                thr = _slow_threshold_for(wname, refs, slow_regime_ratio, slow_regime_tps)
                if _is_slow(req, thr, slow_regime_min_tokens):
                    slow_candidates.append({
                        "pair_index": pidx,
                        "arm": cand_arm,
                        "workload": wname,
                        "decode_tps": effective_decode_tps(req),
                        "threshold_tps": thr,
                        "baseline_tps": refs.get(wname),
                        "completion_tokens": req.get("completion_tokens"),
                    })
    if slow_control:
        classification = "slow_regime_baseline_diagnostic_required"
    elif slow_candidates:
        classification = "mtp_regression_observed_retained"
    else:
        classification = "normal_regime"
    return {
        "regime_classification": classification,
        "control_arm": control_arm,
        "candidate_arms": list(candidate_arms),
        "slow_regime_ratio": slow_regime_ratio,
        "slow_regime_tps_floor": slow_regime_tps,
        "slow_regime_min_tokens": slow_regime_min_tokens,
        "baseline_tps_by_workload": refs,
        "slow_off_events": slow_control,
        "slow_on_events": slow_candidates,
        "slow_control_events": slow_control,
        "slow_candidate_events": slow_candidates,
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


def _aggregate_pair_comparison(pair_results, control_arm, candidate_arm):
    workloads = []
    seen = set()
    for pair in pair_results:
        for arm_name in (control_arm, candidate_arm):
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
        flags = {
            "visible_output_parity": True,
            "reasoning_parity": True,
            "completion_parity": True,
            "finish_reason_parity": True,
            "computational_parity": True,
            "answer_complete": True,
            "exact_output_parity": True,
        }

        for pair in pair_results:
            off_r = (pair.get("arms", {}).get(control_arm) or {}).get("requests", {}).get(wname)
            on_r = (pair.get("arms", {}).get(candidate_arm) or {}).get("requests", {}).get(wname)
            if not off_r or not on_r:
                continue
            off_tps = effective_decode_tps(off_r)
            on_tps = effective_decode_tps(on_r)
            off_ra = (off_r.get("req_metrics") or {}).get("read_amplification_bytes_per_token")
            on_ra = (on_r.get("req_metrics") or {}).get("read_amplification_bytes_per_token")
            p_flags = evaluate_pair_parity(off_r, on_r)
            for k in flags:
                if not p_flags[k]:
                    flags[k] = False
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
                "control_arm": control_arm,
                "candidate_arm": candidate_arm,
                "off_decode_tps": off_tps,
                "on_decode_tps": on_tps,
                "decode_ratio_on_over_off": dr,
                "total_time_ratio_on_over_off": tr,
                "ttft_ratio_on_over_off": fr,
                "read_amp_ratio_on_over_off": rar,
                **p_flags,
            })

        by_workload[wname] = {
            "control_arm": control_arm,
            "candidate_arm": candidate_arm,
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
            "all_visible_output_parity": flags["visible_output_parity"] if pair_entries else None,
            "all_reasoning_parity": flags["reasoning_parity"] if pair_entries else None,
            "all_completion_parity": flags["completion_parity"] if pair_entries else None,
            "all_finish_reason_parity": flags["finish_reason_parity"] if pair_entries else None,
            "all_computational_parity": flags["computational_parity"] if pair_entries else None,
            "all_answer_complete": flags["answer_complete"] if pair_entries else None,
            "all_exact_output_parity": flags["exact_output_parity"] if pair_entries else None,
        }
    return by_workload


def aggregate_pairs(
    pair_results,
    *,
    control_arm="mtp_off",
    candidate_arm="mtp_on",
    compare="off-on",
    slow_regime_ratio=0.75,
    slow_regime_tps=None,
    slow_regime_min_tokens=32,
    baseline_tps_by_workload=None,
):
    """Compute per-workload paired ratios, parity breakdown, and slow-regime classification."""
    if compare == "three-way":
        ctrl, cands = "mtp_off", ("mtp_adaptive", "mtp_full")
        workloads = _aggregate_pair_comparison(pair_results, "mtp_off", "mtp_adaptive")
        comparisons = {
            "adaptive_vs_off": workloads,
            "full_vs_off": _aggregate_pair_comparison(pair_results, "mtp_off", "mtp_full"),
            "full_vs_adaptive": _aggregate_pair_comparison(pair_results, "mtp_adaptive", "mtp_full"),
        }
    elif compare == "adaptive-full":
        ctrl, cands = "mtp_adaptive", ("mtp_full",)
        workloads = _aggregate_pair_comparison(pair_results, "mtp_adaptive", "mtp_full")
        comparisons = {"full_vs_adaptive": workloads}
    else:
        ctrl, cands = control_arm, (candidate_arm,)
        workloads = _aggregate_pair_comparison(pair_results, control_arm, candidate_arm)
        comparisons = {f"{candidate_arm}_vs_{control_arm}": workloads}

    return {
        "compare": compare,
        "regime": classify_campaign(
            pair_results,
            control_arm=ctrl,
            candidate_arms=cands,
            slow_regime_ratio=slow_regime_ratio,
            slow_regime_tps=slow_regime_tps,
            slow_regime_min_tokens=slow_regime_min_tokens,
            baseline_tps_by_workload=baseline_tps_by_workload,
        ),
        "workloads": workloads,
        "comparisons": comparisons,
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
    p.add_argument("--compare", choices=("off-on", "adaptive-full", "three-way"), default="off-on")
    p.add_argument("--pairs", type=int, default=None)
    p.add_argument("--suite", choices=("screen", "full", "italian-vocab"), default="screen")
    p.add_argument("--draft-rows", choices=mtp.MTP_PROFILE["mtp"]["draft_rows_modes"], default="adaptive")
    p.add_argument("--mtp-depth", choices=mtp.MTP_PROFILE["mtp"]["depth_modes"], default="auto")
    p.add_argument("--mtp-prefill", choices=mtp.MTP_PROFILE["mtp"]["prefill_policies"], default="auto")
    tel_grp = p.add_mutually_exclusive_group()
    tel_grp.add_argument("--req-telemetry", dest="req_telemetry", action="store_true", default=True)
    tel_grp.add_argument("--no-req-telemetry", dest="req_telemetry", action="store_false")
    p.add_argument("--slow-regime-ratio", type=float, default=0.75)
    p.add_argument("--slow-regime-tps", type=float, default=None)
    p.add_argument("--slow-regime-min-tokens", type=int, default=32)
    p.add_argument("--calibrate-aa", action="store_true")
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

    schedule = build_pair_schedule(args.order, args.pairs, compare=args.compare)
    control_arm, candidate_arms = compare_roles(args.compare)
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
        "compare": args.compare,
        "order": args.order,
        "schedule": schedule,
        "cache_policy": "static",
        "mtp_config": {
            "draft_rows": args.draft_rows,
            "mtp_depth": args.mtp_depth,
            "mtp_prefill": args.mtp_prefill,
            "req_telemetry": args.req_telemetry,
        },
        "slow_regime_ratio": args.slow_regime_ratio,
        "slow_regime_tps": args.slow_regime_tps,
        "slow_regime_min_tokens": args.slow_regime_min_tokens,
        "calibrate_aa": args.calibrate_aa,
        "calibration": None,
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

            baseline_tps_by_workload = None
            if args.calibrate_aa:
                long_min = max(128, args.slow_regime_min_tokens)
                cal_spec = next(
                    (sp for sp in suite if sp["max_tokens"] >= long_min and not sp["followup_kind"]),
                    next(
                        (sp for sp in suite if sp["max_tokens"] >= args.slow_regime_min_tokens and not sp["followup_kind"]),
                        suite[0],
                    ),
                )
                cal_cfg = arm_config(control_arm, args.draft_rows)
                cal_dest = out / "calibration-aa"
                cal_dest.mkdir()
                cal_log = cal_dest / "server.log"
                cal_env = mtp.mtp_env(
                    cache_policy="static",
                    mtp_prefill=args.mtp_prefill,
                    mtp_depth=args.mtp_depth,
                    draft_rows=cal_cfg["draft_rows"],
                    req_telemetry=args.req_telemetry,
                )
                cal_cmd = [
                    str(source / "ds4-server"),
                    *engine.profile_flags(model),
                    *mtp.mtp_flags("server", mtp_enabled=cal_cfg["mtp_enabled"]),
                    "--ctx", str(args.ctx),
                    "--host", "127.0.0.1",
                    "--port", str(args.port),
                ]
                cal_baseline = local.snapshot(base)["memory"]
                cal_samples = []
                cal_proc = None
                cal_runs = []
                stage("calibrate-aa")
                port_free(args.port)
                try:
                    with cal_log.open("w") as log:
                        started = time.monotonic()
                        cal_proc = subprocess.Popen(
                            cal_cmd, cwd=source, env=cal_env,
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                        )
                        def cal_check():
                            if cal_proc is None or cal_proc.poll() is not None:
                                raise RuntimeError("calibration server exited")
                            return guard(cal_baseline, cal_samples)
                        deadline = started + 300
                        while time.monotonic() < deadline:
                            cal_check()
                            try:
                                with serve.OPENER.open(f"http://127.0.0.1:{args.port}/v1/models", timeout=2) as res:
                                    ids = serve.model_ids(json.load(res))
                                if not serve.ALIASES <= ids:
                                    raise RuntimeError("model aliases missing")
                                break
                            except OSError:
                                time.sleep(0.5)
                        else:
                            raise RuntimeError("calibration server readiness timeout")
                        for idx in range(2):
                            res = guarded_request(args.port, cal_spec, cal_check)
                            tps = effective_decode_tps(res)
                            cal_runs.append({"run": idx, "completion_tokens": res["completion_tokens"], "decode_tps": tps})
                        cal_tps = [x["decode_tps"] for x in cal_runs if x["decode_tps"] is not None]
                        cal_eval = evaluate_calibration_spread(cal_tps)
                        if cal_eval["decision"] == "confirm_third":
                            res = guarded_request(args.port, cal_spec, cal_check)
                            tps = effective_decode_tps(res)
                            cal_runs.append({"run": 2, "completion_tokens": res["completion_tokens"], "decode_tps": tps})
                            cal_tps = [x["decode_tps"] for x in cal_runs if x["decode_tps"] is not None]
                            cal_eval = evaluate_calibration_spread(cal_tps)
                finally:
                    if cal_proc is not None and cal_proc.poll() is None:
                        base.stop(cal_proc)
                port_free(args.port)
                if cal_eval["baseline_tps"] is not None:
                    baseline_tps_by_workload = {cal_spec["name"]: cal_eval["baseline_tps"]}
                report["calibration"] = {
                    "arm": control_arm,
                    "workload": cal_spec["name"],
                    "runs": cal_runs,
                    "calibration_baseline_tps": cal_eval["baseline_tps"],
                    "calibration_median_tps": cal_eval["median_tps"],
                    "aa_spread_ratio": cal_eval["spread_ratio"],
                    "decision": cal_eval["decision"],
                }
                save()
                if cal_eval["decision"] == "suspend":
                    report["status"] = "suspended_unstable_calibration_diagnostic_required"
                    report["stage"] = "done"
                    save()
                    return

            suspended_mid_campaign = False
            for pair_info in schedule:
                pidx = pair_info["pair_index"]
                pair_record = {"pair_index": pidx, "order": pair_info["arms"], "arms": {}}
                report["pairs"].append(pair_record)
                for arm_name in pair_info["arms"]:
                    acfg = arm_config(arm_name, args.draft_rows)
                    mtp_on = acfg["mtp_enabled"]
                    arm_draft_rows = acfg["draft_rows"]
                    stage(f"pair{pidx}-{arm_name}-startup")
                    engine.busy()
                    port_free(args.port)
                    regression.unchanged(model, identity)
                    dest = out / f"pair{pidx}-{arm_name}"
                    dest.mkdir()
                    arm = {
                        "arm": arm_name,
                        "mtp_enabled": mtp_on,
                        "draft_rows": arm_draft_rows,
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
                        draft_rows=arm_draft_rows,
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
                                req_metrics = extract_validated_req_metrics(
                                    final_log,
                                    result.get("response_id"),
                                    require_telemetry=args.req_telemetry,
                                    expected_completion_tokens=result.get("completion_tokens"),
                                    expected_reasoning_tokens=result.get("reasoning_tokens"),
                                )
                                if req_metrics and isinstance(req_metrics.get("mtp"), dict):
                                    vc = req_metrics["mtp"].get("verify_cycles", 0)
                                    if not mtp_on and vc != 0:
                                        raise RuntimeError(f"unexpected MTP verify cycles on {arm_name}: {vc}")
                                    eligible_verify_total += vc
                                result["req_metrics"] = req_metrics
                                result["native_decode"] = decode_log(final_log, result["completion_tokens"])
                                result["effective_decode_tps"] = effective_decode_tps(result)
                                result["answer_complete"] = is_answer_complete(result, spec["enable_thinking"])
                                result["task_validation"] = validate_workload_answer(wname, content)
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

                inter_regime = classify_campaign(
                    report["pairs"],
                    control_arm=control_arm,
                    candidate_arms=candidate_arms,
                    slow_regime_ratio=args.slow_regime_ratio,
                    slow_regime_tps=args.slow_regime_tps,
                    slow_regime_min_tokens=args.slow_regime_min_tokens,
                    baseline_tps_by_workload=baseline_tps_by_workload,
                )
                pair_record["intermediate_regime"] = inter_regime
                save()
                if inter_regime["regime_classification"] == "slow_regime_baseline_diagnostic_required":
                    suspended_mid_campaign = True
                    break

            report["summary"] = aggregate_pairs(
                report["pairs"],
                control_arm=control_arm,
                candidate_arm=candidate_arms[0],
                compare=args.compare,
                slow_regime_ratio=args.slow_regime_ratio,
                slow_regime_tps=args.slow_regime_tps,
                slow_regime_min_tokens=args.slow_regime_min_tokens,
                baseline_tps_by_workload=baseline_tps_by_workload,
            )
            regime_cls = report["summary"]["regime"]["regime_classification"]
            if suspended_mid_campaign or regime_cls == "slow_regime_baseline_diagnostic_required":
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

    # 1. SSE parsing with response_id, reasoning_content, reasoning_tokens and #1408 timings
    chunks = [
        row({"id": "chatcmpl-sse1", "choices": [{"delta": {"role": "assistant"}, "finish_reason": None}]}),
        row({"id": "chatcmpl-sse1", "choices": [{"delta": {"reasoning_content": "step 1 "}, "finish_reason": None}]}),
        row({"id": "chatcmpl-sse1", "choices": [{"delta": {"content": "42"}, "finish_reason": None}]}),
        row({"id": "chatcmpl-sse1", "choices": [{"delta": {}, "finish_reason": "stop"}]}),
        row({
            "id": "chatcmpl-sse1",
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
    assert r["response_id"] == "chatcmpl-sse1"
    assert r["has_visible_content"] is True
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

    # 4. Pair schedule generation (off-on, adaptive-full, three-way)
    assert build_pair_schedule("off-on") == [{"pair_index": 0, "arms": ["mtp_off", "mtp_on"]}]
    assert build_pair_schedule("on-off") == [{"pair_index": 0, "arms": ["mtp_on", "mtp_off"]}]
    assert build_pair_schedule("abba") == [
        {"pair_index": 0, "arms": ["mtp_off", "mtp_on"]},
        {"pair_index": 1, "arms": ["mtp_on", "mtp_off"]},
    ]
    assert len(build_pair_schedule("abba", pairs=4)) == 4
    assert build_pair_schedule("abba", pairs=4)[3]["arms"] == ["mtp_on", "mtp_off"]
    assert build_pair_schedule("abba", compare="adaptive-full") == [
        {"pair_index": 0, "arms": ["mtp_adaptive", "mtp_full"]},
        {"pair_index": 1, "arms": ["mtp_full", "mtp_adaptive"]},
    ]
    assert build_pair_schedule("abba", compare="three-way") == [
        {"pair_index": 0, "arms": ["mtp_off", "mtp_adaptive", "mtp_full"]},
        {"pair_index": 1, "arms": ["mtp_full", "mtp_adaptive", "mtp_off"]},
    ]

    # 5. Suite builders
    assert len(build_suite("italian-vocab")) == 4
    assert len(build_suite("screen")) == 7
    assert len(build_suite("full")) == 10

    # 6. Mandatory req_metrics validation & timestamped server_log() format
    sample_json = json.dumps({
        "req_id": "chatcmpl-sse1",
        "finish": "stop",
        "prompt_tokens": 100,
        "cached_tokens": 0,
        "completion_tokens": 64,
        "reasoning_tokens": 0,
        "prompt_ms": 300,
        "predicted_ms": 2500,
        "mtp": {"verify_cycles": 32, "plain_cycles": 0, "first_proposed": 32, "first_accepted": 20, "emitted_tokens": 52},
        "moe_decode": {
            "layer_visits": 1280, "unique_experts": 15360, "hits": 16000,
            "extra_batch_hits": 4000, "misses": 3200, "pread_bytes": 6400000000, "pread_ms": 1280,
        },
    })
    ts_tail = f"1226 11:19:30 kn-req-metrics {sample_json}\n"
    rm = extract_validated_req_metrics(ts_tail, "chatcmpl-sse1", require_telemetry=True)
    assert rm["read_amplification_bytes_per_token"] == 100000000.0
    assert rm["pread_wall_ms_per_token"] == 20.0
    for bad_tail, rid in (
        ("no metrics here\n", "chatcmpl-sse1"),
        (ts_tail + ts_tail, "chatcmpl-sse1"),
        (ts_tail, "chatcmpl-WRONG"),
    ):
        try:
            extract_validated_req_metrics(bad_tail, rid, require_telemetry=True)
        except RuntimeError:
            pass
        else:
            raise AssertionError(f"invalid telemetry accepted for rid={rid}")

    # 7. Deterministic task validators
    good_json = json.dumps({
        "alpha": {"id": "alpha", "unit": "C", "min_val": 0, "max_val": 100.5, "calibrated": True},
        "beta": {"id": "beta", "unit": "V", "min_val": 0, "max_val": 5, "calibrated": False},
        "gamma": {"id": "gamma", "unit": "Pa", "min_val": 10, "max_val": 200, "calibrated": True},
    })
    assert validate_workload_answer("json-structured", good_json)["pass"] is True
    assert validate_workload_answer("json-structured", '{"alpha":{}}')["pass"] is False
    assert validate_workload_answer("reasoning-math", "Il serbatoio si riempie in 675 minuti.")["pass"] is True
    assert validate_workload_answer("reasoning-math", "In 600 minuti.")["pass"] is False
    assert validate_workload_answer("reasoning-math", "")["pass"] is False

    # 8. Parity breakdown: empty visible content + differing reasoning + length -> FAIL
    def make_req(tps, total_s, ttft_s, sha, comp, ra, *, reasoning_sha=None, finish="stop", complete=True):
        return {
            "completion_tokens": comp,
            "total_seconds": total_s,
            "ttft_first_token_seconds": ttft_s,
            "output_sha256": sha,
            "reasoning_sha256": reasoning_sha,
            "finish_reason": finish,
            "answer_complete": complete,
            "timings": {"predicted_per_second": tps},
            "req_metrics": {"read_amplification_bytes_per_token": ra},
        }

    empty_sha = hashlib.sha256(b"").hexdigest()
    bad_a = make_req(12.0, 10.0, 0.5, empty_sha, 128, 100.0, reasoning_sha="r1", finish="length", complete=False)
    bad_b = make_req(12.0, 10.0, 0.5, empty_sha, 128, 100.0, reasoning_sha="r2", finish="length", complete=False)
    pf = evaluate_pair_parity(bad_a, bad_b)
    assert pf["visible_output_parity"] is True
    assert pf["reasoning_parity"] is False
    assert pf["answer_complete"] is False
    assert pf["exact_output_parity"] is False

    # 9. Relative slow-regime detection (11.5 tok/s HTTP is normal, not false positive)
    normal_http_pairs = [
        {
            "pair_index": 0,
            "arms": {
                "mtp_off": {"requests": {"code-long-greedy": make_req(11.5, 11.1, 0.5, "aaa", 128, 100.0)}},
                "mtp_on": {"requests": {"code-long-greedy": make_req(14.0, 9.2, 0.5, "aaa", 128, 115.0)}},
            },
        },
        {
            "pair_index": 1,
            "arms": {
                "mtp_off": {"requests": {"code-long-greedy": make_req(11.2, 11.4, 0.5, "aaa", 128, 100.0)}},
                "mtp_on": {"requests": {"code-long-greedy": make_req(13.8, 9.3, 0.5, "aaa", 128, 110.0)}},
            },
        },
    ]
    agg = aggregate_pairs(normal_http_pairs, slow_regime_ratio=0.75, slow_regime_tps=None, slow_regime_min_tokens=32)
    assert agg["regime"]["regime_classification"] == "normal_regime"
    w = agg["workloads"]["code-long-greedy"]
    assert w["all_exact_output_parity"] is True
    assert w["all_answer_complete"] is True
    assert w["decode_ratio_on_over_off"]["count"] == 2

    # Baseline drop 11.5 -> 7.5 (0.65 < 0.75) -> suspend & diagnose
    slow_base_pairs = [
        {
            "pair_index": 0,
            "arms": {
                "mtp_off": {"requests": {"code-long-greedy": make_req(11.5, 11.1, 0.5, "aaa", 128, 100.0)}},
                "mtp_on": {"requests": {"code-long-greedy": make_req(13.0, 9.8, 0.5, "aaa", 128, 110.0)}},
            },
        },
        {
            "pair_index": 1,
            "arms": {
                "mtp_off": {"requests": {"code-long-greedy": make_req(7.5, 17.0, 0.5, "aaa", 128, 100.0)}},
                "mtp_on": {"requests": {"code-long-greedy": make_req(9.0, 14.2, 0.5, "aaa", 128, 110.0)}},
            },
        },
    ]
    cls_base = classify_campaign(slow_base_pairs, slow_regime_ratio=0.75, slow_regime_tps=None, slow_regime_min_tokens=32)
    assert cls_base["regime_classification"] == "slow_regime_baseline_diagnostic_required"
    assert len(cls_base["slow_control_events"]) == 1

    # Candidate-only drop 11.5 -> 8.0 (0.70 < 0.75) -> retain as regression
    mtp_reg_pairs = [
        {
            "pair_index": 0,
            "arms": {
                "mtp_off": {"requests": {"code-long-greedy": make_req(11.5, 11.1, 0.5, "aaa", 128, 100.0)}},
                "mtp_on": {"requests": {"code-long-greedy": make_req(8.0, 16.0, 0.5, "aaa", 128, 160.0)}},
            },
        }
    ]
    cls_reg = classify_campaign(mtp_reg_pairs, slow_regime_ratio=0.75, slow_regime_tps=None, slow_regime_min_tokens=32)
    assert cls_reg["regime_classification"] == "mtp_regression_observed_retained"
    assert cls_reg["slow_control_events"] == [] and len(cls_reg["slow_candidate_events"]) == 1

    # 10. three-way aggregation produces all three pairwise views
    tw_pairs = [
        {
            "pair_index": 0,
            "arms": {
                "mtp_off": {"requests": {"prose-it-greedy": make_req(11.5, 11.1, 0.5, "aaa", 128, 100.0)}},
                "mtp_adaptive": {"requests": {"prose-it-greedy": make_req(14.0, 9.2, 0.5, "aaa", 128, 110.0)}},
                "mtp_full": {"requests": {"prose-it-greedy": make_req(13.0, 9.9, 0.5, "aaa", 128, 115.0)}},
            },
        }
    ]
    tw_agg = aggregate_pairs(tw_pairs, compare="three-way", slow_regime_ratio=0.75)
    assert set(tw_agg["comparisons"].keys()) == {"adaptive_vs_off", "full_vs_off", "full_vs_adaptive"}
    assert tw_agg["comparisons"]["full_vs_adaptive"]["prose-it-greedy"]["control_arm"] == "mtp_adaptive"
    assert tw_agg["comparisons"]["full_vs_adaptive"]["prose-it-greedy"]["candidate_arm"] == "mtp_full"

    # 11. 6-permutation three-way balance (each arm appears twice in every slot)
    six_sched = build_pair_schedule("abba", pairs=6, compare="three-way")
    assert len({tuple(p["arms"]) for p in six_sched}) == 6
    for slot in range(3):
        counts = {}
        for p in six_sched:
            arm = p["arms"][slot]
            counts[arm] = counts.get(arm, 0) + 1
        assert counts == {"mtp_off": 2, "mtp_adaptive": 2, "mtp_full": 2}

    # 12. Symmetric baseline stability: 12 -> 20 and 20 -> 12 both trigger diagnostic
    order_low_high = [
        {"pair_index": 0, "arms": {"mtp_off": {"requests": {"w": make_req(12.0, 10.0, 0.5, "a", 128, 100.0)}}}},
        {"pair_index": 1, "arms": {"mtp_off": {"requests": {"w": make_req(20.0, 6.0, 0.5, "a", 128, 100.0)}}}},
    ]
    order_high_low = [
        {"pair_index": 0, "arms": {"mtp_off": {"requests": {"w": make_req(20.0, 6.0, 0.5, "a", 128, 100.0)}}}},
        {"pair_index": 1, "arms": {"mtp_off": {"requests": {"w": make_req(12.0, 10.0, 0.5, "a", 128, 100.0)}}}},
    ]
    assert classify_campaign(order_low_high, slow_regime_ratio=0.75)["regime_classification"] == "slow_regime_baseline_diagnostic_required"
    assert classify_campaign(order_high_low, slow_regime_ratio=0.75)["regime_classification"] == "slow_regime_baseline_diagnostic_required"

    # 13. Truncated JSON has visible content + computational parity, NOT answer_complete
    trunc_a = make_req(12.0, 10.0, 0.5, hashlib.sha256(b'{"sensors":[').hexdigest(), 128, 100.0, finish="length", complete=False)
    trunc_a["has_visible_content"] = True
    trunc_a["task_validation"] = validate_workload_answer("json-structured", '{"sensors":[')
    trunc_a["answer_complete"] = is_answer_complete(trunc_a, False)
    trunc_b = dict(trunc_a)
    assert trunc_a["has_visible_content"] is True
    assert trunc_a["answer_complete"] is False
    assert trunc_a["task_validation"]["pass"] is False
    t_par = evaluate_pair_parity(trunc_a, trunc_b)
    assert t_par["computational_parity"] is True
    assert t_par["answer_complete"] is False
    assert t_par["task_valid"] is False
    assert t_par["exact_output_parity"] is False

    # 14. Strict telemetry invariants reject incomplete/empty/inconsistent records
    for bad_obj, exp_comp, exp_reas in (
        ({"req_id": "c"}, None, None),
        ({"req_id": "c", "completion_tokens": 10, "reasoning_tokens": 0, "mtp": {}, "moe_decode": {}}, 10, 0),
        ({
            "req_id": "c", "completion_tokens": 10, "reasoning_tokens": 0,
            "mtp": {"verify_cycles": 2, "plain_cycles": 0, "depth2_cycles": 2, "depth3_cycles": 0, "first_proposed": 2, "first_accepted": 3, "emitted_tokens": 4},
            "moe_decode": {"layer_visits": 10, "unique_experts": 10, "hits": 10, "extra_batch_hits": 2, "misses": 0, "pread_bytes": 0, "pread_ms": 0.0},
        }, 10, 0),
        ({
            "req_id": "c", "completion_tokens": 10, "reasoning_tokens": 0,
            "mtp": {"verify_cycles": 3, "plain_cycles": 0, "depth2_cycles": 1, "depth3_cycles": 1, "first_proposed": 3, "first_accepted": 1, "emitted_tokens": 4},
            "moe_decode": {"layer_visits": 10, "unique_experts": 10, "hits": 10, "extra_batch_hits": 2, "misses": 0, "pread_bytes": 0, "pread_ms": 0.0},
        }, 10, 0),
        ({
            "req_id": "c", "completion_tokens": 10, "reasoning_tokens": 0,
            "mtp": {"verify_cycles": 2, "plain_cycles": 0, "depth2_cycles": 2, "depth3_cycles": 0, "first_proposed": 2, "first_accepted": 1, "emitted_tokens": 3},
            "moe_decode": {"layer_visits": 10, "unique_experts": 10, "hits": 10, "extra_batch_hits": 12, "misses": 0, "pread_bytes": 0, "pread_ms": 0.0},
        }, 10, 0),
        ({
            "req_id": "c", "completion_tokens": 10, "reasoning_tokens": 0,
            "mtp": {"verify_cycles": 2, "plain_cycles": 0, "depth2_cycles": 2, "depth3_cycles": 0, "first_proposed": 2, "first_accepted": 1, "emitted_tokens": 3},
            "moe_decode": {"layer_visits": 10, "unique_experts": 10, "hits": 10, "extra_batch_hits": 2, "misses": 0, "pread_bytes": 0, "pread_ms": 0.0},
        }, 11, 0),
    ):
        try:
            extract_validated_req_metrics(
                "1226 11:19:30 kn-req-metrics " + json.dumps(bad_obj) + "\n",
                "c",
                require_telemetry=True,
                expected_completion_tokens=exp_comp,
                expected_reasoning_tokens=exp_reas,
            )
        except RuntimeError:
            pass
        else:
            raise AssertionError(f"bad telemetry invariant accepted: {bad_obj}")

    # 15. Calibration A/A spread gate & exact <= boundary
    assert evaluate_calibration_spread([20.0, 19.5])["decision"] == "proceed"
    assert evaluate_calibration_spread([20.0, 17.5])["decision"] == "confirm_third"
    assert evaluate_calibration_spread([20.0, 17.5, 19.0])["decision"] == "proceed"
    assert evaluate_calibration_spread([12.0, 20.0])["decision"] == "suspend"
    assert evaluate_calibration_spread([20.0, 17.5, 12.0])["decision"] == "suspend"
    assert _is_slow(make_req(12.0, 10.0, 0.5, "a", 128, 100.0), 12.0, 32) is True

    # 16. Strict reasoning-math final-answer check rejects excluded 675
    assert validate_workload_answer("reasoning-math", "Ho escluso 675 minuti. Risultato finale 720 minuti.")["pass"] is False
    assert validate_workload_answer("reasoning-math", "Passaggi intermedi.\nRisposta finale: 675 minuti")["pass"] is True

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
