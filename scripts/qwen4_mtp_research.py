#!/usr/bin/env python3
"""Opt-in Qwen4 MTP research profile helper/dry-run launcher (does not alter static2)."""
import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
import qwen4_engine as engine

MTP_PROFILE_PATH = ROOT / "profiles/qwen4/m6-32gb-static2-mtp-research.json"
MTP_PROFILE = json.loads(MTP_PROFILE_PATH.read_text())
CONTROL_PROFILE_PATH = ROOT / "profiles/qwen4/m6-32gb-static2.json"
SOURCE_MANIFEST_PATH = ROOT / "profiles/qwen4/native-source.json"


def mtp_flags(kind, mtp_enabled=True):
    """Return explicit MTP flags for cli/server; reject bench (unsupported)."""
    if kind == "bench":
        raise ValueError("ds4-bench does not support Qwen4 --mtp")
    if kind not in ("cli", "server"):
        raise ValueError(f"unsupported target kind: {kind}")
    if not mtp_enabled:
        return []
    key = "cli_flags" if kind == "cli" else "server_flags"
    return list(MTP_PROFILE["mtp"][key])


def mtp_env(cache_policy="static", mtp_prefill="auto", mtp_depth="auto", draft_rows="adaptive", req_telemetry=False):
    """Build sanitized env from qwen4_engine.profile_env with explicit MTP controls."""
    cfg = MTP_PROFILE["mtp"]
    if mtp_prefill not in cfg["prefill_policies"]:
        raise ValueError(f"invalid mtp_prefill: {mtp_prefill}")
    if mtp_depth not in cfg["depth_modes"]:
        raise ValueError(f"invalid mtp_depth: {mtp_depth}")
    if draft_rows not in cfg["draft_rows_modes"]:
        raise ValueError(f"invalid draft_rows: {draft_rows}")
    env = engine.profile_env(cache_policy)
    env["DS4_QWEN4_MTP_PREFILL"] = mtp_prefill
    if mtp_depth != "auto":
        env["DS4_QWEN4_MTP_DEPTH"] = mtp_depth
    if draft_rows == "full":
        env["DS4_QWEN4_MTP_DRAFT_ROWS"] = "0"
    if req_telemetry:
        env["DS4_KN_REQ_TELEMETRY"] = "1"
    return env


def _derive_request_metrics(entry):
    """Compute derived MTP and MoE read-amplification metrics on a parsed kn-req-metrics object."""
    derived = {}
    completion = entry.get("completion_tokens")
    valid_completion = isinstance(completion, (int, float)) and not isinstance(completion, bool) and completion > 0

    moe_dec = entry.get("moe_decode") if isinstance(entry.get("moe_decode"), dict) else {}
    pread_bytes = moe_dec.get("pread_bytes")
    pread_ms = moe_dec.get("pread_ms")
    unique_exp = moe_dec.get("unique_experts")
    layer_visits = moe_dec.get("layer_visits")
    hits = moe_dec.get("hits")
    extra_hits = moe_dec.get("extra_batch_hits")
    misses = moe_dec.get("misses")

    derived["read_amplification_bytes_per_token"] = (
        pread_bytes / completion
        if valid_completion and isinstance(pread_bytes, (int, float)) and not isinstance(pread_bytes, bool)
        else None
    )
    derived["pread_wall_ms_per_token"] = (
        pread_ms / completion
        if valid_completion and isinstance(pread_ms, (int, float)) and not isinstance(pread_ms, bool)
        else None
    )
    derived["unique_experts_per_layer"] = (
        unique_exp / layer_visits
        if isinstance(unique_exp, (int, float)) and not isinstance(unique_exp, bool)
        and isinstance(layer_visits, (int, float)) and not isinstance(layer_visits, bool)
        and layer_visits > 0
        else None
    )
    if (
        isinstance(hits, int) and not isinstance(hits, bool)
        and isinstance(misses, int) and not isinstance(misses, bool)
    ):
        denom = hits + misses
        derived["selection_hit_rate"] = hits / denom if denom > 0 else None
        if isinstance(extra_hits, int) and not isinstance(extra_hits, bool):
            true_hits = max(0, hits - extra_hits)
            true_denom = true_hits + misses
            derived["true_resident_hits"] = true_hits
            derived["true_resident_hit_rate"] = true_hits / true_denom if true_denom > 0 else None
        else:
            derived["true_resident_hits"] = None
            derived["true_resident_hit_rate"] = None
    else:
        derived["selection_hit_rate"] = None
        derived["true_resident_hits"] = None
        derived["true_resident_hit_rate"] = None

    mtp = entry.get("mtp") if isinstance(entry.get("mtp"), dict) else {}
    vc = mtp.get("verify_cycles")
    pc = mtp.get("plain_cycles", 0)
    emitted = mtp.get("emitted_tokens")
    p1 = mtp.get("first_proposed")
    a1 = mtp.get("first_accepted")
    p2 = mtp.get("second_proposed")
    a2 = mtp.get("second_accepted")
    red = mtp.get("draft_vocab_reduced")
    full = mtp.get("draft_vocab_full")

    vc_ok = isinstance(vc, int) and not isinstance(vc, bool) and vc >= 0
    pc_ok = isinstance(pc, int) and not isinstance(pc, bool) and pc >= 0
    em_ok = isinstance(emitted, (int, float)) and not isinstance(emitted, bool)
    total_cycles = (vc + pc) if (vc_ok and pc_ok) else None
    derived["total_cycles"] = total_cycles
    derived["tokens_per_cycle"] = (
        emitted / total_cycles
        if em_ok and total_cycles is not None and total_cycles > 0
        else None
    )
    derived["tokens_per_verify_cycle"] = (
        (emitted - pc) / vc
        if em_ok and vc_ok and pc_ok and vc > 0 and emitted >= pc
        else None
    )
    derived["client_tokens_per_cycle"] = (
        completion / total_cycles
        if valid_completion and total_cycles is not None and total_cycles > 0
        else None
    )
    derived["first_accept_rate"] = (
        a1 / p1
        if isinstance(a1, (int, float)) and not isinstance(a1, bool)
        and isinstance(p1, (int, float)) and not isinstance(p1, bool)
        and p1 > 0
        else None
    )
    derived["second_accept_rate"] = (
        a2 / p2
        if isinstance(a2, (int, float)) and not isinstance(a2, bool)
        and isinstance(p2, (int, float)) and not isinstance(p2, bool)
        and p2 > 0
        else None
    )
    if (
        isinstance(red, int) and not isinstance(red, bool)
        and isinstance(full, int) and not isinstance(full, bool)
        and (red + full) > 0
    ):
        derived["reduced_vocab_fraction"] = red / (red + full)
    else:
        derived["reduced_vocab_fraction"] = None

    out = dict(entry)
    out.update(derived)
    return out


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_REQ_METRICS_RE = re.compile(r"^(?:\d{4}\s+\d{2}:\d{2}:\d{2}\s+)?kn-req-metrics\s+(.*)$")
_NATIVE_TEARDOWN_RE = re.compile(
    r"^(?:\d{4}\s+\d{2}:\d{2}:\d{2}\s+)?ds4:\s+(?P<model>\S+)\s+mtp:\s+(?P<cycles>\d+)\s+verify cycles,\s+"
    r"(?P<accepted>\d+)\s+first drafts accepted\s*\((?P<pct>\d+(?:\.\d+)?)%\)\s*$",
    re.IGNORECASE,
)


def parse_mtp_telemetry(raw_log):
    """Extract MTP acceptance/cycle/timing lines, per-request metrics, cache plans and worker audit."""
    mtp_lines = []
    session_summaries = []
    request_metrics = []
    malformed_lines = []
    cycles = None
    accepted = None

    for raw_line in raw_log.splitlines():
        line = _ANSI_RE.sub("", raw_line).strip()
        if not line:
            continue
        m_req = _REQ_METRICS_RE.match(line)
        if m_req:
            payload = m_req.group(1).strip()
            try:
                parsed = json.loads(payload)
            except (json.JSONDecodeError, ValueError):
                malformed_lines.append(line)
                continue
            if not isinstance(parsed, dict):
                malformed_lines.append(line)
                continue
            request_metrics.append(_derive_request_metrics(parsed))
            continue

        if re.search(r"\b(?:mtp|spec)\b", line, re.IGNORECASE) and re.search(
            r"(?:cycle|accept|draft|timing|reject|ms|tok)", line, re.IGNORECASE
        ):
            mtp_lines.append(line)
            m_native = _NATIVE_TEARDOWN_RE.match(line)
            if m_native:
                c_val = int(m_native.group("cycles"))
                a_val = int(m_native.group("accepted"))
                p_val = float(m_native.group("pct"))
                session_summaries.append({
                    "model": m_native.group("model"),
                    "cycles": c_val,
                    "accepted": a_val,
                    "accept_pct": p_val,
                    "line": line,
                })
                cycles = c_val
                accepted = a_val
                continue

            m_c = re.search(r"cycles?\s*[=:]\s*(\d+)", line, re.IGNORECASE)
            m_a = re.search(r"accept(?:ed)?\s*[=:]\s*(\d+)", line, re.IGNORECASE)
            if m_c or m_a:
                if m_c:
                    cycles = int(m_c.group(1))
                if m_a:
                    accepted = int(m_a.group(1))
                if m_c and m_a:
                    pct = round(100.0 * accepted / cycles, 1) if cycles > 0 else 0.0
                    session_summaries.append({
                        "model": None,
                        "cycles": cycles,
                        "accepted": accepted,
                        "accept_pct": pct,
                        "line": line,
                    })
            elif re.search(r"verify cycles|first drafts accepted", line, re.IGNORECASE):
                malformed_lines.append(line)

    total_cycles = sum(s["cycles"] for s in session_summaries) if session_summaries else None
    total_accepted = sum(s["accepted"] for s in session_summaries) if session_summaries else None

    cache_plans = []
    for line in raw_log.splitlines():
        if "cache_experts" in line:
            m = re.search(r"cache_experts\s*[=:]\s*(\d+)", line)
            if m:
                cache_plans.append({"cache_experts": int(m.group(1)), "line": line.strip()})
    pools = re.findall(r"^kn-pool threads=(\d+)$", raw_log, re.M)
    workers = re.findall(r"^kn-worker id=(\d+) qos=(\d+) relative=(-?\d+)$", raw_log, re.M)
    worker_audit = {
        "pool_threads": [int(x) for x in pools],
        "worker_count": len(workers),
        "qos": sorted({int(x[1]) for x in workers}),
        "relative_priority": sorted({int(x[2]) for x in workers}),
    }
    return {
        "present": bool(mtp_lines or request_metrics),
        "line_count": len(mtp_lines),
        "lines": mtp_lines,
        "cycles": cycles,
        "accepted": accepted,
        "total_cycles": total_cycles,
        "total_accepted": total_accepted,
        "session_summaries": session_summaries,
        "request_metrics": request_metrics,
        "malformed_lines": malformed_lines,
        "cache_plans": cache_plans,
        "worker_audit": worker_audit,
    }


def build_command(args):
    """Build resolved command and effective env manifest without executing anything."""
    ctx = args.ctx if args.ctx is not None else MTP_PROFILE["context"]["default"]
    if ctx not in MTP_PROFILE["context"]["allowed"]:
        raise ValueError(f"context {ctx} not in allowed {MTP_PROFILE['context']['allowed']}")
    flags = engine.profile_flags(args.model) + mtp_flags(args.kind, mtp_enabled=not args.mtp_off)
    if args.kind == "cli":
        flags += ["--ctx", str(ctx), "-n", str(args.tokens), "--temp", "0", "--seed", "42", "--nothink"]
        if args.prompt_file:
            flags += ["--prompt-file", str(args.prompt_file)]
    else:
        flags += ["--ctx", str(ctx), "--host", "127.0.0.1", "--port", str(args.port)]
    env = mtp_env(
        cache_policy=args.cache_policy,
        mtp_prefill=args.mtp_prefill,
        mtp_depth=args.mtp_depth,
        draft_rows=args.draft_rows,
        req_telemetry=args.req_telemetry,
    )
    binary_name = "ds4" if args.kind == "cli" else "ds4-server"
    binary_path = str(args.build_dir / "source" / binary_name) if args.build_dir else binary_name
    filtered_env = {k: v for k, v in sorted(env.items()) if k.startswith(("DS4_", "KN_"))}
    return {
        "profile_id": MTP_PROFILE["id"],
        "control_profile_id": MTP_PROFILE["control_profile"],
        "status": MTP_PROFILE["status"],
        "kind": args.kind,
        "mtp_enabled": not args.mtp_off,
        "context": ctx,
        "cache_policy": args.cache_policy,
        "command": [binary_path, *flags],
        "effective_env": filtered_env,
        "estimated_extra_graph_mib": MTP_PROFILE["mtp"]["estimated_extra_graph_mib"],
    }


def self_test():
    control = json.loads(CONTROL_PROFILE_PATH.read_text())
    assert control["id"] == "qwen4-m6-32gb-static2"
    assert control["mtp"] is False
    assert MTP_PROFILE["control_profile"] == control["id"]
    for key in ("model", "hardware", "cache", "workers", "session_count", "source_base", "phase_patch_sha256"):
        assert MTP_PROFILE[key] == control[key], f"profile drift on {key}"
    assert MTP_PROFILE["context"]["allowed"] == control["context"]["allowed"]
    assert MTP_PROFILE["context"]["default"] == 4096
    assert MTP_PROFILE["mtp"]["enabled"] is True

    # Validate candidate source manifest when present; otherwise verify static2 control.
    candidate_manifest_path = ROOT / "profiles/qwen4/p0-candidate-source.json"
    if candidate_manifest_path.is_file():
        import hashlib, subprocess
        cand = json.loads(candidate_manifest_path.read_text())
        assert cand["profile_id"] == "qwen4-m6-32gb-static2-p0-candidate"
        for rel, expected_sha in cand["files"].items():
            actual_sha = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
            assert actual_sha == expected_sha, f"candidate hash drift on {rel}"
        base_commit = cand["base_commit"]
        unchanged = "profiles/qwen4/m6-32gb-static2.json"
        base_bytes = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{base_commit}:{unchanged}"])
        assert (ROOT / unchanged).read_bytes() == base_bytes, f"control file modified: {unchanged}"
    manifest = engine.source_manifest(ROOT)
    assert manifest["profile_id"] == control["id"]
    assert SOURCE_MANIFEST_PATH.is_file()

    # mtp_flags behavior
    assert mtp_flags("cli", True) == ["--mtp", "--mtp-timing", "--mtp-exact-sampling"]
    assert mtp_flags("server", True) == ["--mtp", "--mtp-timing", "--mtp-exact-sampling"]
    assert mtp_flags("cli", False) == []
    assert mtp_flags("server", False) == []
    try:
        mtp_flags("bench", True)
    except ValueError:
        pass
    else:
        raise AssertionError("bench must be rejected for Qwen4 MTP")

    # mtp_env behavior (strips inherited overrides and validates args)
    env_default = mtp_env()
    assert env_default["DS4_QWEN4_MTP_PREFILL"] == "auto"
    assert "DS4_QWEN4_MTP_DEPTH" not in env_default
    assert "DS4_QWEN4_MTP_DRAFT_ROWS" not in env_default
    assert env_default["DS4_KN_QWEN4_CACHE_POLICY"] == "static"

    env_custom = mtp_env(cache_policy="cold-grow", mtp_prefill="off", mtp_depth="3", draft_rows="full")
    assert env_custom["DS4_KN_QWEN4_CACHE_POLICY"] == "cold-grow"
    assert env_custom["DS4_QWEN4_MTP_PREFILL"] == "off"
    assert env_custom["DS4_QWEN4_MTP_DEPTH"] == "3"
    assert env_custom["DS4_QWEN4_MTP_DRAFT_ROWS"] == "0"

    for bad_kwargs in (
        {"mtp_prefill": "on"},
        {"mtp_depth": "4"},
        {"draft_rows": "98304"},
        {"cache_policy": "dynamic"},
    ):
        try:
            mtp_env(**bad_kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid mtp_env accepted: {bad_kwargs}")

    # Telemetry parser checks
    empty = parse_mtp_telemetry("plain log with no speculative entries\n")
    assert empty["present"] is False and empty["cycles"] is None and empty["accepted"] is None
    assert empty["session_summaries"] == [] and empty["total_cycles"] is None and empty["total_accepted"] is None
    assert empty["request_metrics"] == [] and empty["malformed_lines"] == []

    # Legacy key/value line check
    fixture = (
        "kn-pool threads=4\n"
        "kn-worker id=0 qos=17 relative=0\n"
        "kn-worker id=1 qos=17 relative=0\n"
        "kn-worker id=2 qos=17 relative=0\n"
        "kn-worker id=3 qos=17 relative=0\n"
        "cache_experts=701\n"
        "ds4: mtp timing cycles=12 accepted=9 draft=112.4ms verify=230.1ms\n"
    )
    parsed = parse_mtp_telemetry(fixture)
    assert parsed["present"] is True
    assert parsed["line_count"] == 1
    assert parsed["cycles"] == 12
    assert parsed["accepted"] == 9
    assert parsed["total_cycles"] == 12
    assert parsed["total_accepted"] == 9
    assert len(parsed["session_summaries"]) == 1
    assert parsed["cache_plans"][0]["cache_experts"] == 701
    assert parsed["worker_audit"]["pool_threads"] == [4]
    assert parsed["worker_audit"]["worker_count"] == 4
    assert parsed["worker_audit"]["qos"] == [17]

    # Exact native teardown format emitted by ds4.c
    native_line = "ds4: Qwen4-35B-A3B mtp: 11 verify cycles, 7 first drafts accepted (63.6%)\n"
    parsed_native = parse_mtp_telemetry(native_line)
    assert parsed_native["present"] is True
    assert parsed_native["cycles"] == 11
    assert parsed_native["accepted"] == 7
    assert parsed_native["total_cycles"] == 11
    assert parsed_native["total_accepted"] == 7
    assert len(parsed_native["session_summaries"]) == 1
    assert parsed_native["session_summaries"][0]["model"] == "Qwen4-35B-A3B"
    assert parsed_native["session_summaries"][0]["accept_pct"] == 63.6
    assert parsed_native["malformed_lines"] == []

    # Repeated teardown summaries
    repeated = (
        "ds4: Qwen4-35B-A3B mtp: 11 verify cycles, 7 first drafts accepted (63.6%)\n"
        "ds4: Qwen4-35B-A3B mtp: 5 verify cycles, 4 first drafts accepted (80.0%)\n"
    )
    parsed_rep = parse_mtp_telemetry(repeated)
    assert len(parsed_rep["session_summaries"]) == 2
    assert parsed_rep["cycles"] == 5 and parsed_rep["accepted"] == 4
    assert parsed_rep["total_cycles"] == 16 and parsed_rep["total_accepted"] == 11

    # Malformed teardown summary line
    bad_summary = "ds4: Qwen4-35B-A3B mtp: bad verify cycles, ? first drafts accepted\n"
    parsed_bad = parse_mtp_telemetry(bad_summary)
    assert parsed_bad["present"] is True
    assert parsed_bad["cycles"] is None and parsed_bad["accepted"] is None
    assert parsed_bad["session_summaries"] == []
    assert len(parsed_bad["malformed_lines"]) == 1

    # Structured per-request kn-req-metrics JSON line
    req_obj = {
        "req_id": "chatcmpl-1",
        "finish": "stop",
        "prompt_tokens": 128,
        "cached_tokens": 0,
        "completion_tokens": 64,
        "reasoning_tokens": 0,
        "prompt_ms": 500.0,
        "predicted_ms": 3200.0,
        "mtp": {
            "verify_cycles": 32,
            "plain_cycles": 0,
            "depth2_cycles": 24,
            "depth3_cycles": 8,
            "first_proposed": 32,
            "first_accepted": 24,
            "second_proposed": 8,
            "second_accepted": 4,
            "emitted_tokens": 60,
            "draft_vocab_reduced": 30,
            "draft_vocab_full": 10,
            "draft_ms": 400.0,
            "verify_ms": 2600.0,
            "snapshot_save_ms": 4.0,
            "rollback_ms": 3.0,
            "replay_ms": 12.0,
            "extra_graph_bytes": 70778880,
        },
        "moe_prefill": {"layer_visits": 40, "pread_bytes": 1000, "pread_ms": 10.0},
        "moe_decode": {
            "layer_visits": 1280,
            "total_selections": 20480,
            "unique_experts": 15360,
            "hits": 16640,
            "extra_batch_hits": 5120,
            "misses": 3840,
            "evictions": 100,
            "overflow_views": 0,
            "pread_bytes": 6794772480,
            "pread_ms": 1600.0,
            "resident_entries": 701,
            "cache_budget": 701,
        },
    }
    parsed_req = parse_mtp_telemetry("kn-req-metrics " + json.dumps(req_obj) + "\n")
    assert parsed_req["present"] is True
    assert parsed_req["malformed_lines"] == []
    assert len(parsed_req["request_metrics"]) == 1
    rm = parsed_req["request_metrics"][0]
    assert abs(rm["read_amplification_bytes_per_token"] - (6794772480 / 64)) < 1e-6
    assert abs(rm["pread_wall_ms_per_token"] - 25.0) < 1e-9
    assert abs(rm["unique_experts_per_layer"] - 12.0) < 1e-9
    assert abs(rm["selection_hit_rate"] - (16640 / 20480)) < 1e-9
    assert rm["true_resident_hits"] == 11520
    assert abs(rm["true_resident_hit_rate"] - (11520 / (11520 + 3840))) < 1e-9
    assert rm["total_cycles"] == 32
    assert abs(rm["tokens_per_cycle"] - (60 / 32)) < 1e-9
    assert abs(rm["tokens_per_verify_cycle"] - (60 / 32)) < 1e-9
    assert abs(rm["client_tokens_per_cycle"] - (64 / 32)) < 1e-9
    assert abs(rm["first_accept_rate"] - 0.75) < 1e-9
    assert abs(rm["second_accept_rate"] - 0.5) < 1e-9
    assert abs(rm["reduced_vocab_fraction"] - 0.75) < 1e-9
    assert rm["mtp"]["snapshot_save_ms"] == 4.0
    assert rm["mtp"]["rollback_ms"] == 3.0
    assert rm["mtp"]["replay_ms"] == 12.0

    # Timestamped server_log() format and ANSI escape codes
    ts_line = "1226 11:19:30 kn-req-metrics " + json.dumps(req_obj) + "\n"
    parsed_ts = parse_mtp_telemetry(ts_line)
    assert len(parsed_ts["request_metrics"]) == 1 and parsed_ts["malformed_lines"] == []
    ansi_line = "\x1b[90m1226 11:19:30 \x1b[0mkn-req-metrics " + json.dumps(req_obj) + "\n"
    parsed_ansi = parse_mtp_telemetry(ansi_line)
    assert len(parsed_ansi["request_metrics"]) == 1 and parsed_ansi["malformed_lines"] == []

    # Mixed plain + verify cycle denominator separation
    mixed_obj = {
        "req_id": "chatcmpl-mixed",
        "completion_tokens": 3,
        "mtp": {"verify_cycles": 1, "plain_cycles": 1, "emitted_tokens": 3},
    }
    parsed_mixed = parse_mtp_telemetry("1226 11:19:31 kn-req-metrics " + json.dumps(mixed_obj) + "\n")
    mm = parsed_mixed["request_metrics"][0]
    assert mm["total_cycles"] == 2
    assert abs(mm["tokens_per_cycle"] - 1.5) < 1e-9
    assert abs(mm["tokens_per_verify_cycle"] - 2.0) < 1e-9
    assert abs(mm["client_tokens_per_cycle"] - 1.5) < 1e-9

    # Malformed kn-req-metrics JSON line
    parsed_bad_json = parse_mtp_telemetry("kn-req-metrics {bad json\n")
    assert len(parsed_bad_json["malformed_lines"]) == 1
    assert parsed_bad_json["request_metrics"] == []

    # req_telemetry env opt-in
    assert "DS4_KN_REQ_TELEMETRY" not in mtp_env()
    assert mtp_env(req_telemetry=True)["DS4_KN_REQ_TELEMETRY"] == "1"

    print("KN_QWEN4_MTP_RESEARCH_SELFTEST=PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    sub = parser.add_subparsers(dest="action")
    dr = sub.add_parser("dry-run", help="Print resolved command and env without executing")
    dr.add_argument("kind", choices=("cli", "server"))
    dr.add_argument("--model", type=Path, required=True)
    dr.add_argument("--build-dir", type=Path)
    dr.add_argument("--prompt-file", type=Path)
    dr.add_argument("--ctx", type=int, choices=MTP_PROFILE["context"]["allowed"])
    dr.add_argument("--tokens", type=int, default=128)
    dr.add_argument("--port", type=int, default=8081)
    dr.add_argument("--cache-policy", choices=MTP_PROFILE["cache"]["policies"], default="static")
    dr.add_argument("--mtp-off", action="store_true")
    dr.add_argument("--mtp-prefill", choices=MTP_PROFILE["mtp"]["prefill_policies"], default="auto")
    dr.add_argument("--mtp-depth", choices=MTP_PROFILE["mtp"]["depth_modes"], default="auto")
    dr.add_argument("--draft-rows", choices=MTP_PROFILE["mtp"]["draft_rows_modes"], default="adaptive")
    dr.add_argument("--req-telemetry", action="store_true", help="Enable DS4_KN_REQ_TELEMETRY=1")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if args.action == "dry-run":
        print(json.dumps(build_command(args), indent=2, sort_keys=True))
        return
    parser.error("specify --self-test or dry-run")


if __name__ == "__main__":
    main()
