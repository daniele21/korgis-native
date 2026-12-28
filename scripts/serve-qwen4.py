#!/usr/bin/env python3
"""Guarded Qwen4 integration server: prebuilt native engine, no runtime source patches."""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
import qwen4_engine as engine
import qwen4_auto as auto
base = engine.load_module("kn_guard", "scripts/run-local-baseline.py")
PROFILE = engine.PROFILE
ALIASES = {"qwen4-35b-a3b-chat", "qwen4-35b-a3b-reasoner"}
MODEL_SHA = PROFILE["model"]["sha256"]
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def model_ids(payload):
    return {item["id"] for item in payload["data"]}


def observe_memory(initial, samples, *, force=False):
    """Override only the research warning/swap stop, not native admission."""
    if not force:
        return base.guard(initial, samples)
    h = base.host()
    warnings = []
    if h["pressure_level"] == 2:
        warnings.append("memory pressure warning")
    if h["swap_used_bytes"] - initial["swap_used_bytes"] > base.SWAP_LIMIT:
        warnings.append("swap growth exceeds 64 MiB")
    previous = samples[-1].get("override_warnings", []) if samples else []
    samples.append({**h, "override_warnings": warnings})
    if h["pressure_level"] not in (1, 2):
        raise RuntimeError("critical or unknown memory pressure: " + str(h))
    if warnings and warnings != previous:
        print("KN_HTTP_MEMORY_OVERRIDE=" + json.dumps(samples[-1]), file=sys.stderr, flush=True)
    return h


def self_test():
    assert model_ids({"data": [{"id": a} for a in ALIASES]}) == ALIASES
    assert len(MODEL_SHA) == 64
    engine.self_test()
    from unittest.mock import patch
    initial = {"pressure_level": 1, "swap_used_bytes": 0}
    warning = {"pressure_level": 2, "swap_used_bytes": base.SWAP_LIMIT + 1}
    swap_only = {**warning, "pressure_level": 1}
    for observation in (warning, swap_only):
        with patch.object(base, "host", return_value=observation):
            try:
                observe_memory(initial, [])
            except RuntimeError:
                pass
            else:
                raise AssertionError("strict policy accepted threshold breach")
            samples = []
            assert observe_memory(initial, samples, force=True) == observation
            assert samples[0]["override_warnings"]
    for level in (4, 0, 3):
        with patch.object(base, "host", return_value={**warning, "pressure_level": level}):
            samples = []
            try:
                observe_memory(initial, samples, force=True)
            except RuntimeError:
                assert samples[0]["pressure_level"] == level
            else:
                raise AssertionError("override accepted critical/unknown pressure")
    with patch.object(base, "host", return_value=initial):
        assert observe_memory(initial, [], force=True) == initial
    print("KN_HTTP_SELFTEST=PASS (helper only)")


def worker_audit(raw):
    pools = re.findall(r"^kn-pool threads=(\d+)$", raw, re.M)
    workers = re.findall(r"^kn-worker id=(\d+) qos=(\d+) relative=(-?\d+)$", raw, re.M)
    count = PROFILE["workers"]["count"]
    if pools != [str(count)] or len(workers) != count or {int(x[0]) for x in workers} != set(range(count)):
        raise RuntimeError("worker pool audit mismatch")
    if any(int(x[1]) != 17 or int(x[2]) != 0 for x in workers):
        raise RuntimeError("worker QoS audit mismatch")
    if "pread pool thread creation failed" in raw or "pread thread creation failed" in raw:
        raise RuntimeError("worker fallback detected")
    return {"pool_threads":count,"initial_qos":[17],"relative_priority":[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--profile", choices=["maximum", "auto", *auto.LAYERS], default="maximum")
    parser.add_argument("--validate-startup", action="store_true",
                        help="Run bounded local smoke requests and exit (validation runner only)")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--ctx", type=int, choices=PROFILE["context"]["allowed"], default=None)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--cache-policy", choices=PROFILE["cache"]["policies"], default="static")
    parser.add_argument("--quiet-host", action="store_true")
    parser.add_argument("--force", action="store_true",
                        help="Research only: continue on pressure warning or swap growth; critical pressure still stops")
    parser.add_argument("--max-seconds", type=int, default=14400)
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if not (args.model and args.out and args.build_dir and args.quiet_host):
        parser.error("--model, --out, --build-dir and --quiet-host required")
    if not 1024 <= args.port <= 65535 or not 1 <= args.max_seconds <= 43200:
        parser.error("invalid port or bounded lifetime")
    resident = args.profile == "maximum"
    if resident and args.cache_policy != "static":
        parser.error("cold-grow requires --profile memory or auto")
    if args.ctx is None:
        args.ctx = 4096 if resident else PROFILE["context"]["default"]
    if args.validate_startup and args.force:
        parser.error("validation requires strict guards")
    engine.host_check()
    model, out = args.model.resolve(), args.out.resolve()
    if not model.is_file() or model.stat().st_size != PROFILE["model"]["bytes"]:
        parser.error("exact inventoried local Qwen4 artifact required; no download")
    source, build_data = engine.verify_build(args.build_dir)
    with (Path.home() / ".korgis-native-baseline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        engine.busy()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", args.port))
        initial = base.host()
        samples = []
        events = []
        speed = auto.maximum_guard(base, events) if resident else None

        def observe():
            if speed:
                return speed(initial, samples)
            return observe_memory(initial, samples, force=args.force)

        observe()
        out.mkdir(parents=True, exist_ok=False)
        report = {
            "status": "preflight", "profile": PROFILE["id"], "cache_policy":args.cache_policy,
            "memory_policy": "warning_override" if args.force else "strict",
            "initial_host": initial,
            "source_revision": build_data["revision"],
            "build_manifest": build_data,
            "model_sha256": MODEL_SHA, "model_bytes": model.stat().st_size,
            "context": args.ctx, "port": args.port, "cache_target_gib": PROFILE["cache"]["target_gib"],
            "prefill_chunk": PROFILE["cache"]["prefill_chunk"], "mtp": PROFILE["mtp"], "session_count": PROFILE["session_count"],
            "host_model": "Mac18,5", "host_ram_bytes": int(base.command("sysctl", "-n", "hw.memsize")),
            "launcher_revision": base.command("git", "-C", str(ROOT), "rev-parse", "HEAD"),
            "limitations": ["engine-lifetime cold grow only when opted in; no populated shrink", "HTTP integration qualification pending",
                            "repository-local cooperative lock; operator confirms host exclusivity"],
        }
        if resident:
            report.update(profile="maximum", build_profile=PROFILE["id"], cache_policy=None,
                          cache_target_gib=None, mtp=True, critical_events=events,
                          memory_policy="speed_transient_critical_10s")
        elif args.force:
            report["limitations"].append("research memory warning/swap override; not memory-qualified")
        def save():
            tmp = out / "manifest.tmp"
            base.write_json(tmp, report)
            tmp.replace(out / "manifest.json")
        save()
        proc = None
        try:
            if base.digest(model) != MODEL_SHA:
                raise RuntimeError("model SHA256 differs from native inventory")
            observe()
            binary = source / "ds4-server"
            report["binary_sha256"] = base.digest(binary)
            report["source_sha256"] = {name: base.digest(source / name) for name in
                                       ("ds4.c", "ds4_metal.m", "ds4_server.c", "metal/qwen4.metal")}
            current = observe()
            decision = auto.choose(args.profile, args.ctx, args.cache_policy, args.force,
                                   current, auto.probe())
            extra, env = auto.configure(decision, args.cache_policy, args.validate_startup)
            report.update(selection=decision, mtp=decision["mtp"], extra_flags=extra)
            save()
            print("KN_PROFILE=" + json.dumps(decision), flush=True)
            if not resident:
                report["worker_config"] = {k: env[k] for k in (engine.THREADS, engine.QOS)}
            help_text = subprocess.run([str(binary), "--help"], cwd=source, env=env,
                                       capture_output=True, text=True, timeout=30)
            help_output = help_text.stdout + help_text.stderr
            (out / "server-help.txt").write_text(help_output)
            flags = (["--metal", "-m", str(model), "--prefill-chunk", "128"]
                     if resident else engine.profile_flags(model))
            cmd = [str(binary), *flags, *extra, "--ctx", str(args.ctx),
                   "--host", "127.0.0.1", "--port", str(args.port)]
            for flag in [*flags, "--ctx", "--host", "--port"]:
                if flag.startswith("--") and flag not in help_output:
                    raise RuntimeError("server help missing " + flag)
            engine.busy()
            observe()
            with (out / "server.log").open("w") as log:
                proc = subprocess.Popen(cmd, cwd=source, env=env, stdout=log,
                                        stderr=subprocess.STDOUT, start_new_session=not args.validate_startup)
                if speed:
                    speed.begin(proc)
                url = f"http://127.0.0.1:{args.port}/v1/models"
                start = time.monotonic()
                ready = False
                while proc.poll() is None and time.monotonic() - start < 300:
                    observe()
                    try:
                        with OPENER.open(url, timeout=2) as res:
                            ids = model_ids(json.load(res))
                        if not ALIASES <= ids:
                            raise RuntimeError("expected Qwen4 chat/reasoner aliases missing")
                        ready = True
                        break
                    except OSError:
                        time.sleep(1)
                if not ready:
                    raise RuntimeError("server failed to become ready")
                raw = (out / "server.log").read_text(errors="replace")
                plans = base.parse_cache_plans(raw)
                if resident:
                    if plans or "kn-hybrid-direct layers=" in raw or "Metal device" not in raw:
                        raise RuntimeError("resident Metal placement not confirmed")
                    report["placement_audit"] = {"placement": "resident", "streaming": False}
                else:
                    if not plans or plans[-1]["cache_experts"] != PROFILE["cache"]["effective_experts"]:
                        raise RuntimeError("admitted 2 GiB expert capacity not confirmed")
                    report["effective_cache"] = plans[-1]
                    report["placement_audit"] = auto.audit(raw, decision)
                    report["cache_policy_audit"] = engine.audit_cache_policy(raw,args.cache_policy,allow_empty=True)
                report.update(status="running", pid=proc.pid, aliases=sorted(ids))
                save()
                print(f"KN_HTTP_READY=http://127.0.0.1:{args.port}/v1", flush=True)
                print("KN_HTTP_MANIFEST=" + str(out / "manifest.json"), flush=True)
                if args.validate_startup:
                    with subprocess.Popen([sys.executable, str(ROOT / "scripts/validate-qwen4-auto.py"),
                                           "--client", str(out)]) as client:
                        try:
                            while client.poll() is None:
                                observe_memory(initial, samples)
                                if proc.poll() is not None or time.monotonic() - start >= args.max_seconds:
                                    raise RuntimeError("validation server stopped or expired")
                                time.sleep(.25)
                            if client.returncode or proc.poll() is not None:
                                raise RuntimeError("validation request failed")
                            observe_memory(initial, samples)
                            report["status"] = "smoke_complete"
                            return
                        finally:
                            if client.poll() is None:
                                client.kill()
                while proc.poll() is None and time.monotonic() - start < args.max_seconds:
                    observe()
                    with (out / "server.log").open("rb") as observed:
                        observed.seek(0, os.SEEK_END)
                        observed.seek(max(0, observed.tell() - 65536))
                        tail = observed.read().decode(errors="replace")
                    if ("could not mlock all buffers" in tail or "pread pool thread creation failed" in tail
                            or "pread thread creation failed" in tail or "kn-cache-policy: transition rejected" in tail):
                        raise RuntimeError("native memory or worker fallback")
                    time.sleep(1)
                if proc.poll() is not None:
                    raise RuntimeError("server exited unexpectedly")
                report["status"] = "lifetime_expired"
        except KeyboardInterrupt:
            report["status"] = "operator_stopped"
        except BaseException as exc:
            report.update(status="stopped_error", error=str(exc))
            raise
        finally:
            if proc is not None:
                if args.validate_startup:
                    proc.terminate()
                    try:
                        proc.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                else:
                    base.stop(proc)
            raw = (out / "server.log").read_text(errors="replace") if (out / "server.log").exists() else ""
            try:
                report["worker_audit"] = worker_audit(raw)
            except RuntimeError as exc:
                report["worker_audit"] = {"status": "unconfirmed", "reason": str(exc)}
            try:
                report["cache_policy_audit"] = engine.audit_cache_policy(raw,args.cache_policy,allow_empty=True)
            except (RuntimeError, ValueError, KeyError) as exc:
                report.update(status="stopped_error", cache_policy_audit={"status":"failed","reason":str(exc)})
            if speed:
                speed.finish()
                report.pop("worker_audit", None)
                report.pop("cache_policy_audit", None)
            base.write_json(out / "host-samples.json", samples)
            save()


if __name__ == "__main__":
    main()
