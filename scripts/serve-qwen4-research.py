#!/usr/bin/env python3
"""Guarded single-session Qwen4 HTTP research server (KN-06/07/08).

Static 2 GiB cache, bitmap + four Utility workers; no bench-only phase hooks.
Build from the frozen source, verify the local artifact, never download weights.
"""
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
spec = importlib.util.spec_from_file_location("policy", ROOT / "scripts/run-m6-policy-screen.py")
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)
base, phase, bitmap = policy.baseline, policy.phase, policy.b
ALIASES = {"qwen4-35b-a3b-chat", "qwen4-35b-a3b-reasoner"}
MODEL_SHA = "9f4ec1d7a5d00d838ff14ba914076367dd5fa9e58bcb502d0b958de1673ba956"
PATCH_SHA = "40c77fc94e596ab589b18faedeb2b7b84cd67ab1e257a796136fe4a27778fe78"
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
    assert len(MODEL_SHA) == len(PATCH_SHA) == 64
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


def busy():
    for name in ("ds4", "ds4-server", "ds4-bench", "ds4-eval", "llama-server", "llama-cli", "powermetrics"):
        if subprocess.run(["pgrep", "-x", name], stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode != 1:
            raise RuntimeError("busy host: " + name)


def build(out, profile):
    source = out / "source"
    source.mkdir()
    with subprocess.Popen(["git", "-C", str(ROOT), "archive", phase.BASE],
                          stdout=subprocess.PIPE) as archive:
        unpack = subprocess.run(["tar", "-xf", "-", "-C", str(source)], stdin=archive.stdout)
        archive.stdout.close()
        if unpack.returncode or archive.wait():
            raise RuntimeError("frozen source archive failed")
    if profile == "static2":
        if base.digest(phase.PATCH) != PATCH_SHA:
            raise RuntimeError("phase patch identity mismatch")
        subprocess.run(["git", "apply", "--check", str(phase.PATCH)], cwd=source, check=True)
        subprocess.run(["git", "apply", str(phase.PATCH)], cwd=source, check=True)
        bitmap.modify(source, True, False)
        # Reuse the exact bitmap hash gate and worker QoS patch. Do not apply
        # Wave 7/8 bench instrumentation, which needs bench-only symbols.
        policy.modify(source, "workers")
    with (out / "build.log").open("w") as log:
        subprocess.run(["make", "-j", str(max(1, (os.cpu_count() or 2) - 1)), "ds4-server"],
                       cwd=source, stdout=log, stderr=subprocess.STDOUT, check=True)
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--profile", choices=("static2", "reference"), default="static2")
    parser.add_argument("--ctx", type=int, choices=(4096, 8192), default=8192)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--quiet-host", action="store_true")
    parser.add_argument("--force", action="store_true",
                        help="Research only: continue on pressure warning or swap growth; critical pressure still stops")
    parser.add_argument("--max-seconds", type=int, default=14400)
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if not (args.model and args.out and args.quiet_host):
        parser.error("--model, --out and --quiet-host required")
    if not 1024 <= args.port <= 65535 or not 1 <= args.max_seconds <= 43200:
        parser.error("invalid port or bounded lifetime")
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        parser.error("Apple Silicon required")
    if base.command("sysctl", "-n", "hw.model") != "Mac18,5":
        parser.error("this research profile targets Mac18,5")
    model, out = args.model.resolve(), args.out.resolve()
    if not model.is_file() or model.stat().st_size != base.MODEL_BYTES:
        parser.error("exact inventoried local Qwen4 artifact required; no download")
    with (Path.home() / ".korgis-native-baseline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        busy()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", args.port))
        initial = base.host()
        samples = []
        observe_memory(initial, samples, force=args.force)
        out.mkdir(parents=True, exist_ok=False)
        report = {
            "status": "preflight", "profile": args.profile,
            "memory_policy": "warning_override" if args.force else "strict",
            "initial_host": initial,
            "source_revision": phase.BASE,
            "model_sha256": MODEL_SHA, "model_bytes": model.stat().st_size,
            "context": args.ctx, "port": args.port, "cache_target_gib": 2,
            "prefill_chunk": 128, "mtp": False, "session_count": 1,
            "host_model": "Mac18,5", "host_ram_bytes": int(base.command("sysctl", "-n", "hw.memsize")),
            "launcher_revision": base.command("git", "-C", str(ROOT), "rev-parse", "HEAD"),
            "limitations": ["static cache, not phase D", "HTTP research qualification pending",
                            "repository-local cooperative lock; operator confirms host exclusivity"],
        }
        if args.force:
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
            observe_memory(initial, samples, force=args.force)
            source = build(out, args.profile)
            binary = source / "ds4-server"
            report["binary_sha256"] = base.digest(binary)
            report["source_sha256"] = {name: base.digest(source / name) for name in
                                       ("ds4.c", "ds4_metal.m", "ds4_server.c", "metal/qwen4.metal")}
            env = {k: v for k, v in os.environ.items() if not k.startswith(("DS4_", "KN_PHASE_"))}
            if args.profile == "static2":
                env.update({policy.THREADS: "4", policy.QOS: "utility"})
            report["worker_config"] = {k: env[k] for k in (policy.THREADS, policy.QOS) if k in env}
            help_text = subprocess.run([str(binary), "--help"], cwd=source, env=env,
                                       capture_output=True, text=True, timeout=30)
            help_output = help_text.stdout + help_text.stderr
            (out / "server-help.txt").write_text(help_output)
            for flag in ("--metal", "--ctx", "--host", "--port", "--ssd-streaming",
                         "--ssd-streaming-cache-experts", "--prefill-chunk"):
                if flag not in help_output:
                    raise RuntimeError("server help missing " + flag)
            cmd = [str(binary), "--metal", "-m", str(model), "--ctx", str(args.ctx),
                   "--host", "127.0.0.1", "--port", str(args.port), "--ssd-streaming",
                   "--ssd-streaming-cache-experts", "2GB", "--prefill-chunk", "128"]
            busy()
            observe_memory(initial, samples, force=args.force)
            with (out / "server.log").open("w") as log:
                proc = subprocess.Popen(cmd, cwd=source, env=env, stdout=log,
                                        stderr=subprocess.STDOUT, start_new_session=True)
                url = f"http://127.0.0.1:{args.port}/v1/models"
                start = time.monotonic()
                ready = False
                while proc.poll() is None and time.monotonic() - start < 300:
                    observe_memory(initial, samples, force=args.force)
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
                if not plans or plans[-1]["cache_experts"] != 701:
                    raise RuntimeError("effective static 2 GiB expert capacity not confirmed")
                report.update(status="running", pid=proc.pid, aliases=sorted(ids), effective_cache=plans[-1])
                save()
                print(f"KN_HTTP_READY=http://127.0.0.1:{args.port}/v1", flush=True)
                print("KN_HTTP_MANIFEST=" + str(out / "manifest.json"), flush=True)
                while proc.poll() is None and time.monotonic() - start < args.max_seconds:
                    observe_memory(initial, samples, force=args.force)
                    with (out / "server.log").open("rb") as observed:
                        observed.seek(0, os.SEEK_END)
                        observed.seek(max(0, observed.tell() - 65536))
                        tail = observed.read().decode(errors="replace")
                    if ("could not mlock all buffers" in tail or "pread pool thread creation failed" in tail
                            or "pread thread creation failed" in tail):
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
                base.stop(proc)
            raw = (out / "server.log").read_text(errors="replace") if (out / "server.log").exists() else ""
            if args.profile == "static2":
                try:
                    report["worker_audit"] = policy.worker_audit(raw, report.get("worker_config", {}))
                except RuntimeError as exc:
                    report["worker_audit"] = {"status": "unconfirmed", "reason": str(exc)}
            base.write_json(out / "host-samples.json", samples)
            save()


if __name__ == "__main__":
    main()
