#!/usr/bin/env python3
"""Materialize once, commit, then build Qwen4 without experimental source rewriting."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
PROFILE_PATH = ROOT / "profiles/qwen4/m6-32gb-static2.json"
SOURCE_MANIFEST = "profiles/qwen4/native-source.json"
SOURCE_FILES = ("ds4.c", "ds4.h", "ds4_gpu.h", "ds4_metal.m", "ds4_bench.c")
AUDIT_FILES = SOURCE_FILES + ("ds4_server.c", "ds4_cli.c", "metal/qwen4.metal", "Makefile", "kn_qwen4_cache_policy.h")
TARGETS = ("ds4", "ds4-server", "ds4-bench")
BRANCH = "integration/qwen4-engine-v0.1"
PROFILE = json.loads(PROFILE_PATH.read_text())
THREADS = "DS4_METAL_STREAMING_EXPERT_PREAD_THREADS"
QOS = "DS4_KN_PREAD_QOS"

def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def hashes(root, names=AUDIT_FILES):
    return {name: digest(root / name) for name in names}

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def archive(revision, dest):
    with subprocess.Popen(["git", "-C", str(ROOT), "archive", revision],
                          stdout=subprocess.PIPE) as p:
        unpack = subprocess.run(["tar", "-xf", "-", "-C", str(dest)], stdin=p.stdout)
        p.stdout.close()
        if unpack.returncode or p.wait():
            raise RuntimeError("git archive failed")

def source_manifest(root):
    data = json.loads((root / SOURCE_MANIFEST).read_text())
    if data["source_base"] != PROFILE["source_base"] or data["profile_id"] != PROFILE["id"]:
        raise RuntimeError("source provenance mismatch")
    if data["files"] != hashes(root):
        raise RuntimeError("materialized source identity mismatch")
    return data

def prepare():
    if git("branch", "--show-current").decode().strip() != BRANCH:
        raise RuntimeError("prepare requires the dedicated integration branch")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("tracked checkout must be clean")
    if (ROOT / SOURCE_MANIFEST).exists():
        raise RuntimeError("already materialized; use build, not prepare")
    p = load_module("kn_materialization_policy", "scripts/run-m6-policy-screen.py")
    phase = p.phase
    if phase.BASE != PROFILE["source_base"] or digest(phase.PATCH) != PROFILE["phase_patch_sha256"]:
        raise RuntimeError("frozen source or patch identity mismatch")
    for name in AUDIT_FILES:
        if (ROOT / name).read_bytes() != git("show", phase.BASE + ":" + name):
            raise RuntimeError("source drift: " + name)
    # All patch work happens in a disposable directory; no build/run touches it.
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for name in AUDIT_FILES:
            dest = tmp / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes((ROOT / name).read_bytes())
        subprocess.run(["git", "apply", "--check", str(phase.PATCH)], cwd=tmp, check=True)
        subprocess.run(["git", "apply", str(phase.PATCH)], cwd=tmp, check=True)
        p.b.modify(tmp, True, False)
        # Exact Wave 3B hash gate is inside this modifier.
        p.modify(tmp, "workers")
        data = {"schema_version": 1, "profile_id": PROFILE["id"],
                "source_base": phase.BASE, "phase_patch_sha256": digest(phase.PATCH),
                "materializer_revision": git("rev-parse", "HEAD").decode().strip(),
                "files": hashes(tmp),
                "limitations": ["static serving only", "phase transition benchmark-only",
                                "physical qualification pending"]}
        for name in SOURCE_FILES:
            (ROOT / name).write_bytes((tmp / name).read_bytes())
        (ROOT / SOURCE_MANIFEST).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
        source_manifest(ROOT)
    print("KN_QWEN4_MATERIALIZED: review git diff; commit the five files and source manifest before building")

def host_check():
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        raise RuntimeError("Apple Silicon required")
    model = subprocess.check_output(["sysctl", "-n", "hw.model"], text=True).strip()
    ram = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True))
    if (model, ram) != (PROFILE["hardware"]["model"], PROFILE["hardware"]["ram_bytes"]):
        raise RuntimeError("profile is restricted to the inventoried M6 32 GiB host")

def profile_flags(model):
    c = PROFILE["cache"]
    return ["--metal", "-m", str(model), "--ssd-streaming",
            "--ssd-streaming-cache-experts", str(c["target_gib"]) + "GB",
            "--prefill-chunk", str(c["prefill_chunk"])]

def profile_env(cache_policy="static"):
    if cache_policy not in PROFILE["cache"]["policies"]:
        raise ValueError("unknown cache policy")
    env = {k:v for k,v in os.environ.items() if not k.startswith(("DS4_", "KN_PHASE_"))}
    env.update({THREADS:str(PROFILE["workers"]["count"]), QOS:PROFILE["workers"]["qos"],
                "DS4_KN_QWEN4_CACHE_POLICY":cache_policy})
    return env

def audit_cache_policy(raw, policy, *, require_growth=False, allow_empty=False):
    rows = []
    for line in raw.splitlines():
        if line.startswith("kn-phase-cache "):
            fields = dict(x.split("=", 1) for x in line.split()[1:])
            rows.append({k: fields[k] if k == "phase" else int(fields[k])
                         for k in ("phase","low","high","effective","resident","slots")})
    if "kn-cache-policy: transition rejected" in raw:
        raise RuntimeError("native cache transition rejected")
    if policy == "static":
        if rows:
            raise RuntimeError("unexpected transition in static arm")
        return {"policy":policy,"transitions":[]}
    phases = [r["phase"] for r in rows]
    valid = [["initial","grow"]] if require_growth else [["initial"],["initial","grow"]]
    if allow_empty and not require_growth:
        valid.append([])
    if policy != "cold-grow" or phases not in valid:
        raise RuntimeError("unexpected cache transition sequence: "+str(phases))
    low, high = PROFILE["cache"]["cold_experts"], PROFILE["cache"]["effective_experts"]
    for row in rows:
        initial = row["phase"] == "initial"
        if row["low"] != low or row["high"] != high or row["effective"] != (low if initial else high):
            raise RuntimeError("cache capacity mismatch")
        if initial and (row["resident"] or row["slots"]):
            raise RuntimeError("cold transition after cache population")
        if not initial and not 0 <= row["resident"] <= row["slots"] <= low:
            raise RuntimeError("unexpected low cache residency at growth")
    return {"policy":policy,"transitions":rows,"growth_observed":phases==["initial","grow"]}

def busy():
    for name in ("ds4", "ds4-server", "ds4-bench", "ds4-eval", "llama-server", "llama-cli", "powermetrics"):
        if subprocess.run(["pgrep", "-x", name], stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode != 1:
            raise RuntimeError("busy host: " + name)

@contextmanager
def exclusive():
    with (Path.home() / ".korgis-native-baseline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        busy()
        yield

def build(out):
    host_check()
    with exclusive():
        build_locked(out)

def build_locked(out):
    if git("status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("commit materialized source before building")
    source_manifest(ROOT)
    revision = git("rev-parse", "HEAD").decode().strip()
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    source = out / "source"
    source.mkdir()
    archive(revision, source)
    source_manifest(source)
    if digest(source / PROFILE_PATH.relative_to(ROOT)) != digest(PROFILE_PATH):
        raise RuntimeError("profile drift")
    with (out / "build.log").open("w") as log:
        subprocess.run(["make", "-j", str(max(1, (os.cpu_count() or 2)-1)), *TARGETS],
                       cwd=source, stdout=log, stderr=subprocess.STDOUT, check=True)
    for name in TARGETS:
        check = subprocess.run([str(source / name), "--help"], cwd=source,
                               env=profile_env(), capture_output=True, timeout=30)
        (out / (name + "-help.txt")).write_bytes(check.stdout + check.stderr)
        if check.returncode:
            raise RuntimeError("native help failed: " + name)
    data = {"schema_version":1,"revision":revision,"profile_id":PROFILE["id"],
            "profile_sha256":digest(PROFILE_PATH),"source":source_manifest(source),
            "binaries":hashes(source, TARGETS),"status":"build_complete_not_qualified"}
    (out / "build-manifest.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    print("KN_QWEN4_BUILD=" + str(out), flush=True)

def verify_build(out):
    out = out.resolve()
    data = json.loads((out / "build-manifest.json").read_text())
    if (data["status"] != "build_complete_not_qualified" or
        data["profile_id"] != PROFILE["id"] or data["profile_sha256"] != digest(PROFILE_PATH)):
        raise RuntimeError("build/profile identity mismatch")
    source = out / "source"
    if data["source"] != source_manifest(ROOT) or data["source"] != source_manifest(source) or data["binaries"] != hashes(source, TARGETS):
        raise RuntimeError("build source/binary identity mismatch")
    return source, data

def run_flags(kind, model, prompt, context, tokens, frontier=512):
    if context not in PROFILE["context"]["allowed"] or not 1 <= tokens < context:
        raise ValueError("invalid context or generation budget")
    flags = profile_flags(model) + ["--prompt-file", str(prompt)]
    if kind == "cli":
        return flags + ["--ctx", str(context), "-n", str(tokens), "--temp", "0", "--seed", "42", "--nothink"]
    if kind != "bench" or frontier < 1 or frontier + tokens >= context:
        raise ValueError("invalid benchmark frontier")
    return flags + ["--ctx-start", str(frontier), "--ctx-max", str(frontier),
                    "--ctx-alloc", str(context), "--gen-tokens", str(tokens), "--teacher-forced-decode"]

def run_native(args):
    host_check()
    model, prompt, out = args.model.resolve(), args.prompt_file.resolve(), args.out.resolve()
    if not model.is_file() or model.stat().st_size != PROFILE["model"]["bytes"]:
        raise RuntimeError("exact local model required")
    if not prompt.is_file():
        raise RuntimeError("prompt file missing")
    if not args.quiet_host or not 1 <= args.max_seconds <= 43200:
        raise RuntimeError("confirm quiet host and bounded runtime")
    source, data = verify_build(args.build_dir)
    cache_policy = getattr(args, "cache_policy", "static")
    target = "ds4" if args.kind == "cli" else "ds4-bench"
    cmd = [str(source / target), *run_flags(args.kind, model, prompt, args.ctx, args.tokens, args.frontier)]
    if args.kind == "bench":
        cmd += ["--csv", str(out / "native.csv")]
    guard = load_module("kn_runtime_guard", "scripts/run-local-baseline.py")
    with exclusive():
        initial = guard.host()
        samples = []
        guard.guard(initial, samples)
        if digest(model) != PROFILE["model"]["sha256"]:
            raise RuntimeError("model digest mismatch")
        guard.guard(initial, samples)
        out.mkdir(parents=True, exist_ok=False)
        report = {"profile_id":PROFILE["id"], "build":data, "kind":args.kind,
                  "context":args.ctx,"tokens":args.tokens,"frontier":args.frontier if args.kind=="bench" else None,
                  "status":"running", "initial_host":initial,"memory_policy":"strict","cache_policy":cache_policy}
        proc = None
        try:
            with (out / "native.log").open("w") as log:
                proc = subprocess.Popen(cmd, cwd=source, env=profile_env(cache_policy), stdout=log,
                                        stderr=subprocess.STDOUT, start_new_session=True)
                start = time.monotonic()
                while proc.poll() is None:
                    guard.guard(initial, samples)
                    if time.monotonic() - start > args.max_seconds:
                        raise RuntimeError("native runtime exceeded bound")
                    time.sleep(0.5)
                guard.guard(initial, samples)
                if proc.returncode:
                    raise RuntimeError("native process exited: " + str(proc.returncode))
            raw = (out / "native.log").read_text(errors="replace")
            plans = guard.parse_cache_plans(raw)
            if not plans or plans[-1]["cache_experts"] != PROFILE["cache"]["effective_experts"]:
                raise RuntimeError("effective cache mismatch")
            if any(msg in raw for msg in ("could not mlock all buffers","pread pool thread creation failed","pread thread creation failed")):
                raise RuntimeError("native allocation/worker fallback")
            report["cache_policy_audit"] = audit_cache_policy(raw,cache_policy,require_growth=args.kind=="bench" and cache_policy=="cold-grow")
            report.update(status="complete_review_required", effective_cache=plans[-1])
        except BaseException as exc:
            report.update(status="stopped_error", error=str(exc))
            raise
        finally:
            if proc is not None and proc.poll() is None:
                guard.stop(proc)
            guard.write_json(out / "host-samples.json", samples)
            guard.write_json(out / "manifest.json", report)
    print("KN_QWEN4_RUN=" + str(out), flush=True)

def self_test():
    assert PROFILE["cache"]["mode"] == "static"
    assert PROFILE["cache"]["default_policy"] == "static"
    assert profile_env("cold-grow")["DS4_KN_QWEN4_CACHE_POLICY"] == "cold-grow"
    assert profile_env()["DS4_KN_QWEN4_CACHE_POLICY"] == "static"
    init = "kn-phase-cache phase=initial low=94 high=701 effective=94 resident=0 slots=0 resize_ms=0.1\n"
    grow = "kn-phase-cache phase=grow low=94 high=701 effective=701 resident=94 slots=94 resize_ms=0.1\n"
    assert audit_cache_policy(init+grow,"cold-grow",require_growth=True)["growth_observed"]
    assert not audit_cache_policy(init,"cold-grow")["growth_observed"]
    for raw, policy in ((init,"static"), (grow,"cold-grow"), (init+grow+init,"cold-grow")):
        try: audit_cache_policy(raw,policy)
        except RuntimeError: pass
        else: raise AssertionError("invalid transition accepted")
    assert PROFILE["workers"] == {"count":4,"qos":"utility"}
    assert PROFILE["cache"]["effective_experts"] == ((2 << 30) - 905969664) // 1769472
    assert profile_flags("fixture.gguf") == ["--metal","-m","fixture.gguf","--ssd-streaming",
            "--ssd-streaming-cache-experts","2GB","--prefill-chunk","128"]
    assert profile_env()[THREADS] == "4" and profile_env()[QOS] == "utility"
    assert PROFILE["context"]["default"] in PROFILE["context"]["allowed"]
    assert not PROFILE["mtp"] and PROFILE["session_count"] == 1
    assert "--nothink" in run_flags("cli","model","prompt",4096,64)
    bench = run_flags("bench","model","prompt",4096,256)
    assert "--teacher-forced-decode" in bench and bench[bench.index("--ctx-alloc")+1]=="4096"
    for kind, ctx, tokens, frontier in (("bad",4096,64,512),("bench",4096,4090,512),("cli",2048,64,512)):
        try:
            run_flags(kind,"model","prompt",ctx,tokens,frontier)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid invocation accepted")
    print("KN_QWEN4_PROFILE_SELFTEST=PASS (configuration only)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("prepare")
    sub.add_parser("self-test")
    b = sub.add_parser("build")
    b.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("kind", choices=("cli","bench"))
    r.add_argument("--model", type=Path, required=True)
    r.add_argument("--build-dir", type=Path, required=True)
    r.add_argument("--prompt-file", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--ctx", type=int, choices=PROFILE["context"]["allowed"], default=4096)
    r.add_argument("--tokens", type=int, default=64)
    r.add_argument("--frontier", type=int, default=512)
    r.add_argument("--max-seconds", type=int, default=600)
    r.add_argument("--cache-policy", choices=PROFILE["cache"]["policies"], default="static")
    r.add_argument("--quiet-host", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "build":
        build(args.out)
    elif args.action == "run":
        run_native(args)
    else:
        self_test()
