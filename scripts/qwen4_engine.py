#!/usr/bin/env python3
"""Materialize once, commit, then build Qwen4 without experimental source rewriting."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PROFILE_PATH = ROOT / "profiles/qwen4/m6-32gb-static2.json"
SOURCE_MANIFEST = "profiles/qwen4/native-source.json"
SOURCE_FILES = ("ds4.c", "ds4.h", "ds4_gpu.h", "ds4_metal.m", "ds4_bench.c")
AUDIT_FILES = SOURCE_FILES + ("ds4_server.c", "ds4_cli.c", "metal/qwen4.metal", "Makefile")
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

def profile_env():
    env = {k:v for k,v in os.environ.items() if not k.startswith(("DS4_", "KN_PHASE_"))}
    env.update({THREADS:str(PROFILE["workers"]["count"]), QOS:PROFILE["workers"]["qos"]})
    return env

def build(out):
    host_check()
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
    if data["source"] != source_manifest(source) or data["binaries"] != hashes(source, TARGETS):
        raise RuntimeError("build source/binary identity mismatch")
    return source, data

def self_test():
    assert PROFILE["cache"]["mode"] == "static"
    assert PROFILE["workers"] == {"count":4,"qos":"utility"}
    assert PROFILE["cache"]["effective_experts"] == ((2 << 30) - 905969664) // 1769472
    assert profile_flags("fixture.gguf") == ["--metal","-m","fixture.gguf","--ssd-streaming",
            "--ssd-streaming-cache-experts","2GB","--prefill-chunk","128"]
    assert profile_env()[THREADS] == "4" and profile_env()[QOS] == "utility"
    assert PROFILE["context"]["default"] in PROFILE["context"]["allowed"]
    assert not PROFILE["mtp"] and PROFILE["session_count"] == 1
    print("KN_QWEN4_PROFILE_SELFTEST=PASS (configuration only)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("prepare")
    sub.add_parser("self-test")
    b = sub.add_parser("build")
    b.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "build":
        build(args.out)
    else:
        self_test()
