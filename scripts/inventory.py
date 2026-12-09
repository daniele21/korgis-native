#!/usr/bin/env python3
"""Read-only local inventory; does not execute DS4 or load the model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

PIN = "807d81acad0eef16bf07fd2b15bc2c502b68e5e3"

def cmd(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL).strip()

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def identity(path, digest):
    before = path.stat()
    if not path.is_file():
        raise ValueError("not a regular file")
    result = {"bytes": before.st_size, "sha256": sha256(path) if digest else None}
    after = path.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError("file changed during inventory")
    return result

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ds4-root", required=True, type=Path)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--hash-model", action="store_true", help="read full GGUF once in quiet window")
    a = p.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        p.error("physical Apple Silicon Mac required")
    root, model = a.ds4_root.expanduser().resolve(), a.model.expanduser().resolve()
    rev = cmd("git", "-C", str(root), "rev-parse", "HEAD")
    dirty = bool(cmd("git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"))
    with model.open("rb") as f:
        magic = f.read(4)
    if magic != b"GGUF":
        p.error("model is not GGUF")
    data = {"schema_version": 1, "source_sha": rev, "candidate_pin": PIN,
            "matches_pin": rev == PIN, "tracked_changes": dirty,
            "host": {"chip": cmd("sysctl", "-n", "machdep.cpu.brand_string"),
                     "memory_bytes": int(cmd("sysctl", "-n", "hw.memsize")),
                     "logical_cores": int(cmd("sysctl", "-n", "hw.logicalcpu")),
                     "os": cmd("sw_vers", "-productVersion")},
            "model": identity(model, a.hash_model),
            "binaries": {}}
    for name in ("ds4", "ds4-server", "ds4-bench", "ds4-eval"):
        path = root / name
        data["binaries"][name] = identity(path, True) if path.is_file() else None
    data["limitations"] = ["no GPU or SSD characterization", "binary/source linkage not proven",
                           "GGUF tensor layout not inspected", "no inference or pressure qualification"]
    print(json.dumps(data, indent=2))
    return 0 if rev == PIN and not dirty and a.hash_model else 2

if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.CalledProcessError):
        print("Inventory failed; check supplied files and local tools.", file=sys.stderr)
        sys.exit(1)
