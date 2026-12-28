#!/usr/bin/env python3
"""Build once, compare strict Static2 and default HTTP startup under one deadline."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import qwen4_engine as engine


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def client(out):
    http = engine.load_module("http_probe", "scripts/run-qwen4-mtp-http-local.py")
    m = read(out / "manifest.json")
    log = out / "server.log"
    rows = []
    for spec in http.build_suite("screen"):
        if spec["name"] not in ("chat-it-short", "code-long-greedy", "json-structured"):
            continue
        offset = log.stat().st_size
        r = http.request(m["port"], spec)
        if not r["response_id"] or not r["has_visible_content"]:
            raise RuntimeError("empty response or missing request ID")
        for _ in range(31):
            raw = log.read_bytes()[offset:].decode(errors="replace")
            if "kn-req-metrics " in raw and raw.endswith("\n"):
                break
            time.sleep(.1)
        n = r["completion_tokens"]
        metrics = http.extract_validated_req_metrics(
            raw, r["response_id"], require_telemetry=True,
            expected_completion_tokens=n, expected_reasoning_tokens=r["reasoning_tokens"])
        cycles = metrics["mtp"]["verify_cycles"]
        if (not m["mtp"] and cycles) or (m["mtp"] and n >= 8 and not cycles):
            raise RuntimeError("MTP counter mismatch")
        row = dict(name=spec["name"], tokens=n, sha256=r["output_sha256"],
                   verify_cycles=cycles, decode_tps=http.effective_decode_tps(r),
                   seconds=r["total_seconds"], ttft=r["ttft_first_token_seconds"])
        print(json.dumps(row), flush=True)
        rows.append(row)
        write(out / "requests.json", rows)
    if len(rows) != 3 or (m["mtp"] and not any(x["verify_cycles"] for x in rows)):
        raise RuntimeError("incomplete request or MTP evidence")


def run(argv, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("campaign deadline")
    print("Starting", argv[0], "remaining seconds", int(remaining), flush=True)
    proc = subprocess.Popen([sys.executable, "-u", *argv], cwd=engine.ROOT, start_new_session=True)
    try:
        if proc.wait(timeout=max(0, deadline - time.monotonic())):
            raise RuntimeError("failed stage " + argv[0])
    except BaseException:
        # Only this stage's group, including make or the validation-only server.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        raise


def signature(rows):
    if len(rows) != 3:
        raise RuntimeError("incomplete comparison")
    return [(x["name"], x["tokens"], x["sha256"]) for x in rows]


def main():
    start = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ctx", type=int, choices=[4096, 8192], default=8192)
    parser.add_argument("--quiet-host", required=True, action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = dict(status="running", stage="build", ctx=args.ctx, arms={})

    def save():
        report["elapsed_seconds"] = round(time.monotonic() - start, 2)
        write(out / "report.json", report)

    def interrupted(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    deadline = start + 1500
    try:
        save()
        if args.model.stat().st_size != engine.PROFILE["model"]["bytes"]:
            raise ValueError("unexpected GGUF size")
        run(["scripts/qwen4_engine.py", "build", "--out", str(out / "build")], deadline)
        for arm in ("memory", "auto"):
            report["stage"] = arm
            save()
            folder = out / arm
            print("Profile", arm, flush=True)
            run(["scripts/serve-qwen4.py", "--quiet-host", "--validate-startup",
                 "--model", str(args.model.resolve()), "--out", str(folder),
                 "--ctx", str(args.ctx), "--build-dir", str(out / "build"),
                 # Distinct port per arm: the previous arm's loopback port stays in TIME_WAIT.
                 "--port", str(18281 + ("memory", "auto").index(arm)),
                 *(["--profile", "memory"] if arm == "memory" else [])], deadline)
            m = read(folder / "manifest.json")
            if (m["status"] != "smoke_complete" or m["selection"]["requested"] != arm
                    or m["worker_audit"].get("pool_threads") != 4):
                raise RuntimeError("startup or worker audit failed")
            report["arms"][arm] = dict(selection=m["selection"], placement=m["placement_audit"],
                                       requests=read(folder / "requests.json"))
            save()
        a, b = report["arms"].values()
        if signature(a["requests"]) != signature(b["requests"]):
            raise RuntimeError("greedy output mismatch")
        report["status"] = "pass_hybrid" if b["selection"]["mtp"] else "pass_static_only"
    except BaseException as exc:
        report.update(status="timeout" if isinstance(exc, (TimeoutError, subprocess.TimeoutExpired))
                      else "stopped", error=repr(exc))
        raise
    finally:
        save()
        print(report["status"], out / "report.json", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--client":
        client(Path(sys.argv[2]))
    else:
        main()
