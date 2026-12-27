#!/usr/bin/env python3
"""KN-17/19/22: local, time-boxed Qwen4 direct-layer screen. No qualification."""
import time
START = time.monotonic()

import argparse
import json
import math
import os
import re
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import traceback

import kn_layer_cost
import qwen4_engine as engine

cross = engine.load_module("kn_cross", "scripts/run-qwen4-cross-runtime.py")
http = cross.http
LIMIT = 25 * 60
ORDER = ["hybrid4", "smart4", "hybrid8"]
SCHEDULE = [ORDER, ORDER[::-1]]
DRAIN_SCHEDULE = [["control", "overlap"], ["overlap", "control"]]
CASES = {"coding": "code-long-greedy", "json": "json-structured"}
CALIBRATION = [
    "Write a short Python example for merging overlapping calendar intervals with two tests.",
    "Elenca dodici città italiane e le rispettive regioni in una tabella Markdown.",
]


def workloads(args):
    templates = {s["name"]: s for s in http.build_suite("screen")}
    return [dict(templates[CASES[k]], max_tokens=getattr(args, k + "_tokens"))
            for k in args.cases]


def calibration():
    return [http.workload_spec(f"cal-{i}", [{"role": "user", "content": prompt}], 96, http.GREEDY)
            for i, prompt in enumerate(CALIBRATION)]


def select(raw):
    rows = kn_layer_cost.summarize(kn_layer_cost.parse(raw))
    rows = [r for r in rows if 0 <= r["layer"] < 40]
    if {r["layer"] for r in rows} != set(range(40)):
        raise ValueError("missing trunk layer costs")
    for row in rows:
        cost = row["rest_ms_call"]
        if not row["calls"] or cost is None or not math.isfinite(cost) or cost < 0:
            raise ValueError("invalid calibration timing")
    rows.sort(key=lambda r: (-r["rest_ms_call"], r["layer"]))
    if not rows[0]["rest_ms_call"]:
        raise ValueError("no measured layer cost")
    return sorted(r["layer"] for r in rows[:4]), rows


def build(out, guard, initial):
    if engine.git("status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("use a clean checkout")
    revision = cross.revision()
    root = out / "source"
    root.mkdir()
    engine.archive(revision, root)
    if engine.source_manifest(root) != engine.source_manifest(engine.ROOT):
        raise RuntimeError("source drift")
    if engine.digest(root / engine.PROFILE_PATH.relative_to(engine.ROOT)) != engine.digest(engine.PROFILE_PATH):
        raise RuntimeError("profile drift")
    cmd = ["make", "-j", str(max(1, (os.cpu_count() or 2)-1)), "ds4-server"]
    env = cross.clean_env()
    with (out / "build.log").open("w") as log:
        proc = subprocess.Popen(cmd, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            guard(initial)
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                continue
        if proc.returncode:
            raise RuntimeError("build failed, see build.log")
    exe = root / "ds4-server"
    help_run = subprocess.run([str(exe), "--help"], cwd=root, env=env,
                              capture_output=True, timeout=15, check=True)
    (out / "server-help.txt").write_bytes(help_run.stdout + help_run.stderr)
    return dict(revision=revision, command=cmd, paths={"native": str(exe)},
                sha256={"native": engine.digest(exe)}, profile_sha256=engine.digest(engine.PROFILE_PATH),
                sources=engine.source_manifest(root)["files"],
                compiler=subprocess.check_output(["cc", "--version"], text=True).splitlines()[0],
                sdk=subprocess.check_output(["xcrun", "--show-sdk-version"], text=True).strip())


class Memory:
    def __init__(self, out):
        self.guard = cross.local.observed_guard(cross.base, False, out / "memory.jsonl")
        self.last = -math.inf
        self.arm = None
        self.path = out / "wired.jsonl"

    def __call__(self, initial, samples=None):
        h = self.guard(initial, samples)
        now = time.monotonic()
        if now - self.last >= 2:
            raw = subprocess.check_output(["/usr/bin/vm_stat"], text=True, timeout=3)
            wired = (cross.reg.vm_occupancy({"vm_stat": raw}) or {}).get("Pages wired down")
            if wired is None:
                raise RuntimeError("missing vm_stat wired pages")
            self.last = now
            a = self.arm
            if a is not None:
                a["wired_peak_bytes"] = max(wired, a.get("wired_peak_bytes", 0))
            with self.path.open("a") as f:
                print(json.dumps(dict(h, wired_bytes=wired, policy=a and a["policy"],
                                      round=a and a["round"])), file=f)
            print(f"  pressure={h['pressure_level']}  wired={wired/2**30:.2f} GiB  "
                  f"swap Δ={(h['swap_used_bytes']-initial['swap_used_bytes'])/2**20:+.1f} MiB",
                  flush=True)
        return h


def validate(arm, reference):
    for k, x in arm["results"].items():
        if not x["client_tps"] or x["tokens"] < 8 or not x["metrics"]["mtp"]["verify_cycles"]:
            raise RuntimeError(f"{k}: insufficient MTP or timing evidence")
        if k == CASES["json"] and not (x["complete"] and x["validation"]):
            raise RuntimeError("JSON truncated or invalid")
        if reference:
            y = reference["results"][k]
            if any(x[f] != y[f] for f in ("hash", "prompt", "cached", "tokens", "finish")):
                raise RuntimeError(f"{k}: text, length or input counts differ")
    if reference:
        a, b = arm["backend"], reference["backend"]
        if any(a[f] != b[f] for f in ("cache_experts", "cache_gib", "staging_gib", "direct_lock")):
            raise RuntimeError("cache or lock differs")
        if arm["policy"] != "hybrid8" and a["direct_bytes"] != b["direct_bytes"]:
            raise RuntimeError("direct byte mismatch")


def drain_metrics(raw, enabled):
    rows = re.findall(r"kn-drain enabled=([01]) eligible=(\d+) prepared=(\d+) consumed=(\d+) "
                      r"setup_ms=([\d.]+) wait_ms=([\d.]+)\s*$", raw, re.M)
    if len(rows) != 1:
        raise RuntimeError("expected one shutdown drain record")
    mode, eligible, prepared, consumed = map(int, rows[0][:4])
    setup, wait = map(float, rows[0][4:])
    if (mode != int(enabled) or eligible <= 0 or not math.isfinite(wait+setup)
            or prepared != (eligible if enabled else 0) or not 0 <= consumed <= prepared
            or (enabled and consumed == 0) or (not enabled and setup != 0)):
        raise RuntimeError("drain activation or coverage mismatch")
    costs = kn_layer_cost.parse(raw)
    calls = sum(r["dec_calls"] for r in costs)
    wall = sum(r["dec_wall_ms"] for r in costs)
    sync = sum(r["dec_sync_ms"] for r in costs)
    if calls < eligible or not 0 <= sync <= wall or not math.isfinite(wall):
        raise RuntimeError("invalid drain cost evidence")
    return dict(enabled=enabled, eligible=eligible, prepared=prepared, consumed=consumed,
                wait_us=1000*wait/eligible, setup_us=1000*setup/eligible,
                dec_calls=int(calls), entry_us=1000*sync/calls,
                wall_us=1000*wall/calls, rest_us=1000*(wall-sync)/calls)


def count_target(report):
    return sum(map(len, report.get("schedule", SCHEDULE))) * len(report["cases"])


def compare(report):
    drain = report.get("drain_ab")
    policies = DRAIN_SCHEDULE[0] if drain else ORDER
    candidate = "overlap" if drain else "smart4"
    controls = ("control",) if drain else ("hybrid4", "hybrid8")
    results = {(a["round"], a["policy"]): a["results"] for a in report["arms"] if a["round"]}
    tables = {}
    for case in report["limits"]:
        values = {p: [results[i, p][case]["client_tps"] for i in (1, 2)] for p in policies}
        pairs = {p: [a/b for a, b in zip(values[candidate], values[p])] for p in controls}
        tables[case] = dict(tps=values, ratios=pairs, medians={k: statistics.median(v) for k,v in values.items()},
                            gain_pct={p: 100*(statistics.median(v)-1) for p,v in pairs.items()})
    return tables


def campaign(args, report):
    path = args.out / "report.json"
    def stage(label):
        report["phase"] = label
        cross.save(path, report)
        print(f"\n[{time.monotonic()-START:.0f}s] {label}", flush=True)

    stage("preflight")
    if os.getenv("GITHUB_ACTIONS"):
        raise RuntimeError("local terminal only")
    engine.host_check()
    args.model = args.model.expanduser().resolve(strict=True)
    if engine.PROFILE["model"]["sha256"] != cross.MODEL_SHA:
        raise RuntimeError("reference changed")
    http.port_free(args.port)
    initial = cross.base.host()
    guard = Memory(args.out)
    guard(initial)
    report["before"] = cross.local.snapshot(cross.base)
    stage("build ds4-server")
    report["build"] = build(args.out, guard, initial)
    guard(initial)
    stage("verify GGUF (F_NOCACHE)")
    identity, info = cross.reg.verify_model(args.model, guard, initial, nocache=True)
    report["model"] = info
    specs = workloads(args)
    report["limits"] = {s["name"]: s["max_tokens"] for s in specs}
    drain = report.get("drain_ab", False)
    report["schedule"] = DRAIN_SCHEDULE if drain else SCHEDULE
    prep = [] if drain else calibration()
    report["payloads"] = {s["name"]: http.payload(s) for s in prep+specs}
    args.mode = "screen"

    def run(i, policy, name, cases, ids=None):
        arm = dict(name=name, policy=policy, round=i, status="running", results={})
        report["arms"].append(arm)
        guard.arm = arm
        guard.last = -math.inf
        stage(f"round {i} | {policy} | MTP on")
        cross.run_arm(args, arm, report, identity, guard, initial, specs=cases,
                      direct_ids=ids, supervised=True, drain_overlap=policy == "overlap")
        if i:
            raw = (args.out / f"{i:02d}-{policy}/server.log").read_text(errors="replace")
            streamed = {r["layer"] for r in kn_layer_cost.summarize(kn_layer_cost.parse(raw))
                        if r["layer"] < 40 and r["calls"]}
            if streamed != set(range(40)) - set(arm["backend"]["layer_ids"]):
                raise RuntimeError("actual streamed layers differ from expected placement")
            if drain:
                arm["drain"] = drain_metrics(raw, policy == "overlap")
                d = arm["drain"]
                print(f"  wait {d['wait_us']:.1f} µs | streamed wall {d['wall_us']:.1f} µs/call "
                      f"| tables used {d['consumed']}/{d['prepared']}", flush=True)
        cross.save(path, report)
        return arm

    ids = None
    if not drain:
        cal = run(0, "calibration", "static2_on", prep)
        validate(cal, None)
        log = (args.out / "00-calibration/server.log").read_text(errors="replace")
        ids, costs = select(log)
        report.update(selected=ids, calibration_costs=costs)
        print("Selected trunk layers:", ids, flush=True)
    else:
        report["selected"] = list(range(4))
    reference = None
    for i, order in enumerate(report["schedule"], 1):
        for policy in order:
            smart = policy == "smart4"
            arm = run(i, policy, "hybrid4_on" if smart or drain else policy+"_on", specs, ids if smart else None)
            validate(arm, reference)
            reference = reference or arm
    guard(initial)
    report["comparison"] = compare(report)
    report["status"] = "complete_review_required"
    stage("done")


def worker(args):
    path = args.out / "report.json"
    report = json.loads(path.read_text())
    try:
        if os.getpgrp() != os.getpid():
            raise RuntimeError("missing private process group")
        with engine.exclusive():
            campaign(args, report)
    except BaseException as exc:
        report.update(status="stopped", error=repr(exc))
        cross.save(path, report)
        traceback.print_exc()
        return 1
    return 0


def supervise(command, deadline, grace=8):
    """Single private process group for worker, compiler jobs and servers."""
    proc = subprocess.Popen(command, start_new_session=True)
    try:
        return proc.wait(timeout=max(0, deadline-time.monotonic()-grace))
    except subprocess.TimeoutExpired:
        return 124
    finally:
        # Even a failed worker can leave make or a server alive.
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            until = min(deadline-0.5, time.monotonic()+grace-0.5)
            while time.monotonic() < until:
                proc.poll()
                os.killpg(proc.pid, 0)
                time.sleep(.05)
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=1)


def finish(out, code, elapsed):
    path = out / "report.json"
    r = json.loads(path.read_text())
    if code or r["status"] != "complete_review_required":
        r.pop("comparison", None)
        r["status"] = "timeout" if code == 124 else "stopped"
        r.setdefault("error", f"supervisor exit {code} during {r['phase']}")
        for a in r["arms"]:
            if a["status"] == "running":
                a["status"] = "stopped"
    r["elapsed_s"] = round(elapsed, 2)
    cross.save(path, r)
    summary = {k: r.get(k) for k in ("status", "phase", "elapsed_s", "selected", "limits", "drain_ab", "schedule",
                                     "comparison", "qualification", "runner_sha256", "budget_s")}
    summary["build"] = {k:v for k,v in r.get("build", {}).items() if k != "paths"}
    summary["model_sha256"] = r.get("model", {}).get("sha256")
    summary["runs"] = []
    for a in r["arms"]:
        entry = {k:a.get(k) for k in ("round","policy","status","backend","wired_peak_bytes",
                                       "rss_peak_mib","memory","startup_s","mtp","drain")}
        entry["results"] = {k:{f:v for f,v in x.items() if f != "metrics"}
                            for k,x in a["results"].items()}
        summary["runs"].append(entry)
    cross.save(out / "summary.json", summary)
    n = sum(len(a["results"]) for a in r["arms"] if a["round"])
    lines = [f"# Quick Discovery | {r['status']}", "", f"{n}/{count_target(r)} requests | "
             f"{elapsed:.1f} s | layers {r.get('selected', 'n/a')}", ""]
    if r.get("comparison") and r.get("drain_ab"):
        lines += ["Hybrid4 MTP on. Paired decode gains. Screening only.", "",
                  "| Case | Control tok/s | Overlap tok/s | R1 | R2 | Paired median |",
                  "|---|---:|---:|---:|---:|---:|"]
        for k,t in r["comparison"].items():
            m = t["medians"]
            a,b = [100*(v-1) for v in t["ratios"]["control"]]
            lines.append(f"| {k} | {m['control']:.2f} | {m['overlap']:.2f} | "
                         f"{a:+.1f}% | {b:+.1f}% | {t['gain_pct']['control']:+.1f}% |")
        lines += ["", "Session averages in µs per call, including warmup.",
                  "", "| Arm | Wait | Setup | Entry | Rest | Streamed wall | Tables used / prepared |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for arm in r["arms"]:
            d = arm["drain"]
            lines.append(f"| R{arm['round']} {arm['policy']} | {d['wait_us']:.1f} | {d['setup_us']:.1f} "
                         f"| {d['entry_us']:.1f} | {d['rest_us']:.1f} | {d['wall_us']:.1f} "
                         f"| {d['consumed']} / {d['prepared']} |")
        lines += ["", "Wait and setup are included in entry. Use wall time and paired throughput to decide."]
    elif r.get("comparison"):
        lines += ["Median decode (tok/s). Gains use paired round ratios. Exploratory only.",
                  "", "| Case | Hybrid4 | Smart4 | Hybrid8 | vs 4 | vs 8 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for k,t in r["comparison"].items():
            m,g = t["medians"],t["gain_pct"]
            lines.append(f"| {k} | {m['hybrid4']:.2f} | {m['smart4']:.2f} | {m['hybrid8']:.2f} "
                         f"| {g['hybrid4']:+.1f}% | {g['hybrid8']:+.1f}% |")
        lines += ["", "Paired Smart4 gains by round (R1 / R2)"]
        for k,t in r["comparison"].items():
            for control, ratios in t["ratios"].items():
                gains = " / ".join(f"{(v-1)*100:+.1f}%" for v in ratios)
                lines.append(f"- {k} vs {control}  {gains}")
        if r["selected"] == list(range(4)):
            lines.append("Calibration selected the control prefix. Treat this as A/A.")
        lines += ["", "Check both rounds in summary.json. Capped code is a throughput sample."]
    else:
        lines += [f"Stopped during {r['phase']}. See local report.json and build.log. No ranking."]
    table = "\n".join(lines)+"\n"
    (out / "summary.md").write_text(table)
    print(table, "Results:", out, flush=True)


def watch(out):
    while True:
        r = json.loads((out / "report.json").read_text())
        elapsed = max(0, int(time.time()-r["started_unix"]))
        left = max(0, r["budget_s"]-elapsed)
        rows = [(a, k, v) for a in r["arms"] if a["round"] for k,v in a["results"].items()]
        lines = [f"Quick Discovery   {r['status']}   {r['phase']}",
                 f"{len(rows)}/{count_target(r)}   {left//60:02d}:{left%60:02d} left   "
                 f"Layers {r.get('selected', '...')}"]
        journal = out / "wired.jsonl"
        if journal.exists():
            with journal.open("rb") as f:
                f.seek(max(0, journal.stat().st_size-4096))
                samples = f.read().splitlines()
            for row in reversed(samples):
                try:
                    h = json.loads(row)
                except json.JSONDecodeError:
                    continue
                lines.append(f"Pressure {h['pressure_level']}   wired {h['wired_bytes']/2**30:.2f} GiB"
                             f"   swap {h['swap_used_bytes']/2**30:.2f} GiB (host)")
                break
        for a,k,x in rows:
            lines.append(f"R{a['round']}  {a['policy']:8} {k:18} {cross.fmt(x['client_tps']):>7} tok/s"
                         f"   {x['tokens']:3} tokens  {x['finish']}")
        print(("\033[2J\033[H" if sys.stdout.isatty() else "") + "\n".join(lines), flush=True)
        if (out/"summary.md").exists():
            print((out/"summary.md").read_text())
            if r.get("error"):
                print(r["error"])
            return 0
        if elapsed > r["budget_s"]+3:
            print("No final summary. Inspect the local report and run log.")
            return 1
        time.sleep(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=cross.DEFAULT_MODEL)
    parser.add_argument("--port", type=int, default=18195)
    parser.add_argument("--drain-ab", action="store_true", help="Hybrid4 MTP on, control/overlap/overlap/control")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--coding-tokens", type=int, default=256)
    parser.add_argument("--json-tokens", type=int, default=128)
    parser.add_argument("--watch", action="store_true", help="read a running or finished --out directory")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.out = args.out.expanduser().resolve()
    if not 1024 <= args.port <= 65535 or len(set(args.cases)) != len(args.cases):
        parser.error("use an unprivileged port and distinct cases")
    if not (32 <= args.coding_tokens <= 512 and 128 <= args.json_tokens <= 256):
        parser.error("coding 32..512, JSON 128..256")
    os.umask(0o077)
    if args.watch:
        return watch(args.out)
    if args.worker:
        return worker(args)
    args.out.mkdir(parents=True, exist_ok=False)
    cross.save(args.out / "report.json", dict(status="running", phase="start", qualification=False,
               budget_s=LIMIT, started_unix=time.time(), cases=args.cases, drain_ab=args.drain_ab,
               schedule=DRAIN_SCHEDULE if args.drain_ab else SCHEDULE,
               runner_sha256=engine.digest(__file__), argv=sys.argv, arms=[]))
    print("Quick Discovery | 25 min including build |", args.out, flush=True)
    def cancel(*unused):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGHUP, cancel)
    try:
        code = supervise([sys.executable, "-u", str(Path(__file__).resolve()), "--worker",
                          *sys.argv[1:]], START+LIMIT)
    except KeyboardInterrupt:
        code = 130
    finish(args.out, code, time.monotonic()-START)
    return code


if __name__ == "__main__":
    sys.exit(main())
