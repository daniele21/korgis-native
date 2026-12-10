#!/usr/bin/env python3
"""Isolated phase-aware expert cache qualification on Apple Silicon."""
import argparse
import fcntl
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = "bcead18b6733f7a18f88660a659490a7e6e1738c"
PATCH = ROOT / "experiments/phase-aware-expert-cache.patch"
spec = importlib.util.spec_from_file_location("baseline", ROOT / "scripts/run-local-baseline.py")
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)
ARMS = {
    "A": (1, None), "B": (2, None),
    "C": (2, 0), "D": (2, 1),
}
ORDERS = ("ABCD", "DCBA", "BCDA")

def records(raw, prefix, numeric_int=()):
    rows = []
    for line in raw.splitlines():
        if not line.startswith(prefix + " "):
            continue
        row = dict(item.split("=", 1) for item in line[len(prefix)+1:].split())
        for k, v in row.items():
            if k != "phase":
                row[k] = int(v) if k in numeric_int else float(v)
                if not math.isfinite(row[k]) or row[k] < 0:
                    raise RuntimeError("invalid " + k)
        rows.append(row)
    return rows

def analyze(raw, arm, n):
    ints = ("budget", "resident", "slots", "hits", "misses", "evictions", "pread_bytes", "mlock_failures", "low", "high", "effective")
    stats = records(raw, "kn-cache-stats", ints)
    switch = records(raw, "kn-phase-cache", ints)
    metrics = records(raw, "kn-phase-metrics")
    plans = baseline.parse_cache_plans(raw)
    if len(metrics) != 1 or [s["phase"] for s in stats] != ["prefill", "decode"] or not plans:
        raise RuntimeError("missing phase evidence")
    p, d = stats
    if arm in "CD":
        if [x["phase"] for x in switch] != ["initial", "grow"]:
            raise RuntimeError("missing cache transition")
        i, g = switch
        if not (i["resident"] == i["slots"] == 0 and
                i["low"] == g["low"] == p["budget"] == i["effective"] and
                i["high"] == g["high"] == d["budget"] == g["effective"] == plans[-1]["cache_experts"] and
                0 < i["low"] < i["high"]):
            raise RuntimeError("phase budgets inconsistent or capped")
        if g["resident"] < 0 or g["resident"] > i["low"] or g["slots"] > i["low"]:
            raise RuntimeError("transition resident or slab cap inconsistent")
    elif switch or p["budget"] != d["budget"] or d["budget"] != plans[-1]["cache_experts"]:
        raise RuntimeError("static budget unexpectedly changed or capped")
    if any(s["resident"] > s["budget"] or s["slots"] > s["budget"] or s["mlock_failures"] for s in stats):
        raise RuntimeError("cache cap exceeded or mlock failed")
    counters = ("hits", "misses", "evictions", "pread_bytes")
    delta = {k: d[k]-p[k] for k in counters}
    if min(delta.values()) < 0:
        raise RuntimeError("cache counters reset during decode")
    lookup = delta["hits"] + delta["misses"]
    m = metrics[0]
    if not (0 < m["prefill_ms"] <= m["first_step_wall_ms"] <= m["end_to_end_ms"] and
            0 < m["decode_ms"] <= m["end_to_end_ms"] and
            0 < m["first16_ms"] <= m["decode_ms"]):
        raise RuntimeError("invalid timing boundaries")
    return {"timing":m, "cache":stats, "transition":switch, "plans":plans,
            "decode_delta":delta, "decode_hit_rate":delta["hits"]/lookup if lookup else None,
            "decode_first16_tps":16000/m["first16_ms"],
            "decode_wall_tps":1000*n/m["decode_ms"],
            "resize_ms":switch[-1]["resize_ms"] if switch else 0.0}

def run_case(out, source, model, arm, n, diagnostic, initial, *, extra_env=None):
    out.mkdir()
    target, grow = ARMS[arm]
    cmd = ["/usr/bin/time","-l",str(source/"ds4-bench"),"--metal","-m",str(model),
           "--ssd-streaming","--ssd-streaming-cache-experts",f"{target}GB",
           "--prompt-file",str(source/"speed-bench/promessi_sposi.txt"),"--ctx-start","512",
           "--ctx-max","512","--ctx-alloc","2048","--prefill-chunk","128",
           "--gen-tokens",str(n),"--teacher-forced-decode","--csv",str(out/"native.csv")]
    if grow is not None:
        cmd += ["--ssd-prefill-cache-gib","1","--ssd-cache-grow-after",str(grow)]
    env = {k:v for k,v in os.environ.items() if not k.startswith(("DS4_","KN_PHASE_"))}
    env["KN_PHASE_CACHE_METRICS"] = "1"
    if extra_env:
        env.update(extra_env)
    if diagnostic:
        env["DS4_BENCH_DECODE_LOGITS_HASH"] = "1"
        (out/"logits").mkdir()
        cmd += ["--dump-frontier-logits-dir",str(out/"logits")]
    baseline.write_json(out/"config.json", {"command":cmd,"arm":arm,"tokens":n,"diagnostic":diagnostic,"extra_env":extra_env or {}})
    print(f"START {out.name} arm={arm} decode={n}", flush=True)
    samples = []
    proc = None
    t0 = time.monotonic()
    with (out/"native.log").open("w") as log:
        try:
            baseline.guard(initial,samples)
            proc = subprocess.Popen(cmd,cwd=source,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            while proc.poll() is None:
                time.sleep(1)
                baseline.guard(initial,samples)
                if time.monotonic()-t0 > 600:
                    raise RuntimeError("case timeout")
            if proc.returncode:
                raise RuntimeError(f"native exit {proc.returncode}: {out}")
            baseline.guard(initial,samples)
        finally:
            if proc is not None:
                baseline.stop(proc)
            baseline.write_json(out/"host-samples.json",samples)
    raw = (out/"native.log").read_text(errors="replace")
    r = analyze(raw,arm,n)
    r.update(arm=arm,tokens=n,diagnostic=diagnostic,native=baseline.parse_csv(out/"native.csv",512,n),
             swap_growth_bytes=max(s["swap_used_bytes"] for s in samples)-initial["swap_used_bytes"])
    for key,label in (("peak_rss_bytes","maximum resident set size"),("peak_footprint_bytes","peak memory footprint")):
        v = re.findall(r"^\s*(\d+)\s+"+label+r"\s*$",raw,re.M)
        r[key] = int(v[-1]) if v else None
    if diagnostic:
        hashes = re.findall(r"decode-hash frontier=(\d+) step=(\d+) ([0-9a-f]{16})",raw)
        if [(int(f),int(i)) for f,i,_ in hashes] != [(512,i) for i in range(n)]:
            raise RuntimeError("missing decode hashes")
        r["hashes"] = [h for _,_,h in hashes]
        logits = json.loads((out/"logits/frontier_000512.logits.json").read_text())
        if logits["frontier_tokens"] != 512 or len(logits["logits"]) != 248320:
            raise RuntimeError("invalid frontier logits")
        r["frontier_logits"] = baseline.digest(out/"logits/frontier_000512.logits.json")
        # Compare actual numeric array rather than JSON metadata.
        import hashlib
        r["frontier_array_hash"] = hashlib.sha256(json.dumps(logits["logits"],separators=(",",":")).encode()).hexdigest()
    baseline.write_json(out/"result.json",r)
    print(f"PASS {out.name}: {r['timing']['end_to_end_ms']:.2f} ms",flush=True)
    return r

def check_budget(r, low, high):
    p,d = r["cache"]
    expected = {"A":(low,low),"B":(high,high),"C":(low,high),"D":(low,high)}[r["arm"]]
    if (p["budget"],d["budget"]) != expected:
        raise RuntimeError("effective expert count does not match static control")

def aggregate(runs):
    rows = []
    for n in (64,256):
        for arm in ARMS:
            rr = [r for r in runs if not r["diagnostic"] and r["tokens"]==n and r["arm"]==arm]
            if rr:
                row = {"arm":arm,"tokens":n,"repeats":len(rr)}
                for k in ("prefill_ms","first_step_wall_ms","decode_ms","end_to_end_ms","first16_ms"):
                    row[k+"_median"] = statistics.median(r["timing"][k] for r in rr)
                for k in ("resize_ms","decode_wall_tps","decode_first16_tps"):
                    row[k+"_median"] = statistics.median(r[k] for r in rr)
                row["pread_bytes_median"] = statistics.median(r["decode_delta"]["pread_bytes"] for r in rr)
                row["evictions_median"] = statistics.median(r["decode_delta"]["evictions"] for r in rr)
                rates = [r["decode_hit_rate"] for r in rr if r["decode_hit_rate"] is not None]
                row["hit_rate_median"] = statistics.median(rates) if rates else None
                row["prefill_tps_median"] = statistics.median(r["native"]["prefill_tps"] for r in rr)
                row["decode_steady_tps_median"] = statistics.median(r["native"]["gen_steady_tps"] for r in rr)
                rows.append(row)
    return rows

def self_test():
    plan = "ds4: Qwen SSD: 5.41 GiB static weights, 1.72 GiB graph reserve, 0.84 GiB staging, 700 cached experts (1.16 GiB)"
    metrics = "kn-phase-metrics prefill_ms=2000 first_step_wall_ms=2100 decode_ms=6000 first16_ms=1500 end_to_end_ms=8000"
    p = "kn-cache-stats phase=prefill budget=100 resident=100 slots=100 hits=10 misses=20 evictions=3 pread_bytes=1000 mlock_failures=0"
    d = "kn-cache-stats phase=decode budget=700 resident=600 slots=700 hits=70 misses=60 evictions=8 pread_bytes=3000 mlock_failures=0"
    initial = "kn-phase-cache phase=initial low=100 high=700 effective=100 resident=0 slots=0 resize_ms=0.1"
    grow = "kn-phase-cache phase=grow low=100 high=700 effective=700 resident=100 slots=100 resize_ms=0.2"
    raw = "\n".join((plan, initial, p, grow, d, metrics))
    r = analyze(raw,"C",64)
    r["arm"] = "C"
    check_budget(r,100,700)
    assert r["decode_delta"] == {"hits":60,"misses":40,"evictions":5,"pread_bytes":2000}
    assert r["decode_hit_rate"] == .6 and r["resize_ms"] == .2
    for bad in (raw.replace("effective=700","effective=699"),
                raw.replace("hits=70","hits=0"),
                raw.replace("mlock_failures=0","mlock_failures=1"),
                raw.replace("end_to_end_ms=8000","end_to_end_ms=1"),
                raw.replace(grow,"")):
        try:
            analyze(bad,"C",64)
        except RuntimeError:
            pass
        else:
            raise AssertionError("invalid evidence accepted")
    static = "\n".join((plan,p.replace("budget=100","budget=700"),d,metrics))
    assert analyze(static,"B",64)["resize_ms"] == 0
    print("KN_PHASE_CACHE_SELFTEST=PASS")

def main():
    import sys
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        return
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--quiet-host",action="store_true",required=True)
    p.add_argument("--canary-only",action="store_true")
    a = p.parse_args()
    if (platform.system(),platform.machine()) != ("Darwin","arm64"):
        p.error("Apple Silicon required")
    model = a.model.resolve()
    if not model.is_file() or model.stat().st_size != baseline.MODEL_BYTES:
        p.error("expected exact Qwen4 GGUF size")
    out = a.out.resolve()
    with (Path.home()/".korgis-native-baseline.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ("ds4","ds4-server","ds4-bench","ds4-eval","llama-server","llama-cli"):
            if subprocess.run(["pgrep","-x",name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode != 1:
                raise RuntimeError("busy host or failed process check: "+name)
        out.mkdir(parents=True,exist_ok=False)
        report = {"status":"building","base_sha":BASE,"patch_sha256":baseline.digest(PATCH),
                  "model_bytes":model.stat().st_size,"model_path":str(model),"model_hash_reverified":False,
                  "prompt_tokens":512,"prefill_chunk":128,"context":2048,"runs":[],
                  "limitations":["single-frontier teacher-forced; not HTTP TTFT","OS file-cache state uncontrolled",
                  "pread counters measure application reads, not physical SSD traffic","full 2 GiB admission in dynamic arms",
                  "resize_ms measures limit transition, not later lazy allocations; actual timing includes both"]}
        def save():
            report["aggregate"] = aggregate(report["runs"])
            baseline.write_json(out/"summary.json",report)
        save()
        try:
            source = out/"source"
            source.mkdir()
            with subprocess.Popen(["git","-C",str(ROOT),"archive",BASE],stdout=subprocess.PIPE) as archive:
                result = subprocess.run(["tar","-xf","-","-C",str(source)],stdin=archive.stdout)
                archive.stdout.close()
                if result.returncode or archive.wait():
                    raise RuntimeError("source archive failed")
            subprocess.run(["git","apply","--check",str(PATCH)],cwd=source,check=True)
            subprocess.run(["git","apply",str(PATCH)],cwd=source,check=True)
            jobs = max(1,(os.cpu_count() or 2)-1)
            with (out/"build.log").open("w") as log:
                subprocess.run(["make","-j",str(jobs),"ds4-bench"],cwd=source,stdout=log,stderr=subprocess.STDOUT,check=True)
            report["binary_sha256"] = baseline.digest(source/"ds4-bench")
            report["fixture_sha256"] = baseline.digest(source/"speed-bench/promessi_sposi.txt")
            report["status"] = "preflight"
            save()
            initial = baseline.host()
            for _ in range(5):
                time.sleep(2)
                baseline.guard(initial)
            report["initial_host"] = initial
            report["status"] = "canary"
            save()
            canaries = {}
            for arm in ARMS:
                r = run_case(out/f"canary-{arm}",source,model,arm,16,True,initial)
                report["runs"].append(r)
                canaries[arm] = r
                save()
            low = canaries["A"]["cache"][0]["budget"]
            high = canaries["B"]["cache"][0]["budget"]
            if not 0 < low < high:
                raise RuntimeError("static expert counts not distinct")
            for arm,r in canaries.items():
                check_budget(r,low,high)
                if (r["hashes"],r["frontier_array_hash"]) != (canaries["A"]["hashes"],canaries["A"]["frontier_array_hash"]):
                    raise RuntimeError("bitwise parity mismatch in "+arm+"; investigate before performance")
            report["parity"] = "bitwise_pass"
            report["effective_experts"] = {"low":low,"high":high}
            report["status"] = "canary_pass"
            save()
            print("KN_PHASE_CACHE_CANARY=PASS",flush=True)
            if not a.canary_only:
                report["status"] = "measuring"
                save()
                for n in (64,256):
                    for rep,order in enumerate(ORDERS,1):
                        for arm in order:
                            r = run_case(out/f"n{n}-r{rep}-{arm}",source,model,arm,n,False,initial)
                            check_budget(r,low,high)
                            report["runs"].append(r)
                            save()
                report["status"] = "measurements_complete_review_required"
                save()
        except BaseException as exc:
            report["status"] = "stopped"
            report["error"] = str(exc)
            save()
            raise
        finally:
            print("KN_PHASE_CACHE_SUMMARY="+str(out/"summary.json"),flush=True)

if __name__ == "__main__":
    main()
