#!/usr/bin/env python3
"""Exclusive operator-run, fixed-artifact A/B baseline. No model downloads."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import signal
import statistics
import struct
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PIN = "807d81acad0eef16bf07fd2b15bc2c502b68e5e3"
CANDIDATE = "9f3c0462b8885789ac61c03416196ff271c504fd"
MODEL_BYTES = 66253568128
SWAP_LIMIT = 64 * 1024**2
EVIDENCE = ROOT / "docs/evidence/20261209-header-build.json"

def command(*args):
    return subprocess.check_output(args, text=True, timeout=8, stderr=subprocess.STDOUT).strip()

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else old_digest(f)

def old_digest(f):
    h = hashlib.sha256()
    for chunk in iter(lambda: f.read(1024*1024), b""):
        h.update(chunk)
    return h.hexdigest()

def parse_swap_binary(raw):
    # Darwin xsw_usage: total, available, used, page size, encrypted.
    # Apple Silicon is little-endian. Reject unknown layouts, not guess.
    if len(raw) != struct.calcsize("<QQQII"):
        raise ValueError(f"unexpected xsw_usage size: {len(raw)}")
    total, available, used, pagesize, encrypted = struct.unpack("<QQQII", raw)
    if available > total or used > total or available + used != total:
        raise ValueError("inconsistent xsw_usage byte counters")
    if pagesize not in (0, 4096, 16384, 65536) or encrypted not in (0, 1):
        raise ValueError("unexpected xsw_usage fields")
    if pagesize == 0 and total != 0:
        raise ValueError("invalid active swap page size")
    return used

def parse_swap_text(raw):
    matches = re.findall(
        r"\bused\s*[:=]\s*(\d+(?:[.,]\d+)?)\s*(bytes?|[kmgt](?:i?b)?|b)?(?=\s|[,;)]|$)",
        raw, re.IGNORECASE,
    )
    if len(matches) != 1:
        raise ValueError("missing or ambiguous swap used field")
    value, unit = matches[0]
    value = float(value.replace(",", "."))
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid swap value")
    if not unit and value != 0:
        raise ValueError("nonzero swap value has no unit")
    unit = unit.lower()
    power = {"k": 1, "m": 2, "g": 3, "t": 4}.get(unit[:1], 0)
    return round(value * 1024**power)

def swap_used():
    # Prefer raw byte counters over rounded, locale-dependent sysctl text.
    env = dict(os.environ, LC_ALL="C", LANG="C")
    try:
        raw = subprocess.check_output(
            ["/usr/sbin/sysctl", "-b", "vm.swapusage"], timeout=8,
            stderr=subprocess.PIPE, env=env,
        )
        return parse_swap_binary(raw), "sysctl_binary"
    except (OSError, ValueError, subprocess.SubprocessError) as binary_error:
        try:
            raw = subprocess.check_output(
                ["/usr/sbin/sysctl", "vm.swapusage"], text=True, timeout=8,
                stderr=subprocess.STDOUT, env=env,
            ).strip()
            return parse_swap_text(raw), "sysctl_text"
        except (OSError, ValueError, subprocess.SubprocessError) as text_error:
            raise RuntimeError(
                f"unrecognized swap counter; binary={binary_error}; "
                f"text={text_error}; raw={locals().get('raw', None)!r}"
            ) from text_error

def host():
    level = int(command("sysctl", "-n", "kern.memorystatus_vm_pressure_level"))
    swap, source = swap_used()
    return {"pressure_level":level, "swap_used_bytes":swap, "swap_source":source}

def self_test():
    import unittest
    from unittest.mock import patch

    class SwapTests(unittest.TestCase):
        def test_binary(self):
            self.assertEqual(parse_swap_binary(struct.pack("<QQQII", 0, 0, 0, 16384, 1)), 0)
            self.assertEqual(parse_swap_binary(struct.pack("<QQQII", 2**30, 2**29, 2**29, 16384, 1)), 2**29)
        def test_binary_invalid(self):
            for raw in (b"", b"\0"*24, struct.pack("<QQQII", 1, 0, 2, 16384, 1),
                        struct.pack("<QQQII", 100, 0, 20, 16384, 1)):
                with self.subTest(raw=raw), self.assertRaises(ValueError):
                    parse_swap_binary(raw)
        def test_text_formats(self):
            for raw, expected in (
                ("total = 0.00M  used = 0.00M  free = 0.00M", 0),
                ("vm.swapusage: total = 0 used = 0 free = 0", 0),
                ("used = 0 bytes", 0),
                ("used = 0.00 B", 0),
                ("used = 1.5GiB", 1610612736),
                ("used = 64m", 67108864),
                ("used: 0,50 MB", 524288),
                ("used = 4096 bytes", 4096),
            ):
                with self.subTest(raw=raw):
                    self.assertEqual(parse_swap_text(raw), expected)
        def test_text_invalid(self):
            for raw in ("unknown", "unused = 0M", "used = -1M", "used = 1",
                        "used = 5X", "used = 0M used = 1M", "used = 1..2M"):
                with self.subTest(raw=raw), self.assertRaises(ValueError):
                    parse_swap_text(raw)
        def test_fallback(self):
            with patch("subprocess.check_output", side_effect=[b"", "used = 0 bytes"]):
                self.assertEqual(swap_used(), (0, "sysctl_text"))
        def test_missing_fails_closed(self):
            with patch("subprocess.check_output", side_effect=[b"", "unknown"]):
                with self.assertRaisesRegex(RuntimeError, "unrecognized swap counter"):
                    swap_used()
        def test_guard(self):
            initial = {"pressure_level": 1, "swap_used_bytes": 0}
            for h in ({"pressure_level": 2, "swap_used_bytes": 0},
                      {"pressure_level": 1, "swap_used_bytes": SWAP_LIMIT+1}):
                with patch(__name__+".host", return_value=h):
                    with self.assertRaises(RuntimeError):
                        guard(initial)
            with patch(__name__+".host", return_value=initial):
                self.assertEqual(guard(initial), initial)

    class CacheTests(unittest.TestCase):
        def test_plan(self):
            raw='ds4: Qwen SSD: 5.20 GiB static weights, 1.10 GiB graph reserve, 0.85 GiB staging, 700 cached experts (1.15 GiB)'
            self.assertEqual(parse_cache_plans(raw), [{"static_gib":5.2,"graph_gib":1.1,"staging_gib":0.85,"cache_experts":700,"cache_gib":1.15}])
            self.assertEqual(parse_cache_plans('no plan'), [])
        def test_failure_sample_retained(self):
            initial={"pressure_level":1,"swap_used_bytes":0}
            bad={"pressure_level":2,"swap_used_bytes":SWAP_LIMIT+1}
            samples=[]
            with patch(__name__+'.host',return_value=bad), self.assertRaises(RuntimeError):
                guard(initial,samples)
            self.assertEqual(samples,[bad])

    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromTestCase(SwapTests),
                            unittest.defaultTestLoader.loadTestsFromTestCase(CacheTests)]))
    if not result.wasSuccessful():
        raise SystemExit(1)
    print("KN_SWAP_PARSER_SELFTEST=PASS")

def guard(initial, samples=None):
    h = host()
    if samples is not None:
        samples.append(h)
    if h["pressure_level"] != 1:
        raise RuntimeError("non-normal memory pressure: "+str(h))
    if h["swap_used_bytes"] - initial["swap_used_bytes"] > SWAP_LIMIT:
        raise RuntimeError("swap growth exceeds 64 MiB: "+str(h))
    return h

def stop(proc):
    if proc.poll() is not None: return
    os.killpg(proc.pid, signal.SIGTERM)
    try: proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)

def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")

def parse_csv(path, frontier, tokens):
    with path.open(newline="") as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=1: raise RuntimeError("expected exactly one native CSV row")
    r=rows[0]
    for k in ("ctx_tokens","prefill_tokens"):
        if int(r[k])!=frontier: raise RuntimeError("frontier mismatch")
    if int(r["gen_tokens"])!=tokens: raise RuntimeError("generation length mismatch")
    result={k:float(r[k]) for k in ("prefill_tps","gen_tps","gen_first_ms","gen_steady_tps")}
    if not all(math.isfinite(v) and v>0 for v in result.values()):
        raise RuntimeError("invalid native metrics")
    return result

def parse_cache_plans(raw):
    pattern = (r"Qwen SSD:\s*([\d.]+) GiB static weights,\s*([\d.]+) GiB graph reserve,\s*"
               r"([\d.]+) GiB staging,\s*(\d+) cached experts \(([\d.]+) GiB\)")
    return [{"static_gib":float(a),"graph_gib":float(b),"staging_gib":float(c),
             "cache_experts":int(d),"cache_gib":float(e)}
            for a,b,c,d,e in re.findall(pattern,raw)]

def parity(a,b):
    if a["cache_plans"][-1] != b["cache_plans"][-1]:
        raise RuntimeError("effective cache plans differ")
    if len(a["decode_hashes"])!=16 or len(b["decode_hashes"])!=16:
        raise RuntimeError("missing decode hashes")
    if a["decode_hashes"]!=b["decode_hashes"]:
        raise RuntimeError("decode logits hash mismatch")
    if a["frontier_logits_sha256"]!=b["frontier_logits_sha256"]:
        raise RuntimeError("frontier logits mismatch")

def run_case(arm, build, model, fixture, out, frontier, tokens, diagnostic, initial, cache_gib, prefill_chunk):
    out.mkdir()
    logs=out/"logits"
    logs.mkdir()
    env={k:v for k,v in os.environ.items() if not k.startswith("DS4_")}
    cmd=["/usr/bin/time","-l",str(build/"ds4-bench"),"--metal","-m",str(model),"--ssd-streaming",
         "--prompt-file",str(fixture),"--ctx-start",str(frontier),"--ctx-max",str(frontier),
         "--ctx-alloc","2048","--gen-tokens",str(tokens),"--teacher-forced-decode",
         "--csv",str(out/"native.csv")]
    if cache_gib is not None:
        cmd += ["--ssd-streaming-cache-experts", f"{cache_gib}GB"]
    if prefill_chunk is not None:
        cmd += ["--prefill-chunk", str(prefill_chunk)]
    write_json(out/"config.json", {"arm":arm,"frontier":frontier,"generation":tokens,
                                   "diagnostic":diagnostic,"cache_target_gib":cache_gib,
                                   "prefill_chunk":prefill_chunk})
    print(f"START {arm} ctx={frontier} diagnostic={diagnostic} cache={cache_gib} chunk={prefill_chunk}",flush=True)
    if diagnostic:
        env["DS4_BENCH_DECODE_LOGITS_HASH"]="1"
        cmd += ["--dump-frontier-logits-dir",str(logs)]
    samples=[]
    started=time.monotonic()
    proc=None
    with (out/"native.log").open("w") as log:
        try:
            guard(initial, samples)
            proc=subprocess.Popen(cmd,cwd=build,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            while proc.poll() is None:
                time.sleep(1)
                guard(initial, samples)
                if time.monotonic()-started>600:
                    raise RuntimeError("case timeout")
            if proc.returncode: raise RuntimeError("native exit "+str(proc.returncode))
            guard(initial, samples)
        finally:
            if proc is not None: stop(proc)
            write_json(out/"host-samples.json",samples)
    raw=(out/"native.log").read_text(errors="replace")
    plans = parse_cache_plans(raw)
    if not plans:
        raise RuntimeError("Qwen SSD effective cache plan missing; inspect native.log")
    rss=re.findall(r"^\s*(\d+)\s+maximum resident set size",raw,re.M)
    footprint=re.findall(r"^\s*(\d+)\s+peak memory footprint",raw,re.M)
    result={"arm":arm,"frontier":frontier,"generation":tokens,"diagnostic":diagnostic,
            "wall_seconds":time.monotonic()-started,"metrics":parse_csv(out/"native.csv",frontier,tokens),
            "peak_rss_bytes":int(rss[-1]) if rss else None,
            "peak_footprint_bytes":int(footprint[-1]) if footprint else None,
            "swap_growth_bytes":max(x["swap_used_bytes"] for x in samples)-initial["swap_used_bytes"],
            "pressure_levels":sorted(set(x["pressure_level"] for x in samples)),
            "cache_requested":"auto" if cache_gib is None else f"{cache_gib}GB",
            "prefill_chunk_requested":prefill_chunk,"cache_plans":plans,
            "cache_effective_gib_reported":plans[-1]["cache_gib"],"os_cache_state":"unknown",
            "logical_read_bytes":None,"physical_read_bytes":None,"http_ttft_ms":None}
    if diagnostic:
        hashes=re.findall(r"decode-hash frontier=(\d+) step=(\d+) ([0-9a-f]{16})",raw)
        if [(int(x),int(y)) for x,y,_ in hashes]!=[(frontier,i) for i in range(tokens)]:
            raise RuntimeError("missing/unexpected decode hash positions")
        doc=json.loads((logs/f"frontier_{frontier:06d}.logits.json").read_text())
        if doc["frontier_tokens"]!=frontier or len(doc["logits"])!=248320:
            raise RuntimeError("unexpected frontier logits shape")
        result["decode_hashes"]=[h for _,_,h in hashes]
        result["frontier_logits_sha256"]=hashlib.sha256(json.dumps(doc["logits"],separators=(",",":")).encode()).hexdigest()
    write_json(out/"result.json",result)
    print(f"{arm} ctx={frontier} diagnostic={diagnostic}: {result['metrics']}",flush=True)
    return result

def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        return
    if sys.argv[1:] == ["--host-check"]:
        if platform.system()!="Darwin" or platform.machine()!="arm64":
            raise RuntimeError("Apple Silicon required")
        initial=host()
        print(json.dumps(guard(initial), indent=2))
        print("KN_HOST_CHECK=PASS")
        return
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build-dir",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--quiet-host",action="store_true",required=True,help="operator confirms no other inference/build/hash/SSD-heavy job")
    p.add_argument("--repeats",type=int,choices=(1,3,5),default=3)
    p.add_argument("--cache-gib",type=int,choices=(1,2,3,4,6,8,12),help="Qwen SSD total cache target includes prefill staging; omitted=auto")
    p.add_argument("--prefill-chunk",type=int,choices=(64,128,256,512,1024,2048))
    p.add_argument("--canary-only",action="store_true",help="run two numeric canaries; no throughput campaign")
    a=p.parse_args()
    if platform.system()!="Darwin" or platform.machine()!="arm64": p.error("Apple Silicon required")
    build=a.build_dir.resolve()
    model=a.model.resolve()
    fixture=(ROOT/"speed-bench/promessi_sposi.txt").resolve()
    e=json.loads(EVIDENCE.read_text())
    if not model.is_file() or model.stat().st_size!=MODEL_BYTES: p.error("model size mismatch")
    for arm,rev in (("reference",PIN),("candidate",CANDIDATE)):
        if (build/f"{arm}.source-sha.txt").read_text().strip()!=rev: p.error("source identity mismatch")
        if digest(build/arm/"ds4-bench")!=e["build"][arm]["sha256"]["ds4-bench"]: p.error("binary identity mismatch")
    # Same operator-verified GGUF by size/path; no full rehash here.
    lock_path=Path.home()/".korgis-native-baseline.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ("ds4","ds4-server","ds4-bench","ds4-eval","llama-server","llama-cli"):
            check=subprocess.run(["pgrep","-x",name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            if check.returncode!=1: raise RuntimeError("busy host or failed process check: "+name)
        out=a.out.resolve()
        out.mkdir(parents=True,exist_ok=False)
        try:
            initial=host()
            # Refuse a host already actively swapping before model launch.
            for _ in range(5):
                time.sleep(2)
                guard(initial)
        except Exception as exc:
            write_json(out/"summary.json", {"status":"stopped_preflight","error":str(exc),"runs":[]})
            print("KN_BASELINE_SUMMARY="+str(out/"summary.json"),flush=True)
            raise
        print("KN_HOST_PREFLIGHT="+json.dumps(initial),flush=True)
        report={"schema_version":1,"kind":"preliminary_native_baseline","source_sha":{"reference":PIN,"candidate":CANDIDATE},
                "model_sha256_prior_inventory":e["model_sha256_prior_inventory"],
                "model_hash_reverified":False,"fixture_sha256":digest(fixture),"initial_host":initial,
                "repeats":a.repeats,"runs":[],"status":"incomplete",
                "cache_target_gib":a.cache_gib,"prefill_chunk_requested":a.prefill_chunk,
                "limitations":["manual host exclusivity; lock is repository-local cooperative only","teacher-forced decode; not HTTP or MCB","effective cache GiB rounded by DS4; exact expert count captured","no independent physical SSD/GPU counters","diagnostic runs excluded from performance"]}
        def case(arm,frontier,tokens,diagnostic,index):
            case_dir=out/f"{index:02d}-{arm}-{frontier}"
            try:
                r=run_case(arm,build/arm,model,fixture,case_dir,frontier,tokens,diagnostic,initial,a.cache_gib,a.prefill_chunk)
            except Exception as exc:
                report["failed_case"]={"arm":arm,"frontier":frontier,"diagnostic":diagnostic,"error":str(exc)}
                log=case_dir/"native.log"
                if log.exists():
                    raw=log.read_text(errors="replace")
                    report["failed_case"]["cache_plans"]=parse_cache_plans(raw)
                    report["failed_case"]["native_log_tail"]=raw[-6000:].replace(str(Path.home()), "~")
                samples=case_dir/"host-samples.json"
                if samples.exists():
                    report["failed_case"]["host_samples"]=json.loads(samples.read_text())
                raise
            report["runs"].append(r)
            write_json(out/"summary.json",report)
            return r
        try:
            parity(case("reference",512,16,True,0),case("candidate",512,16,True,1))
            report["numeric_canary"]="exact"
            if a.canary_only:
                report["status"]="numeric_canary_complete"
                return
            i=2
            for frontier in (128,512,1024):
                for rep in range(a.repeats):
                    order=("reference","candidate") if (rep+(frontier==512))%2==0 else ("candidate","reference")
                    for arm in order:
                        case(arm,frontier,64,False,i)
                        i+=1
            report["aggregate"]={}
            for frontier in (128,512,1024):
                arms={}
                for arm in ("reference","candidate"):
                    rows=[r["metrics"] for r in report["runs"] if not r["diagnostic"] and r["frontier"]==frontier and r["arm"]==arm]
                    arms[arm]={k:{"median":statistics.median(r[k] for r in rows),"min":min(r[k] for r in rows),"max":max(r[k] for r in rows)} for k in rows[0]}
                plans=[r["cache_plans"][-1] for r in report["runs"] if not r["diagnostic"] and r["frontier"]==frontier]
                if any(plan != plans[0] for plan in plans):
                    raise RuntimeError(f"unmatched effective cache plans at frontier {frontier}")
                report["aggregate"][str(frontier)]=arms
            report["status"]="measurements_complete_review_required"
        except (Exception,KeyboardInterrupt) as exc:
            report["status"]="stopped"
            report["error"]=str(exc)
            raise
        finally:
            write_json(out/"summary.json",report)
            print("KN_BASELINE_SUMMARY="+str(out/"summary.json"),flush=True)

if __name__=="__main__":
    try: main()
    except (Exception,KeyboardInterrupt) as exc:
        print("KN_BASELINE_STOP:",exc,file=sys.stderr)
        sys.exit(1)
