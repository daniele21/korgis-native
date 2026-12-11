#!/usr/bin/env python3
"""P0-5: matched Metal encoder profiling at 2 and 8 GiB."""
import argparse
import fcntl
import importlib.util
import json
from pathlib import Path
import platform
import subprocess
import time

import p0_5_instrument as instrument
import p0_5_parser as parser
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("p0",ROOT/"scripts/run-m6-p0.py")
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
r,b,w,phase,baseline,screen,v=p.r,p.b,p.w,p.phase,p.baseline,p.screen,p.v
ENV="DS4_METAL_ENCODER_TIMELINE"

def modify(source,bitmap,expected_source):
    original=p.modify(source,"cache",bitmap)
    if original!=expected_source:raise RuntimeError("prior cache8 source identity mismatch")
    instrument.modify(source)
    return {f:baseline.digest(source/f) for f in ("ds4.c","ds4_metal.m","ds4_bench.c","kn_recount.h","kn_wave8_gpu.inc","metal/qwen4.metal")}

def self_test():
    p.self_test();parser.self_test()
    print("KN_P05_SELFTEST=PASS (parser only; native build pending)")

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--self-test",action="store_true")
    a.add_argument("--previous",type=Path);a.add_argument("--cache8",type=Path)
    a.add_argument("--out",type=Path);a.add_argument("--pairs",type=int,choices=(2,4,6),default=2)
    a.add_argument("--quiet-host",action="store_true")
    args=a.parse_args()
    if args.self_test:return self_test()
    if not(args.previous and args.cache8 and args.out and args.quiet_host):a.error("previous/cache8/out/quiet-host required")
    if (platform.system(),platform.machine())!=("Darwin","arm64") or subprocess.check_output(["sysctl","-n","hw.model"],text=True).strip()!="Mac18,5":a.error("Mac18,5 required")
    bitmap,model,ref=screen.identity(args.previous.resolve())
    prev=json.loads((args.cache8/"summary.json").read_text())
    if (prev.get("status"),prev.get("parity"),prev.get("mode"),prev.get("target_gib"),prev.get("previous"))!=("measurements_complete_review_required","bitwise_pass","cache",8,str(args.previous.resolve())):
        raise RuntimeError("qualified cache8 prerequisite mismatch")
    expected={}
    for run in prev["runs"]:
        if not run["diagnostic"]:
            k=run["target_gib"];d=run["decode_delta"]
            if expected.setdefault(k,d)!=d:raise RuntimeError("prior cache workload mismatch")
    if set(expected)!={2,8}:raise RuntimeError("prior cache arms missing")
    out=args.out.resolve()
    with (Path.home()/".korgis-native-baseline.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ("ds4","ds4-server","ds4-bench","ds4-eval","llama-server","llama-cli","powermetrics"):
            if subprocess.run(["pgrep","-x",name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=1:
                raise RuntimeError("busy host: "+name)
        out.mkdir(parents=True,exist_ok=False)
        report={"status":"preflight","mode":"p0-5","runs":[],"cache_targets":[2,8],
                "prior_cache8_summary_sha256":baseline.digest(args.cache8/"summary.json"),
                "runner_commit":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
                "scope":"decode encoder diagnostics; no promotion"}
        def save():
            report["aggregate"]=p.aggregate(report["runs"])
            baseline.write_json(out/"summary.json",report)
        save()
        try:
            self_test();initial=baseline.host();baseline.guard(initial);r.native_probe(out)
            old=b.modify
            def patch(source,indexed,profile):
                old(source,indexed,profile);return modify(source,bitmap,prev["candidate_build"]["source_sha256"])
            try:b.modify=patch;source,report["build"]=b.build(out/"native-build",True,False)
            finally:b.modify=old
            baseline.guard(initial);save()
            for _ in range(5):time.sleep(2);baseline.guard(initial)
            def run(target,arm,pair,n,canary):
                label=("canary" if canary else f"p{pair:02}")+f"-cache{target}-{arm}"
                dest=out/label;env=p.fixed(True)
                if arm=="B":env[ENV]=str(dest/"encoder-timeline.tsv")
                old=phase.ARMS["D"];phase.ARMS["D"]=(target,1)
                try:result=phase.run_case(dest,source,model,"D",n,canary,initial,extra_env=env)
                finally:phase.ARMS["D"]=old
                raw=(dest/"native.log").read_text(errors="replace")
                p.check_reads(result,target)
                if canary:
                    p.parity(result,ref)
                    if target==2 and result["decode_delta"]!=ref["decode_delta"]:raise RuntimeError("2 GiB canary workload changed")
                elif result["decode_delta"]!=expected[target]:raise RuntimeError("prior workload changed")
                result["role_audit"]=r.audit(raw,env)
                result["pool_audit"]=v.pool_audit(raw,env,require_peak=not canary)
                result["index_audit"]=b.parse_index(raw,result)
                rec=r.parse(raw,n,4,result["role_audit"]["coordinator_tid"])
                gpu=v.parse_gpu(raw,n,result["decode_delta"]["pread_bytes"],rec)
                result["recount"]=rec;result["gpu_blocks"]=gpu
                baseline.write_json(dest/"recount.json",rec);baseline.write_json(dest/"gpu-blocks.json",gpu)
                if arm=="B":
                    profile=parser.parse(dest/"encoder-timeline.tsv",n,raw)
                    baseline.write_json(dest/"operator-profile.json",profile)
                    result["operator_profile"]={k:v for k,v in profile.items() if k not in ("geometry_rows","block_rows")}
                elif (dest/"encoder-timeline.tsv").exists():raise RuntimeError("unexpected encoder profiling")
                result.update(name=label,candidate=f"observer-cache{target}",pair=pair,
                    arm_name="candidate" if arm=="B" else "control",target_gib=target,common=p.normalize(result,n))
                report["runs"].append(result);baseline.write_json(dest/"result.json",result);save()
                time.sleep(2);baseline.guard(initial)
            report["status"]="canary";save()
            for target in (2,8):
                for arm in "AB":run(target,arm,0,16,True)
            report["parity"]="bitwise_pass";report["status"]="screening";save()
            orders={t:b.orders(args.pairs,20261211+t) for t in (2,8)}
            report["orders"]=orders
            for pair in range(1,args.pairs+1):
                for target in ((2,8) if pair%2 else (8,2)):
                    for arm in orders[target][pair-1]:run(target,arm,pair,256,False)
            report["status"]="measurements_complete_review_required";save()
        except BaseException as e:
            report["status"]="stopped";report["error"]=str(e);save();raise
        finally:print("KN_P05_SUMMARY="+str(out/"summary.json"),flush=True)

if __name__=="__main__":main()
