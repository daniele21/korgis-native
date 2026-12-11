#!/usr/bin/env python3
"""P0-6A: empirical GEMV vs read-only logical bandwidth with real GGUF slices."""
import argparse
import fcntl
import importlib.util
import json
from pathlib import Path
import platform
import subprocess
import time

import p0_6a_inventory as inventory
import p0_6a_parser as parser
ROOT=Path(__file__).resolve().parents[1]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,ROOT/path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
p=load("p0","scripts/run-m6-p0.py")
g=load("wave5_gemv","scripts/run-m6-bf16-gemv.py")
baseline,phase=p.baseline,p.phase
HOST=ROOT/"experiments/kn_p06a_host.m"
INC=ROOT/"experiments/kn_p06a_host.inc"
READ=ROOT/"experiments/kn_p06a_read.metal"

def shader():
    src,h=g.metal_source()
    marker="kernel void kn_nr1_sg2("
    if src.count(marker)!=1:raise RuntimeError("standalone source generation changed")
    src=src[:src.index(marker)]+"\n"+READ.read_text()
    if src.count("kernel void kernel_qwen4_multi_gemv(")!=1:raise RuntimeError("original export mismatch")
    return src,h

def self_test():
    inventory.self_test();parser.self_test()
    s,h=shader()
    assert len(h)==64 and s.count("kernel void kn_p06a_read(")==1
    print("KN_P06A_SELFTEST=PASS (source/parser only)")

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--self-test",action="store_true")
    a.add_argument("--previous",type=Path);a.add_argument("--profile",type=Path)
    a.add_argument("--out",type=Path);a.add_argument("--quiet-host",action="store_true")
    args=a.parse_args()
    if args.self_test:return self_test()
    if not(args.previous and args.profile and args.out and args.quiet_host):a.error("previous/profile/out/quiet-host required")
    if (platform.system(),platform.machine())!=("Darwin","arm64") or subprocess.check_output(["sysctl","-n","hw.model"],text=True).strip()!="Mac18,5":a.error("Mac18,5 required")
    _,model,_=p.screen.identity(args.previous.resolve())
    prev=json.loads((args.profile/"summary.json").read_text())
    if (prev.get("status"),prev.get("mode"),prev.get("parity"))!=("measurements_complete_review_required","p0-5","bitwise_pass"):
        raise RuntimeError("P0-5 prerequisite mismatch")
    good=[r for r in prev["runs"] if not r["diagnostic"] and r["target_gib"]==8 and r["arm_name"]=="candidate"]
    if len(good)<2 or any(r["common"]["decode_tps"]<18 or r["operator_profile"]["attributed_raw_duration_fraction"]<.95 for r in good):
        raise RuntimeError("fast diagnostic coverage prerequisite")
    out=args.out.resolve()
    with (Path.home()/".korgis-native-baseline.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ("ds4","ds4-server","ds4-bench","ds4-eval","llama-server","llama-cli","powermetrics"):
            if subprocess.run(["pgrep","-x",name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=1:
                raise RuntimeError("busy host: "+name)
        out.mkdir(parents=True,exist_ok=False)
        report={"status":"preflight","mode":"p0-6a","base_sha":phase.BASE,"groups":[],
                "prior_profile_sha256":baseline.digest(args.profile/"summary.json"),
                "runner_commit":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
                "limitations":["real local GGUF weights, deterministic synthetic activation; no inference or quality claim",
                    "standalone fast-math library with pinned export, not engine pipeline",
                    "GPU command buffer duration, not individual dispatch timestamp or physical DRAM counters",
                    "read reference sums every logical 32-bit word, not theoretical hardware ceiling",
                    "same rotation per pair, explicit warmup; actual cache residency unknown",
                    "single projection cohorts; no mixed multi-output attention or MoE benchmark",
                    "logical FLOPs=2*K*N, excludes conversion, reductions and other instructions",
                    "output head only one real matrix; no fabricated distinct output heads"]}
        def save():baseline.write_json(out/"summary.json",report)
        save()
        try:
            self_test();initial=baseline.host();baseline.guard(initial)
            inv=inventory.inventory(model)
            baseline.write_json(out/"tensor-inventory.json",inv)
            report["model_file_bytes"]=inv["header"]["file_bytes"]
            report["inventory_sha256"]=baseline.digest(out/"tensor-inventory.json")
            src,h=shader();(out/"gemv.metal").write_text(src)
            report["original_kernel_sha256"]=h
            report["generated_source_sha256"]=baseline.digest(out/"gemv.metal")
            report["host_source_sha256"]={f.name:baseline.digest(f) for f in (HOST,INC,READ)}
            with (out/"build.log").open("w") as log:
                subprocess.run(["clang","-O2","-Wall","-Wextra","-fobjc-arc","-framework","Foundation","-framework","Metal",
                    str(HOST),"-o",str(out/"gemv-host")],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
            report["binary_sha256"]=baseline.digest(out/"gemv-host")
            report["status"]="screening";save()
            baseline.guard(initial)
            for _ in range(5):time.sleep(2);baseline.guard(initial)
            for group in inv["groups"]:
                dest=out/group["group"];dest.mkdir()
                inventory.write_manifest(dest/"manifest.txt",group)
                baseline.write_json(dest/"config.json",group)
                print("START "+group["group"],flush=True)
                samples=[];proc=None;t0=time.monotonic()
                with (dest/"native.log").open("w") as log:
                    try:
                        baseline.guard(initial,samples)
                        proc=subprocess.Popen([str(out/"gemv-host"),str(out/"gemv.metal"),str(model),str(dest/"manifest.txt")],
                            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                        while proc.poll() is None:
                            time.sleep(1);baseline.guard(initial,samples)
                            if time.monotonic()-t0>600:raise RuntimeError("group timeout")
                        if proc.returncode:raise RuntimeError("native failure: "+group["group"])
                        baseline.guard(initial,samples)
                    finally:
                        if proc is not None:baseline.stop(proc)
                        baseline.write_json(dest/"host-samples.json",samples)
                data=parser.parse((dest/"native.log").read_text(),group)
                data.update({k:v for k,v in group.items() if k not in ("all_tensors","selected")})
                baseline.write_json(dest/"result.json",data)
                report["groups"].append({k:v for k,v in data.items() if k!="measurements"})
                print("PASS "+group["group"],flush=True);save()
                time.sleep(2);baseline.guard(initial)
            report["status"]="measurements_complete_review_required";save()
        except BaseException as e:
            report["status"]="stopped";report["error"]=str(e);save();raise
        finally:print("KN_P06A_SUMMARY="+str(out/"summary.json"),flush=True)

if __name__=="__main__":main()
