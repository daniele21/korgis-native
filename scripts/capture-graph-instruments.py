#!/usr/bin/env python3
"""Replay one validated diagnostic case under an operator-selected Instruments template."""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("baseline",ROOT/"scripts/run-local-baseline.py")
baseline=importlib.util.module_from_spec(spec);spec.loader.exec_module(baseline)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous",type=Path,required=True,help="completed graph-resource-profile output")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--template",required=True,help="installed template name or local .tracetemplate; use xctrace list templates")
    p.add_argument("--quiet-host",action="store_true",required=True)
    a=p.parse_args()
    if (platform.system(),platform.machine())!=("Darwin","arm64"):p.error("Apple Silicon required")
    prev=a.previous.resolve();out=a.out.resolve()
    prior=json.loads((prev/"summary.json").read_text())
    if prior.get("status")!="measurements_complete_review_required" or prior.get("parity")!="bitwise_pass":
        p.error("completed graph trace screening required")
    r=next(r for r in prior["runs"] if r["mode"]=="diagnostic" and not r["diagnostic"])
    config=json.loads((prev/r["name"]/"config.json").read_text())
    native=list(config["command"])
    if native[:2]!=["/usr/bin/time","-l"] or config["tokens"]!=256 or config["diagnostic"]:
        raise RuntimeError("unexpected source case")
    native=native[2:]
    binary=Path(native[0]).resolve()
    if binary!=prev/"diagnostic-build/source/ds4-bench" or baseline.digest(binary)!=prior["build"]["binary_sha256"]:
        raise RuntimeError("diagnostic binary identity mismatch")
    with (Path.home()/".korgis-native-baseline.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ("ds4","ds4-server","ds4-bench","ds4-eval","llama-server","llama-cli","powermetrics","xctrace"):
            if subprocess.run(["pgrep","-x",name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=1:
                raise RuntimeError("busy host: "+name)
        out.mkdir(parents=True,exist_ok=False)
        native[native.index("--csv")+1]=str(out/"native.csv")
        envs=dict(config["extra_env"],KN_GRAPH_TRACE=str(out/"graph-trace.tsv"),KN_PHASE_CACHE_METRICS="1")
        cmd=["xcrun","xctrace","record","--template",a.template,"--time-limit","120s","--no-prompt",
             "--output",str(out/"capture.trace"),"--target-stdout",str(out/"native-stdout.log")]
        for k,v in sorted(envs.items()):cmd+=["--env",k+"="+str(v)]
        cmd+=["--launch","--"]+native
        baseline.write_json(out/"capture-config.json",{"command":cmd,"source_case":r["name"]})
        env={k:v for k,v in os.environ.items() if not k.startswith(("DS4_","KN_"))}
        initial=baseline.host();baseline.guard(initial)
        samples=[];proc=None;rc=None
        report={"status":"recording","template":a.template,"previous":str(prev),"initial_host":initial,
                "limitations":["separate instrumented replay; not an unprofiled performance benchmark",
                               "recorded instruments and counters depend on installed template and hardware",
                               "trace bundle and TOC require review; no assumed resource attribution"]}
        try:
            with (out/"xctrace.log").open("w") as log:
                proc=subprocess.Popen(cmd,cwd=binary.parent,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                t0=time.monotonic()
                while proc.poll() is None:
                    time.sleep(1);baseline.guard(initial,samples)
                    if time.monotonic()-t0>160:raise RuntimeError("Instruments capture timeout")
                rc=proc.returncode
            baseline.guard(initial,samples)
            if rc:raise RuntimeError("xctrace returned "+str(rc)+"; inspect xctrace.log")
            if not (out/"capture.trace").exists() or not (out/"graph-trace.tsv").is_file():
                raise RuntimeError("missing trace or native semantic spans")
            report["native"]=baseline.parse_csv(out/"native.csv",512,256)
            with (out/"trace-toc.xml").open("w") as f:
                subprocess.run(["xcrun","xctrace","export","--input",str(out/"capture.trace"),"--toc"],
                               stdout=f,stderr=subprocess.PIPE,timeout=60,check=True)
            report["status"]="capture_complete_review_required"
        except BaseException as e:
            report["status"]="stopped";report["error"]=str(e);raise
        finally:
            if proc is not None:baseline.stop(proc)
            baseline.write_json(out/"host-samples.json",samples)
            report["possible_remaining_ds4_processes"]=subprocess.run(["pgrep","-x","ds4-bench"],capture_output=True,text=True).stdout.split()
            baseline.write_json(out/"summary.json",report)
            print("KN_GRAPH_INSTRUMENTS_SUMMARY="+str(out/"summary.json"),flush=True)
if __name__=="__main__":main()
