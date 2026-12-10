#!/usr/bin/env python3
"""Run the bounded hardware capability probe under the existing host guard."""
import argparse
import fcntl
import importlib.util
import json
from pathlib import Path
import platform
import statistics
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("baseline",ROOT/"scripts/run-local-baseline.py")
baseline=importlib.util.module_from_spec(spec);spec.loader.exec_module(baseline)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--model",type=Path,help="optional existing model; read-only logical I/O probe")
    p.add_argument("--quiet-host",action="store_true",required=True)
    a=p.parse_args()
    if (platform.system(),platform.machine())!=("Darwin","arm64"):p.error("Apple Silicon required")
    if a.model and not a.model.is_file():p.error("model path does not exist")
    out=a.out.resolve()
    with (Path.home()/".korgis-native-baseline.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ("ds4","ds4-server","ds4-bench","ds4-eval","llama-server","llama-cli","powermetrics"):
            if subprocess.run(["pgrep","-x",name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=1:
                raise RuntimeError("busy host: "+name)
        out.mkdir(parents=True,exist_ok=False)
        src=ROOT/"experiments/hardware/m6-capability-probe.m"
        binary=out/"kn-m6-probe"
        with (out/"build.log").open("w") as log:
            subprocess.run(["xcrun","clang","-O2","-fobjc-arc","-framework","Foundation","-framework","Metal",
                            str(src),"-o",str(binary)],stdout=log,stderr=subprocess.STDOUT,check=True)
        initial=baseline.host()
        baseline.guard(initial)
        samples=[]
        cmd=[str(binary)]+([str(a.model.resolve())] if a.model else [])
        proc=None
        try:
            with (out/"raw.json").open("w") as stdout,(out/"native.log").open("w") as stderr:
                proc=subprocess.Popen(cmd,stdout=stdout,stderr=stderr,start_new_session=True)
                t0=time.monotonic()
                while proc.poll() is None:
                    time.sleep(1);baseline.guard(initial,samples)
                    if time.monotonic()-t0>180:raise RuntimeError("hardware probe timeout")
                if proc.returncode:raise RuntimeError("hardware probe failed; inspect native.log")
                baseline.guard(initial,samples)
        finally:
            if proc is not None:baseline.stop(proc)
            baseline.write_json(out/"host-samples.json",samples)
        report=json.loads((out/"raw.json").read_text())
        if report["schema"]!="korgis.hardware.v1" or not report["samples"]:raise RuntimeError("invalid probe output")
        med={}
        for name in sorted({r["test"] for r in report["samples"]}):
            rr=[r for r in report["samples"] if r["test"]==name]
            med[name]={"n":len(rr)}
            for k in ("wall_ms","gpu_ms","gpu_logical_GB_s","gpu_estimated_GFLOP_s","cpu_logical_GB_s","logical_GB_s"):
                v=[r[k] for r in rr if r.get(k) is not None]
                if v:med[name][k]={"median":statistics.median(v),"min":min(v),"max":max(v)}
        report.update(status="measurements_complete_review_required",aggregate=med,initial_host=initial,
                      source_sha256=baseline.digest(src),binary_sha256=baseline.digest(binary),
                      swap_growth_bytes=max(s["swap_used_bytes"] for s in samples)-initial["swap_used_bytes"])
        baseline.write_json(out/"summary.json",report)
        # Discover tools and topology, but don't assume full Xcode is installed.
        for name,cmd in (("xctrace-templates",["xcrun","xctrace","list","templates"]),
                         ("hardware",["/usr/sbin/sysctl","hw.model","hw.ncpu","hw.memsize"]),
                         ("system-profiler",["/usr/sbin/system_profiler","SPHardwareDataType","SPDisplaysDataType"])):
            if name=="system-profiler":continue # serial number/UUID not required
            try:
                r=subprocess.run(cmd,capture_output=True,text=True,timeout=20)
                (out/(name+".txt")).write_text(r.stdout+r.stderr)
            except (OSError,subprocess.TimeoutExpired) as e:
                (out/(name+".txt")).write_text(str(e))
        print("KN_M6_CAPABILITY_SUMMARY="+str(out/"summary.json"),flush=True)
if __name__=="__main__":main()
