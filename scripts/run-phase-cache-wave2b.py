#!/usr/bin/env python3
"""Wave 2B: decode-block root-cause profiling on unchanged cache arm D."""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("wave1",ROOT/"scripts/run-phase-cache-wave1.py")
w=importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)
phase=w.phase
baseline=w.baseline
RESOURCE_INTS=("tokens","voluntary","involuntary","inblock","majflt","minflt")

def instrument(source):
    w.instrument(source)
    metal=source/"ds4_metal.m"
    s=metal.read_text()
    # Existing benchmark hook already dispatches to the Qwen Metal backend.
    # Reuse it for a read-only snapshot, without emitting extra phase-cache rows.
    anchor='    fprintf(stderr, "kn-cache-stats phase=%s'
    s=w.replace_once(s,anchor,'    if (!strcmp(phase, "block")) return;\n'+anchor)
    metal.write_text(s)
    bench=source/"ds4_bench.c"
    s=bench.read_text()
    s=w.replace_once(s,"#include <time.h>","#include <time.h>\n#include <sys/resource.h>")
    anchor="static uint64_t bench_snapshot_max_bytes(void) {"
    helper=r'''static void kn_w2_resource(int tokens) {
    struct rusage r;
    struct timespec ts;
    if (getrusage(RUSAGE_SELF, &r) || clock_gettime(CLOCK_REALTIME, &ts)) {
        fprintf(stderr, "kn-w2-resource-error\n");
        return;
    }
    fprintf(stderr, "kn-w2-resource tokens=%d epoch_ms=%.3f user_ms=%.3f sys_ms=%.3f voluntary=%ld involuntary=%ld inblock=%ld majflt=%ld minflt=%ld\n",
            tokens, (double)ts.tv_sec*1000.0 + ts.tv_nsec/1000000.0,
            r.ru_utime.tv_sec*1000.0 + r.ru_utime.tv_usec/1000.0,
            r.ru_stime.tv_sec*1000.0 + r.ru_stime.tv_usec/1000.0,
            r.ru_nvcsw, r.ru_nivcsw, r.ru_inblock, r.ru_majflt, r.ru_minflt);
}

'''
    s=w.replace_once(s,anchor,helper+anchor)
    anchor="        const double gen_t0 = bench_now_sec();"
    s=w.replace_once(s,anchor,anchor+'\n        if (phase_metrics && getenv("KN_PHASE_PROFILE")) kn_w2_resource(0);')
    old=r'''            if (phase_metrics && getenv("KN_PHASE_PROFILE") && gen_done > 0 && gen_done % 16 == 0)
                fprintf(stderr, "kn-profile-block tokens=%d elapsed_ms=%.6f\n", gen_done, (token_t1 - gen_t0)*1000.0);'''
    new=r'''            if (phase_metrics && getenv("KN_PHASE_PROFILE") && gen_done > 0 && gen_done % 16 == 0) {
                fprintf(stderr, "kn-profile-block tokens=%d elapsed_ms=%.6f\n", gen_done, (token_t1 - gen_t0)*1000.0);
                kn_w2_resource(gen_done);
                ds4_engine_bench_cache_stats(engine, "block");
            }'''
    s=w.replace_once(s,old,new)
    bench.write_text(s)
    return {p.name:baseline.digest(p) for p in (metal,bench)}

def block_data(raw,n):
    if "kn-w2-resource-error" in raw:
        raise RuntimeError("resource snapshot failed")
    rows=phase.records(raw,"kn-profile",w.COUNTS)
    if [r["phase"] for r in rows]!=["prefill"]+["block"]*(n//16)+["decode"]:
        raise RuntimeError("unexpected Metal snapshot order")
    resources=phase.records(raw,"kn-w2-resource",RESOURCE_INTS)
    if [r["tokens"] for r in resources]!=list(range(0,n+1,16)):
        raise RuntimeError("missing resource snapshots")
    p=w.profile_data("\n".join(s for s in raw.splitlines() if not s.startswith("kn-profile phase=block ")),n)
    for i,b in enumerate(p["blocks"]):
        before,after=rows[i:i+2]
        if set(before)!=set(after):
            raise RuntimeError("Metal counter schema changed")
        delta={k:after[k]-before[k] for k in before if k!="phase"}
        if min(delta.values())<0 or not 0<delta["gpu_samples"]<=delta["wait_calls"]:
            raise RuntimeError("invalid Metal block delta")
        r0,r1=resources[i:i+2]
        if set(r0)!=set(r1):
            raise RuntimeError("resource schema changed")
        cpu={k:r1[k]-r0[k] for k in r0 if k not in ("tokens","epoch_ms")}
        if min(cpu.values())<0 or r1["epoch_ms"]<=r0["epoch_ms"]:
            raise RuntimeError("invalid resource delta")
        b.update(metal=delta,resources=cpu,epoch_start_ms=r0["epoch_ms"],epoch_end_ms=r1["epoch_ms"])
    return p

def self_test():
    raw="\n".join([
        "kn-profile phase=prefill wait_calls=10 gpu_samples=9 pread_ms=10",
        "kn-w2-resource tokens=0 epoch_ms=1000 user_ms=10 sys_ms=20",
        "kn-profile-block tokens=16 elapsed_ms=800",
        "kn-w2-resource tokens=16 epoch_ms=1800 user_ms=30 sys_ms=80",
        "kn-profile phase=block wait_calls=30 gpu_samples=25 pread_ms=30",
        "kn-profile-block tokens=32 elapsed_ms=1600",
        "kn-w2-resource tokens=32 epoch_ms=2600 user_ms=50 sys_ms=140",
        "kn-profile phase=block wait_calls=50 gpu_samples=41 pread_ms=60",
        "kn-profile phase=decode wait_calls=50 gpu_samples=41 pread_ms=60",
    ])
    p=block_data(raw,32)
    assert p["blocks"][1]["metal"]["pread_ms"]==30
    assert p["blocks"][0]["resources"]["sys_ms"]==60
    assert p["blocks"][0]["block_tps"]==20
    for bad in (raw.replace("tokens=32 epoch_ms","tokens=31 epoch_ms"),
                raw.replace("phase=block wait_calls=50","phase=block wait_calls=1")):
        try: block_data(bad,32)
        except RuntimeError: pass
        else: raise AssertionError("invalid snapshots accepted")
    assert power_command(2)==["sudo","-n","/usr/bin/powermetrics","--samplers","cpu_power,gpu_power","-i","1000","-n","2"]
    print("KN_WAVE2B_SELFTEST=PASS")

def summary(runs):
    result={}
    for mode in ("original","profile","power"):
        rr=[r for r in runs if r["mode"]==mode and not r["diagnostic"]]
        if not rr: continue
        v=[r["decode_wall_tps"] for r in rr]
        result[mode]={"n":len(v),"tps":v,"median":statistics.median(v),
                      "slow":sum(x<15 for x in v),"fast":sum(x>=20 for x in v)}
        if mode!="original":
            bs=[b for r in rr for b in r["profile"]["blocks"]]
            groups={}
            for label,group in (("slow",[b for b in bs if b["block_tps"]<14]),
                                ("fast",[b for b in bs if b["block_tps"]>=18])):
                if group:
                    groups[label]={"n":len(group),"median_tps":statistics.median(b["block_tps"] for b in group)}
                    for key in ("metal","resources"):
                        groups[label][key]={k:statistics.median(b[key][k] for b in group) for k in group[0][key]}
            result[mode]["block_groups"]=groups
    return result

def power_command(samples):
    return ["sudo","-n","/usr/bin/powermetrics",
            "--samplers","cpu_power,gpu_power","-i","1000","-n",str(samples)]

def power_authorize():
    # Keep sudo validation and execution in the same controlling terminal
    # and Python parent. Never run the benchmark itself as root.
    if not os.isatty(0):
        raise RuntimeError("power mode needs an interactive terminal (SSH with -t if remote)")
    subprocess.run(["sudo","-v"],check=True)

def power_preflight(out):
    power_authorize()
    log=out/"powermetrics-preflight.log"
    with log.open("w") as f:
        proc=subprocess.run(power_command(2),stdout=f,stderr=subprocess.STDOUT,timeout=15)
    if proc.returncode:
        raise RuntimeError("powermetrics preflight failed: "+str(log)+"\n"+log.read_text(errors="replace")[-2000:])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--previous",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--quiet-host",action="store_true")
    p.add_argument("--pairs",type=int,default=8)
    p.add_argument("--power",action="store_true",help="separate diagnostic runs with powermetrics; interactive sudo required")
    a=p.parse_args()
    if a.self_test: return self_test()
    if not(a.previous and a.out and a.quiet_host) or not 1<=a.pairs<=24: p.error("previous, out, quiet-host and 1-24 pairs required")
    if (platform.system(),platform.machine())!=("Darwin","arm64"): p.error("Apple Silicon required")
    prev=a.previous.resolve()
    prior=json.loads((prev/"summary.json").read_text())
    source=prev/"source"
    if not prior.get("model_path"): p.error("previous must be completed phase-cache experiment, not Wave 2A")
    model=Path(prior["model_path"]).resolve()
    if (prior.get("status")!="measurements_complete_review_required" or prior.get("parity")!="bitwise_pass"
        or prior.get("base_sha")!=phase.BASE or prior.get("patch_sha256")!=w.EXPECTED_PATCH
        or prior.get("effective_experts")!={"low":94,"high":701}
        or baseline.digest(phase.PATCH)!=w.EXPECTED_PATCH
        or baseline.digest(source/"ds4-bench")!=w.EXPECTED_BINARY
        or baseline.digest(source/"speed-bench/promessi_sposi.txt")!=w.EXPECTED_FIXTURE
        or not model.is_file() or model.stat().st_size!=baseline.MODEL_BYTES):
        raise RuntimeError("baseline identity mismatch")
    out=a.out.resolve()
    with (Path.home()/".korgis-native-baseline.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ("ds4","ds4-server","ds4-bench","ds4-eval","llama-server","llama-cli","powermetrics"):
            if subprocess.run(["pgrep","-x",name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=1:
                raise RuntimeError("busy host: "+name)
        out.mkdir(parents=True,exist_ok=False)
        report={"status":"building","previous":str(prev),"runs":[],"power_mode":a.power,
                "original_binary_sha256":w.EXPECTED_BINARY,"model_hash_reverified":False,
                "limitations":["profile counters overlap and are not additive",
                    "first block Metal delta starts at prefill snapshot; process resource delta starts at decode start",
                    "block snapshots add overhead; original controls separate; no QoS override",
                    "power samples system-wide, not process-attributed; 1s sample interval",
                    "no OS cache flush; teacher-forced; no HTTP TTFT; stack sampling not included"]}
        def save():
            report["aggregate"]=summary(report["runs"])
            baseline.write_json(out/"summary.json",report)
        save()
        try:
            if a.power:
                report["status"]="power_preflight"
                save()
                power_preflight(out)
                report["status"]="building"
                save()
            # Reuse the proven archive/build implementation with an extended instrumenter.
            original_instrument=w.instrument
            # instrument() calls Wave 1 implementation; avoid recursion by passing it explicitly.
            def extended(src):
                w.instrument=original_instrument
                return instrument(src)
            w.instrument=extended
            try: prof,hashes=w.build_profile(out)
            finally: w.instrument=original_instrument
            report["profile_source_sha256"]=hashes
            report["profile_binary_sha256"]=baseline.digest(prof/"ds4-bench")
            initial=baseline.host()
            for _ in range(5):
                time.sleep(2)
                baseline.guard(initial)
            report["initial_host"]=initial
            expected=next(r for r in prior["runs"] if r["diagnostic"] and r["arm"]=="D")
            def run(name,mode,n,diagnostic):
                isprofile=mode!="original"
                powerlog=None
                powerproc=None
                start=time.time()
                try:
                    if mode=="power":
                        power_authorize()
                        powerlog=(out/(name+"-powermetrics.log")).open("w")
                        # Preserve controlling TTY; setsid would invalidate tty-scoped sudo tickets.
                        start=time.time()
                        powerproc=subprocess.Popen(power_command(45),
                            stdout=powerlog,stderr=subprocess.STDOUT)
                        time.sleep(2)
                        if powerproc.poll() is not None:
                            raise RuntimeError("powermetrics failed; inspect "+powerlog.name)
                    r=phase.run_case(out/name,prof if isprofile else source,model,"D",n,diagnostic,
                                     initial,extra_env=w.PROFILE_ENV if isprofile else {})
                finally:
                    if powerproc is not None:
                        # Keep sampling to its bounded natural exit; do not kill a privileged process group.
                        try: rc=powerproc.wait(timeout=55)
                        finally: powerlog.close()
                    elif powerlog is not None: powerlog.close()
                if powerproc is not None and rc:
                    raise RuntimeError("powermetrics failed; inspect "+powerlog.name)
                phase.check_budget(r,94,701)
                r.update(mode=mode,name=name,run_start_epoch=start)
                if isprofile:
                    raw=(out/name/"native.log").read_text(errors="replace")
                    r["profile"]=block_data(raw,n)
                if diagnostic and (r["hashes"],r["frontier_array_hash"])!=(expected["hashes"],expected["frontier_array_hash"]):
                    raise RuntimeError("bitwise parity mismatch")
                if mode=="power": r["powermetrics_log"]=name+"-powermetrics.log"
                report["runs"].append(r)
                baseline.write_json(out/name/"result.json",r)
                save()
            report["status"]="canary"
            save()
            run("canary-profile","profile",16,True)
            report["parity"]="bitwise_pass"
            report["status"]="diagnostic"
            save()
            if a.power:
                for i in range(1,a.pairs+1): run(f"power-{i:02}","power",256,False)
            else:
                for i in range(1,a.pairs+1):
                    modes=("original","profile") if i%2 else ("profile","original")
                    for mode in modes: run(f"p{i:02}-{mode}",mode,256,False)
            report["status"]="measurements_complete_review_required"
            save()
        except BaseException as e:
            report["status"]="stopped"
            report["error"]=str(e)
            save()
            raise
        finally:
            print("KN_WAVE2B_SUMMARY="+str(out/"summary.json"),flush=True)

if __name__=="__main__":
    main()
