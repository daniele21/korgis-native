#!/usr/bin/env python3
"""Wave 2A: balanced QoS screen, unchanged phase-cache candidate D."""
import argparse
import ctypes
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
ORDERS=("012","120","201","210","021","102")
QOS={"0":0,"1":0x19,"2":0x21}

def launcher(out):
    # Set QoS in the actual benchmark process, before main, not in its parent.
    src=out/"qos.c"
    src.write_text(r'''
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
__attribute__((constructor)) static void kn_qos(void) {
    const char *s=getenv("KN_W2_QOS");
    if (!s) return;
    unsigned q=(unsigned)strtoul(s, NULL, 10);
    int rc=q ? pthread_set_qos_class_self_np((qos_class_t)q,0) : 0;
    qos_class_t actual=QOS_CLASS_UNSPECIFIED;
    int relative=0;
    int grc=pthread_get_qos_class_np(pthread_self(), &actual,&relative);
    fprintf(stderr,"kn-qos requested=%u actual=%u rc=%d get_rc=%d\n",q,(unsigned)actual,rc,grc);
    if(rc || grc || (q && actual!=q)) _exit(97);
}
''')
    lib=out/"qos.dylib"
    subprocess.run(["cc","-dynamiclib","-O2",str(src),"-o",str(lib)],check=True)
    return lib

def qos_evidence(raw,arm):
    rows=phase.records(raw,"kn-qos",("requested","actual","rc","get_rc"))
    if not rows or any(r["requested"]!=QOS[arm] or r["rc"] or r["get_rc"] or
                       (QOS[arm] and r["actual"]!=QOS[arm]) for r in rows):
        raise RuntimeError("QoS not verified")
    return rows

def aggregate(runs):
    result={}
    for arm in QOS:
        rr=[r for r in runs if r["qos_arm"]==arm and not r["diagnostic"]]
        if not rr: continue
        v=[r["decode_wall_tps"] for r in rr]
        result[arm]={"n":len(v),"tps":v,"median":statistics.median(v),
                     "min":min(v),"max":max(v),
                     "cv":statistics.pstdev(v)/statistics.mean(v),
                     "above_15":sum(x>15 for x in v),
                     "max_swap_growth":max(r["swap_growth_bytes"] for r in rr)}
    return result

def self_test():
    from collections import Counter
    assert all(Counter(o)==Counter("012") for o in ORDERS)
    for i in range(3):
        assert Counter(o[i] for o in ORDERS)==Counter({"0":2,"1":2,"2":2})
    assert qos_evidence("kn-qos requested=25 actual=25 rc=0 get_rc=0","1")
    try: qos_evidence("kn-qos requested=25 actual=0 rc=0 get_rc=0","1")
    except RuntimeError: pass
    else: raise AssertionError("unverified QoS accepted")
    print("KN_WAVE2_SELFTEST=PASS")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--previous",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--quiet-host",action="store_true")
    a=p.parse_args()
    if a.self_test: return self_test()
    if not (a.previous and a.out and a.quiet_host): p.error("previous, out and quiet-host required")
    if (platform.system(),platform.machine())!=("Darwin","arm64"): p.error("Apple Silicon required")
    prev=a.previous.resolve()
    prior=json.loads((prev/"summary.json").read_text())
    source=prev/"source"
    if "model_path" not in prior or "effective_experts" not in prior:
        p.error("--previous must point to the completed phase-aware expert cache experiment (not the original baseline or Wave 1 report)")
    model=Path(prior["model_path"]).resolve()
    if (prior["status"]!="measurements_complete_review_required" or prior["parity"]!="bitwise_pass"
        or prior["base_sha"]!=phase.BASE or prior["patch_sha256"]!=w.EXPECTED_PATCH
        or prior["effective_experts"]!={"low":94,"high":701}
        or baseline.digest(phase.PATCH)!=w.EXPECTED_PATCH
        or baseline.digest(source/"ds4-bench")!=w.EXPECTED_BINARY
        or baseline.digest(source/"speed-bench/promessi_sposi.txt")!=w.EXPECTED_FIXTURE
        or not model.is_file() or model.stat().st_size!=baseline.MODEL_BYTES):
        raise RuntimeError("baseline identity mismatch")
    out=a.out.resolve()
    with (Path.home()/".korgis-native-baseline.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ("ds4","ds4-server","ds4-bench","ds4-eval","llama-server","llama-cli"):
            if subprocess.run(["pgrep","-x",name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=1:
                raise RuntimeError("busy host: "+name)
        out.mkdir(parents=True,exist_ok=False)
        report={"status":"preflight","previous":str(prev),"runs":[],"orders":ORDERS,
                "binary_sha256":w.EXPECTED_BINARY,"model_hash_reverified":False,
                "limitations":["main thread QoS only; GPU frequency and worker QoS not measured",
                "DYLD injection must be verified; all arms use same library",
                "teacher-forced; no HTTP TTFT; OS cache uncontrolled",
                "six observations per arm; exploratory, not final qualification"]}
        def save():
            report["aggregate"]=aggregate(report["runs"])
            baseline.write_json(out/"summary.json",report)
        save()
        try:
            lib=launcher(out)
            # /usr/bin/time is SIP-protected and may strip DYLD variables.
            # Inject via a shell-free env executable AFTER time by adapting Popen.
            real_popen=subprocess.Popen
            def wrapped(cmd,*args,**kw):
                if isinstance(cmd,list) and cmd[:2]==["/usr/bin/time","-l"] and "env" in kw:
                    env=kw["env"].copy()
                    dylib=env.pop("DYLD_INSERT_LIBRARIES",None)
                    if dylib:
                        cmd=cmd[:2]+["/usr/bin/env","DYLD_INSERT_LIBRARIES="+dylib]+cmd[2:]
                        kw["env"]=env
                return real_popen(cmd,*args,**kw)
            initial=baseline.host()
            for _ in range(5):
                time.sleep(2)
                baseline.guard(initial)
            report["initial_host"]=initial
            expected=next(r for r in prior["runs"] if r["diagnostic"] and r["arm"]=="D")
            def run(name,arm,n,diagnostic):
                env={"DYLD_INSERT_LIBRARIES":str(lib),"KN_W2_QOS":str(QOS[arm])}
                subprocess.Popen=wrapped
                try:
                    r=phase.run_case(out/name,source,model,"D",n,diagnostic,initial,extra_env=env)
                finally:
                    subprocess.Popen=real_popen
                phase.check_budget(r,94,701)
                raw=(out/name/"native.log").read_text(errors="replace")
                r["qos_arm"]=arm
                r["qos_evidence"]=qos_evidence(raw,arm)
                r["time_resource_lines"]=[s.strip() for s in raw.splitlines() if any(k in s for k in ("context switches","page faults","block input operations"," user "," sys "))]
                if diagnostic and (r["hashes"],r["frontier_array_hash"])!=(expected["hashes"],expected["frontier_array_hash"]):
                    raise RuntimeError("bitwise parity mismatch")
                report["runs"].append(r)
                baseline.write_json(out/name/"result.json",r)
                save()
            for arm in QOS: run("canary-"+arm,arm,16,True)
            report["parity"]="bitwise_pass"
            report["status"]="screening"
            save()
            for block,order in enumerate(ORDERS,1):
                for arm in order:
                    run(f"b{block}-E{arm}",arm,256,False)
            report["status"]="measurements_complete_review_required"
            save()
        except BaseException as e:
            report["status"]="stopped"
            report["error"]=str(e)
            save()
            raise
        finally:
            print("KN_WAVE2_SUMMARY="+str(out/"summary.json"),flush=True)

if __name__=="__main__":
    main()
