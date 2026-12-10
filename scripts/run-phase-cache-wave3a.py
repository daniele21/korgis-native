#!/usr/bin/env python3
"""Wave 3A: balanced 2x2 decode-only worker QoS / bounded CPU activity screen."""
import argparse
from collections import Counter
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("wave2b",ROOT/"scripts/run-phase-cache-wave2b.py")
w2b=importlib.util.module_from_spec(spec)
spec.loader.exec_module(w2b)
w=w2b.w
phase=w.phase
baseline=w.baseline
ARMS={"0":(0,0),"1":(25,0),"2":(0,1),"3":(25,1)}
LABELS={"0":"control","1":"worker-qos","2":"cpu-pulse","3":"combined"}
ORDERS=("0132","1203","2310","3021")
EXPECTED_DELTA={"hits":61903,"misses":20017,"evictions":19410,"pread_bytes":35419521024}

# The flag is owned by ds4.c. Only the benchmark writes it, atomically.
# Target workers opt in on their first actual decode job, not creation.
WORKER=r'''
#include <pthread.h>
#include <stdlib.h>
#include <stdio.h>
int kn_w3_decode_active;
static _Thread_local int kn_w3_seen;
void kn_w3_worker(const char *role) {
    if (kn_w3_seen || !__atomic_load_n(&kn_w3_decode_active,__ATOMIC_ACQUIRE)
        || pthread_main_np()) return;
    kn_w3_seen=1;
    const char *s=getenv("KN_W3_WORKER_QOS");
    unsigned requested=s ? (unsigned)strtoul(s,NULL,10) : 0;
    qos_class_t before=QOS_CLASS_UNSPECIFIED, actual=QOS_CLASS_UNSPECIFIED;
    int relative=0;
    int brc=pthread_get_qos_class_np(pthread_self(),&before,&relative);
    int rc=requested ? pthread_set_qos_class_self_np((qos_class_t)requested,0) : 0;
    int grc=pthread_get_qos_class_np(pthread_self(),&actual,&relative);
    fprintf(stderr,"kn-w3-worker phase=%s requested=%u before=%u actual=%u brc=%d rc=%d grc=%d\n",
            role,requested,(unsigned)before,(unsigned)actual,brc,rc,grc);
    if (brc || rc || grc || (requested && actual!=requested)) abort();
}
'''
# One low-duty-cycle, register-only control thread. No allocation, disk I/O,
# GPU submissions, affinity changes, root privileges or private APIs.
PULSE=r'''
#include <pthread.h>
#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <time.h>
#include <unistd.h>
extern int kn_w3_decode_active;
static pthread_t kn_w3_pulse_thread;
static int kn_w3_stop,kn_w3_ready,kn_w3_running;
static uint64_t kn_w3_cycles,kn_w3_busy_ns,kn_w3_wall_ns;
static uint64_t kn_w3_now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC,&t)) abort();
    return (uint64_t)t.tv_sec*1000000000ull+(uint64_t)t.tv_nsec;
}
static void *kn_w3_pulse(void *arg) {
    (void)arg;
    int rc=pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED,0);
    qos_class_t actual=QOS_CLASS_UNSPECIFIED;
    int rel=0;
    int grc=pthread_get_qos_class_np(pthread_self(),&actual,&rel);
    fprintf(stderr,"kn-w3-pulse-qos requested=25 actual=%u rc=%d grc=%d\n",(unsigned)actual,rc,grc);
    if (rc || grc || actual!=QOS_CLASS_USER_INITIATED) abort();
    __atomic_store_n(&kn_w3_ready,1,__ATOMIC_RELEASE);
    const uint64_t start=kn_w3_now();
    uint64_t x=1;
    while (!__atomic_load_n(&kn_w3_stop,__ATOMIC_ACQUIRE)) {
        uint64_t t=kn_w3_now();
        if (t-start>=90000000000ull) break;
        // 2 ms busy / 8 ms sleep: nominal maximum 20% of one core.
        while (kn_w3_now()-t<2000000ull &&
               !__atomic_load_n(&kn_w3_stop,__ATOMIC_RELAXED)) {
            for (int i=0;i<64;i++) {
                x=x*6364136223846793005ull+1;
                __asm__ volatile("" : "+r"(x));
            }
        }
        kn_w3_busy_ns+=kn_w3_now()-t;
        kn_w3_cycles++;
        struct timespec sleep_for={0,8000000};
        nanosleep(&sleep_for,NULL);
    }
    kn_w3_wall_ns=kn_w3_now()-start;
    return NULL;
}
static void kn_w3_begin(void) {
    const char *s=getenv("KN_W3_PULSE");
    int pulse=s && s[0]=='1';
    kn_w3_cycles=kn_w3_busy_ns=kn_w3_wall_ns=0;
    if (pulse) {
        __atomic_store_n(&kn_w3_stop,0,__ATOMIC_RELAXED);
        __atomic_store_n(&kn_w3_ready,0,__ATOMIC_RELAXED);
        if (pthread_create(&kn_w3_pulse_thread,NULL,kn_w3_pulse,NULL)) abort();
        kn_w3_running=1;
        uint64_t deadline=kn_w3_now()+2000000000ull;
        while (!__atomic_load_n(&kn_w3_ready,__ATOMIC_ACQUIRE)) {
            if (kn_w3_now()>deadline) abort();
            usleep(1000);
        }
    }
    __atomic_store_n(&kn_w3_decode_active,1,__ATOMIC_RELEASE);
    struct timespec t;
    if (clock_gettime(CLOCK_REALTIME,&t)) abort();
    fprintf(stderr,"kn-w3-boundary phase=start epoch_ms=%.3f\n",
            (double)t.tv_sec*1000.0+t.tv_nsec/1000000.0);
}
static void kn_w3_end(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_REALTIME,&t)) abort();
    fprintf(stderr,"kn-w3-boundary phase=end epoch_ms=%.3f\n",
            (double)t.tv_sec*1000.0+t.tv_nsec/1000000.0);
    __atomic_store_n(&kn_w3_decode_active,0,__ATOMIC_RELEASE);
    if (kn_w3_running) {
        __atomic_store_n(&kn_w3_stop,1,__ATOMIC_RELEASE);
        if (pthread_join(kn_w3_pulse_thread,NULL)) abort();
        kn_w3_running=0;
    }
    fprintf(stderr,"kn-w3-pulse cycles=%llu busy_ns=%llu wall_ns=%llu\n",
            (unsigned long long)kn_w3_cycles,(unsigned long long)kn_w3_busy_ns,
            (unsigned long long)kn_w3_wall_ns);
}
'''

def instrument(source):
    core=source/"ds4.c"
    s=core.read_text()
    anchor="static void *metal_graph_selected_async_load_worker_main(void *arg) {"
    s=w.replace_once(s,anchor,WORKER+"\n"+anchor)
    # This anchor is inside the persistent service worker; not the synchronous caller.
    s=w.replace_once(s,"        metal_graph_selected_async_load_run(&job);",
                    '        kn_w3_worker("async-loader");\n        metal_graph_selected_async_load_run(&job);')
    core.write_text(s)
    metal=source/"ds4_metal.m"
    s=metal.read_text()
    anchor="static void *ds4_gpu_stream_expert_pread_worker(void *arg) {"
    s=w.replace_once(s,anchor,"extern void kn_w3_worker(const char *role);\n"+anchor+
                    '\n    kn_w3_worker("pread-fallback");')
    anchor="            task->ok = ds4_gpu_stream_expert_pread_into(task->offset,"
    s=w.replace_once(s,anchor,'            kn_w3_worker("pread-pool");\n'+anchor)
    metal.write_text(s)
    bench=source/"ds4_bench.c"
    s=bench.read_text()
    anchor="static uint64_t bench_snapshot_max_bytes(void) {"
    s=w.replace_once(s,anchor,PULSE+"\n"+anchor)
    s=w.replace_once(s,"        const double gen_t0 = bench_now_sec();",
                    "        kn_w3_begin();\n        const double gen_t0 = bench_now_sec();")
    s=w.replace_once(s,"        const double gen_t1 = bench_now_sec();",
                    "        const double gen_t1 = bench_now_sec();\n        kn_w3_end();")
    bench.write_text(s)
    return {p.name:baseline.digest(p) for p in (core,metal,bench)}

def order_for(blocks,seed):
    rng=random.Random(seed)
    result=[]
    for _ in range(blocks//4):
        q=list(ORDERS)
        rng.shuffle(q)
        result+=q
    return result

def evidence(raw,arm):
    qos,pulse=ARMS[arm]
    workers=phase.records(raw,"kn-w3-worker",("requested","before","actual","brc","rc","grc"))
    if not workers:
        raise RuntimeError("no targeted worker performed decode work; intervention not exercised")
    if any(x["requested"]!=qos or x["brc"] or x["rc"] or x["grc"] or
           (qos and x["actual"]!=qos) for x in workers):
        raise RuntimeError("worker QoS not verified")
    bounds=phase.records(raw,"kn-w3-boundary")
    if [x["phase"] for x in bounds]!=["start","end"] or bounds[1]["epoch_ms"]<=bounds[0]["epoch_ms"]:
        raise RuntimeError("invalid decode boundaries")
    rows=phase.records(raw,"kn-w3-pulse",("cycles","busy_ns","wall_ns"))
    q=phase.records(raw,"kn-w3-pulse-qos",("requested","actual","rc","grc"))
    if len(rows)!=1: raise RuntimeError("missing pulse record")
    r=rows[0]
    if pulse:
        if len(q)!=1 or q[0]!={"requested":25,"actual":25,"rc":0,"grc":0}:
            raise RuntimeError("pulse QoS not verified")
        if not (0<r["busy_ns"]<=r["wall_ns"] and r["cycles"]>0 and r["wall_ns"]<=91000000000):
            raise RuntimeError("invalid bounded pulse")
        if r["wall_ns"]/1e6+25 < bounds[1]["epoch_ms"]-bounds[0]["epoch_ms"]:
            raise RuntimeError("pulse ended before decode completed")
    elif q or any(r.values()):
        raise RuntimeError("unexpected pulse activity")
    return {"workers":workers,"worker_roles":dict(Counter(x["phase"] for x in workers)),
            "boundaries":bounds,"pulse":r,"pulse_qos":q}

def aggregate(runs):
    result={}
    for arm in ARMS:
        rr=[r for r in runs if r["schedule_arm"]==arm and not r["diagnostic"]]
        if not rr: continue
        v=[r["decode_wall_tps"] for r in rr]
        result[arm]={"label":LABELS[arm],"n":len(v),"tps":v,"median":statistics.median(v),
                     "min":min(v),"max":max(v),"cv":statistics.pstdev(v)/statistics.mean(v),
                     "slow_below_15":sum(x<15 for x in v),"fast_ge_20":sum(x>=20 for x in v),
                     "min_ge_18":sum(x>=18 for x in v),
                     "median_prefill_tps":statistics.median(512000/r["timing"]["prefill_ms"] for r in rr),
                     "median_first_step_wall_ms":statistics.median(r["timing"]["first_step_wall_ms"] for r in rr),
                     "max_swap_growth":max(r["swap_growth_bytes"] for r in rr)}
    contrasts=[]
    for b in sorted({r["block"] for r in runs if not r["diagnostic"]}):
        rr={r["schedule_arm"]:r["decode_wall_tps"] for r in runs
            if not r["diagnostic"] and r["block"]==b}
        if set(rr)==set(ARMS):
            contrasts.append({"block":b,"qos_only_minus_control":rr["1"]-rr["0"],
                "pulse_only_minus_control":rr["2"]-rr["0"],
                "combined_minus_control":rr["3"]-rr["0"],
                "interaction":rr["3"]-rr["2"]-rr["1"]+rr["0"]})
    return {"arms":result,"complete_block_contrasts":contrasts}

def self_test():
    assert Counter(o[i] for o in ORDERS for i in [0])==Counter("0123")
    for i in range(4): assert Counter(o[i] for o in ORDERS)==Counter("0123")
    assert Counter(o[i:i+2] for o in ORDERS for i in range(3))==Counter(
        a+b for a in ARMS for b in ARMS if a!=b)
    assert Counter(order_for(8,42))==Counter({o:2 for o in ORDERS})
    raw=("kn-w3-worker phase=pread-pool requested=25 before=21 actual=25 brc=0 rc=0 grc=0\n"
         "kn-w3-boundary phase=start epoch_ms=1000\n"
         "kn-w3-boundary phase=end epoch_ms=2000\n"
         "kn-w3-pulse cycles=100 busy_ns=200000000 wall_ns=1010000000\n"
         "kn-w3-pulse-qos requested=25 actual=25 rc=0 grc=0\n")
    assert evidence(raw,"3")["worker_roles"]=={"pread-pool":1}
    for bad in (raw.replace("actual=25 brc","actual=21 brc"),raw.replace("cycles=100","cycles=0"),
                raw.replace("phase=end epoch_ms=2000","phase=end epoch_ms=900")):
        try: evidence(bad,"3")
        except RuntimeError: pass
        else: raise AssertionError("invalid evidence accepted")
    assert aggregate([])=={"arms":{},"complete_block_contrasts":[]}
    print("KN_WAVE3A_SELFTEST=PASS")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--previous",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--blocks",type=int,default=8)
    p.add_argument("--seed",type=int,default=20261210)
    p.add_argument("--power",action="store_true",help="separate diagnostic cohort; interactive sudo")
    p.add_argument("--quiet-host",action="store_true")
    a=p.parse_args()
    if a.self_test: return self_test()
    if not(a.previous and a.out and a.quiet_host) or a.blocks not in (4,8,12,16):
        p.error("previous, out, quiet-host and 4/8/12/16 blocks required")
    if (platform.system(),platform.machine())!=("Darwin","arm64"): p.error("Apple Silicon required")
    prev=a.previous.resolve()
    prior=json.loads((prev/"summary.json").read_text())
    source=prev/"source"
    if not prior.get("model_path"): p.error("previous must be completed phase-cache experiment")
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
        orders=order_for(a.blocks,a.seed)
        report={"status":"preflight","previous":str(prev),"runs":[],"power_mode":a.power,
                "orders":orders,"seed":a.seed,"arms":LABELS,"original_binary_sha256":w.EXPECTED_BINARY,
                "model_hash_reverified":False,"limitations":[
                    "same minimally instrumented candidate binary for all arms; not unmodified production timing",
                    "only targeted expert pread/async loader threads, not Metal driver/GCD or CPU affinity",
                    "worker QoS set once per thread on first decode job; worker activity logged, core placement not measured",
                    "pulse nominal 2ms busy/8ms sleep, bounded one thread, not a production proposal",
                    "pulse startup and join excluded from native decode timer; resource time includes them",
                    "balanced block order, uncontrolled OS cache and inter-block state, no parallel runs",
                    "power mode is separate; telemetry whole-system, not process attributed",
                    "teacher-forced; no HTTP TTFT; screening, not qualification"]}
        def save():
            report["aggregate"]=aggregate(report["runs"])
            baseline.write_json(out/"summary.json",report)
        save()
        try:
            if a.power: w2b.power_preflight(out)
            report["status"]="building";save()
            original=w.instrument
            try:
                w.instrument=instrument
                candidate,hashes=w.build_profile(out)
            finally: w.instrument=original
            report["candidate_source_sha256"]=hashes
            report["candidate_binary_sha256"]=baseline.digest(candidate/"ds4-bench")
            initial=baseline.host()
            for _ in range(5):
                time.sleep(2);baseline.guard(initial)
            report["initial_host"]=initial
            expected=next(r for r in prior["runs"] if r["diagnostic"] and r["arm"]=="D")
            def run(name,arm,n,diagnostic,block):
                qos,pulse=ARMS[arm]
                env={"KN_W3_WORKER_QOS":str(qos),"KN_W3_PULSE":str(pulse)}
                powerproc=None
                powerfile=None
                try:
                    if a.power and not diagnostic:
                        w2b.power_authorize()
                        powerfile=(out/(name+"-powermetrics.log")).open("w")
                        powerproc=subprocess.Popen(w2b.power_command(60),stdout=powerfile,stderr=subprocess.STDOUT)
                        time.sleep(2)
                        if powerproc.poll() is not None: raise RuntimeError("powermetrics exited before benchmark")
                    r=phase.run_case(out/name,candidate,model,"D",n,diagnostic,initial,extra_env=env)
                finally:
                    if powerproc is not None:
                        try: power_rc=powerproc.wait(timeout=70)
                        finally: powerfile.close()
                    elif powerfile is not None: powerfile.close()
                if powerproc is not None and power_rc:
                    raise RuntimeError("powermetrics failed: "+powerfile.name)
                phase.check_budget(r,94,701)
                raw=(out/name/"native.log").read_text(errors="replace")
                r.update(name=name,schedule_arm=arm,block=block,scheduling=evidence(raw,arm))
                r["time_resource_lines"]=[s.strip() for s in raw.splitlines() if any(k in s for k in
                    ("context switches","page faults","block input operations"," user "," sys "))]
                if powerproc is not None: r["powermetrics_log"]=name+"-powermetrics.log"
                if diagnostic:
                    if (r["hashes"],r["frontier_array_hash"])!=(expected["hashes"],expected["frontier_array_hash"]):
                        raise RuntimeError("bitwise parity mismatch")
                elif r["decode_delta"]!=EXPECTED_DELTA:
                    raise RuntimeError("decode cache workload changed")
                report["runs"].append(r)
                baseline.write_json(out/name/"result.json",r)
                save()
                time.sleep(2)
                baseline.guard(initial)
            report["status"]="canary";save()
            for arm in ARMS: run("canary-"+arm,arm,16,True,0)
            report["parity"]="bitwise_pass"
            report["status"]="screening";save()
            for block,order in enumerate(orders,1):
                for arm in order:
                    run(f"b{block:02}-{LABELS[arm]}",arm,256,False,block)
            report["status"]="measurements_complete_review_required";save()
        except BaseException as e:
            report["status"]="stopped";report["error"]=str(e);save();raise
        finally:
            print("KN_WAVE3A_SUMMARY="+str(out/"summary.json"),flush=True)

if __name__=="__main__":
    main()
