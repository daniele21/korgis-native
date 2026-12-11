#!/usr/bin/env python3
"""Wave 8: phase-aware persistent pool, utility finalist and joint CPU/GPU blocks."""
import argparse
import fcntl
import importlib.util
import json
import math
from pathlib import Path
import platform
import random
import re
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("recount",ROOT/"scripts/run-m6-recount-screen.py")
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
screen,n,b,w,phase,baseline=r.screen,r.n,r.b,r.w,r.phase,r.baseline
THREADS,QOS,RECOUNT=r.THREADS,r.QOS,r.RECOUNT
PREFILL="DS4_KN_POOL_PREFILL"
DECODE="DS4_KN_POOL_DECODE"
GPU="DS4_KN_GPU_BLOCKS"
INC=ROOT/"experiments/kn_wave8_gpu.inc"
# Exact Wave 7 sources qualified by operator evidence (30 completed runs).
WAVE7_HASHES={"ds4_metal.m":"c28aad490862690c0dee969e11dd60710f0a22efb630c1d2d47afd74dc9d0909",
              "ds4_bench.c":"83ba40c7659cfa06b7c062c355bb3e46b1971fbe284888635d4985aa405bb015",
              "kn_recount.h":"fe599547d3631de4ed489a000e9ad0a92294707ef90f7362d68da9f007861573"}
def config(cap,prefill,decode,qos="initiated",sample=True,gpu=False):
    e={THREADS:str(cap),PREFILL:str(prefill),DECODE:str(decode)}
    if qos:e[QOS]=qos
    if sample:e[RECOUNT]="1"
    if gpu:e[GPU]="1"
    return e

MODES={
    "pool":{
        "prefill-9-vs-4":(config(9,4,4),config(9,9,4)),
        "decode-4-vs-9":(config(9,9,9),config(9,9,4)),
    },
    "utility":{"utility-vs-initiated":(config(4,4,4,sample=False),config(4,4,4,"utility",sample=False))},
    "gpu":{
        "gpu-observer":(config(4,4,4),config(4,4,4,gpu=True)),
        "background-vs-initiated":(config(4,4,4,gpu=True),config(4,4,4,"background",gpu=True)),
        "explicit-9-vs-inherited":(config(9,9,9,qos=None,gpu=True),config(9,9,9,gpu=True)),
    },
}
POOL_CONFIG=r'''
static uint32_t kn_w8_active_cap,kn_w8_prefill_cap,kn_w8_decode_cap;
static unsigned kn_w8_phase;
static uint64_t kn_w8_hist[2][10],kn_w8_serial[2],kn_w8_fallback[2];
static uint32_t kn_w8_cap_env(const char *name,uint32_t capacity){
    const char *s=getenv(name);
    if(!s)return capacity;
    char *end=NULL;unsigned long v=strtoul(s,&end,10);
    if(end==s || *end || v<2 || v>capacity)abort();
    return (uint32_t)v;
}
void kn_w8_pool_config(void){
    const uint32_t capacity=ds4_gpu_stream_expert_pread_thread_limit();
    if(capacity<2 || capacity>9)abort();
    kn_w8_prefill_cap=kn_w8_cap_env("DS4_KN_POOL_PREFILL",capacity);
    kn_w8_decode_cap=kn_w8_cap_env("DS4_KN_POOL_DECODE",capacity);
    __atomic_store_n(&kn_w8_active_cap,kn_w8_prefill_cap,__ATOMIC_RELEASE);
    fprintf(stderr,"kn-w8-pool-config capacity=%u prefill=%u decode=%u\n",
        capacity,kn_w8_prefill_cap,kn_w8_decode_cap);
}
'''
POOL_PHASE=r'''
void kn_w8_pool_decode(void){
    pthread_mutex_lock(&g_stream_expert_pread_pool_mutex);
    if(!g_stream_expert_pread_pool_initialized ||
       g_stream_expert_pread_pool_remaining_workers ||
       g_stream_expert_pread_pool_tasks!=NULL ||
       g_stream_expert_pread_pool_thread_count!=ds4_gpu_stream_expert_pread_thread_limit())abort();
    __atomic_store_n(&kn_w8_phase,1u,__ATOMIC_RELEASE);
    __atomic_store_n(&kn_w8_active_cap,kn_w8_decode_cap,__ATOMIC_RELEASE);
    pthread_mutex_unlock(&g_stream_expert_pread_pool_mutex);
}
void kn_w8_pool_dump(void){
    pthread_mutex_lock(&g_stream_expert_pread_pool_mutex);
    if(g_stream_expert_pread_pool_remaining_workers || g_stream_expert_pread_pool_tasks!=NULL)abort();
    for(unsigned p=0;p<2;p++){
        fprintf(stderr,"kn-w8-pool-hist %u",p);
        for(unsigned i=2;i<=9;i++)fprintf(stderr," %llu",(unsigned long long)kn_w8_hist[p][i]);
        fputc('\n',stderr);
        fprintf(stderr,"kn-w8-pool-path %u %llu %llu\n",p,
            (unsigned long long)__atomic_load_n(&kn_w8_serial[p],__ATOMIC_RELAXED),
            (unsigned long long)__atomic_load_n(&kn_w8_fallback[p],__ATOMIC_RELAXED));
    }
    pthread_mutex_unlock(&g_stream_expert_pread_pool_mutex);
}
'''

def modify(source):
    if r.modify(source)!=WAVE7_HASHES:raise RuntimeError("qualified Wave 7 source identity mismatch")
    metal=source/"ds4_metal.m";s=metal.read_text()
    s=w.replace_once(s,"static uint32_t ds4_gpu_stream_expert_pread_thread_count(uint32_t n_tasks) {",
        POOL_CONFIG+"\nstatic uint32_t ds4_gpu_stream_expert_pread_thread_count(uint32_t n_tasks) {")
    # Keep allocation capacity in pool_begin; change only per-batch worker limit.
    s=w.replace_once(s,"    uint32_t threads = ds4_gpu_stream_expert_pread_thread_limit();",
        "    uint32_t threads = __atomic_load_n(&kn_w8_active_cap,__ATOMIC_ACQUIRE);\n"
        "    if(!threads)abort();")
    s=w.replace_once(s,"static int ds4_gpu_stream_expert_pread_pool_enabled(void) {",
        POOL_PHASE+"\nstatic int ds4_gpu_stream_expert_pread_pool_enabled(void) {")
    s=w.replace_once(s,"    g_stream_expert_pread_pool_tasks = tasks;\n    g_stream_expert_pread_pool_n_tasks = n_tasks;",
        "    if(n_workers<2 || n_workers>9 || n_workers>__atomic_load_n(&kn_w8_active_cap,__ATOMIC_ACQUIRE))abort();\n"
        "    kn_w8_hist[__atomic_load_n(&kn_w8_phase,__ATOMIC_ACQUIRE)][n_workers]++;\n"
        "    g_stream_expert_pread_pool_tasks = tasks;\n    g_stream_expert_pread_pool_n_tasks = n_tasks;")
    # Serial calls are legitimate; temporary threads bypass the registered
    # persistent pool's QoS and cannot be accepted as equivalent evidence.
    start=s.index("static int ds4_gpu_stream_expert_pread_tasks(")
    end=s.index("static void ds4_gpu_stream_expert_cache_warn_mlock_failure(",start)
    segment=s[start:end]
    segment=w.replace_once(segment,"    if (n_workers <= 1) {\n        ds4_gpu_stream_expert_pread_worker_args wa = {",
        "    if (n_workers <= 1) {\n"
        "        __atomic_fetch_add(&kn_w8_serial[__atomic_load_n(&kn_w8_phase,__ATOMIC_ACQUIRE)],1ull,__ATOMIC_RELAXED);\n"
        "        ds4_gpu_stream_expert_pread_worker_args wa = {")
    segment=w.replace_once(segment,"        pthread_t threads[18];",
        "        __atomic_fetch_add(&kn_w8_fallback[__atomic_load_n(&kn_w8_phase,__ATOMIC_ACQUIRE)],1ull,__ATOMIC_RELAXED);\n"
        "        pthread_t threads[18];")
    s=s[:start]+segment+s[end:]
    anchor="static int ds4_gpu_wait_command_buffer(id<MTLCommandBuffer> cb, const char *label) {\n    [cb waitUntilCompleted];"
    s=w.replace_once(s,anchor,'#include "kn_wave8_gpu.inc"\n'+anchor+"\n    kn_w8_gpu_observe(cb);")
    metal.write_text(s)
    bench=source/"ds4_bench.c";s=bench.read_text()
    s=w.replace_once(s,'#include "kn_recount.h"','#include "kn_recount.h"\n'
        'extern void kn_w8_pool_config(void),kn_w8_pool_decode(void),kn_w8_pool_dump(void);\n'
        'extern void kn_w8_gpu_begin(void),kn_w8_gpu_mark(unsigned),kn_w8_gpu_dump(void);')
    s=w.replace_once(s,"    kn_r_init();","    kn_r_init();\n    kn_w8_pool_config();")
    s=w.replace_once(s,"        kn_r_decode_begin();","        kn_w8_pool_decode();\n        kn_r_decode_begin();")
    s=w.replace_once(s,"        kn_r_snapshot(0);","        kn_r_snapshot(0);\n        kn_w8_gpu_begin();kn_w8_gpu_mark(0);")
    s=w.replace_once(s,"            if (kn_r_on && gen_done>0 && gen_done%16==0)kn_r_snapshot((unsigned)gen_done);",
        "            if (gen_done>0 && gen_done%16==0)kn_w8_gpu_mark((unsigned)gen_done);\n"
        "            if (kn_r_on && gen_done>0 && gen_done%16==0)kn_r_snapshot((unsigned)gen_done);")
    s=w.replace_once(s,"        kn_r_dump();","        kn_r_dump();kn_w8_gpu_dump();kn_w8_pool_dump();")
    bench.write_text(s)
    inc=source/"kn_wave8_gpu.inc";inc.write_bytes(INC.read_bytes())
    return {f.name:baseline.digest(f) for f in (metal,bench,source/"kn_recount.h",inc)}

def pool_audit(raw,env,require_peak=True):
    cfg=re.findall(r"^kn-w8-pool-config capacity=(\d+) prefill=(\d+) decode=(\d+)$",raw,re.M)
    expect=tuple(int(env[k]) for k in (THREADS,PREFILL,DECODE))
    if len(cfg)!=1 or tuple(map(int,cfg[0]))!=expect:raise RuntimeError("pool config mismatch")
    rows={}
    for line in raw.splitlines():
        if not line.startswith("kn-w8-pool-hist "):continue
        p,*h=map(int,line.split()[1:])
        if p in rows or len(h)!=8 or any(x<0 for x in h):raise RuntimeError("invalid pool histogram")
        rows[p]=dict(zip(range(2,10),h))
    if set(rows)!={0,1}:raise RuntimeError("missing pool histogram")
    paths={}
    for p,serial,fallback in re.findall(r"^kn-w8-pool-path (\d+) (\d+) (\d+)$",raw,re.M):
        p,serial,fallback=map(int,(p,serial,fallback))
        if p in paths:raise RuntimeError("duplicate pool path counters")
        paths[p]=(serial,fallback)
    if set(paths)!={0,1}:raise RuntimeError("missing pool path counters")
    if any(v[1] for v in paths.values()):raise RuntimeError("temporary pread workers bypass registered QoS")
    result={"capacity":expect[0],"phases":{}}
    for p,label,cap in ((0,"startup_prefill",expect[1]),(1,"decode",expect[2])):
        hist=rows[p]
        peak=max((k for k,v in hist.items() if v),default=0)
        if peak>cap or (require_peak and peak!=cap):
            raise RuntimeError("requested active cap not exercised: "+label)
        result["phases"][label]={"active_cap":cap,"observed_peak":peak,"admitted_batches":sum(hist.values()),
            "serial_batches":paths[p][0],"temporary_fallback_batches":paths[p][1],"histogram":hist}
    return result

def union(xs):
    total=0.;end=-math.inf
    for a,z in sorted(xs):
        if z>a:
            total+=max(0.,z-max(a,end));end=max(end,z)
    return total

def parse_gpu(raw,tokens,expected_bytes,recount):
    marks=[];cbs=[]
    for line in raw.splitlines():
        if line.startswith("kn-w8-gpu-mark "):
            step,n,invalid,host,logical,pread=line.split()[1:]
            marks.append((int(step),int(n),int(invalid),float(host)/1000,int(logical),float(pread)))
        elif line.startswith("kn-w8-gpu-cb "):
            i,a,z=line.split()[1:]
            if int(i)!=len(cbs):raise RuntimeError("GPU record order")
            a,z=float(a),float(z)
            if not (math.isfinite(a) and math.isfinite(z) and 0<a<=z):raise RuntimeError("invalid GPU span")
            cbs.append((a,z))
    if [m[0] for m in marks]!=list(range(0,tokens+1,16)) or not cbs or marks[0][1]!=0 or marks[-1][1]!=len(cbs):
        raise RuntimeError("GPU sample coverage")
    if marks[-1][4]-marks[0][4]!=expected_bytes:raise RuntimeError("GPU block logical read coverage")
    if len(recount["blocks"])!=len(marks)-1:raise RuntimeError("Recount block coverage")
    all_union=union(cbs)
    full_clipped=union((max(marks[0][3],a),min(marks[-1][3],z)) for a,z in cbs)
    if all_union<=0 or full_clipped/all_union<.95:
        raise RuntimeError("GPU timestamps do not align with Mach host clock")
    blocks=[]
    # Intersect all observed intervals with each block, not just those whose
    # completion was observed during that block. This handles boundary spill.
    for i,(a,z) in enumerate(zip(marks,marks[1:])):
        if z[1]<a[1] or z[2]<a[2] or z[3]<=a[3] or z[4]<a[4] or z[5]<a[5]:
            raise RuntimeError("nonmonotonic GPU block counter")
        wall=z[3]-a[3]
        busy=union((max(a[3],u),min(z[3],v)) for u,v in cbs)
        if busy<=0 or busy>wall+1e-6:raise RuntimeError("invalid block union")
        rr=recount["blocks"][i]
        if rr["start_token"]!=a[0] or rr["end_token"]!=z[0] or abs(rr["elapsed_wall_ms"]-wall*1000)>10:
            raise RuntimeError("GPU and Recount boundary mismatch")
        blocks.append({"start_token":a[0],"end_token":z[0],"wall_ms":wall*1000,
            "observed_gpu_union_ms":busy*1000,"outside_observed_gpu_ms":max(0,wall-busy)*1000,
            "completed_wait_samples":z[1]-a[1],"invalid_timestamps":z[2]-a[2],
            "logical_pread_bytes":z[4]-a[4],"cumulative_pread_delta_ms":z[5]-a[5],
            "coordinator":rr["coordinator"],"workers":rr["workers"],"tps":16/wall})
    return {"blocks":blocks,"valid_wait_samples":len(cbs),"invalid_timestamps":marks[-1][2],
        "clock_overlap_fraction":full_clipped/all_union,
        "valid_timestamp_fraction":len(cbs)/(len(cbs)+marks[-1][2]),
        "limitations":["only observed completed command buffers through main-thread wait wrapper",
            "GPU union is not GPU occupancy, frequency or per-kernel execution",
            "outside observed GPU is not proven GPU idle",
            "pread delta is native cumulative duration, not exclusive wall time or physical SSD",
            "block alignment includes small sequential snapshot boundary offsets"]}

def self_test():
    r.self_test()
    assert union([(1,3),(2,5),(7,8)])==5
    cfg=config(9,9,4)
    a=pool_audit("kn-w8-pool-config capacity=9 prefill=9 decode=4\nkn-w8-pool-hist 0 0 0 0 0 0 0 0 2\nkn-w8-pool-hist 1 0 0 2 0 0 0 0 0\nkn-w8-pool-path 0 0 0\nkn-w8-pool-path 1 1 0\n",cfg)
    assert a["phases"]["decode"]["active_cap"]==4
    try:pool_audit("",cfg)
    except RuntimeError:pass
    else:raise AssertionError("invalid pool audit accepted")
    raw="kn-w8-gpu-mark 0 0 0 1000 0 0\nkn-w8-gpu-mark 16 2 0 2000 100 2\nkn-w8-gpu-cb 0 1.1 1.5\nkn-w8-gpu-cb 1 1.4 1.8\n"
    rr={"blocks":[{"start_token":0,"end_token":16,"elapsed_wall_ms":1000,"workers":{},"coordinator":{}}]}
    x=parse_gpu(raw,16,100,rr)
    assert abs(x["blocks"][0]["observed_gpu_union_ms"]-700)<1e-6
    print("KN_M6_WAVE8_SELFTEST=PASS (parser only)")

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--self-test",action="store_true");a.add_argument("--previous",type=Path)
    a.add_argument("--out",type=Path);a.add_argument("--pairs",type=int,choices=(2,4,6))
    a.add_argument("--mode",choices=tuple(MODES),default="pool")
    a.add_argument("--candidate");a.add_argument("--unsampled",action="store_true",help="pool finalist only")
    a.add_argument("--quiet-host",action="store_true");args=a.parse_args()
    if args.self_test:return self_test()
    if not(args.previous and args.out and args.quiet_host):a.error("previous, out, quiet-host required")
    if args.unsampled and (args.mode!="pool" or not args.candidate):a.error("unsampled requires selected pool candidate")
    if args.pairs is None:args.pairs=6 if args.mode=="utility" else 2
    if (platform.system(),platform.machine())!=("Darwin","arm64") or subprocess.check_output(["sysctl","-n","hw.model"],text=True).strip()!="Mac18,5":
        a.error("Mac18,5 Apple Silicon required")
    cases=MODES[args.mode]
    if args.candidate:
        if args.candidate not in cases:a.error("unknown candidate for mode")
        cases={args.candidate:cases[args.candidate]}
    if args.unsampled:cases={k:tuple({x:y for x,y in e.items() if x!=RECOUNT} for e in pair) for k,pair in cases.items()}
    _,model,ref=screen.identity(args.previous.resolve())
    out=args.out.resolve()
    with (Path.home()/".korgis-native-baseline.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ("ds4","ds4-server","ds4-bench","ds4-eval","llama-server","llama-cli","powermetrics"):
            if subprocess.run(["pgrep","-x",name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=1:
                raise RuntimeError("busy host: "+name)
        out.mkdir(parents=True,exist_ok=False)
        report={"status":"preflight","mode":args.mode,"previous":str(args.previous.resolve()),"cases":cases,"runs":[],
            "qualified_wave7_source_sha256":WAVE7_HASHES,
            "limitations":["fixed persistent pool capacity; active cap changes only at quiescent decode boundary",
                "pool audit counts admitted multiworker batches, serial calls and temporary fallback; no fixed core placement",
                "Recount includes parked workers; CPU shares not wall-clock occupancy",
                "GPU union from main-thread existing completed command-buffer waits only; not total GPU busy or frequency",
                "GPU observer paired controls; no additional waits or external sampler",
                "no auto-promotion or full-run logits parity"]}
        def save():
            report["aggregate"]=screen.aggregate(report["runs"])
            baseline.write_json(out/"summary.json",report)
        save()
        try:
            self_test();initial=baseline.host();baseline.guard(initial)
            if any(RECOUNT in env for pair in cases.values() for env in pair):r.native_probe(out)
            old=b.modify
            def patched(source,indexed,profile):
                old(source,indexed,profile);return modify(source)
            try:b.modify=patched;source,report["build"]=b.build(out/"native-build",True,False)
            finally:b.modify=old
            baseline.guard(initial);save()
            for _ in range(5):time.sleep(2);baseline.guard(initial)
            def run(name,arm,pair,tokens,canary):
                label=("canary" if canary else f"p{pair:02}")+"-"+name+"-"+arm
                env=cases[name][arm=="B"]
                result=phase.run_case(out/label,source,model,"D",tokens,canary,initial,extra_env=env)
                phase.check_budget(result,94,701)
                raw=(out/label/"native.log").read_text(errors="replace")
                result.update(name=label,candidate=name,arm_name="candidate" if arm=="B" else "control",
                         pair=pair,index_audit=b.parse_index(raw,result),role_audit=r.audit(raw,env),pool_audit=pool_audit(raw,env,require_peak=not canary))
                if RECOUNT in env:
                    result["recount"]=r.parse(raw,tokens,int(env[THREADS]),result["role_audit"]["coordinator_tid"])
                    baseline.write_json(out/label/"recount.json",result["recount"])
                elif "kn-recount-meta " in raw:raise RuntimeError("unexpected sample activation")
                if GPU in env:
                    result["gpu_blocks"]=parse_gpu(raw,tokens,result["decode_delta"]["pread_bytes"],result["recount"])
                    baseline.write_json(out/label/"gpu-blocks.json",result["gpu_blocks"])
                elif "kn-w8-gpu-mark " in raw:raise RuntimeError("unexpected GPU sample activation")
                if canary:
                    if (result["hashes"],result["frontier_array_hash"],result["decode_delta"])!=(ref["hashes"],ref["frontier_array_hash"],ref["decode_delta"]):
                        raise RuntimeError("bitwise canary mismatch")
                elif result["decode_delta"]!=b.EXPECTED_DELTA or any(result["cache"][0][k]!=v for k,v in b.EXPECTED_PREFILL.items()):
                    raise RuntimeError("cache workload changed")
                report["runs"].append(result);baseline.write_json(out/label/"result.json",result);save()
                time.sleep(2);baseline.guard(initial)
            report["status"]="canary";save()
            for name in cases:
                for arm in "AB":run(name,arm,0,16,True)
            report["parity"]="bitwise_pass";report["status"]="screening";save()
            orders={name:b.orders(args.pairs,20261211+i) for i,name in enumerate(cases)}
            report["orders"]=orders
            rng=random.Random(20261211)
            for pair in range(1,args.pairs+1):
                names=list(cases);rng.shuffle(names)
                for name in names:
                    for arm in orders[name][pair-1]:run(name,arm,pair,256,False)
            report["status"]="measurements_complete_review_required";save()
        except BaseException as e:
            report["status"]="stopped";report["error"]=str(e);save();raise
        finally:print("KN_M6_WAVE8_SUMMARY="+str(out/"summary.json"),flush=True)

if __name__=="__main__":main()
