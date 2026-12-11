#!/usr/bin/env python3
"""Wave 7: role-aware decode Recount, paired observer overhead and QoS isolation."""
import argparse
import fcntl
import importlib.util
import json
from pathlib import Path
import platform
import random
import re
import statistics
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("policy",ROOT/"scripts/run-m6-policy-screen.py")
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
screen,n,b,w,phase,baseline=p.screen,p.n,p.b,p.w,p.phase,p.baseline
THREADS,QOS=p.THREADS,p.QOS
COORD="DS4_KN_COORD_QOS"
RECOUNT="DS4_KN_RECOUNT"
HEADER=ROOT/"experiments/kn_recount.h"
LEVELS=("Super","Performance","Efficiency")
CLASSES={"interactive":33,"initiated":25,"utility":17,"background":9}
FIXED={THREADS:"4",QOS:"initiated"}
SAMPLED={**FIXED,RECOUNT:"1"}
# Each comparison has exactly one changed requested parameter.
CASES={
    "observer":(FIXED,SAMPLED),
    "coordinator-initiated":(SAMPLED,{**SAMPLED,COORD:"initiated"}),
    "coordinator-interactive":(SAMPLED,{**SAMPLED,COORD:"interactive"}),
    "worker-utility":(SAMPLED,{**SAMPLED,QOS:"utility"}),
    "worker-background":(SAMPLED,{**SAMPLED,QOS:"background"}),
}
# Separate unsampled verification of a candidate if selected by review.
FINALISTS={name:({k:v for k,v in a.items() if k!=RECOUNT},
                 {k:v for k,v in z.items() if k!=RECOUNT})
           for name,(a,z) in CASES.items() if name!="observer"}

def modify(source):
    p.modify(source,"workers")
    metal=source/"ds4_metal.m";s=metal.read_text()
    s=w.replace_once(s,'                        !strcmp(kn_qos,"utility")?QOS_CLASS_UTILITY:QOS_CLASS_UNSPECIFIED;',
        '''                        !strcmp(kn_qos,"utility")?QOS_CLASS_UTILITY:
                        !strcmp(kn_qos,"background")?QOS_CLASS_BACKGROUND:QOS_CLASS_UNSPECIFIED;''')
    s=w.replace_once(s,"static void *ds4_gpu_stream_expert_pread_pool_worker(void *arg) {",
        "extern void kn_recount_register_worker(unsigned index);\nstatic void *ds4_gpu_stream_expert_pread_pool_worker(void *arg) {")
    s=w.replace_once(s,"    uint64_t seen_generation = 0;",
        "    kn_recount_register_worker((unsigned)(uintptr_t)arg);\n    uint64_t seen_generation = 0;")
    metal.write_text(s)
    bench=source/"ds4_bench.c";s=bench.read_text()
    s=w.replace_once(s,"int main(int argc, char **argv) {",
        '#include "kn_recount.h"\nint main(int argc, char **argv) {')
    s=w.replace_once(s,"    bench_config cfg = parse_options(argc, argv);",
        '''    bench_config cfg = parse_options(argc, argv);
    kn_r_init();
    if(kn_r_on && (!cfg.teacher_forced_decode || cfg.ctx_start!=512 || cfg.ctx_max!=512 ||
                    (cfg.gen_tokens!=16 && cfg.gen_tokens!=256) || cfg.dspark))
        kn_r_die("unsupported benchmark shape");''')
    s=w.replace_once(s,"        const double gen_t0 = bench_now_sec();",
        "        kn_r_decode_begin();\n        kn_r_snapshot(0);\n        const double gen_t0 = bench_now_sec();")
    s=w.replace_once(s,"            if (phase_metrics && gen_done >= 16 && phase_first16_wall == 0.0)",
        "            if (kn_r_on && gen_done>0 && gen_done%16==0)kn_r_snapshot((unsigned)gen_done);\n"
        "            if (phase_metrics && gen_done >= 16 && phase_first16_wall == 0.0)")
    s=w.replace_once(s,"        const double gen_t1 = bench_now_sec();",
        "        const double gen_t1 = bench_now_sec();\n        kn_r_dump();")
    bench.write_text(s)
    (source/"kn_recount.h").write_bytes(HEADER.read_bytes())
    return {f.name:baseline.digest(f) for f in (metal,bench,source/"kn_recount.h")}

def audit(raw,env):
    # Reuse pool audit with explicit Background extension.
    audit_env=env if env.get(QOS)!="background" else {k:v for k,v in env.items() if k!=QOS}
    a=p.worker_audit(raw,audit_env)
    if env.get(QOS)=="background" and (a["initial_qos"]!=[9] or a["relative_priority"]!=[0]):
        raise RuntimeError("background worker QoS audit mismatch")
    rows=re.findall(r"^kn-coordinator tid=(\d+) qos=(\d+) relative=(-?\d+)$",raw,re.M)
    if len(rows)!=1:raise RuntimeError("coordinator role audit missing")
    tid,cls,rel=map(int,rows[0])
    if COORD in env and (cls!=CLASSES[env[COORD]] or rel!=0):
        raise RuntimeError("coordinator QoS audit mismatch")
    a.update(coordinator_tid=tid,coordinator_qos=cls,coordinator_relative=rel)
    return a

def parse(raw,tokens,workers,coord_tid):
    meta=re.findall(r"^kn-recount-meta numer=(\d+) denom=(\d+) workers=(\d+) samples=(\d+)$",raw,re.M)
    if len(meta)!=1:raise RuntimeError("missing Recount metadata")
    numer,denom,nw,ns=map(int,meta[0]);steps=list(range(0,tokens+1,16))
    if not numer or not denom or nw!=workers or ns!=len(steps):raise RuntimeError("Recount metadata mismatch")
    factor=numer/denom/1e6
    windows={}
    for step,start,end in re.findall(r"^kn-recount-window step=(\d+) start=(\d+) end=(\d+)$",raw,re.M):
        step,start,end=map(int,(step,start,end))
        if step in windows or end<start:raise RuntimeError("invalid snapshot")
        windows[step]=(start,end)
    if sorted(windows)!=steps:raise RuntimeError("snapshot steps mismatch")
    rows={};ids={}
    for line in raw.splitlines():
        if not line.startswith("kn-recount-row "):continue
        v=list(map(int,line.split()[1:]))
        if len(v)!=11:raise RuntimeError("Recount row ABI mismatch")
        step,role,tid,level,start,end,*counts=v
        key=(step,role,level)
        if key in rows or step not in windows or not 0<=role<=workers or not 0<=level<3:
            raise RuntimeError("unexpected counter row")
        if not windows[step][0]<=start<=end<=windows[step][1] or not tid or any(x<0 for x in counts):
            raise RuntimeError("invalid counter values")
        if ids.setdefault(role,tid)!=tid:raise RuntimeError("thread identity changed")
        rows[key]=(start,end,counts)
    expected={(s,r,l) for s in steps for r in range(workers+1) for l in range(3)}
    if set(rows)!=expected or len(set(ids.values()))!=workers+1 or ids.get(0)!=coord_tid:
        raise RuntimeError("counter/role coverage mismatch")
    blocks=[]
    for a,z in zip(steps,steps[1:]):
        if windows[z][0]<windows[a][1]:raise RuntimeError("overlapping snapshot windows")
        # Work interval excludes both endpoint collection windows. Counters
        # themselves include some collection cost, especially for coordinator.
        work_ms=(windows[z][0]-windows[a][1])*factor
        elapsed_ms=(windows[z][1]-windows[a][1])*factor
        if work_ms<=0:raise RuntimeError("nonpositive decode window")
        block={"start_token":a,"end_token":z,"work_wall_ms":work_ms,"elapsed_wall_ms":elapsed_ms,
               "work_tps":16000/work_ms,"elapsed_tps":16000/elapsed_ms,
               "snapshot_ms":(windows[z][1]-windows[z][0])*factor,"threads":[]}
        for role in range(workers+1):
            t={"role":"coordinator" if role==0 else f"pread-{role-1}","tid":ids[role],"levels":[]}
            for l,name in enumerate(LEVELS):
                x=rows[a,role,l];y=rows[z,role,l];d=[v-u for u,v in zip(x[2],y[2])]
                if any(v<0 for v in d):raise RuntimeError("counter reset or regression")
                ins,cyc,user,system,energy=d;cpu=(user+system)*factor
                t["levels"].append({"level":name,"cpu_ms":cpu,"instructions":ins,"cycles":cyc,
                    "user_ms":user*factor,"system_ms":system*factor,"energy_nj":energy,
                    "ipc":ins/cyc if cyc else None,"cycles_per_cpu_ns":cyc/(cpu*1e6) if cpu else None})
            block["threads"].append(t)
        for group,ts in (("coordinator",block["threads"][:1]),("workers",block["threads"][1:])):
            counts=[sum(t["levels"][l]["cpu_ms"] for t in ts) for l in range(3)]
            total=sum(counts)
            block[group]={"cpu_ms":total,"by_level_ms":dict(zip(LEVELS,counts)),
                "efficiency_share":counts[2]/total if total else None,
                "instructions":sum(c["instructions"] for t in ts for c in t["levels"]),
                "cycles":sum(c["cycles"] for t in ts for c in t["levels"])}
        blocks.append(block)
    if sum(x["coordinator"]["cpu_ms"] for x in blocks)<=0 or sum(x["workers"]["cpu_ms"] for x in blocks)<=0:
        raise RuntimeError("missing active thread CPU accounting")
    return {"levels":list(LEVELS),"roles":ids,"blocks":blocks,
        "snapshot_total_ms":sum((z-a)*factor for a,z in windows.values()),
        "limitations":["registered coordinator and persistent pread pool only; other threads not attributed",
            "16-token decode intervals, not exact individual token placement",
            "sequential snapshots bracket each query; CPU deltas include some observer work",
            "cycle/CPU ns is counter-derived, not a direct clock sensor",
            "zero energy or instruction counter may mean unavailable"]}

def self_test():
    assert all(len(set(a)|set(z)) and sum(a.get(k)!=z.get(k) for k in set(a)|set(z))==1
               for a,z in CASES.values())
    raw=["kn-recount-meta numer=1 denom=1 workers=2 samples=2"]
    for s,start in ((0,100),(16,1000000100)):
        raw.append(f"kn-recount-window step={s} start={start} end={start+10}")
        for r in range(3):
            for l in range(3):
                raw.append(f"kn-recount-row {s} {r} {1000+r} {l} {start} {start+10} {s*1000} {s*2000} {s*1000} 0 0")
    result=parse("\n".join(raw),16,2,1000)
    assert len(result["blocks"])==1 and abs(result["blocks"][0]["workers"]["efficiency_share"]-1/3)<1e-9
    try:parse("\n".join(raw[:-1]),16,2,1000)
    except RuntimeError:pass
    else:raise AssertionError("incomplete sample accepted")
    print("KN_M6_RECOUNT_SELFTEST=PASS (parser only)")

def native_probe(out):
    source=out/"recount-probe.c";exe=out/"recount-probe"
    source.write_text(r'''
#include "kn_recount.h"
static _Atomic int done;
static void *worker(void *arg) {
    (void)arg;
    kn_recount_register_worker(0);
    while(!atomic_load(&done))usleep(1000);
    return NULL;
}
int main(void){
    setenv("DS4_KN_RECOUNT","1",1);kn_r_init();kn_r_probe();
    pthread_t thread;
    if(pthread_create(&thread,NULL,worker,NULL))return 2;
    uint64_t tid=0;
    for(unsigned i=0;i<1000 && !tid;i++){tid=atomic_load(&kn_r_ids[1]);if(!tid)usleep(1000);}
    if(!tid)kn_r_die("probe worker registration");
    kn_r_reply r;kn_r_read(tid,&r);
    atomic_store(&done,1);
    if(pthread_join(thread,NULL))return 3;
    puts("KN_RECOUNT_WORKER_PROBE=PASS");
    return 0;
}
''')
    with (out/"probe-build.log").open("w") as log:
        subprocess.run(["clang","-std=c99","-D_DARWIN_C_SOURCE","-O2","-I",str(HEADER.parent),str(source),"-o",str(exe)],
                       stdout=log,stderr=subprocess.STDOUT,check=True,timeout=60)
    with (out/"probe.log").open("w") as log:
        subprocess.run([str(exe)],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=15)
    raw=(out/"probe.log").read_text()
    if not all(x in raw for x in ("KN_RECOUNT_NATIVE_PROBE=PASS","KN_RECOUNT_WORKER_PROBE=PASS")):
        raise RuntimeError("Recount native preflight failed")

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--self-test",action="store_true");a.add_argument("--previous",type=Path)
    a.add_argument("--out",type=Path);a.add_argument("--pairs",type=int,choices=(2,4,6),default=2)
    a.add_argument("--candidate",choices=tuple(CASES));a.add_argument("--unsampled",action="store_true")
    a.add_argument("--quiet-host",action="store_true");args=a.parse_args()
    if args.self_test:return self_test()
    if not(args.previous and args.out and args.quiet_host):a.error("previous, out, quiet-host required")
    if args.unsampled and args.candidate not in FINALISTS:a.error("unsampled requires a selected QoS candidate")
    if (platform.system(),platform.machine())!=("Darwin","arm64") or subprocess.check_output(["sysctl","-n","hw.model"],text=True).strip()!="Mac18,5":
        a.error("Mac18,5 Apple Silicon required")
    cases=FINALISTS if args.unsampled else CASES
    if args.candidate:cases={args.candidate:cases[args.candidate]}
    _,model,ref=screen.identity(args.previous.resolve())
    out=args.out.resolve()
    with (Path.home()/".korgis-native-baseline.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ("ds4","ds4-server","ds4-bench","ds4-eval","llama-server","llama-cli","powermetrics"):
            if subprocess.run(["pgrep","-x",name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=1:
                raise RuntimeError("busy host: "+name)
        out.mkdir(parents=True,exist_ok=False)
        report={"status":"preflight","previous":str(args.previous.resolve()),"cases":cases,"runs":[],
            "limitations":["exploratory diagnostic build; four workers fixed and explicit QoS",
                "coordinator QoS applied at decode boundary; worker QoS applies to prefill too",
                "no hard affinity; initial QoS is not effective scheduling under all conditions",
                "observer A/B measures overhead; sample results do not prove unsampled performance",
                "no auto-promotion, full-run logits parity or automatic scheduler adaptation"]}
        def save():
            report["aggregate"]=screen.aggregate(report["runs"])
            baseline.write_json(out/"summary.json",report)
        save()
        try:
            self_test();initial=baseline.host();baseline.guard(initial)
            native_probe(out)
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
                r=phase.run_case(out/label,source,model,"D",tokens,canary,initial,extra_env=env)
                phase.check_budget(r,94,701)
                raw=(out/label/"native.log").read_text(errors="replace")
                r.update(name=label,candidate=name,arm_name="candidate" if arm=="B" else "control",
                         pair=pair,index_audit=b.parse_index(raw,r),role_audit=audit(raw,env))
                if RECOUNT in env:
                    r["recount"]=parse(raw,tokens,4,r["role_audit"]["coordinator_tid"])
                    baseline.write_json(out/label/"recount.json",r["recount"])
                elif "kn-recount-meta " in raw:raise RuntimeError("unexpected sample activation")
                if canary:
                    if (r["hashes"],r["frontier_array_hash"],r["decode_delta"])!=(ref["hashes"],ref["frontier_array_hash"],ref["decode_delta"]):
                        raise RuntimeError("bitwise canary mismatch")
                elif r["decode_delta"]!=b.EXPECTED_DELTA or any(r["cache"][0][k]!=v for k,v in b.EXPECTED_PREFILL.items()):
                    raise RuntimeError("cache workload changed")
                report["runs"].append(r);baseline.write_json(out/label/"result.json",r);save()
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
        finally:print("KN_M6_RECOUNT_SUMMARY="+str(out/"summary.json"),flush=True)

if __name__=="__main__":main()
