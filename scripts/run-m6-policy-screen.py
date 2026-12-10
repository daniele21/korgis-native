#!/usr/bin/env python3
"""Wave 6A: isolated worker/QoS and decode-only Q4_K K512 dispatch policies."""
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
spec=importlib.util.spec_from_file_location("operators",ROOT/"scripts/run-m6-operator-microbench.py")
op=importlib.util.module_from_spec(spec);spec.loader.exec_module(op)
screen=op.g.wave
n,b,w,phase,baseline=screen.n,screen.b,screen.w,screen.phase,screen.baseline
THREADS="DS4_METAL_STREAMING_EXPERT_PREAD_THREADS"
QOS="DS4_KN_PREAD_QOS"
DOWN="DS4_KN_DOWN_POLICY"
WORKERS={"workers2":{THREADS:"2"},"workers4":{THREADS:"4"},"workers6":{THREADS:"6"},
         "workers4-initiated":{THREADS:"4",QOS:"initiated"},
         "workers4-utility":{THREADS:"4",QOS:"utility"}}
POLICIES={"static":{DOWN:"static"},"adaptive":{DOWN:"adaptive"}}

def modify(source,mode):
    p=source/"ds4_metal.m";s=p.read_text()
    if baseline.digest(p)!=n.BITMAP_METAL:raise RuntimeError("bitmap source identity mismatch")
    if mode=="workers":
        # Set QoS only on persistent pool worker threads, never on a caller
        # that executes a serial pread fallback. Report actual initial class.
        s=w.replace_once(s,"static void *ds4_gpu_stream_expert_pread_pool_worker(void *arg) {\n",
            '''static void *ds4_gpu_stream_expert_pread_pool_worker(void *arg) {
    const char *kn_qos=getenv("DS4_KN_PREAD_QOS");
    if (kn_qos) {
        qos_class_t cls=!strcmp(kn_qos,"initiated")?QOS_CLASS_USER_INITIATED:
                        !strcmp(kn_qos,"utility")?QOS_CLASS_UTILITY:QOS_CLASS_UNSPECIFIED;
        if(cls==QOS_CLASS_UNSPECIFIED || pthread_set_qos_class_self_np(cls,0)!=0) {
            fprintf(stderr,"kn-worker QoS configuration failed\\n");abort();
        }
    }
    qos_class_t kn_actual=QOS_CLASS_UNSPECIFIED;
    int kn_relative=0;
    if(pthread_get_qos_class_np(pthread_self(),&kn_actual,&kn_relative)!=0)abort();
    fprintf(stderr,"kn-worker id=%u qos=%u relative=%d\\n",(unsigned)(uintptr_t)arg,
            (unsigned)kn_actual,kn_relative);
''')
        # A failed pool init is not equivalent to an admitted QoS arm.
        s=w.replace_once(s,"    g_stream_expert_pread_pool_initialized = 1;\n    return 1;",
            '''    g_stream_expert_pread_pool_initialized = 1;
    fprintf(stderr,"kn-pool threads=%u\\n",n_threads);
    return 1;''')
    else:
        # Only the actual generic down dispatch changes. Derive NR/NSG from
        # compacted grid.height, and set geometry and function constants
        # together so they cannot disagree. No global specialization override.
        s=w.replace_once(s,
            "            const bool specialize = !q4_mid && !iq2_mid && !q2_down && qwen4_moe_mv_specialize(a->weight_type, a->in_dim);\n            const uint32_t values[] = {a->weight_type, a->shared_type, specialize ? a->in_dim : 0u, specialize ? qwen4_moe_mv_rows(a->weight_type, a->in_dim) : 0u};",
            '''            const char *kn_policy=getenv("DS4_KN_DOWN_POLICY");
            const bool kn_down=kn_policy && kernel==QWEN4_K_MOE_DOWN && addresses &&
                a->n_tokens==1u && a->in_dim==512u && a->out_rows==2048u &&
                a->weight_type==12u && a->shared_type==30u &&
                ds4_gpu_device_name_contains("Apple M6");
            uint32_t kn_nr=0,kn_sg=0;
            if(kn_down){
                if(strcmp(kn_policy,"static") && strcmp(kn_policy,"adaptive"))return 0;
                if(grid.height<1 || grid.height>9)return 0;
                const bool wide=!strcmp(kn_policy,"adaptive") && grid.height>=5;
                kn_nr=wide?4u:2u;kn_sg=wide?8u:4u;
                grid.width=(a->out_rows+kn_nr*kn_sg-1u)/(kn_nr*kn_sg);
                tg=MTLSizeMake(32u*kn_sg,1,1);
            }
            const bool specialize = kn_down || (!q4_mid && !iq2_mid && !q2_down && qwen4_moe_mv_specialize(a->weight_type, a->in_dim));
            const uint32_t values[] = {a->weight_type, a->shared_type, specialize ? a->in_dim : 0u,
                kn_down?kn_nr:(specialize ? qwen4_moe_mv_rows(a->weight_type, a->in_dim) : 0u)};''')
        # Locate end of the MoE pipeline selection, inside the scope of kn_down.
        start=s.index("static int qwen4_dispatch_resident(")
        end=s.index("        } else if (kernel >= QWEN4_K_MOE_MM_MID",start)
        s=s[:end]+'''            if(kn_down){
                if(!pipeline || pipeline.threadExecutionWidth!=32u ||
                   tg.width>pipeline.maxTotalThreadsPerThreadgroup ||
                   pipeline.staticThreadgroupMemoryLength+tg_mem>[g_device maxThreadgroupMemoryLength])return 0;
                static unsigned kn_seen=0;
                unsigned bit=1u<<(unsigned)grid.height;
                if(!(kn_seen&bit)){
                    kn_seen|=bit;
                    fprintf(stderr,"kn-down slots=%lu nr=%u sg=%u dim=%u\\n",
                        (unsigned long)grid.height,kn_nr,kn_sg,values[2]);
                }
            }
'''+s[end:]
    p.write_text(s)
    return {p.name:baseline.digest(p),"ds4_bench.c":baseline.digest(source/"ds4_bench.c")}

def worker_audit(raw,env):
    pools=re.findall(r"^kn-pool threads=(\d+)$",raw,re.M)
    workers=re.findall(r"^kn-worker id=(\d+) qos=(\d+) relative=(-?\d+)$",raw,re.M)
    count=int(env.get(THREADS,"9"))
    if pools!=[str(count)] or len(workers)!=count or {int(x[0]) for x in workers}!=set(range(count)):
        raise RuntimeError("worker pool audit mismatch")
    qos={"initiated":25,"utility":17}.get(env.get(QOS))
    if qos is not None and any(int(x[1])!=qos or int(x[2])!=0 for x in workers):
        raise RuntimeError("worker QoS audit mismatch")
    if "pread pool thread creation failed" in raw or "pread thread creation failed" in raw:
        raise RuntimeError("worker fallback detected")
    return {"pool_threads":count,"initial_qos":sorted({int(x[1]) for x in workers}),
            "relative_priority":sorted({int(x[2]) for x in workers})}

def down_audit(raw,env):
    rows=[tuple(map(int,m)) for m in re.findall(r"^kn-down slots=(\d+) nr=(\d+) sg=(\d+) dim=(\d+)$",raw,re.M)]
    policy=env.get(DOWN)
    if bool(rows)!=bool(policy):raise RuntimeError("down activation mismatch")
    for slots,nr,sg,dim in rows:
        expected=(4,8) if policy=="adaptive" and slots>=5 else (2,4)
        if not 1<=slots<=9 or (nr,sg)!=expected or dim!=512:raise RuntimeError("down geometry mismatch")
    if policy=="adaptive" and {r[1] for r in rows}!={2,4}:raise RuntimeError("adaptive branches not both exercised")
    return [{"slots":a,"nr":b,"sg":c,"dim":d} for a,b,c,d in rows]

def qualify_moe(directory):
    e=json.loads((directory/"summary.json").read_text())
    if e.get("status")!="measurements_complete_review_required" or e.get("mode")!="moe" or e.get("base_sha")!=phase.BASE:
        raise RuntimeError("matching completed isolated MoE evidence required")
    p=directory/"operator.metal"
    if baseline.digest(p)!=e["source_sha256"] or p.read_text()!=op.metal_source("moe"):
        raise RuntimeError("isolated shader identity mismatch")
    checks={(x["mask"],x["variant"]):x["bitwise"] for x in e["checks"] if x["op"]==2}
    results={(x["mask"],x["variant"]):x for x in e["summaries"] if x["op"]==2}
    masks=(1,3,7,15,31,63,127,255,256,257,259,263,271,287,319,383,511)
    for mask in masks:
        for v in {1,3 if mask.bit_count()>=5 else 1}:
            r=results.get((mask,v),{})
            if not checks.get((mask,v)) or len(r.get("ratios",[]))!=4 or r.get("median_speedup",0)<=1:
                raise RuntimeError("selected down candidate lacks isolated evidence")
    return {"source_sha256":e["source_sha256"],"masks":len(masks),"selection":"static NR2/SG4; adaptive >=5 slots NR4/SG8"}

def self_test():
    assert worker_audit("kn-worker id=0 qos=25 relative=0\nkn-worker id=1 qos=25 relative=0\nkn-pool threads=2\n",{THREADS:"2",QOS:"initiated"})["pool_threads"]==2
    assert len(down_audit("kn-down slots=2 nr=2 sg=4 dim=512\nkn-down slots=8 nr=4 sg=8 dim=512\n",{DOWN:"adaptive"}))==2
    for fn,args in ((worker_audit,("",{})),(down_audit,("kn-down slots=8 nr=2 sg=4 dim=512\n",{DOWN:"adaptive"}))):
        try:fn(*args)
        except RuntimeError:pass
        else:raise AssertionError("invalid audit accepted")
    print("KN_M6_POLICY_SELFTEST=PASS")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true");p.add_argument("--mode",choices=("workers","down"))
    p.add_argument("--previous",type=Path);p.add_argument("--microbench",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--pairs",type=int,choices=(2,4,6),default=2);p.add_argument("--candidate")
    p.add_argument("--quiet-host",action="store_true")
    a=p.parse_args()
    if a.self_test:return self_test()
    if not(a.mode and a.previous and a.out and a.quiet_host) or (a.mode=="down" and not a.microbench):
        p.error("mode, previous, out, quiet-host required; down requires microbench")
    if (platform.system(),platform.machine())!=("Darwin","arm64") or subprocess.check_output(["sysctl","-n","hw.model"],text=True).strip()!="Mac18,5":
        p.error("Mac18,5 Apple Silicon required")
    candidates=WORKERS if a.mode=="workers" else POLICIES
    if a.candidate:
        if a.candidate not in candidates:p.error("unknown candidate")
        candidates={a.candidate:candidates[a.candidate]}
    prev=a.previous.resolve();_,model,ref=screen.identity(prev)
    selection=qualify_moe(a.microbench.resolve()) if a.mode=="down" else None
    out=a.out.resolve()
    with (Path.home()/".korgis-native-baseline.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ("ds4","ds4-server","ds4-bench","ds4-eval","llama-server","llama-cli","powermetrics"):
            if subprocess.run(["pgrep","-x",name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=1:
                raise RuntimeError("busy host: "+name)
        out.mkdir(parents=True,exist_ok=False)
        report={"status":"building","mode":a.mode,"previous":str(prev),"selection":selection,"runs":[],
            "candidates":candidates,"limitations":["same isolated build in both arms; default remains unchanged",
                "worker QoS is initial thread class, not fixed core affinity; temporary boosts possible",
                "worker count applies across prefill and decode; down restricted to T1 addressed K512 Q4_K/BF16",
                "canary bitwise; full runs check cache workload, not full logits",
                "no powermetrics during performance runs; regime variability remains uncontrolled",
                "two pairs are exploratory; no automatic promotion"]}
        def save():
            report["aggregate"]=screen.aggregate(report["runs"])
            baseline.write_json(out/"summary.json",report)
        save()
        try:
            self_test();initial=baseline.host();baseline.guard(initial)
            old=b.modify
            def patched(s,indexed,profile):
                old(s,indexed,profile);return modify(s,a.mode)
            try:b.modify=patched;source,report["build"]=b.build(out/"native-build",True,False)
            finally:b.modify=old
            baseline.guard(initial);save()
            for _ in range(5):time.sleep(2);baseline.guard(initial)
            def run(candidate,arm,pair,tokens,canary):
                name=("canary" if canary else f"p{pair:02}")+"-"+candidate+"-"+arm
                env=candidates[candidate] if arm=="B" else {}
                r=phase.run_case(out/name,source,model,"D",tokens,canary,initial,extra_env=env)
                phase.check_budget(r,94,701)
                raw=(out/name/"native.log").read_text(errors="replace")
                r.update(name=name,candidate=candidate,arm_name="candidate" if arm=="B" else "control",
                         pair=pair,index_audit=b.parse_index(raw,r),policy_audit=(worker_audit if a.mode=="workers" else down_audit)(raw,env))
                if canary:
                    if (r["hashes"],r["frontier_array_hash"],r["decode_delta"])!=(ref["hashes"],ref["frontier_array_hash"],ref["decode_delta"]):
                        raise RuntimeError("bitwise canary mismatch")
                elif r["decode_delta"]!=b.EXPECTED_DELTA or any(r["cache"][0][k]!=v for k,v in b.EXPECTED_PREFILL.items()):
                    raise RuntimeError("cache workload changed")
                report["runs"].append(r);baseline.write_json(out/name/"result.json",r);save()
                time.sleep(2);baseline.guard(initial)
            report["status"]="canary";save()
            run(next(iter(candidates)),"A",0,16,True)
            for name in candidates:run(name,"B",0,16,True)
            report["parity"]="bitwise_pass";report["status"]="screening";save()
            orders={name:b.orders(a.pairs,20261210+i) for i,name in enumerate(candidates)}
            report["orders"]=orders
            rng=random.Random(20261210)
            for pair in range(1,a.pairs+1):
                names=list(candidates);rng.shuffle(names)
                for name in names:
                    for arm in orders[name][pair-1]:run(name,arm,pair,256,False)
            report["status"]="measurements_complete_review_required";save()
        except BaseException as e:
            report["status"]="stopped";report["error"]=str(e);save();raise
        finally:print("KN_M6_POLICY_SUMMARY="+str(out/"summary.json"),flush=True)

if __name__=="__main__":main()
