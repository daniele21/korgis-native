#!/usr/bin/env python3
"""Native resource profiler: CPU time, logical expert IO and semantic Metal encoder timing."""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("wave3b",ROOT/"scripts/run-phase-cache-wave3b.py")
b=importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)
w,phase,baseline=b.w,b.phase,b.baseline
BITMAP_BINARY="2fb91bb0b4a3a981aeab98ea84d98ec27ac5621db3f3acc741ffc06bb8c4aee1"
BITMAP_METAL="07bb5757c7e874240ec13c1b2ea22448d3b83c5edcc0ec6cf8ef7f117c4f3c96"
PROFILE_METAL="4b1027a6b2cd0a2ca11b40db6bc29cb06470cb67d90f6da2ffd31426dd9a8254"
PROFILE_BENCH="3e963ce16246729e5cc1af7f61df0b7b19794854f9d44d41443ebcd97f03ca5f"



import csv
from collections import defaultdict
gspec=importlib.util.spec_from_file_location("graphv1",ROOT/"scripts/run-graph-resource-profile.py")
g=importlib.util.module_from_spec(gspec);gspec.loader.exec_module(g)

def add_counters(source):
    g.add_counters(source)
    h=source/"kn_graph_trace.h"
    s=h.read_text()
    s=w.replace_once(s,"    uint64_t start;","    uint64_t start,cpu_start;")
    s=w.replace_once(s,"#define KN_G_SCOPE",'''typedef struct {
    uint32_t pos,rows,layer;
    const char *stage;
} kn_g_ctx;
kn_g_ctx kn_g_context(void);
uint64_t kn_g_cpu_now(void);
void kn_g_io(uint64_t bytes,uint64_t cpu_ns,uint32_t tasks,uint32_t workers);
#define KN_G_SCOPE''')
    h.write_text(s)
    c=source/"ds4.c"
    s=c.read_text()
    s=w.replace_once(s,"    uint64_t start,end;\n    double gpu_start,gpu_end;",
                     "    uint64_t start,end,cpu_ns,logical_bytes;\n    uint32_t tasks,workers;\n    double gpu_start,gpu_end;")
    s=w.replace_once(s,"static _Thread_local kn_g_span kn_g_outer;",'''static _Thread_local kn_g_span kn_g_outer;
uint64_t kn_g_cpu_now(void){
    struct timespec t;
    if(clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t))abort();
    return (uint64_t)t.tv_sec*1000000000ull+t.tv_nsec;
}
kn_g_ctx kn_g_context(void){
    return (kn_g_ctx){kn_g_pos,kn_g_rows,kn_g_layer,kn_g_stage};
}''')
    # Preserve old columns and append measurements. Nested spans include
    # their children. CPU time is not wall time or per-core residency.
    s=w.replace_once(s,'gpu_end_s\\tcompleted\\n");','gpu_end_s\\tcompleted\\tcpu_ns\\tlogical_bytes\\ttasks\\tworkers\\n");')
    s=w.replace_once(s,'%.9f\\t%.9f\\t%d\\n",','%.9f\\t%.9f\\t%d\\t%llu\\t%llu\\t%u\\t%u\\n",')
    s=w.replace_once(s,"e->gpu_start,e->gpu_end,e->completed);","e->gpu_start,e->gpu_end,e->completed,(unsigned long long)e->cpu_ns,(unsigned long long)e->logical_bytes,e->tasks,e->workers);")
    # Keep semantic stage context; operation attribution uses stage, not
    # nested op, unless a specific encoder has a unique stage.
    s=w.replace_once(s,"    span.start=mach_absolute_time();","    span.cpu_start=kn_g_cpu_now();\n    span.start=mach_absolute_time();")
    s=w.replace_once(s,'    kn_g_record("cpu",span->label,span->start,end,0,0,-1);',
        '    const uint64_t cpu=kn_g_cpu_now()-span->cpu_start;\n'
        '    unsigned before=kn_g_n;\n    kn_g_record("cpu",span->label,span->start,end,0,0,-1);\n'
        '    if(kn_g_n>before)kn_g_events[before].cpu_ns=cpu;')
    s=w.replace_once(s,"void kn_g_wait(const char *label,uint64_t start",'''void kn_g_io(uint64_t bytes,uint64_t cpu_ns,uint32_t tasks,uint32_t workers){
    if(!kn_g_stage)return;
    const uint64_t t=mach_absolute_time();unsigned before=kn_g_n;
    kn_g_record("io","expert_pread_batch",t,t,0,0,-1);
    if(kn_g_n>before){
        kn_g_event *e=&kn_g_events[before];e->cpu_ns=cpu_ns;e->logical_bytes=bytes;e->tasks=tasks;e->workers=workers;
    }
}
void kn_g_wait(const char *label,uint64_t start''')
    c.write_text(s)
    m=source/"ds4_metal.m"
    s=m.read_text()
    # Existing DwarfStar timestamp profiler already captures stage-boundary
    # encoder passes. Reuse it in a separate canary, never main timing cohort.
    s=w.replace_once(s,"#define DS4_TIMELINE_NAME_MAX 400",'#include "kn_graph_trace.h"\n#define DS4_TIMELINE_NAME_MAX 400')
    s=w.replace_once(s,"    uintptr_t caller;\n    uint32_t n_dispatch;","    uintptr_t caller;\n    kn_g_ctx context;\n    uint32_t mixed_context;\n    uint32_t n_dispatch;")
    s=w.replace_once(s,"static BOOL g_timeline_encoder_hooked;","static BOOL g_timeline_encoder_hooked;\nstatic __weak id<MTLComputeCommandEncoder> kn_tracked_encoder;")
    s=w.replace_once(s,"static ds4_timeline_rec *ds4_gpu_timeline_current_rec(void) {","static ds4_timeline_rec *ds4_gpu_timeline_current_rec(id encoder) {\n    if (!pthread_main_np() || encoder!=kn_tracked_encoder) return NULL;")
    if s.count("ds4_gpu_timeline_current_rec();")!=3:raise RuntimeError("timeline hook inventory")
    s=s.replace("ds4_gpu_timeline_current_rec();","ds4_gpu_timeline_current_rec(self);")
    anchor="    rec->n_dispatch++;"
    if s.count(anchor)!=2:raise RuntimeError("dispatch hook inventory")
    s=s.replace(anchor,'''    kn_g_ctx ctx=kn_g_context();
    if(ctx.pos!=rec->context.pos || ctx.rows!=rec->context.rows ||
       ctx.layer!=rec->context.layer || ctx.stage!=rec->context.stage)
        rec->mixed_context=1;
    rec->n_dispatch++;''')
    s=w.replace_once(s,"    rec->caller = caller;\n    ds4_gpu_timeline_hook_encoder(enc);",
        "    rec->caller = caller;\n    rec->context=kn_g_context();\n    kn_tracked_encoder=enc;\n    ds4_gpu_timeline_hook_encoder(enc);")
    s=w.replace_once(s,"    rec->caller = (uintptr_t)__builtin_return_address(0);\n    rec->n_dispatch = n_ops;",
        "    rec->caller = (uintptr_t)__builtin_return_address(0);\n    rec->context=kn_g_context();\n    rec->n_dispatch = n_ops;")
    s=w.replace_once(s,"        if (end) prev_end = end;",
        '''        fprintf(g_timeline_file,"K %llu %u %u %u %u %u %s\\n",
            (unsigned long long)b->seq,i,r->context.pos,r->context.rows,r->context.layer,
            r->mixed_context,r->context.stage?r->context.stage:"unattributed");
        if (end) prev_end = end;''')
    # Task-owned storage, written by exactly the worker handling that task.
    # Parent reads only after join/pool completion; no cross-thread event log.
    s=w.replace_once(s,"    int ok;\n} ds4_gpu_stream_expert_pread_task;","    int ok;\n    uint64_t kn_cpu_ns;\n} ds4_gpu_stream_expert_pread_task;")
    pat=r"(?m)^([ \t]*)task->ok = ds4_gpu_stream_expert_pread_into\(task->offset,\n\s+task->len,\n\s+task->dst,\n\s+&task->read_bytes,\n\s+&task->ms\);"
    hits=list(re.finditer(pat,s))
    if len(hits)!=2:raise RuntimeError("pread worker inventory")
    for x in reversed(hits):
        i=x.group(1)
        s=s[:x.start()]+i+"uint64_t kn_cpu0=kn_g_cpu_now();\n"+x.group(0)+"\n"+i+"task->kn_cpu_ns=kn_g_cpu_now()-kn_cpu0;"+s[x.end():]
    s=w.replace_once(s,"    if (total_bytes) *total_bytes = bytes;\n    if (wall_ms) *wall_ms = dt;",
        "    uint64_t kn_worker_cpu=0;\n    for(uint32_t i=0;i<n_tasks;i++)kn_worker_cpu+=tasks[i].kn_cpu_ns;\n"
        "    kn_g_io(bytes,kn_worker_cpu,n_tasks,n_workers);\n"
        "    if (total_bytes) *total_bytes = bytes;\n    if (wall_ms) *wall_ms = dt;")
    m.write_text(s)
    return {p.name:baseline.digest(p) for p in (c,m,h,source/"ds4_bench.c")}

def parse(path,profile,n):
    r=g.parse(path,profile,n)
    with path.open() as f:
        schema=f.readline()
        rows=list(csv.DictReader(f,delimiter="\t"))
    result=defaultdict(lambda:{"calls":0,"cpu_ns":0,"logical_bytes":0,"tasks":0})
    for x in rows:
        if int(x["pos"])<512 or int(x["rows"])!=1:continue
        if x["kind"] not in ("cpu","io"):continue
        key=x["kind"]+"|"+x["stage"]+"|"+x["label"]
        d=result[key];d["calls"]+=1
        for k in ("cpu_ns","logical_bytes","tasks"):
            v=int(x[k])
            if v<0:raise RuntimeError("negative resource counter")
            d[k]+=v
    io=result.get("io|moe|expert_pread_batch")
    if not io:raise RuntimeError("no pread batch resource events")
    r["pread_coverage"]={"observed_batches":io["calls"],"profile_load_calls":profile["decode"]["load_calls"],
        "observed_logical_bytes":io["logical_bytes"],
        "expected_full_decode_bytes":b.EXPECTED_DELTA["pread_bytes"] if n==256 else None}
    r["pread_coverage"]["full_decode_bytes_match"]=(io["logical_bytes"]==b.EXPECTED_DELTA["pread_bytes"]) if n==256 else None
    r["resources"]=dict(result)
    return r

def parse_encoders(path):
    batches={};enc={};ctx={}
    for line in path.read_text().splitlines():
        p=line.split()
        if not p or p[0]=="#":continue
        if p[0]=="B":
            if int(p[1]) in batches:raise RuntimeError("duplicate batch")
            batches[int(p[1])]=(int(p[2]),float(p[3]),float(p[4]))
        elif p[0]=="E":
            key=(int(p[1]),int(p[2]))
            if key in enc:raise RuntimeError("duplicate encoder")
            enc[key]=(int(p[3]),int(p[4]),int(p[8]),p[-1])
        elif p[0]=="K":
            key=(int(p[1]),int(p[2]))
            if key in ctx:raise RuntimeError("duplicate encoder context")
            ctx[key]=(int(p[3]),int(p[4]),int(p[5]),int(p[6]),p[7])
    expected={(seq,i) for seq,(n,_,__) in batches.items() for i in range(n)}
    if not enc or set(enc)!=expected or set(ctx)!=expected:
        raise RuntimeError("incomplete encoder log")
    out=defaultdict(lambda:{"passes":0,"dispatches":0,"raw_duration_ns":0})
    invalid=0;unknown=0;mixed=0;covered=set()
    for key,(a,z,dispatch,kernel) in enc.items():
        pos,rows,layer,ismixed,stage=ctx[key]
        if pos<512 or rows!=1:continue
        if a==0 or z<a or z==2**64-1:invalid+=1;continue
        if ismixed:mixed+=1;stage="mixed"
        if kernel=="?":unknown+=1
        covered.add(pos)
        d=out[stage+"|"+kernel];d["passes"]+=1;d["dispatches"]+=dispatch;d["raw_duration_ns"]+=z-a
    if not out or not covered:raise RuntimeError("no valid decode encoder timestamps")
    return {"batches":len(batches),"encoders":len(enc),"decode_positions":sorted(covered),
            "invalid_decode_timestamps":invalid,"unknown_kernel_passes":unknown,"mixed_context_passes":mixed,
            "per_stage_kernel":dict(out),
            "limitations":["separate instrumented pass boundaries; not native unprofiled timing",
                "raw counter duration interpreted as ns by upstream profiler; no absolute clock alignment claimed",
                "encoder groups may contain several dispatches; not individual kernel timings",
                "coverage limited to upstream batch encoder path; no occupancy/DRAM counters"]}

def aggregate(runs):
    out=g.aggregate(runs)
    rr=[r for r in runs if r["mode"]=="diagnostic" and not r["diagnostic"]]
    if rr:
        keys=sorted({k for r in rr for k in r["graph_trace"]["resources"]})
        out["diagnostic"]["resource_medians"]={k:{f:statistics.median(r["graph_trace"]["resources"].get(k,{}).get(f,0) for r in rr)
            for f in ("calls","cpu_ns","logical_bytes","tasks")} for k in keys}
    return out

def self_test():
    import tempfile
    assert aggregate([])=={}
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/"encoders.log"
        p.write_text("B 1 1 1000 3000\nE 1 0 1100 2100 1.0 0.0 0x123 2 1x1x1 32x1x1 test_kernel\nK 1 0 512 1 0 0 moe\n")
        q=parse_encoders(p)
        assert q["per_stage_kernel"]["moe|test_kernel"]=={"passes":1,"dispatches":2,"raw_duration_ns":1000}
        p.write_text("B 1 1 1000 3000\n")
        try:parse_encoders(p)
        except RuntimeError:pass
        else:raise AssertionError("incomplete trace accepted")
    print("KN_NATIVE_RESOURCE_SELFTEST=PASS (Python parser smoke test; native compile and parity required)")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--previous",type=Path,help="completed Wave 3B result directory")
    p.add_argument("--out",type=Path)
    p.add_argument("--pairs",type=int,default=4)
    p.add_argument("--seed",type=int,default=20261210)
    p.add_argument("--quiet-host",action="store_true")
    a=p.parse_args()
    if a.self_test: return self_test()
    if not(a.previous and a.out and a.quiet_host) or a.pairs not in (2,4,6,8):
        p.error("previous, out, quiet-host and even pair count 2/4/6/8 required")
    if (platform.system(),platform.machine())!=("Darwin","arm64"): p.error("Apple Silicon required")
    prev=a.previous.resolve()
    prior=json.loads((prev/"summary.json").read_text())
    if prior.get("status")!="measurements_complete_review_required" or prior.get("parity")!="bitwise_pass":
        raise RuntimeError("previous must be completed Wave 3B report")
    source=prev/"original-B/source"
    original=json.loads((Path(prior["previous"])/"summary.json").read_text())
    model=Path(original["model_path"]).resolve()
    if (prior.get("original_binary_sha256")!=w.EXPECTED_BINARY or
        prior["builds"]["original-B"]["binary_sha256"]!=BITMAP_BINARY or
        baseline.digest(source/"ds4-bench")!=BITMAP_BINARY or
        baseline.digest(source/"ds4_metal.m")!=BITMAP_METAL or
        baseline.digest(source/"speed-bench/promessi_sposi.txt")!=w.EXPECTED_FIXTURE or
        original.get("base_sha")!=phase.BASE or original.get("patch_sha256")!=w.EXPECTED_PATCH or
        original.get("effective_experts")!={"low":94,"high":701} or
        baseline.digest(phase.PATCH)!=w.EXPECTED_PATCH or
        not model.is_file() or model.stat().st_size!=baseline.MODEL_BYTES):
        raise RuntimeError("Wave 3B bitmap baseline identity mismatch")
    expected={r["tokens"]:r for r in prior["runs"] if r["mode"]=="profile" and r["index_arm"]=="B"}
    canary=next(r for r in prior["runs"] if r["diagnostic"] and r["mode"]=="original" and r["index_arm"]=="B")
    out=a.out.resolve()
    with (Path.home()/".korgis-native-baseline.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ("ds4","ds4-server","ds4-bench","ds4-eval","llama-server","llama-cli","powermetrics"):
            if subprocess.run(["pgrep","-x",name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=1:
                raise RuntimeError("busy host: "+name)
        out.mkdir(parents=True,exist_ok=False)
        orders=b.orders(a.pairs,a.seed)
        report={"status":"building","previous":str(prev),"runs":[],"orders":orders,
                "control_binary_sha256":BITMAP_BINARY,"model_hash_reverified":False,
                "limitations":["diagnostic build only; no new GPU waits or graph dependencies",
                    "CPU stage wall spans include encoding and blocking; not GPU kernel execution",
                    "Metal wait intervals contain GPUStartTime/GPUEndTime for the waited buffer, not necessarily the current stage",
                    "nested spans overlap; no summation as exclusive critical-path time",
                    "GPU times in host mach seconds; raw timestamps and bracketed epoch anchors retained; no per-kernel attribution",
                    "signposts available for Instruments when collected; per-stage hardware saturation not yet measured",
                    "CPU clock measures current host thread, worker CPU separately; encoder canary alters pass boundaries; no physical saturation; fixed fixture"]}
        def save():
            report["aggregate"]=aggregate(report["runs"])
            baseline.write_json(out/"summary.json",report)
        save()
        try:
            self_test()
            original_modify=b.modify
            def modified(s,indexed,profile):
                hashes=original_modify(s,indexed,profile)
                if hashes!={"ds4_metal.m":PROFILE_METAL,"ds4_bench.c":PROFILE_BENCH}:
                    raise RuntimeError("Wave 3B profile source identity mismatch")
                return add_counters(s)
            try:
                b.modify=modified
                diagnostic,report["build"]=b.build(out/"diagnostic-build",True,True)
            finally: b.modify=original_modify
            save()
            initial=baseline.host()
            for _ in range(5): time.sleep(2);baseline.guard(initial)
            report["initial_host"]=initial
            def run(arm,pair,n,is_canary,encoder=False):
                mode="control" if arm=="A" else "diagnostic"
                name="encoder-canary" if encoder else f"{'canary' if is_canary else f'p{pair:02}'}-{mode}"
                r=phase.run_case(out/name,source if arm=="A" else diagnostic,model,"D",n,is_canary,initial,
                                 extra_env=({**w.PROFILE_ENV,"KN_GRAPH_TRACE":str(out/name/"graph-trace.tsv"),**({"DS4_METAL_ENCODER_TIMELINE":str(out/name/"encoders.log")} if encoder else {})} if arm=="B" else {}))
                phase.check_budget(r,94,701)
                raw=(out/name/"native.log").read_text(errors="replace")
                r.update(name=name,mode=mode,pair=pair,index_audit=b.parse_index(raw,r))
                if arm=="B":
                    r["profile"]=w.profile_data(raw,n)
                    r["trace"]=b.parse_trace(raw,r)
                    ref=expected[n]["trace"]
                    if r["trace"]!=ref: raise RuntimeError("Wave 3B eviction trace/scan counts changed")
                    r["graph_trace"]=parse(out/name/"graph-trace.tsv",r["profile"],n)
                    if encoder: r["encoder_trace"]=parse_encoders(out/name/"encoders.log")
                if is_canary:
                    if (r["hashes"],r["frontier_array_hash"])!=(canary["hashes"],canary["frontier_array_hash"]):
                        raise RuntimeError("bitwise parity mismatch")
                elif r["decode_delta"]!=b.EXPECTED_DELTA or any(r["cache"][0][k]!=v for k,v in b.EXPECTED_PREFILL.items()):
                    raise RuntimeError("cache workload changed")
                report["runs"].append(r)
                baseline.write_json(out/name/"result.json",r)
                save()
                time.sleep(2);baseline.guard(initial)
            report["status"]="canary";save()
            for arm in "AB": run(arm,0,16,True)
            report["parity"]="bitwise_pass";report["status"]="screening";save()
            for pair,order in enumerate(orders,1):
                for arm in order: run(arm,pair,256,False)
            report["native_screening"]="measurements_complete_review_required"
            report["status"]="encoder_diagnostic";save()
            run("B",0,16,True,encoder=True)
            report["encoder_screening"]="bitwise_pass"
            report["status"]="measurements_complete_review_required";save()
        except BaseException as e:
            report["status"]="stopped";report["error"]=str(e);save();raise
        finally:
            print("KN_NATIVE_RESOURCE_SUMMARY="+str(out/"summary.json"),flush=True)

if __name__=="__main__":
    main()
