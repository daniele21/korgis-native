#!/usr/bin/env python3
"""Wave 4C v1: semantic CPU spans, Metal wait timeline, Instruments signposts."""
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
HEADER=r'''
#ifndef KN_GRAPH_TRACE_H
#define KN_GRAPH_TRACE_H
#include <stdint.h>
#include <os/log.h>
#include <os/signpost.h>
typedef struct {
    uint64_t start;
    os_signpost_id_t signpost;
    const char *label;
    int signposted;
} kn_g_span;
kn_g_span kn_g_sub_begin(const char *label);
void kn_g_sub_end(kn_g_span *span);
void kn_g_wait(const char *label, uint64_t start, uint64_t end,
               double gpu_start,double gpu_end,int completed);
#define KN_G_SCOPE(name) kn_g_span kn_g_local __attribute__((cleanup(kn_g_sub_end)))=kn_g_sub_begin(name)
#endif
'''
CORE=r'''
#include "kn_graph_trace.h"
#include <mach/mach_time.h>
#include <time.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#define KN_G_CAP 262144u
typedef struct {
    uint64_t start,end;
    double gpu_start,gpu_end;
    uint32_t pos,rows,layer;
    int completed;
    const char *kind,*stage;
    char label[128];
} kn_g_event;
static kn_g_event kn_g_events[KN_G_CAP];
static unsigned kn_g_n,kn_g_dropped;
static int kn_g_init;
static const char *kn_g_path;
static os_log_t kn_g_log;
static uint64_t kn_g_anchor_tick,kn_g_anchor_epoch_ns,kn_g_anchor_error_ticks;
static void kn_g_anchor(uint64_t *tick,uint64_t *epoch,uint64_t *error){
    struct timespec t;
    uint64_t a=mach_absolute_time();
    if(clock_gettime(CLOCK_REALTIME,&t))abort();
    uint64_t b=mach_absolute_time();
    *tick=a+(b-a)/2;*epoch=(uint64_t)t.tv_sec*1000000000ull+t.tv_nsec;*error=b-a;
}
static _Thread_local uint32_t kn_g_pos,kn_g_rows,kn_g_layer;
static _Thread_local const char *kn_g_stage;
static _Thread_local kn_g_span kn_g_outer;
static void kn_g_dump(void) {
    FILE *f=fopen(kn_g_path,"w");
    if(!f)abort();
    mach_timebase_info_data_t tb;
    if(mach_timebase_info(&tb)!=KERN_SUCCESS)abort();
    uint64_t end_tick,end_epoch,end_error;
    kn_g_anchor(&end_tick,&end_epoch,&end_error);
    fprintf(f,"#schema=korgis.graph.v1 numer=%u denom=%u dropped=%u events=%u anchor_tick=%llu anchor_epoch_ns=%llu anchor_error_ticks=%llu end_tick=%llu end_epoch_ns=%llu end_error_ticks=%llu\n",tb.numer,tb.denom,kn_g_dropped,kn_g_n,(unsigned long long)kn_g_anchor_tick,(unsigned long long)kn_g_anchor_epoch_ns,(unsigned long long)kn_g_anchor_error_ticks,(unsigned long long)end_tick,(unsigned long long)end_epoch,(unsigned long long)end_error);
    fprintf(f,"kind\tpos\trows\tlayer\tstage\tlabel\tstart_tick\tend_tick\tgpu_start_s\tgpu_end_s\tcompleted\n");
    for(unsigned i=0;i<kn_g_n;i++){
        kn_g_event *e=&kn_g_events[i];
        fprintf(f,"%s\t%u\t%u\t%u\t%s\t%s\t%llu\t%llu\t%.9f\t%.9f\t%d\n",
            e->kind,e->pos,e->rows,e->layer,e->stage,e->label,
            (unsigned long long)e->start,(unsigned long long)e->end,
            e->gpu_start,e->gpu_end,e->completed);
    }
    if(fclose(f))abort();
}
static int kn_g_enabled(void) {
    if(!kn_g_init){
        kn_g_init=1;
        kn_g_path=getenv("KN_GRAPH_TRACE");
        if(kn_g_path){kn_g_anchor(&kn_g_anchor_tick,&kn_g_anchor_epoch_ns,&kn_g_anchor_error_ticks);kn_g_log=os_log_create("org.korgis.native","graph");if(atexit(kn_g_dump))abort();}
    }
    return kn_g_path!=NULL;
}
static void kn_g_record(const char *kind,const char *label,uint64_t start,uint64_t end,
                        double gs,double ge,int completed){
    if(!kn_g_stage || !start)return;
    if(kn_g_n>=KN_G_CAP){kn_g_dropped++;return;}
    kn_g_event *e=&kn_g_events[kn_g_n++];
    *e=(kn_g_event){.start=start,.end=end,.gpu_start=gs,.gpu_end=ge,.pos=kn_g_pos,
        .rows=kn_g_rows,.layer=kn_g_layer,.completed=completed,.kind=kind,.stage=kn_g_stage};
    snprintf(e->label,sizeof(e->label),"%s",label?label:"unknown");
    for(char *p=e->label;*p;p++)if(*p=='\t'||*p=='\n'||*p=='\r')*p=' ';
}
kn_g_span kn_g_sub_begin(const char *label){
    kn_g_span span={0};
    if(!kn_g_stage)return span;
    span.label=label;
    span.signposted=os_signpost_enabled(kn_g_log);
    if(span.signposted){
        span.signpost=os_signpost_id_generate(kn_g_log);
        os_signpost_interval_begin(kn_g_log,span.signpost,"Graph stage",
          "pos=%u rows=%u layer=%u stage=%{public}s op=%{public}s",
          kn_g_pos,kn_g_rows,kn_g_layer,kn_g_stage,label);
    }
    span.start=mach_absolute_time();
    return span;
}
void kn_g_sub_end(kn_g_span *span){
    if(!span->start)return;
    uint64_t end=mach_absolute_time();
    kn_g_record("cpu",span->label,span->start,end,0,0,-1);
    if(span->signposted)os_signpost_interval_end(kn_g_log,span->signpost,"Graph stage");
    span->start=0;
}
static void kn_g_end(void){
    if(kn_g_stage){kn_g_sub_end(&kn_g_outer);kn_g_stage=NULL;}
}
static void kn_g_begin(uint32_t pos,uint32_t rows,uint32_t layer,const char *stage){
    if(!kn_g_enabled())return;
    if(kn_g_stage)abort();
    kn_g_pos=pos;kn_g_rows=rows;kn_g_layer=layer;kn_g_stage=stage;
    kn_g_outer=kn_g_sub_begin(stage);
}
void kn_g_wait(const char *label,uint64_t start,uint64_t end,double gs,double ge,int completed){
    kn_g_record("wait",label,start,end,gs,ge,completed);
}
'''
def edit_region(s,start,end,fn):
    i=s.index(start);j=s.index(end,i+len(start))
    return s[:i]+fn(s[i:j])+s[j:]

def add_counters(source):
    (source/"kn_graph_trace.h").write_text(HEADER)
    core=source/"ds4.c"
    s=core.read_text()
    anchor="static bool qwen4_graph_moe_impl("
    s=w.replace_once(s,anchor,CORE+"\n"+anchor)
    def moe(r):
        r=w.replace_once(r,"    bool ok = qwen4_gemv(g->router,",
            '    kn_g_span kn_router=kn_g_sub_begin("router_encode");\n    bool ok = qwen4_gemv(g->router,')
        r=w.replace_once(r,"    ds4_gpu_tensor **fields[] = {",
            "    kn_g_sub_end(&kn_router);\n    ds4_gpu_tensor **fields[] = {")
        r=w.replace_once(r,"        ok = ok && ds4_gpu_qwen4_moe_reduce_tensor(",
            '        kn_g_span kn_reduce=kn_g_sub_begin("combine_encode");\n        ok = ok && ds4_gpu_qwen4_moe_reduce_tensor(')
        return w.replace_once(r,"        goto done;\n    }\n#endif",
            "        kn_g_sub_end(&kn_reduce);\n        goto done;\n    }\n#endif")
    s=edit_region(s,anchor,"static bool qwen4_graph_moe(",moe)
    def graph(r):
        r=w.replace_once(r,"    if (!inputs_staged && (!qwen4_graph_stage_embeddings(",
            '    kn_g_begin(pos0,T,UINT32_MAX,"input_stage");\n    if (!inputs_staged && (!qwen4_graph_stage_embeddings(')
        r=w.replace_once(r,"(!ple_overlap && !qwen4_graph_stage_ple(g, m, tokens, T, NULL)))) return false;",
            "(!ple_overlap && !qwen4_graph_stage_ple(g, m, tokens, T, NULL)))) {kn_g_end();return false;}\n    kn_g_end();")
        r=w.replace_once(r,"        const ds4_layer_weights *l = &w->layer[il];",
            '        const ds4_layer_weights *l = &w->layer[il];\n        kn_g_begin(pos0,T,il,"ple");')
        for idx,name in (("0","hc_attention"),("1","attention"),("ds4_qwen4_layer_is_linear(il) ? 2 : 3","hc_ffn"),("4","moe")):
            stage='ds4_qwen4_layer_is_linear(il)?"gdn":"attention"' if name=="attention" else '"'+name+'"'
            a="        QWEN4_PROF("+idx+");"
            r=w.replace_once(r,a,"        kn_g_end();\n"+a+"\n        kn_g_begin(pos0,T,il,"+stage+");")
        r=w.replace_once(r,"        QWEN4_PROF(5);","        kn_g_end();\n        QWEN4_PROF(5);")
        r=w.replace_once(r,"        if (ok && flush_layer &&",
            '        kn_g_begin(pos0,T,il,"layer_flush");\n        if (ok && flush_layer &&')
        r=w.replace_once(r,"            ok = ds4_gpu_flush_commands() != 0;\n    }\n    if (prof_on)",
            "            ok = ds4_gpu_flush_commands() != 0;\n        kn_g_end();\n    }\n    if (prof_on)")
        r=w.replace_once(r,"    if (ok && logits_out && all_rows) {",
            '    kn_g_begin(pos0,T,UINT32_MAX,"output_encode");\n    if (ok && logits_out && all_rows) {')
        r=w.replace_once(r,"    if (!ds4_gpu_end_commands()) ok = false;",
            '    kn_g_end();\n    kn_g_begin(pos0,T,UINT32_MAX,"output_drain");\n    if (!ds4_gpu_end_commands()) ok = false;\n    kn_g_end();')
        r=w.replace_once(r,"    if (ok && logits_out) {\n        const uint64_t rows",
            '    kn_g_begin(pos0,T,UINT32_MAX,"logits_read");\n    if (ok && logits_out) {\n        const uint64_t rows')
        return w.replace_once(r,"    if (timing) {\n        static double acc[4];",
            "    kn_g_end();\n    if (timing) {\n        static double acc[4];")
    s=edit_region(s,"static bool qwen4_graph_forward_tokens_impl(","static bool qwen4_graph_forward_tokens(",graph)
    core.write_text(s)
    metal=source/"ds4_metal.m"
    s=metal.read_text()
    anchor="static int ds4_gpu_wait_command_buffer(id<MTLCommandBuffer> cb, const char *label) {"
    s=w.replace_once(s,anchor,'#include "kn_graph_trace.h"\n#include <mach/mach_time.h>\n'+anchor)
    s=w.replace_once(s,"    [cb waitUntilCompleted];\n    if (kn_profile) {",
        "    const int kn_g_completed=cb.status==MTLCommandBufferStatusCompleted;\n"
        "    const uint64_t kn_g_start=mach_absolute_time();\n"
        "    [cb waitUntilCompleted];\n"
        "    const uint64_t kn_g_finish=mach_absolute_time();\n"
        "    if (kn_profile) {")
    s=w.replace_once(s,"        kn_wait_ms += ds4_gpu_now_ms() - kn_t0;",
        "        kn_wait_ms += ds4_gpu_now_ms() - kn_t0;\n"
        "        kn_g_wait(label,kn_g_start,kn_g_finish,cb.GPUStartTime,cb.GPUEndTime,kn_g_completed);")
    # Scoped host wall time; these spans are nested, not exclusive.
    for name in ("ds4_gpu_qwen4_moe_stream_tensor","qwen4_stream_mid_before_read",
                 "qwen4_stream_missing_gate_up_ready","ds4_gpu_stream_expert_cache_prepare_selected_batch",
                 "ds4_gpu_stream_expert_pread_tasks","ds4_gpu_stream_expert_cache_wait_inflight",
                 "ds4_gpu_synchronize"):
        pat=r"(?m)^(?:static )?int "+name+r"\([^;]*?\)\s*\{"
        hits=list(re.finditer(pat,s))
        if len(hits)!=1:raise RuntimeError("scope anchor: "+name)
        i=hits[0].end()
        s=s[:i]+'\n    KN_G_SCOPE("'+name+'");'+s[i:]
    metal.write_text(s)
    return {p.name:baseline.digest(p) for p in (core,metal,source/"ds4_bench.c",source/"kn_graph_trace.h")}

def parse(path,profile,n):
    with path.open() as f:
        schema=dict(x.split("=",1) for x in f.readline().strip()[1:].split())
        if schema["schema"]!="korgis.graph.v1" or int(schema["dropped"]):raise RuntimeError("trace overflow/schema")
        factor=int(schema["numer"])/int(schema["denom"])/1e6
        rows=list(csv.DictReader(f,delimiter="\t"))
    if len(rows)!=int(schema["events"]) or not rows:raise RuntimeError("trace size mismatch")
    stats={}
    positions=set()
    wait_count=0
    by_position={}
    for r in rows:
        a,b=int(r["start_tick"]),int(r["end_tick"])
        if b<a:raise RuntimeError("invalid span")
        pos=int(r["pos"]);nr=int(r["rows"]);layer=int(r["layer"])
        if pos<512 or nr!=1:continue
        positions.add(pos)
        if r["kind"]=="wait":wait_count+=1
        key=r["kind"]+"|"+r["stage"]+"|"+r["label"]
        d=stats.setdefault(key,{"calls":0,"wall_ms":0,"max_ms":0})
        dt=(b-a)*factor
        d["calls"]+=1;d["wall_ms"]+=dt;d["max_ms"]=max(d["max_ms"],dt)
        if r["kind"]=="cpu" and r["label"]==r["stage"] and layer!=4294967295:
            by_position.setdefault(pos,set()).add((layer,r["stage"]))
    if len(positions)!=n:raise RuntimeError("decode position coverage: "+str(len(positions)))
    if not 0<wait_count<=profile["decode"]["wait_calls"]:raise RuntimeError("wait coverage invalid")
    return {"schema":schema,"path":str(path),"events":len(rows),"decode_positions":len(positions),
            "wait_count":wait_count,"wrapper_wait_count":profile["decode"]["wait_calls"],
            "wait_coverage":wait_count/profile["decode"]["wait_calls"],
            "layer_stage_counts":{str(p):len(v) for p,v in sorted(by_position.items())},
            "spans":stats}

def aggregate(runs):
    out={}
    for mode in ("control","diagnostic"):
        rr=[r for r in runs if r["mode"]==mode and not r["diagnostic"]]
        if not rr:continue
        t=[r["decode_wall_tps"] for r in rr]
        row={"n":len(t),"tps":t,"median_tps":statistics.median(t),"min_tps":min(t),"max_tps":max(t)}
        if mode=="diagnostic":
            keys=sorted({k for r in rr for k in r["graph_trace"]["spans"]})
            row["spans_median"]={k:{f:statistics.median(r["graph_trace"]["spans"].get(k,{}).get(f,0) for r in rr)
                                    for f in ("calls","wall_ms","max_ms")} for k in keys}
            row["wait_coverage"]=[r["graph_trace"]["wait_coverage"] for r in rr]
        out[mode]=row
    return out

def self_test():
    assert aggregate([])=={}
    print("KN_GRAPH_TRACE_SELFTEST=PASS (Python smoke test; native compilation required)")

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
                    "fixed fixture; teacher-forced; no production qualification"]}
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
            def run(arm,pair,n,is_canary):
                mode="control" if arm=="A" else "diagnostic"
                name=f"{'canary' if is_canary else f'p{pair:02}'}-{mode}"
                r=phase.run_case(out/name,source if arm=="A" else diagnostic,model,"D",n,is_canary,initial,
                                 extra_env=({**w.PROFILE_ENV,"KN_GRAPH_TRACE":str(out/name/"graph-trace.tsv")} if arm=="B" else {}))
                phase.check_budget(r,94,701)
                raw=(out/name/"native.log").read_text(errors="replace")
                r.update(name=name,mode=mode,pair=pair,index_audit=b.parse_index(raw,r))
                if arm=="B":
                    r["profile"]=w.profile_data(raw,n)
                    r["trace"]=b.parse_trace(raw,r)
                    ref=expected[n]["trace"]
                    if r["trace"]!=ref: raise RuntimeError("Wave 3B eviction trace/scan counts changed")
                    r["graph_trace"]=parse(out/name/"graph-trace.tsv",r["profile"],n)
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
            report["status"]="measurements_complete_review_required";save()
        except BaseException as e:
            report["status"]="stopped";report["error"]=str(e);save();raise
        finally:
            print("KN_GRAPH_TRACE_SUMMARY="+str(out/"summary.json"),flush=True)

if __name__=="__main__":
    main()
