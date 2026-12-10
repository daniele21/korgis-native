#!/usr/bin/env python3
"""Wave 4A: attribute Metal waits and overlap allocations on validated bitmap baseline."""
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

# Reuse Wave 3B profile counters; preserve every original wait and commit.
# Scope identifies why a drain is requested, not where a pending CB originated.
COUNTERS=r'''
typedef struct {
    char label[128];
    unsigned scope,kind;
    uint64_t calls,completed,wait_ns,gpu_ns,gpu_samples;
} kn_w4_row;
static kn_w4_row kn_w4_rows[128];
static unsigned kn_w4_n;
static _Thread_local unsigned kn_w4_scope,kn_w4_pending;
static uint64_t kn_w4_flush[3],kn_w4_empty_end[3],kn_w4_end[3];
static uint64_t kn_w4_snapshot_calls,kn_w4_snapshot_bytes,kn_w4_snapshot_ns;
static inline uint64_t kn_w4_ns(double ms) {
    return ms>0 ? (uint64_t)(ms*1000000.0) : 0;
}
static void kn_w4_record(const char *label,unsigned kind,int completed,
                          double ms,double gpu_ms,int gpu_valid) {
    if (!label) label="(null)";
    unsigned i;
    for (i=0;i<kn_w4_n;i++) {
        kn_w4_row *r=&kn_w4_rows[i];
        if (r->scope==kn_w4_scope && r->kind==kind && !strcmp(r->label,label)) break;
    }
    if (i==kn_w4_n) {
        if (i>=128 || strlen(label)>=sizeof(kn_w4_rows[i].label)) abort();
        strcpy(kn_w4_rows[i].label,label);
        kn_w4_rows[i].scope=kn_w4_scope;
        kn_w4_rows[i].kind=kind;
        kn_w4_n++;
    }
    kn_w4_row *r=&kn_w4_rows[i];
    r->calls++;
    r->completed+=completed!=0;
    r->wait_ns+=kn_w4_ns(ms);
    if (gpu_valid) { r->gpu_samples++;r->gpu_ns+=kn_w4_ns(gpu_ms); }
}
static void kn_w4_direct_wait(id<MTLCommandBuffer> cb,const char *label) {
    const int completed=cb.status==MTLCommandBufferStatusCompleted;
    const double t0=ds4_gpu_now_ms();
    [cb waitUntilCompleted];
    const double elapsed=ds4_gpu_now_ms()-t0;
    const double start=cb.GPUStartTime,end=cb.GPUEndTime;
    kn_w4_record(label,2,completed,elapsed,(end-start)*1000.0,start>0 && end>=start);
}
static void kn_w4_snapshot_note(uint64_t bytes,double t0) {
    kn_w4_snapshot_calls++;
    kn_w4_snapshot_bytes+=bytes;
    kn_w4_snapshot_ns+=kn_w4_ns(ds4_gpu_now_ms()-t0);
}
static void kn_w4_report(const char *phase) {
    for(unsigned i=0;i<kn_w4_n;i++) {
        kn_w4_row *r=&kn_w4_rows[i];
        fprintf(stderr,"kn-w4a-wait phase=%s scope=%u kind=%u calls=%llu completed=%llu wait_ns=%llu gpu_ns=%llu gpu_samples=%llu label=%s\n",
            phase,r->scope,r->kind,(unsigned long long)r->calls,(unsigned long long)r->completed,
            (unsigned long long)r->wait_ns,(unsigned long long)r->gpu_ns,(unsigned long long)r->gpu_samples,r->label);
    }
    fprintf(stderr,"kn-w4a-meta phase=%s flush_other=%llu flush_router=%llu flush_overlap=%llu end_other=%llu end_router=%llu end_overlap=%llu empty_other=%llu empty_router=%llu empty_overlap=%llu snapshot_calls=%llu snapshot_bytes=%llu snapshot_ns=%llu\n",
        phase,(unsigned long long)kn_w4_flush[0],(unsigned long long)kn_w4_flush[1],(unsigned long long)kn_w4_flush[2],
        (unsigned long long)kn_w4_end[0],(unsigned long long)kn_w4_end[1],(unsigned long long)kn_w4_end[2],
        (unsigned long long)kn_w4_empty_end[0],(unsigned long long)kn_w4_empty_end[1],(unsigned long long)kn_w4_empty_end[2],
        (unsigned long long)kn_w4_snapshot_calls,(unsigned long long)kn_w4_snapshot_bytes,(unsigned long long)kn_w4_snapshot_ns);
}
'''
META=tuple(prefix+"_"+scope for prefix in ("flush","end","empty") for scope in ("other","router","overlap"))+("snapshot_calls","snapshot_bytes","snapshot_ns")
FIELDS=("calls","completed","wait_ns","gpu_ns","gpu_samples")
SCOPES=("other","qwen_router_readback","qwen_overlap")
KINDS=("owned_or_direct_wrapper","pending_drain","raw_wait","shared_event")
def add_counters(source):
    metal=source/"ds4_metal.m"
    s=metal.read_text()
    # Enumerate original raw waits before adding our own helper. The first is
    # already instrumented by Wave 1. Preserve all remaining wait semantics.
    pat=r"\[(cb|old_cb|g_batch_cb) waitUntilCompleted\];"
    hits=list(re.finditer(pat,s))
    if len(hits)!=6: raise RuntimeError("raw wait inventory changed")
    for i,m in reversed(list(enumerate(hits))[1:]):
        s=s[:m.start()]+f'kn_w4_direct_wait({m.group(1)},"raw-site-{i}");'+s[m.end():]
    # The existing forward declaration precedes the wait wrapper.
    anchor="static int ds4_gpu_wait_command_buffer(id<MTLCommandBuffer> cb, const char *label) {"
    s=w.replace_once(s,anchor,COUNTERS+"\n"+anchor)
    s=w.replace_once(s,"    [cb waitUntilCompleted];\n    if (kn_profile) {",
                     "    const int kn_w4_completed=kn_profile && cb.status==MTLCommandBufferStatusCompleted;\n"
                     "    [cb waitUntilCompleted];\n    if (kn_profile) {")
    s=w.replace_once(s,"        kn_wait_ms += ds4_gpu_now_ms() - kn_t0;",
        "        const double kn_w4_elapsed=ds4_gpu_now_ms()-kn_t0;\n"
        "        kn_wait_ms += kn_w4_elapsed;\n"
        "        const double kn_w4_gs=cb.GPUStartTime,kn_w4_ge=cb.GPUEndTime;\n"
        "        kn_w4_record(label,kn_w4_pending?1:0,kn_w4_completed,kn_w4_elapsed,"
        "(kn_w4_ge-kn_w4_gs)*1000.0,kn_w4_gs>0 && kn_w4_ge>=kn_w4_gs);")
    s=w.replace_once(s,"        if (!ds4_gpu_wait_command_buffer(pending, label)) ok = 0;",
        "        const unsigned kn_w4_prev=kn_w4_pending;\n"
        "        kn_w4_pending=1;\n"
        "        if (!ds4_gpu_wait_command_buffer(pending, label)) ok = 0;\n"
        "        kn_w4_pending=kn_w4_prev;")
    # Scope the actual router readback drain. Do not remove the synchronization.
    anchor="    int ok = ds4_gpu_synchronize();\n    if (timing) { sync_ms ="
    s=w.replace_once(s,anchor,
        "    const unsigned kn_w4_saved_scope=kn_w4_scope;\n"
        "    kn_w4_scope=1;\n"
        "    int ok = ds4_gpu_synchronize();\n"
        "    kn_w4_scope=kn_w4_saved_scope;\n    if (timing) { sync_ms =")
    # Only the resident/missing overlap callbacks, not unrelated flush callers.
    for name in ("qwen4_stream_mid_before_read","qwen4_stream_missing_gate_up_ready"):
        start=s.index("static int "+name+"(")
        end=s.index("\n}\n",start)+2
        r=s[start:end]
        r=w.replace_once(r,"    if (ok) ok = ds4_gpu_flush_commands();",
            "    if (ok) {\n"
            "        const unsigned kn_w4_saved=kn_w4_scope;\n"
            "        kn_w4_scope=2;\n"
            "        ok = ds4_gpu_flush_commands();\n"
            "        kn_w4_scope=kn_w4_saved;\n    }")
        # These snapshots were not covered by the Wave 3C six Metal sites.
        r,n=re.subn(r"(?m)^(    )(snapshot\.(?:gate|up|down) = \[g_device newBufferWithLength:addr_bytes options:MTLResourceStorageModeShared\];)$",
            r"\1{ const double kn_w4_t0=ds4_gpu_now_ms();\n\1  \2\n\1  kn_w4_snapshot_note(addr_bytes,kn_w4_t0); }",r)
        if n!=(3 if name=="qwen4_stream_mid_before_read" else 2):
            raise RuntimeError("snapshot allocation inventory changed")
        s=s[:start]+r+s[end:]
    for name,extra in (("ds4_gpu_flush_commands","    kn_w4_flush[kn_w4_scope]++;\n"),
                       ("ds4_gpu_end_commands","    kn_w4_end[kn_w4_scope]++;\n    if (!g_batch_has_work) kn_w4_empty_end[kn_w4_scope]++;\n")):
        start=s.index("int "+name+"(void) {")
        end=s.index("\n}\n",start)+2
        r=s[start:end]
        r=w.replace_once(r,"    ds4_gpu_close_batch_encoder();",extra+"    ds4_gpu_close_batch_encoder();")
        s=s[:start]+r+s[end:]
    # Count existing shared-event wait APIs separately, without changing availability guards.
    pat=r"(?m)^([ \t]*)const BOOL signaled =\s*\[g_selected_readback_event waitUntilSignaledValue:(event_value|value) timeoutMS:60000\];"
    hits=list(re.finditer(pat,s))
    if len(hits)!=3: raise RuntimeError("shared event wait inventory changed")
    for i,m in reversed(list(enumerate(hits))):
        indent=m.group(1)
        new=(indent+"const double kn_w4_event_t0=ds4_gpu_now_ms();\n"+m.group(0)+"\n"+indent+
            f'kn_w4_record("event-site-{i}",3,0,ds4_gpu_now_ms()-kn_w4_event_t0,0,0);')
        s=s[:m.start()]+new+s[m.end():]
    anchor="void ds4_gpu_bench_cache_stats(const char *phase) {"
    s=w.replace_once(s,anchor,anchor+"\n    kn_w4_report(phase);")
    metal.write_text(s)
    return {p.name:baseline.digest(p) for p in (metal,source/"ds4_bench.c")}

def parse(raw,profile):
    phases={"prefill":{},"decode":{}}
    for l in raw.splitlines():
        if not l.startswith("kn-w4a-wait "): continue
        data,label=l.split(" label=",1)
        d=dict(x.split("=",1) for x in data.split()[1:])
        phase_name=d.pop("phase")
        scope,kind=int(d.pop("scope")),int(d.pop("kind"))
        key=f"{SCOPES[scope]}|{KINDS[kind]}|{label}"
        if key in phases[phase_name] or set(d)!=set(FIELDS): raise RuntimeError("wait row schema")
        row={k:int(v) for k,v in d.items()}
        if min(row.values())<0 or max(row["completed"],row["gpu_samples"])>row["calls"]: raise RuntimeError("wait row values")
        phases[phase_name][key]=row
    zero={k:0 for k in FIELDS}
    if not phases["prefill"] or not phases["decode"]: raise RuntimeError("wait attribution missing")
    if set(phases["prefill"])-set(phases["decode"]): raise RuntimeError("wait rows disappeared")
    delta={key:{k:row[k]-phases["prefill"].get(key,zero)[k] for k in FIELDS}
           for key,row in phases["decode"].items()}
    if any(min(r.values())<0 for r in delta.values()): raise RuntimeError("nonmonotonic wait counters")
    wrapper=[r for k,r in delta.items() if k.split("|")[1] in KINDS[:2]]
    if sum(r["calls"] for r in wrapper)!=profile["decode"]["wait_calls"]:
        raise RuntimeError("wait count does not match Wave 1 wrapper")
    if abs(sum(r["wait_ns"] for r in wrapper)/1e6-profile["decode"]["wait_ms"])>1:
        raise RuntimeError("wait time does not match Wave 1 wrapper")
    meta=phase.records(raw,"kn-w4a-meta",META)
    if [r["phase"] for r in meta]!=["prefill","decode"] or any(set(r)!={"phase",*META} for r in meta):
        raise RuntimeError("wait metadata missing")
    md={k:meta[1][k]-meta[0][k] for k in META}
    if min(md.values())<0: raise RuntimeError("nonmonotonic metadata")
    return {"prefill":phases["prefill"],"decode":delta,"meta":md}

def aggregate(runs):
    result={}
    for mode in ("control","diagnostic"):
        rr=[r for r in runs if r["mode"]==mode and not r["diagnostic"]]
        if not rr: continue
        t=[r["decode_wall_tps"] for r in rr]
        row={"n":len(t),"tps":t,"median_tps":statistics.median(t),"min_tps":min(t),"max_tps":max(t)}
        if mode=="diagnostic":
            def group(g):
                keys=sorted({k for r in g for k in r["wait_attribution"]["decode"]})
                med={k:{f:statistics.median(r["wait_attribution"]["decode"].get(k,{}).get(f,0) for r in g)
                        for f in FIELDS} for k in keys}
                return {"n":len(g),"per_site":med,
                        "meta_median":{k:statistics.median(r["wait_attribution"]["meta"][k] for r in g) for k in META}}
            row["all"]=group(rr)
            for label,test in (("slow",lambda r:r["decode_wall_tps"]<15),("fast",lambda r:r["decode_wall_tps"]>=18)):
                g=[r for r in rr if test(r)]
                if g: row[label]=group(g)
        result[mode]=row
    return result

def self_test():
    def row(p,n,ns):
        return f"kn-w4a-wait phase={p} scope=1 kind=1 calls={n} completed={n} wait_ns={ns} gpu_ns=0 gpu_samples=0 label=command batch"
    def meta(p):
        return "kn-w4a-meta phase="+p+" "+" ".join(k+"=0" for k in META)
    raw="\n".join((row("prefill",1,1000),meta("prefill"),row("decode",3,3000),meta("decode")))
    profile={"decode":{"wait_calls":2,"wait_ms":.002}}
    assert parse(raw,profile)["decode"]["qwen_router_readback|pending_drain|command batch"]["calls"]==2
    try: parse(raw,{"decode":{"wait_calls":3,"wait_ms":.002}})
    except RuntimeError: pass
    else: raise AssertionError("bad accounting accepted")
    assert aggregate([])=={}
    print("KN_WAVE4A_SELFTEST=PASS")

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
                "limitations":["diagnostic only; no graph/synchronization semantics changed",
                    "wrapper labels identify drain sites, not necessarily original submission sites",
                    "pending origin distinguished from owned/direct waits; status is sampled immediately before wait",
                    "GPU elapsed and wait elapsed overlap; neither is removable overhead",
                    "direct waits and shared-event waits measured separately from Wave 1 wrapper counts",
                    "snapshot allocations in Qwen overlap callback measured separately, not full process allocator coverage",
                    "uncontrolled OS cache/hardware states; no powermetrics",
                    "single teacher-forced fixture; no production qualification"]}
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
                                 extra_env=w.PROFILE_ENV if arm=="B" else {})
                phase.check_budget(r,94,701)
                raw=(out/name/"native.log").read_text(errors="replace")
                r.update(name=name,mode=mode,pair=pair,index_audit=b.parse_index(raw,r))
                if arm=="B":
                    r["profile"]=w.profile_data(raw,n)
                    r["trace"]=b.parse_trace(raw,r)
                    ref=expected[n]["trace"]
                    if r["trace"]!=ref: raise RuntimeError("Wave 3B eviction trace/scan counts changed")
                    r["wait_attribution"]=parse(raw,r["profile"])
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
            print("KN_WAVE4A_SUMMARY="+str(out/"summary.json"),flush=True)

if __name__=="__main__":
    main()
