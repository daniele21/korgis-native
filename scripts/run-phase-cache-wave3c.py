#!/usr/bin/env python3
"""Wave 3C discovery: measure explicit expert allocations on validated bitmap baseline."""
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
SITES=("explicit","slab","compact_addr","selected_id","expert_addr","validator","batch_ids","batch_tasks")
FUNCTIONS=("ds4_gpu_stream_expert_alloc_buffer","ds4_gpu_stream_expert_alloc_slab_buffer",
           "ds4_gpu_stream_compact_addr_ensure_buffers","ds4_gpu_stream_selected_ids_prepare",
           "ds4_gpu_stream_expert_cache_ensure_addr_buffers","ds4_gpu_stream_expert_validate_status_buffer")
DETAILS={
    "buffer_allocs":"g_stream_expert_cache_buffer_allocs",
    "buffer_reuses":"g_stream_expert_cache_buffer_reuses",
    "mlock_failures":"g_stream_expert_cache_mlock_failures",
    "batch_reuse_calls":"g_stream_expert_timing_prepare_batch_reuse_calls",
    "prepare_buffer_calls":"g_stream_expert_timing_prepare_buffer_calls",
    "prepare_task_experts":"g_stream_expert_timing_prepare_task_experts",
    "readahead_calls":"g_stream_expert_timing_readahead_calls",
    "batch_reuse_ms":"g_stream_expert_timing_prepare_batch_reuse_ms",
    "prepare_buffer_ms":"g_stream_expert_timing_prepare_buffer_ms",
    "prepare_task_ms":"g_stream_expert_timing_prepare_task_ms",
    "reuse_clear_ms":"g_stream_expert_timing_reuse_clear_ms",
    "readahead_ms":"g_stream_expert_timing_readahead_ms",
    "reuse_scan_ms":"g_stream_expert_timing_reuse_scan_ms",
    "load_prepare_ms":"g_stream_expert_timing_load_prepare_ms",
    "mlock_ms":"g_stream_expert_cache_mlock_ms",
}
INTS=tuple(k for k in DETAILS if not k.endswith("_ms"))+tuple(
    site+"_"+metric for site in SITES for metric in ("calls","bytes","fails","ns"))

C_COUNTERS=r'''
/* Targeted diagnostic counters, not a process-wide allocator tracer.
 * Calls/bytes describe requests. Timing excludes downstream mlock and memset.
 * Atomic counters preserve correctness if service thread paths are exercised. */
static uint64_t kn_w3c_counts[8][4];
static inline void kn_w3c_note(unsigned site, uint64_t bytes, int ok, double t0) {
    double ms=ds4_gpu_now_ms()-t0;
    uint64_t ns=ms>0.0 ? (uint64_t)(ms*1000000.0) : 0;
    __atomic_fetch_add(&kn_w3c_counts[site][0],1,__ATOMIC_RELAXED);
    __atomic_fetch_add(&kn_w3c_counts[site][1],bytes,__ATOMIC_RELAXED);
    __atomic_fetch_add(&kn_w3c_counts[site][2],!ok,__ATOMIC_RELAXED);
    __atomic_fetch_add(&kn_w3c_counts[site][3],ns,__ATOMIC_RELAXED);
}
'''

def edit_function(s,name,edit):
    anchors=list(re.finditer(r"^static [^\n]*\b"+re.escape(name)+r"\(",s,re.M))
    if len(anchors)!=1: raise RuntimeError("function anchor missing/ambiguous: "+name)
    start=anchors[0].start()
    end=s.index("\n}\n",start)+2
    return s[:start]+edit(s[start:end])+s[end:]

def metal_alloc(region,site):
    pat=r"(?m)^([ \t]*)(?:(?:id<MTLBuffer>\s+)?)(buffer|b) = \[g_device newBufferWithLength:([^\n]+)\n\s+options:MTLResourceStorageModeShared\];"
    matches=list(re.finditer(pat,region))
    if len(matches)!=1: raise RuntimeError("expected exactly one Metal allocation in "+SITES[site])
    m=matches[0]
    indent,var,length=m.groups()
    old=m.group(0)
    # Keep the original ARC assignment and ownership semantics at the site.
    new=indent+"const double kn_w3c_t0=ds4_gpu_now_ms();\n"+old+"\n"+indent+(
        f"kn_w3c_note({site},(uint64_t)({length}),{var} != nil,kn_w3c_t0);")
    return region[:m.start()]+new+region[m.end():]

def add_counters(source):
    metal=source/"ds4_metal.m"
    s=metal.read_text()
    for i,name in enumerate(FUNCTIONS):
        s=edit_function(s,name,lambda r,i=i:metal_alloc(r,i))
    def batch(r):
        r=w.replace_once(r,"    int32_t *ids = malloc((size_t)n_ids * sizeof(ids[0]));",
            "    const double kn_w3c_ids_t0=ds4_gpu_now_ms();\n"
            "    int32_t *ids = malloc((size_t)n_ids * sizeof(ids[0]));\n"
            "    kn_w3c_note(6,n_ids*sizeof(ids[0]),ids!=NULL,kn_w3c_ids_t0);")
        return w.replace_once(r,"        tasks = calloc((size_t)unique_count * 3u, sizeof(tasks[0]));",
            "        const double kn_w3c_tasks_t0=ds4_gpu_now_ms();\n"
            "        tasks = calloc((size_t)unique_count * 3u, sizeof(tasks[0]));\n"
            "        kn_w3c_note(7,(uint64_t)unique_count*3u*sizeof(tasks[0]),tasks!=NULL,kn_w3c_tasks_t0);")
    s=edit_function(s,"ds4_gpu_stream_expert_cache_prepare_selected_batch",batch)
    # Phase snapshots are cumulative. Capture first 16 tokens separately to
    # distinguish cache growth/one-off setup from the steady decode path.
    fmt="kn-w3c-alloc phase=%s"
    args=[]
    for i,site in enumerate(SITES):
        for j,k in enumerate(("calls","bytes","fails","ns")):
            fmt+=" "+site+"_"+k+"=%llu"
            args.append(f"(unsigned long long)__atomic_load_n(&kn_w3c_counts[{i}][{j}],__ATOMIC_RELAXED)")
    for k,v in DETAILS.items():
        fmt+=" "+k+("=%.6f" if k.endswith("_ms") else "=%llu")
        args.append(v if k.endswith("_ms") else "(unsigned long long)"+v)
    report=C_COUNTERS+'\nvoid ds4_gpu_kn_w3c_report(const char *phase) {\n    fprintf(stderr,"'+fmt+r'\n'+'",phase,\n        '+",\n        ".join(args)+");\n}\n"
    anchor="void ds4_gpu_bench_cache_stats(const char *phase) {"
    s=w.replace_once(s,anchor,report+"\n"+anchor+"\n    ds4_gpu_kn_w3c_report(phase);")
    metal.write_text(s)
    bench=source/"ds4_bench.c"
    s=bench.read_text()
    anchor="            if (phase_metrics && getenv(\"KN_PHASE_PROFILE\") && gen_done > 0 && gen_done % 16 == 0)"
    s=w.replace_once(s,anchor,
        '            if (phase_metrics && gen_done == 16) {\n'
        '                extern void ds4_gpu_kn_w3c_report(const char *phase);\n'
        '                ds4_gpu_kn_w3c_report("first16");\n'
        '            }\n'+anchor)
    bench.write_text(s)
    return {p.name:baseline.digest(p) for p in (metal,bench)}

def parse(raw):
    rows=phase.records(raw,"kn-w3c-alloc",INTS)
    if [x["phase"] for x in rows]!=["prefill","first16","decode"]:
        raise RuntimeError("allocation snapshots missing or out of order")
    if any(set(x)!={"phase",*INTS,*(k for k in DETAILS if k.endswith("_ms"))} for x in rows):
        raise RuntimeError("allocation counter schema mismatch")
    def delta(p,q):
        d={k:q[k]-p[k] for k in p if k!="phase"}
        if min(d.values()) < -1e-6: raise RuntimeError("allocation counters decreased")
        for s in SITES:
            if d[s+"_fails"]>d[s+"_calls"]: raise RuntimeError("allocation failure count invalid")
        return d
    return {"snapshots":rows,"first16":delta(rows[0],rows[1]),
            "steady":delta(rows[1],rows[2]),"decode":delta(rows[0],rows[2])}

def allocation_summary(d):
    return {"metal_calls":sum(d[s+"_calls"] for s in SITES[:6]),
            "heap_calls":sum(d[s+"_calls"] for s in SITES[6:]),
            "requested_bytes":sum(d[s+"_bytes"] for s in SITES),
            "failed_calls":sum(d[s+"_fails"] for s in SITES),
            "site_ms":sum(d[s+"_ns"] for s in SITES)/1e6,
            "metal_site_ms":sum(d[s+"_ns"] for s in SITES[:6])/1e6,
            "heap_site_ms":sum(d[s+"_ns"] for s in SITES[6:])/1e6}

def aggregate(runs):
    result={}
    for mode in ("control","diagnostic"):
        rr=[r for r in runs if r["mode"]==mode and not r["diagnostic"]]
        if not rr: continue
        speeds=[r["decode_wall_tps"] for r in rr]
        row={"n":len(rr),"tps":speeds,"median_tps":statistics.median(speeds),
             "min_tps":min(speeds),"max_tps":max(speeds)}
        if mode=="diagnostic":
            for region in ("first16","steady","decode"):
                aa=[r["allocations"][region] for r in rr]
                totals=[allocation_summary(d) for d in aa]
                row[region]={"median":{k:statistics.median(t[k] for t in totals) for k in totals[0]},
                             "max":{k:max(t[k] for t in totals) for k in totals[0]},
                             "median_details":{k:statistics.median(d[k] for d in aa) for k in DETAILS},
                             "per_site_median":{s:{k:statistics.median(d[s+"_"+k] for d in aa) for k in ("calls","bytes","fails","ns")} for s in SITES}}
            row["steady_measured_allocation_share"]=[
                allocation_summary(r["allocations"]["steady"])["site_ms"]/
                (r["timing"]["decode_ms"]-r["timing"]["first16_ms"]) for r in rr]
            row["regime_groups"]={}
            for label,test in (("slow",lambda r:r["decode_wall_tps"]<15),("fast",lambda r:r["decode_wall_tps"]>=18)):
                g=[r for r in rr if test(r)]
                if g:
                    row["regime_groups"][label]={"n":len(g),
                        "median_steady_site_ms":statistics.median(allocation_summary(r["allocations"]["steady"])["site_ms"] for r in g),
                        "median_decode_details":{k:statistics.median(r["allocations"]["decode"][k] for r in g) for k in DETAILS}}
        result[mode]=row
    return result

def self_test():
    assert allocation_summary({k:0 for k in INTS})["metal_calls"]==0
    fields={k:0 for k in INTS}
    fields.update({k:0 for k in DETAILS if k.endswith("_ms")})
    def record(p,d):
        return "kn-w3c-alloc phase="+p+" "+" ".join(f"{k}={v}" for k,v in d.items())
    later=dict(fields,slab_calls=1,slab_bytes=4096,slab_ns=1000000)
    raw="\n".join((record("prefill",fields),record("first16",later),record("decode",later)))
    assert allocation_summary(parse(raw)["first16"])["site_ms"]==1.0
    assert allocation_summary(parse(raw)["steady"])["metal_calls"]==0
    try: parse(raw.replace("phase=first16","phase=wrong"))
    except RuntimeError: pass
    else: raise AssertionError("bad snapshot accepted")
    example='    id<MTLBuffer> buffer = [g_device newBufferWithLength:(NSUInteger)len\n                                                 options:MTLResourceStorageModeShared];'
    assert "kn_w3c_note(0,(uint64_t)((NSUInteger)len),buffer != nil,kn_w3c_t0);" in metal_alloc(example,0)
    assert aggregate([])=={}
    print("KN_WAVE3C_SELFTEST=PASS")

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
                "limitations":["diagnostic only; no allocation strategy or scheduling changed",
                    "targeted explicit expert Metal buffer and batch malloc/calloc sites, not process-wide malloc/ARC/driver allocations",
                    "allocation site elapsed time excludes page lock/initialization and may include scheduler delays",
                    "existing nested timing counters overlap; do not sum",
                    "first16 snapshot separates growth from steady decode; small snapshot overhead",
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
                    r["allocations"]=parse(raw)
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
            print("KN_WAVE3C_SUMMARY="+str(out/"summary.json"),flush=True)

if __name__=="__main__":
    main()
