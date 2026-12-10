#!/usr/bin/env python3
"""Wave 3B: ordered resident bitmap for expert victim scans (not a new eviction policy)."""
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
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("wave1",ROOT/"scripts/run-phase-cache-wave1.py")
w=importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)
phase=w.phase
baseline=w.baseline
EXPECTED_DELTA={"hits":61903,"misses":20017,"evictions":19410,"pread_bytes":35419521024}
EXPECTED_PREFILL={"hits":103148,"misses":7444,"evictions":7350,"pread_bytes":22999597056}

# Fixed-size, ordered resident membership index. Existing layer/expert lookup
# and the physical slab free list are already direct; do not duplicate them.
BITMAP=r'''
enum { KN_W3B_WORDS = (DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT+63)/64 };
static uint64_t kn_w3b_resident[DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER][KN_W3B_WORDS];

static inline void kn_w3b_insert(uint32_t layer, uint32_t expert) {
    const uint64_t mask=UINT64_C(1)<<(expert&63u);
    uint64_t *word=&kn_w3b_resident[layer][expert>>6];
    if (*word&mask) abort();
    *word |= mask;
}
static inline void kn_w3b_remove(uint32_t layer, uint32_t expert) {
    const uint64_t mask=UINT64_C(1)<<(expert&63u);
    uint64_t *word=&kn_w3b_resident[layer][expert>>6];
    if (!(*word&mask)) abort();
    *word &= ~mask;
}
static inline uint32_t kn_w3b_next(uint32_t layer, uint32_t start) {
    if (start>=DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT)
        return DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT;
    uint32_t i=start>>6;
    uint64_t bits=kn_w3b_resident[layer][i] & (UINT64_MAX<<(start&63u));
    for (;;) {
        if (bits) return i*64u+(uint32_t)__builtin_ctzll(bits);
        if (++i>=KN_W3B_WORDS) return DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT;
        bits=kn_w3b_resident[layer][i];
    }
}
'''
AUDIT=r'''
/* Called outside measured prefill/decode timers, not per victim scan. */
static void kn_w3b_audit(const char *phase) {
    uint32_t total=0;
    for (uint32_t l=0;l<DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER;l++) {
        uint32_t n=0;
        for (uint32_t e=0;e<DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT;e++) {
            const int bit=(int)((kn_w3b_resident[l][e>>6]>>(e&63u))&1u);
            if (bit!=!!g_stream_expert_cache[l][e].valid) abort();
            n+=(uint32_t)bit;
        }
        if (n!=g_stream_expert_cache_layer_count[l]) abort();
        total+=n;
    }
    if (total!=g_stream_expert_cache_entry_count) abort();
    fprintf(stderr,"kn-w3b-index phase=%s resident=%u\n",phase,total);
}
'''
TRACE=r'''
/* Diagnostic build only. Hash exact ordered victim IDs, not payloads. */
static uint64_t kn_w3b_victim_hash=UINT64_C(14695981039346656037);
static uint64_t kn_w3b_victim_count;
static inline void kn_w3b_trace(uint32_t layer,uint32_t expert) {
    kn_w3b_victim_hash ^= ((uint64_t)layer<<32)|expert;
    kn_w3b_victim_hash *= UINT64_C(1099511628211);
    kn_w3b_victim_count++;
}
static void kn_w3b_trace_report(const char *phase) {
    fprintf(stderr,"kn-w3b-trace phase=%s victims=%llu hash=%llu scan_entries=%llu\n",
            phase,(unsigned long long)kn_w3b_victim_count,
            (unsigned long long)kn_w3b_victim_hash,
            (unsigned long long)g_stream_expert_timing_reuse_scan_entries);
}
'''

def modify(source,indexed,profile):
    if profile: w.instrument(source)
    metal=source/"ds4_metal.m"
    s=metal.read_text()
    # Restrict the optimization to the three reuse selection algorithms.
    # Preserve their exact traversal order, protection, inflight handling,
    # hotness/LRU comparator, batch victim ordering and buffer ownership.
    regions=(
        ("static int ds4_gpu_stream_expert_cache_take_reusable(",
         "typedef struct {\n    uint32_t layer, expert, hotness;"),
        ("static int ds4_gpu_stream_expert_cache_plan_reuse(",
         "static int ds4_gpu_stream_expert_cache_take_planned_reuse("),
        ("static uint32_t ds4_gpu_stream_expert_cache_take_reusable_batch(",
         "static int ds4_gpu_stream_expert_batch_reuse_enabled("),
    )
    for k,(begin,end) in enumerate(regions):
        start=s.index(begin)
        stop=s.index(end,start)
        r=s[start:stop]
        if indexed:
            if k==1:
                old="for (uint32_t expert = 0; expert < DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT; expert++)"
                new="for (uint32_t expert = kn_w3b_next(layer,0); expert < DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT; expert=kn_w3b_next(layer,expert+1))"
            else:
                old="""for (uint32_t expert = 0;
             expert < DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT;
             expert++)"""
                new="""for (uint32_t expert = kn_w3b_next(layer,0);
             expert < DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT;
             expert=kn_w3b_next(layer,expert+1))"""
            r=w.replace_once(r,old,new)
        # Existing plan path hardcodes universe size in telemetry. Count
        # actual examined entries in both diagnostic builds instead.
        if k==1 and profile:
            r=w.replace_once(r,"    int inflight = 0;","    int inflight = 0;\n    uint64_t scan_entries=0;")
            r=w.replace_once(r,"            const ds4_gpu_stream_expert_cache_entry *e =",
                             "            scan_entries++;\n            const ds4_gpu_stream_expert_cache_entry *e =")
            r=w.replace_once(r,"        DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER * DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT,",
                             "        scan_entries,")
        s=s[:start]+r+s[stop:]
    if indexed:
        s=w.replace_once(s,"static uint64_t g_stream_expert_cache_layer_last_pread_bytes",BITMAP+
                         "\nstatic uint64_t g_stream_expert_cache_layer_last_pread_bytes")
        s=w.replace_once(s,"    e->inflight_seq = 0;\n    e->slab_slot = 0;\n    e->valid = 0;",
                         "    e->inflight_seq = 0;\n    e->slab_slot = 0;\n    kn_w3b_remove(layer,expert);\n    e->valid = 0;")
        s=w.replace_once(s,"    e->valid = 1;\n    g_stream_expert_cache_layer_count[layer]++;",
                         "    e->valid = 1;\n    kn_w3b_insert(layer,expert);\n    g_stream_expert_cache_layer_count[layer]++;")
        # No independent bitmap reset: all resident entries must go through
        # clear_entry_internal, including layer/all clear. Assert this at phase boundaries.
        s=w.replace_once(s,"void ds4_gpu_bench_cache_stats(const char *phase) {",
                         AUDIT+"\nvoid ds4_gpu_bench_cache_stats(const char *phase) {\n    kn_w3b_audit(phase);")
    if profile:
        s=w.replace_once(s,"void ds4_gpu_bench_cache_stats(const char *phase) {",
                         TRACE+"\nvoid ds4_gpu_bench_cache_stats(const char *phase) {\n    kn_w3b_trace_report(phase);")
        s=w.replace_once(s,"    if (count_eviction) {\n        g_stream_expert_cache_evictions++;",
                         "    if (count_eviction) {\n        kn_w3b_trace(layer,expert);\n        g_stream_expert_cache_evictions++;")
        s=w.replace_once(s,"    if (reset_stats) {\n        g_stream_expert_cache_hits = 0;",
                         "    if (reset_stats) {\n        kn_w3b_victim_hash=UINT64_C(14695981039346656037);\n        kn_w3b_victim_count=0;\n        g_stream_expert_cache_hits = 0;")
    metal.write_text(s)
    return {p.name:baseline.digest(p) for p in (metal,source/"ds4_bench.c")}

def build(out,indexed,profile):
    out.mkdir()
    source=out/"source"
    source.mkdir()
    with subprocess.Popen(["git","-C",str(ROOT),"archive",phase.BASE],stdout=subprocess.PIPE) as archive:
        unpack=subprocess.run(["tar","-xf","-","-C",str(source)],stdin=archive.stdout)
        archive.stdout.close()
        if unpack.returncode or archive.wait(): raise RuntimeError("archive failed")
    subprocess.run(["git","apply","--check",str(phase.PATCH)],cwd=source,check=True)
    subprocess.run(["git","apply",str(phase.PATCH)],cwd=source,check=True)
    hashes=modify(source,indexed,profile)
    print("BUILD "+out.name,flush=True)
    with (out/"build.log").open("w") as log:
        subprocess.run(["make","-j",str(max(1,(os.cpu_count() or 2)-1)),"ds4-bench"],
                       cwd=source,stdout=log,stderr=subprocess.STDOUT,check=True)
    if baseline.digest(source/"speed-bench/promessi_sposi.txt")!=w.EXPECTED_FIXTURE:
        raise RuntimeError("fixture mismatch")
    return source,{"source_sha256":hashes,"binary_sha256":baseline.digest(source/"ds4-bench")}

def parse_index(raw,r):
    rows=phase.records(raw,"kn-w3b-index",("resident",))
    if [x["phase"] for x in rows]!=["prefill","decode"] or [x["resident"] for x in rows]!=[x["resident"] for x in r["cache"]]:
        raise RuntimeError("missing/invalid resident bitmap audit")
    return rows

def parse_trace(raw,r):
    rows=phase.records(raw,"kn-w3b-trace",("victims","hash","scan_entries"))
    if [x["phase"] for x in rows]!=["prefill","decode"]:
        raise RuntimeError("missing victim trace")
    if any(x["victims"]!=c["evictions"] for x,c in zip(rows,r["cache"])):
        raise RuntimeError("victim trace count mismatch")
    if rows[1]["scan_entries"]<=rows[0]["scan_entries"]:
        raise RuntimeError("missing decode reuse scan work")
    return rows

def orders(n,seed):
    rng=random.Random(seed)
    q=["AB","BA"]*(n//2)
    rng.shuffle(q)
    return q

def aggregate(runs):
    result={}
    for mode in ("original","profile"):
        rr=[r for r in runs if r["mode"]==mode and not r["diagnostic"]]
        if not rr: continue
        arms={}
        for arm in "AB":
            ar=[r for r in rr if r["index_arm"]==arm]
            if not ar: continue
            v=[r["decode_wall_tps"] for r in ar]
            row={"n":len(v),"tps":v,"median":statistics.median(v),"min":min(v),"max":max(v),
                 "cv":statistics.pstdev(v)/statistics.mean(v),"ge18":sum(x>=18 for x in v),
                 "ge20":sum(x>=20 for x in v),"slow_below15":sum(x<15 for x in v),
                 "median_prefill_tps":statistics.median(512000/r["timing"]["prefill_ms"] for r in ar),
                 "median_first_step_wall_ms":statistics.median(r["timing"]["first_step_wall_ms"] for r in ar)}
            if mode=="profile":
                row["median_scan_entries"]=statistics.median(r["trace"][1]["scan_entries"]-r["trace"][0]["scan_entries"] for r in ar)
                for k in ("reuse_scan_ms","load_prepare_ms","selected_bind_ms","gpu_ms","wait_calls","reuse_scan_calls"):
                    row["median_"+k]=statistics.median(r["profile"]["decode"][k] for r in ar)
            arms[arm]=row
        pairs=[]
        for i in sorted({r["pair"] for r in rr}):
            p={r["index_arm"]:r for r in rr if r["pair"]==i}
            if set(p)!=set("AB"): continue
            a,b=p["A"],p["B"]
            row={"pair":i,"control_tps":a["decode_wall_tps"],"bitmap_tps":b["decode_wall_tps"],
                 "delta_tps":b["decode_wall_tps"]-a["decode_wall_tps"],
                 "speed_ratio":b["decode_wall_tps"]/a["decode_wall_tps"]}
            if mode=="profile":
                sa=a["trace"][1]["scan_entries"]-a["trace"][0]["scan_entries"]
                sb=b["trace"][1]["scan_entries"]-b["trace"][0]["scan_entries"]
                row.update(scan_entries_control=sa,scan_entries_bitmap=sb,
                           scan_entry_reduction=1-sb/sa,
                           victim_trace_equal=all(x["hash"]==y["hash"] for x,y in zip(a["trace"],b["trace"])))
            pairs.append(row)
        result[mode]={"arms":arms,"pairs":pairs}
        if pairs:
            result[mode]["median_paired_ratio"]=statistics.median(p["speed_ratio"] for p in pairs)
            result[mode]["wins"]=sum(p["delta_tps"]>0 for p in pairs)
    return result

def self_test():
    assert Counter(orders(8,42))=={"AB":4,"BA":4}
    # Compile and exercise the exact C bitmap used in the candidate.
    harness=r'''
#include <stdint.h>
#include <stdlib.h>
#include <assert.h>
#include <string.h>
enum { DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER=80,
       DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT=512 };
'''+BITMAP+r'''
static uint8_t ref[80][512];
static void check(void) {
    for (uint32_t l=0;l<80;l++) {
        uint32_t got=kn_w3b_next(l,0);
        for (uint32_t e=0;e<512;e++) if(ref[l][e]) {
            assert(got==e);
            got=kn_w3b_next(l,got+1);
        }
        assert(got==512);
    }
}
int main(void) {
    check();
    const uint32_t edges[]={0,63,64,127,128,255,256,511};
    for(uint32_t i=0;i<8;i++){kn_w3b_insert(79,edges[i]);ref[79][edges[i]]=1;}
    check();
    uint32_t x=17;
    for(uint32_t i=0;i<100000;i++) {
        x=x*1664525u+1013904223u;
        uint32_t l=(x>>16)%80,e=x%512;
        if(ref[l][e]) {kn_w3b_remove(l,e);ref[l][e]=0;}
        else {kn_w3b_insert(l,e);ref[l][e]=1;}
        if(i%1000==0)check();
    }
    check();
    for(uint32_t l=0;l<80;l++)for(uint32_t e=0;e<512;e++)
        if(ref[l][e]){kn_w3b_remove(l,e);ref[l][e]=0;}
    check();
    return 0;
}
'''
    with tempfile.TemporaryDirectory() as td:
        p=Path(td);(p/"test.c").write_text(harness)
        subprocess.run(["cc","-std=c11","-O2","-Wall","-Wextra","-Werror",str(p/"test.c"),"-o",str(p/"test")],check=True)
        subprocess.run([str(p/"test")],check=True)
    assert aggregate([])=={}
    print("KN_WAVE3B_SELFTEST=PASS")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--previous",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--pairs",type=int,default=8)
    p.add_argument("--profile-pairs",type=int,default=4)
    p.add_argument("--seed",type=int,default=20261210)
    p.add_argument("--quiet-host",action="store_true")
    a=p.parse_args()
    if a.self_test: return self_test()
    if not(a.previous and a.out and a.quiet_host) or a.pairs not in (2,4,6,8,10,12,16,20) or a.profile_pairs not in (2,4,6,8):
        p.error("previous, out, quiet-host and even pair counts required")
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
        schedules={"original":orders(a.pairs,a.seed),"profile":orders(a.profile_pairs,a.seed+1)}
        report={"status":"building","previous":str(prev),"runs":[],"orders":schedules,
                "seed":a.seed,"arms":{"A":"original D","B":"ordered resident bitmap D"},
                "original_binary_sha256":w.EXPECTED_BINARY,"model_hash_reverified":False,"builds":{},
                "limitations":["single Qwen Metal fixture; no worker QoS or pulse",
                    "lookup already direct; optimization is sparse victim enumeration, not O(1) eviction",
                    "bitmap 5120 bytes; scans retain layer/expert order and dynamic eligibility",
                    "candidate bitmap audit outside prefill/decode timers; first-step wall includes prefill audit",
                    "profile builds separate; trace hash is a compact equality check, not full trace or proof for arbitrary workloads",
                    "OS cache and hardware regimes uncontrolled; no power telemetry",
                    "teacher-forced; no HTTP TTFT; screening not qualification"]}
        def save():
            report["aggregate"]=aggregate(report["runs"])
            baseline.write_json(out/"summary.json",report)
        save()
        try:
            self_test()
            sources={("original","A"):source}
            for mode,arm in (("original","B"),("profile","A"),("profile","B")):
                name=mode+"-"+arm
                sources[mode,arm],report["builds"][name]=build(out/name,arm=="B",mode=="profile")
                save()
            initial=baseline.host()
            for _ in range(5): time.sleep(2);baseline.guard(initial)
            report["initial_host"]=initial
            expected=next(r for r in prior["runs"] if r["diagnostic"] and r["arm"]=="D")
            trace_reference={}
            def run(mode,arm,pair,n,diagnostic):
                name=f"{mode}-{'canary' if diagnostic else f'p{pair:02}'}-{arm}"
                r=phase.run_case(out/name,sources[mode,arm],model,"D",n,diagnostic,initial,
                                 extra_env=w.PROFILE_ENV if mode=="profile" else {})
                phase.check_budget(r,94,701)
                raw=(out/name/"native.log").read_text(errors="replace")
                r.update(name=name,mode=mode,index_arm=arm,pair=pair)
                if arm=="B": r["index_audit"]=parse_index(raw,r)
                if mode=="profile":
                    r["profile"]=w.profile_data(raw,n)
                    r["trace"]=parse_trace(raw,r)
                    signature=[(x["victims"],x["hash"]) for x in r["trace"]]
                    if n not in trace_reference: trace_reference[n]=signature
                    elif signature!=trace_reference[n]: raise RuntimeError("ordered eviction trace changed")
                if diagnostic:
                    if (r["hashes"],r["frontier_array_hash"])!=(expected["hashes"],expected["frontier_array_hash"]):
                        raise RuntimeError("bitwise parity mismatch")
                elif r["decode_delta"]!=EXPECTED_DELTA or any(r["cache"][0][k]!=v for k,v in EXPECTED_PREFILL.items()):
                    raise RuntimeError("cache workload changed")
                report["runs"].append(r)
                baseline.write_json(out/name/"result.json",r)
                save()
                time.sleep(2);baseline.guard(initial)
            report["status"]="canary";save()
            for mode in schedules:
                for arm in "AB": run(mode,arm,0,16,True)
            report["parity"]="bitwise_pass";report["status"]="screening";save()
            for mode,schedule in schedules.items():
                for pair,order in enumerate(schedule,1):
                    for arm in order: run(mode,arm,pair,256,False)
            report["status"]="measurements_complete_review_required";save()
        except BaseException as e:
            report["status"]="stopped";report["error"]=str(e);save();raise
        finally:
            print("KN_WAVE3B_SUMMARY="+str(out/"summary.json"),flush=True)

if __name__=="__main__":
    main()
