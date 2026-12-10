#!/usr/bin/env python3
"""Wave 1: matched predecessor experiment and isolated Metal profiling."""
import argparse
import fcntl
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("phase",ROOT/"scripts/run-phase-aware-cache.py")
phase = importlib.util.module_from_spec(spec)
spec.loader.exec_module(phase)
baseline = phase.baseline
# Each block has exactly one of each ordered pair. First process conditions
# the host, second is the primary observation. No claim of cold OS cache.
BLOCKS = (("CC","DD","CD","DC"),("DC","CD","DD","CC"))
PROFILE_BLOCK = ("CD","DC","CC","DD")
EXPECTED_BINARY = "c0ddf2e3fddb436f13c8764d786ac69b4856bc29a2f310dc3583d3d5f0b52b19"
EXPECTED_PATCH = "40c77fc94e596ab589b18faedeb2b7b84cd67ab1e257a796136fe4a27778fe78"
EXPECTED_FIXTURE = "f53e0d80cb2d4492d24ebd63c7000c397b16ae70f9bf09b3763e5d8323ec209f"
PROFILE_ENV = {"KN_PHASE_PROFILE":"1","DS4_METAL_STREAMING_EXPERT_TIMING_SUMMARY":"1"}
COUNTS = ("wait_calls","gpu_samples","selected_calls","split_layers","load_calls","reuse_scan_calls","cache_mixed_layers","cache_all_resident_layers","cache_all_missing_layers")

def replace_once(s, old, new):
    if s.count(old)!=1:
        raise RuntimeError("profiling anchor missing/ambiguous: "+old[:100])
    return s.replace(old,new,1)

def instrument(source):
    metal = source/"ds4_metal.m"
    s = metal.read_text()
    s = replace_once(s, "static double g_gpu_busy_accum;", """/* Wave 1 diagnostic counters; no additional command submissions. */
static double ds4_gpu_now_ms(void);
static uint64_t kn_wait_calls, kn_gpu_samples;
static double kn_wait_ms, kn_gpu_ms, kn_driver_ms, kn_queue_ms;
static double g_gpu_busy_accum;""")
    s = replace_once(s, """static int ds4_gpu_wait_command_buffer(id<MTLCommandBuffer> cb, const char *label) {
    [cb waitUntilCompleted];""", """static int ds4_gpu_wait_command_buffer(id<MTLCommandBuffer> cb, const char *label) {
    static int kn_profile = -1;
    if (kn_profile < 0) kn_profile = getenv("KN_PHASE_PROFILE") != NULL;
    const double kn_t0 = kn_profile ? ds4_gpu_now_ms() : 0.0;
    [cb waitUntilCompleted];
    if (kn_profile) {
        kn_wait_calls++;
        kn_wait_ms += ds4_gpu_now_ms() - kn_t0;
        if (cb.GPUStartTime > 0 && cb.GPUEndTime >= cb.GPUStartTime) {
            kn_gpu_samples++;
            kn_gpu_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            if (cb.kernelStartTime > 0 && cb.kernelEndTime >= cb.kernelStartTime)
                kn_driver_ms += (cb.kernelEndTime - cb.kernelStartTime) * 1000.0;
            if (cb.kernelEndTime > 0 && cb.GPUStartTime >= cb.kernelEndTime)
                kn_queue_ms += (cb.GPUStartTime - cb.kernelEndTime) * 1000.0;
        }
    }""")
    anchor = "void ds4_gpu_bench_cache_stats(const char *phase) {"
    fields = {
        "wait_calls": "kn_wait_calls", "gpu_samples": "kn_gpu_samples",
        "wait_ms": "kn_wait_ms", "gpu_ms": "kn_gpu_ms",
        "driver_ms": "kn_driver_ms", "queue_ms": "kn_queue_ms",
        "pread_ms": "g_stream_expert_cache_pread_ms",
        "mlock_ms": "g_stream_expert_cache_mlock_ms",
        "selected_calls": "g_stream_expert_timing_selected_calls",
        "selected_sync_ms": "g_stream_expert_timing_selected_sync_ms",
        "selected_read_ms": "g_stream_expert_timing_selected_read_ms",
        "selected_copy_ms": "g_stream_expert_timing_selected_copy_ms",
        "selected_bind_ms": "g_stream_expert_timing_selected_bind_ms",
        "split_layers": "g_stream_expert_timing_split_layers",
        "split_missing_wait_ms": "g_stream_expert_timing_split_missing_wait_ms",
        "split_missing_load_ms": "g_stream_expert_timing_split_missing_load_ms",
        "load_calls": "g_stream_expert_timing_load_calls",
        "load_pread_ms": "g_stream_expert_timing_load_pread_ms",
        "load_prepare_ms": "g_stream_expert_timing_load_prepare_ms",
        "load_install_ms": "g_stream_expert_timing_load_install_ms",
        "reuse_scan_calls": "g_stream_expert_timing_reuse_scan_calls",
        "reuse_scan_ms": "g_stream_expert_timing_reuse_scan_ms",
        "readahead_ms": "g_stream_expert_timing_readahead_ms",
        "cache_mixed_layers": "g_stream_expert_timing_cache_mixed_layers",
        "cache_all_resident_layers": "g_stream_expert_timing_cache_all_resident_layers",
        "cache_all_missing_layers": "g_stream_expert_timing_cache_all_missing_layers",
    }
    fmt = "kn-profile phase=%s" + "".join(" "+k+"="+("%llu" if k in COUNTS else "%.6f") for k in fields) + r"\n"
    args = ",\n                ".join(("(unsigned long long)" if k in COUNTS else "")+v for k,v in fields.items())
    s = replace_once(s,anchor,anchor+'\n    if (getenv("KN_PHASE_PROFILE")) {\n        fprintf(stderr, "'+fmt+'", phase,\n                '+args+');\n    }')
    metal.write_text(s)
    bench = source/"ds4_bench.c"
    s = bench.read_text()
    anchor = "            if (phase_metrics && gen_done >= 16 && phase_first16_wall == 0.0)"
    s = replace_once(s,anchor,'''            if (phase_metrics && getenv("KN_PHASE_PROFILE") && gen_done > 0 && gen_done % 16 == 0)
                fprintf(stderr, "kn-profile-block tokens=%d elapsed_ms=%.6f\\n", gen_done, (token_t1 - gen_t0)*1000.0);
'''+anchor)
    bench.write_text(s)
    return {p.name:baseline.digest(p) for p in (metal,bench)}

def profile_data(raw,n):
    rows = phase.records(raw,"kn-profile",COUNTS)
    if [r["phase"] for r in rows] != ["prefill","decode"]:
        raise RuntimeError("missing profiling phase counters")
    p,d = rows
    if set(p)!=set(d):
        raise RuntimeError("inconsistent profile fields")
    delta = {k:d[k]-p[k] for k in p if k!="phase"}
    if min(delta.values())<0 or not 0 < delta["gpu_samples"] <= delta["wait_calls"]:
        raise RuntimeError("invalid cumulative profile counters")
    blocks = phase.records(raw,"kn-profile-block",("tokens",))
    if [r["tokens"] for r in blocks]!=list(range(16,n+1,16)):
        raise RuntimeError("missing block timings")
    last=0.0
    for b in blocks:
        dt=b["elapsed_ms"]-last
        if dt<=0:
            raise RuntimeError("nonmonotonic block time")
        last=b["elapsed_ms"]
        b["block_tps"]=16000/dt
    return {"prefill":p,"decode":delta,"blocks":blocks}

def build_profile(out):
    source=out/"profile-source"
    source.mkdir()
    with subprocess.Popen(["git","-C",str(ROOT),"archive",phase.BASE],stdout=subprocess.PIPE) as archive:
        unpack=subprocess.run(["tar","-xf","-","-C",str(source)],stdin=archive.stdout)
        archive.stdout.close()
        if unpack.returncode or archive.wait():
            raise RuntimeError("source archive failed")
    subprocess.run(["git","apply","--check",str(phase.PATCH)],cwd=source,check=True)
    subprocess.run(["git","apply",str(phase.PATCH)],cwd=source,check=True)
    hashes=instrument(source)
    with (out/"profile-build.log").open("w") as log:
        subprocess.run(["make","-j",str(max(1,(os.cpu_count() or 2)-1)),"ds4-bench"],cwd=source,stdout=log,stderr=subprocess.STDOUT,check=True)
    if baseline.digest(source/"speed-bench/promessi_sposi.txt")!=EXPECTED_FIXTURE:
        raise RuntimeError("profile fixture mismatch")
    return source,hashes

def summarize(runs):
    output=[]
    for mode in ("original","profile"):
        for pred in "CD":
            for arm in "CD":
                rr=[r for r in runs if r["mode"]==mode and r["role"]=="observed" and r["predecessor"]==pred and r["arm"]==arm]
                if not rr:
                    continue
                speeds=[r["decode_wall_tps"] for r in rr]
                row={"mode":mode,"predecessor":pred,"arm":arm,"n":len(rr),
                     "decode_tps":speeds,"median_tps":statistics.median(speeds),
                     "min_tps":min(speeds),"max_tps":max(speeds),
                     "runs_above_15_tps":sum(v>=15 for v in speeds),
                     "median_end_to_end_ms":statistics.median(r["timing"]["end_to_end_ms"] for r in rr)}
                output.append(row)
    return output

def self_test():
    from collections import Counter
    assert Counter(p for block in BLOCKS for p in block)==Counter({"CC":2,"CD":2,"DC":2,"DD":2})
    assert Counter(PROFILE_BLOCK)==Counter({"CC":1,"CD":1,"DC":1,"DD":1})
    assert replace_once("abc","b","B")=="aBc"
    try:
        replace_once("abcabc","abc","x")
    except RuntimeError:
        pass
    else:
        raise AssertionError("ambiguous anchor accepted")
    p="kn-profile phase=prefill wait_calls=10 gpu_samples=9 pread_ms=10"
    d="kn-profile phase=decode wait_calls=30 gpu_samples=25 pread_ms=30"
    raw="\n".join((p,d,"kn-profile-block tokens=16 elapsed_ms=800","kn-profile-block tokens=32 elapsed_ms=1600"))
    r=profile_data(raw,32)
    assert r["decode"]["wait_calls"]==20 and r["decode"]["pread_ms"]==20
    assert r["blocks"][1]["block_tps"]==20
    try:
        profile_data(raw,64)
    except RuntimeError:
        pass
    else:
        raise AssertionError("missing blocks accepted")
    print("KN_WAVE1_SELFTEST=PASS")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--previous",type=Path,help="directory of completed phase-cache experiment")
    p.add_argument("--out",type=Path)
    p.add_argument("--quiet-host",action="store_true")
    p.add_argument("--replication-only",action="store_true")
    a=p.parse_args()
    if a.self_test:
        self_test()
        return
    if not (a.previous and a.out and a.quiet_host):
        p.error("--previous, --out and --quiet-host required")
    if (platform.system(),platform.machine())!=("Darwin","arm64"):
        p.error("Apple Silicon required")
    prev=a.previous.resolve()
    prior=json.loads((prev/"summary.json").read_text())
    source=prev/"source"
    model=Path(prior["model_path"]).resolve()
    if (prior["status"]!="measurements_complete_review_required" or prior["parity"]!="bitwise_pass" or
        prior["base_sha"]!=phase.BASE or prior["patch_sha256"]!=EXPECTED_PATCH or
        prior["binary_sha256"]!=EXPECTED_BINARY or prior["fixture_sha256"]!=EXPECTED_FIXTURE or
        prior["effective_experts"]!={"low":94,"high":701} or
        baseline.digest(phase.PATCH)!=EXPECTED_PATCH or
        baseline.digest(source/"ds4-bench")!=EXPECTED_BINARY or
        baseline.digest(source/"speed-bench/promessi_sposi.txt")!=EXPECTED_FIXTURE or
        not model.is_file() or model.stat().st_size!=baseline.MODEL_BYTES):
        raise RuntimeError("original evidence/source identity mismatch")
    out=a.out.resolve()
    with (Path.home()/".korgis-native-baseline.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ("ds4","ds4-server","ds4-bench","ds4-eval","llama-server","llama-cli"):
            if subprocess.run(["pgrep","-x",name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=1:
                raise RuntimeError("busy host or failed process check: "+name)
        out.mkdir(parents=True,exist_ok=False)
        report={"status":"preflight","original_binary":EXPECTED_BINARY,"fixture":EXPECTED_FIXTURE,
                "previous":str(prev),"model_hash_reverified":False,"tokens":256,"runs":[],
                "limitations":["predecessor conditioning, not OS cache flush; earlier history may carry over",
                               "profile build measured separately; instrumentation may affect timing",
                               "GPU/driver/queue sums over waited command buffers may overlap and are not additive",
                               "pread wall times may overlap GPU work; no direct physical SSD read attribution",
                               "teacher-forced single frontier; no HTTP TTFT","n=2 per original cell; exploratory"]}
        def save():
            report["aggregate"]=summarize(report["runs"])
            baseline.write_json(out/"summary.json",report)
        save()
        try:
            initial=baseline.host()
            for _ in range(5):
                time.sleep(2)
                baseline.guard(initial)
            report["initial_host"]=initial
            def run_pair(mode, src, block, index, pair, env):
                for i,arm in enumerate(pair):
                    name=f"{mode}-b{block}-p{index}-{pair}-{i+1}"
                    role="conditioner" if i==0 else "observed"
                    r=phase.run_case(out/name,src,model,arm,256,False,initial,extra_env=env)
                    phase.check_budget(r,94,701)
                    raw=(out/name/"native.log").read_text(errors="replace")
                    r.update(mode=mode,role=role,block=block,pair=pair,predecessor=pair[0] if i else None)
                    if mode=="profile":
                        r["profile"]=profile_data(raw,256)
                    # Preserve time(1) resource counters without calling them physical SSD bytes.
                    r["time_resource_lines"]=[line.strip() for line in raw.splitlines() if re.search(r"\b(block input operations|page reclaims|page faults|voluntary context switches|involuntary context switches)\s*$",line)]
                    baseline.write_json(out/name/"result.json",r)
                    report["runs"].append(r)
                    save()
            report["status"]="replication"
            save()
            for b,block in enumerate(BLOCKS,1):
                for i,pair in enumerate(block,1):
                    run_pair("original",source,b,i,pair,{})
            report["status"]="replication_complete"
            save()
            if not a.replication_only:
                report["status"]="profile_build"
                save()
                prof, hashes=build_profile(out)
                report["profile_source_sha256"]=hashes
                report["profile_binary_sha256"]=baseline.digest(prof/"ds4-bench")
                report["status"]="profile_canary"
                save()
                initial=baseline.host()
                for _ in range(5):
                    time.sleep(2)
                    baseline.guard(initial)
                report["profile_initial_host"]=initial
                expected={r["arm"]:r for r in prior["runs"] if r["diagnostic"]}
                for arm in "CD":
                    r=phase.run_case(out/f"profile-canary-{arm}",prof,model,arm,16,True,initial,extra_env=PROFILE_ENV)
                    phase.check_budget(r,94,701)
                    if (r["hashes"],r["frontier_array_hash"])!=(expected[arm]["hashes"],expected[arm]["frontier_array_hash"]):
                        raise RuntimeError("profile bitwise parity mismatch")
                    profile_data((out/f"profile-canary-{arm}"/"native.log").read_text(errors="replace"),16)
                report["profile_parity"]="bitwise_pass"
                report["status"]="profiling"
                save()
                for i,pair in enumerate(PROFILE_BLOCK,1):
                    run_pair("profile",prof,1,i,pair,PROFILE_ENV)
                report["status"]="measurements_complete_review_required"
                save()
        except BaseException as e:
            report["status"]="stopped"
            report["error"]=str(e)
            save()
            raise
        finally:
            print("KN_WAVE1_SUMMARY="+str(out/"summary.json"),flush=True)

if __name__=="__main__":
    main()
