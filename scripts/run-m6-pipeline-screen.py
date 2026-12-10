#!/usr/bin/env python3
"""Wave 5C.0: actual Qwen4 pipeline capabilities and isolated MoE policy screening.

No model download, no changes to the accepted source tree, no default activation.
Physical runs are exclusive and use the exact Wave 3B bitmap control.
"""
import argparse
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

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("native_resource", ROOT/"scripts/run-native-resource-profile.py")
n = importlib.util.module_from_spec(spec)
spec.loader.exec_module(n)
b, w, phase, baseline = n.b, n.w, n.phase, n.baseline

PROBE_ENV = "DS4_KN_PIPELINE_PROBE"
DOWN_ENV = "DS4_KN_M6_Q4_DOWN"
MID = {
    "nr1-sg2": {"DS4_QWEN4_Q4K_MID_NR":"1", "DS4_QWEN4_Q4K_MID_NSG":"2"},
    "nr1-sg8": {"DS4_QWEN4_Q4K_MID_NR":"1", "DS4_QWEN4_Q4K_MID_NSG":"8"},
    "nr2-sg2": {"DS4_QWEN4_Q4K_MID_NR":"2", "DS4_QWEN4_Q4K_MID_NSG":"2"},
    "nr2-sg4": {"DS4_QWEN4_Q4K_MID_NR":"2", "DS4_QWEN4_Q4K_MID_NSG":"4"},
}
DOWN = {
    "k512-nr2-sg4": {DOWN_ENV:"1","DS4_QWEN4_MOE_MV_NR_12":"2","DS4_QWEN4_MOE_MV_NSG_12":"4"},
    "k512-nr2-sg8": {DOWN_ENV:"1","DS4_QWEN4_MOE_MV_NR_12":"2","DS4_QWEN4_MOE_MV_NSG_12":"8"},
    "k512-nr4-sg8": {DOWN_ENV:"1","DS4_QWEN4_MOE_MV_NR_12":"4","DS4_QWEN4_MOE_MV_NSG_12":"8"},
    "k512-nr4-sg16": {DOWN_ENV:"1","DS4_QWEN4_MOE_MV_NR_12":"4","DS4_QWEN4_MOE_MV_NSG_12":"16"},
}
TARGETS = {"kernel_qwen4_multi_gemv","kernel_qwen4_moe_mid_q4k_nr1",
           "kernel_qwen4_moe_down","kernel_qwen4_hc_gate_mix_bf16"}

# Insert only after pipeline creation in the production Qwen4 dispatch wrapper.
# No encoder, synchronization, buffer, or numerical operation is changed.
PROBE = r'''
        if (getenv("DS4_KN_PIPELINE_PROBE") &&
            (kernel == QWEN4_K_MULTI_GEMV || kernel == QWEN4_K_HC_GATE_MIX_BF16 ||
             kernel == QWEN4_K_MOE_MID_Q4K || kernel == QWEN4_K_MOE_MID_Q4K_NR1 ||
             kernel == QWEN4_K_MOE_DOWN || kernel == QWEN4_K_MOE_DOWN_Q2K ||
             kernel == QWEN4_K_MOE_DOWN_MXFP4_PF || kernel == QWEN4_K_MOE_DOWN_REDUCE)) {
            static NSMutableSet *kn_seen = nil;
            if (!kn_seen) {
                kn_seen = [[NSMutableSet alloc] init];
                MTLSize lim = [g_device maxThreadsPerThreadgroup];
                fprintf(stderr,"kn-device tg_x=%lu tg_y=%lu tg_z=%lu tg_mem=%lu\n",
                    (unsigned long)lim.width,(unsigned long)lim.height,(unsigned long)lim.depth,
                    (unsigned long)[g_device maxThreadgroupMemoryLength]);
            }
            MTLSize lim=[g_device maxThreadsPerThreadgroup];
            NSUInteger width=[pipeline threadExecutionWidth];
            NSUInteger threads=tg.width*tg.height*tg.depth;
            if (!width || threads%width || threads>[pipeline maxTotalThreadsPerThreadgroup] ||
                tg.width>lim.width || tg.height>lim.height || tg.depth>lim.depth ||
                [pipeline staticThreadgroupMemoryLength]+tg_mem>[g_device maxThreadgroupMemoryLength]) {
                fprintf(stderr,"kn-pipeline-refused %s threads=%lu max=%lu\n",qwen4_kernel_names[kernel],
                    (unsigned long)threads,(unsigned long)[pipeline maxTotalThreadsPerThreadgroup]);
                return 0;
            }
            uint32_t T=0,K=0,N=0,projections=0,slots=0,shared=0,masked=0,shared_type=0,shared_rb=0;
            uint32_t types[4]={0}, rows[4]={0}, rb[4]={0}, active_shared=0, specialized=0, nr=0;
            uint64_t logical=0;
            if (kernel == QWEN4_K_MULTI_GEMV) {
                uint32_t a[16];
                if (args_len != sizeof(a)) abort();
                memcpy(a,args,sizeof(a));
                T=a[0]; K=a[1]; projections=a[2];
                for (uint32_t i=0;i<4;i++) {
                    rows[i]=a[4+i]; types[i]=a[8+i]; rb[i]=a[12+i];
                    N+=rows[i]; logical+=(uint64_t)rows[i]*rb[i];
                }
                nr=(T==2 && projections==1 && types[0]==30)?1:2;
            } else if (kernel == QWEN4_K_HC_GATE_MIX_BF16) {
                uint32_t a[4];
                if (args_len != sizeof(a)) abort();
                memcpy(a,args,sizeof(a));
                T=a[0]; N=a[1]; slots=a[2]; K=a[3]; types[0]=30;
                rows[0]=N*slots; rb[0]=2*K; logical=(uint64_t)rows[0]*rb[0]; nr=1;
            } else {
                const qwen4_moe_args *a=args;
                if (args_len != sizeof(*a)) abort();
                T=a->n_tokens; K=a->in_dim; N=a->out_rows; slots=a->n_slots;
                shared=a->has_shared; masked=a->masked_tokens; types[0]=a->weight_type;
                rb[0]=a->row_bytes; shared_type=a->shared_type; shared_rb=a->shared_row_bytes;
                rows[0]=N;
                bool mid=kernel==QWEN4_K_MOE_MID_Q4K || kernel==QWEN4_K_MOE_MID_Q4K_NR1;
                specialized=!mid && kernel!=QWEN4_K_MOE_DOWN_Q2K &&
                    qwen4_moe_mv_specialize(types[0],K);
                nr=mid?(kernel==QWEN4_K_MOE_MID_Q4K_NR1?1:2):
                    (kernel==QWEN4_K_MOE_DOWN_REDUCE?4:(specialized?qwen4_moe_mv_rows(types[0],K):2));
                if (T==1 && kernel!=QWEN4_K_MOE_DOWN_REDUCE) {
                    active_shared=shared && (!masked || (slots<32 && (a->slot_mask[0]&(1u<<slots))));
                    if (grid.height >= active_shared)
                        logical=(uint64_t)N*((grid.height-active_shared)*rb[0]+active_shared*shared_rb)*(mid?2u:1u);
                }
            }
            char line[2048];
            int len=snprintf(line,sizeof(line),
                "kernel=%s T=%u K=%u N=%u projections=%u slots=%u shared=%u masked=%u active_shared=%u "
                "types=%u,%u,%u,%u rows=%u,%u,%u,%u row_bytes=%u,%u,%u,%u shared_type=%u shared_rb=%u "
                "addresses=%u specialized=%u nr=%u weight_bytes=%llu width=%lu max_threads=%lu static_mem=%lu dynamic_mem=%lu "
                "grid=%lu,%lu,%lu tg=%lu,%lu,%lu",
                qwen4_kernel_names[kernel],T,K,N,projections,slots,shared,masked,active_shared,
                types[0],types[1],types[2],types[3],rows[0],rows[1],rows[2],rows[3],
                rb[0],rb[1],rb[2],rb[3],shared_type,shared_rb,(unsigned)addresses,specialized,nr,
                (unsigned long long)logical,(unsigned long)[pipeline threadExecutionWidth],
                (unsigned long)[pipeline maxTotalThreadsPerThreadgroup],
                (unsigned long)[pipeline staticThreadgroupMemoryLength],(unsigned long)tg_mem,
                (unsigned long)grid.width,(unsigned long)grid.height,(unsigned long)grid.depth,
                (unsigned long)tg.width,(unsigned long)tg.height,(unsigned long)tg.depth);
            if (len<0 || (size_t)len>=sizeof(line)) abort();
            NSString *key=[NSString stringWithUTF8String:line];
            if (![kn_seen containsObject:key]) {
                if ([kn_seen count]>=4096) abort();
                [kn_seen addObject:key];
                fprintf(stderr,"kn-pipeline %s\n",line);
            }
        }
'''

def modify(source):
    p=source/"ds4_metal.m"
    s=p.read_text()
    if baseline.digest(p)!=n.BITMAP_METAL:
        raise RuntimeError("bitmap source identity mismatch")
    start=s.index("static int qwen4_dispatch_resident(")
    stop=s.index("        int owned = 0;\n        id<MTLCommandBuffer> cb",start)
    s=s[:stop]+PROBE+s[stop:]
    # Extend the existing M5 specialization only under an explicit M6 experiment flag.
    # This is intentionally local to Q4_K K512, not the global MoE override.
    s=w.replace_once(s,
        "return type == 12u && width == 512u && ds4_gpu_device_is_m5_apple_silicon();",
        "return type == 12u && width == 512u && (ds4_gpu_device_is_m5_apple_silicon() ||\n"
        "        (getenv(\"DS4_KN_M6_Q4_DOWN\") && ds4_gpu_device_is_m5_or_m6_apple_silicon()));")
    p.write_text(s)
    return {p.name:baseline.digest(p),"ds4_bench.c":baseline.digest(source/"ds4_bench.c"),
            "qwen4.metal":baseline.digest(source/"metal/qwen4.metal")}

def fields(line):
    return dict(x.split("=",1) for x in line.split()[1:])

def parse_probe(raw, require_targets=True):
    devices=[fields(x) for x in raw.splitlines() if x.startswith("kn-device ")]
    if len(devices)!=1:
        raise RuntimeError("missing or duplicate device record")
    device={k:int(v) for k,v in devices[0].items()}
    rows=[]
    for line in raw.splitlines():
        if not line.startswith("kn-pipeline "): continue
        row=fields(line)
        for k,v in tuple(row.items()):
            if k=="kernel": continue
            row[k]=[int(x) for x in v.split(",")] if "," in v else int(v)
        if len(row["tg"])!=3 or len(row["grid"])!=3 or min(row["tg"]+row["grid"])<=0:
            raise RuntimeError("invalid dispatch geometry")
        threads=row["tg"][0]*row["tg"][1]*row["tg"][2]
        if (row["width"]<=0 or threads%row["width"] or threads>row["max_threads"] or
            any(t>device["tg_"+axis] for t,axis in zip(row["tg"],"xyz")) or
            row["static_mem"]+row["dynamic_mem"]>device["tg_mem"]):
            raise RuntimeError("dispatch exceeds recorded pipeline/device constraints")
        if "weight_bytes" in row and not row["weight_bytes"]: row["weight_bytes"]=None
        row["threads"]=threads
        row["simd_groups"]=threads//row["width"]
        rows.append(row)
    if not rows or len({json.dumps(x,sort_keys=True) for x in rows})!=len(rows):
        raise RuntimeError("missing or duplicate pipeline records")
    if require_targets and not TARGETS.issubset({r["kernel"] for r in rows if r["T"]==1}):
        raise RuntimeError("one or more decode target kernels not observed")
    return {"device":device,"unique_dispatch_signatures":rows,
            "decode_signatures":sum(x["T"]==1 for x in rows)}

def self_test():
    sample=("kn-device tg_x=1024 tg_y=1024 tg_z=1024 tg_mem=32768\n"
            "kn-pipeline kernel=kernel_qwen4_multi_gemv T=1 K=2048 N=8192 width=32 "
            "max_threads=1024 static_mem=0 dynamic_mem=0 grid=1024,1,1 tg=128,1,1\n")
    assert parse_probe(sample,False)["unique_dispatch_signatures"][0]["simd_groups"]==4
    for bad in (sample.replace("tg=128,1,1","tg=129,1,1"),
                sample.replace("max_threads=1024","max_threads=64"),
                sample.replace("static_mem=0","static_mem=65536"),sample+sample):
        try: parse_probe(bad,False)
        except RuntimeError: pass
        else: raise AssertionError("invalid probe accepted")
    assert len(MID)==len(DOWN)==4
    assert all(len(set(b.orders(2,seed)))==2 for seed in range(10))
    print("KN_M6_PIPELINE_SELFTEST=PASS",flush=True)

def identity(prev):
    prior=json.loads((prev/"summary.json").read_text())
    original=json.loads((Path(prior["previous"])/"summary.json").read_text())
    source=prev/"original-B/source"
    model=Path(original["model_path"]).resolve()
    if (prior.get("status")!="measurements_complete_review_required" or prior.get("parity")!="bitwise_pass" or
        prior.get("original_binary_sha256")!=w.EXPECTED_BINARY or
        prior["builds"]["original-B"]["binary_sha256"]!=n.BITMAP_BINARY or
        baseline.digest(source/"ds4-bench")!=n.BITMAP_BINARY or
        baseline.digest(source/"ds4_metal.m")!=n.BITMAP_METAL or
        baseline.digest(source/"speed-bench/promessi_sposi.txt")!=w.EXPECTED_FIXTURE or
        original.get("base_sha")!=phase.BASE or original.get("patch_sha256")!=w.EXPECTED_PATCH or
        original.get("effective_experts")!={"low":94,"high":701} or
        baseline.digest(phase.PATCH)!=w.EXPECTED_PATCH or
        not model.is_file() or model.stat().st_size!=baseline.MODEL_BYTES):
        raise RuntimeError("Wave 3B baseline identity mismatch")
    canary=next(r for r in prior["runs"] if r["diagnostic"] and r["mode"]=="original" and r["index_arm"]=="B")
    if canary["tokens"]!=16: raise RuntimeError("unexpected reference canary length")
    return source,model,canary

def aggregate(runs):
    result={}
    for candidate in sorted({r["candidate"] for r in runs if not r["diagnostic"]}):
        rr=[r for r in runs if not r["diagnostic"] and r["candidate"]==candidate]
        pairs=[]
        for pair in sorted({r["pair"] for r in rr}):
            a=[r for r in rr if r["pair"]==pair and r["arm_name"]=="control"]
            c=[r for r in rr if r["pair"]==pair and r["arm_name"]=="candidate"]
            if len(a)==len(c)==1:
                pairs.append({"pair":pair,"control_tps":a[0]["decode_wall_tps"],
                    "candidate_tps":c[0]["decode_wall_tps"],
                    "decode_ratio":c[0]["decode_wall_tps"]/a[0]["decode_wall_tps"],
                    "prefill_ratio":a[0]["timing"]["prefill_ms"]/c[0]["timing"]["prefill_ms"]})
        if pairs:
            result[candidate]={"pairs":pairs,
                "median_decode_ratio":statistics.median(x["decode_ratio"] for x in pairs),
                "median_prefill_ratio":statistics.median(x["prefill_ratio"] for x in pairs)}
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--previous",type=Path,help="completed Wave 3B result directory")
    p.add_argument("--out",type=Path)
    p.add_argument("--mode",choices=("probe","mid","down"),default="probe")
    p.add_argument("--probe",type=Path,help="completed probe result directory (required for mid/down)")
    p.add_argument("--pairs",type=int,choices=(2,4,6),default=2)
    p.add_argument("--seed",type=int,default=20261210)
    p.add_argument("--quiet-host",action="store_true")
    a=p.parse_args()
    if a.self_test: return self_test()
    if not(a.previous and a.out and a.quiet_host) or (a.mode!="probe" and not a.probe):
        p.error("previous, out, quiet-host required; mid/down also require probe")
    if (platform.system(),platform.machine())!=("Darwin","arm64"):
        p.error("Apple Silicon required")
    if subprocess.check_output(["sysctl","-n","hw.model"],text=True).strip()!="Mac18,5":
        p.error("this research profile is specific to Mac18,5")
    prev=a.previous.resolve()
    source,model,reference=identity(prev)
    out=a.out.resolve()
    with (Path.home()/".korgis-native-baseline.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ("ds4","ds4-server","ds4-bench","ds4-eval","llama-server","llama-cli","powermetrics"):
            if subprocess.run(["pgrep","-x",name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=1:
                raise RuntimeError("busy host: "+name)
        out.mkdir(parents=True,exist_ok=False)
        report={"status":"preflight","mode":a.mode,"previous":str(prev),"runs":[],
            "control_binary_sha256":n.BITMAP_BINARY,"model_hash_reverified":False,"seed":a.seed,
            "limitations":["single-frontier teacher-forced; fixed prompt and cache D",
                "probe records distinct dispatch signatures, not invocation counts or occupancy",
                "T=1 identifies single-row dispatches, not a phase timestamp",
                "weight_bytes is logical matrix payload per invocation (MoE T>1 unavailable)",
                "screening changes full graph policy including any applicable prefill calls",
                "screening is not an isolated kernel microbenchmark or promotion gate",
                "short bitwise canaries; full runs check cache workload, not every logit",
                "OS page-cache state and hardware regime are uncontrolled"]}
        def save():
            report["aggregate"]=aggregate(report["runs"])
            baseline.write_json(out/"summary.json",report)
        save()
        try:
            self_test()
            initial=baseline.host()
            baseline.guard(initial)
            if a.mode=="probe":
                old=b.modify
                def patched(s,indexed,profile):
                    old(s,indexed,profile)
                    return modify(s)
                try:
                    b.modify=patched
                    source,report["build"]=b.build(out/"probe-build",True,False)
                finally: b.modify=old
                save()
            else:
                probe=a.probe.resolve()
                evidence=json.loads((probe/"summary.json").read_text())
                if (evidence["status"]!="measurements_complete_review_required" or evidence["mode"]!="probe" or
                    evidence["previous"]!=str(prev) or evidence.get("parity")!="bitwise_pass"):
                    raise RuntimeError("completed matching pipeline probe required")
                probe_source=probe/"probe-build/source"
                build=evidence["build"]
                for key,path in (("ds4_metal.m","ds4_metal.m"),("ds4_bench.c","ds4_bench.c"),("qwen4.metal","metal/qwen4.metal")):
                    if baseline.digest(probe_source/path)!=build["source_sha256"][key]:
                        raise RuntimeError("probe source changed")
                if baseline.digest(probe_source/"ds4-bench")!=build["binary_sha256"] or baseline.digest(probe_source/"speed-bench/promessi_sposi.txt")!=w.EXPECTED_FIXTURE:
                    raise RuntimeError("probe binary/fixture changed")
                matching=[r for r in evidence["pipeline_probe"]["unique_dispatch_signatures"]
                          if r["kernel"]=="kernel_qwen4_moe_down" and r["T"]==1 and r["K"]==512 and r["types"][0]==12]
                if a.mode=="down":
                    if not matching: raise RuntimeError("Q4_K K512 down not observed; do not assume dtype")
                    source=probe_source
                report["probe_build"]=build
                report["probe"]=str(probe)
            report["active_binary_sha256"]=baseline.digest(source/"ds4-bench")
            baseline.guard(initial)
            initial=baseline.host()
            for _ in range(5): time.sleep(2);baseline.guard(initial)
            report["initial_host"]=initial
            def run(name,candidate,arm,pair,tokens,diagnostic,env,run_source=None):
                r=phase.run_case(out/name,run_source or source,model,"D",tokens,diagnostic,initial,extra_env=env)
                phase.check_budget(r,94,701)
                raw=(out/name/"native.log").read_text(errors="replace")
                r.update(name=name,candidate=candidate,arm_name=arm,pair=pair,index_audit=b.parse_index(raw,r),
                         binary_sha256=baseline.digest((run_source or source)/"ds4-bench"))
                if diagnostic:
                    if (r["hashes"],r["frontier_array_hash"])!=(reference["hashes"],reference["frontier_array_hash"]):
                        raise RuntimeError("bitwise parity mismatch: "+name)
                    if r["decode_delta"]!=reference["decode_delta"]:
                        raise RuntimeError("canary cache workload changed: "+name)
                elif r["decode_delta"]!=b.EXPECTED_DELTA or any(r["cache"][0][k]!=v for k,v in b.EXPECTED_PREFILL.items()):
                    raise RuntimeError("cache workload changed: "+name)
                if PROBE_ENV in env: r["pipeline_probe"]=parse_probe(raw,require_targets=(candidate=="baseline"))
                report["runs"].append(r)
                baseline.write_json(out/name/"result.json",r)
                save()
                time.sleep(2);baseline.guard(initial)
                return r
            report["status"]="canary";save()
            if a.mode=="probe":
                r=run("pipeline-canary","baseline","control",0,16,True,{PROBE_ENV:"1"})
                report["pipeline_probe"]=r["pipeline_probe"]
                report["parity"]="bitwise_pass"
            else:
                candidates=MID if a.mode=="mid" else DOWN
                run("canary-control","baseline","control",0,16,True,{})
                for name,env in candidates.items():
                    r=run("canary-"+name,name,"candidate",0,16,True,
                          {**env,PROBE_ENV:"1"},run_source=probe_source)
                    if a.mode=="down":
                        expected_nr=int(env["DS4_QWEN4_MOE_MV_NR_12"])
                        expected_sg=int(env["DS4_QWEN4_MOE_MV_NSG_12"])
                        observed=[x for x in r["pipeline_probe"]["unique_dispatch_signatures"]
                                  if x["kernel"]=="kernel_qwen4_moe_down" and x["T"]==1 and x["K"]==512 and x["types"][0]==12]
                        if not observed or any(x["specialized"]!=1 or x["nr"]!=expected_nr or x["simd_groups"]!=expected_sg for x in observed):
                            raise RuntimeError("requested down specialization not effective: "+name)
                    else:
                        expected_nr=int(env["DS4_QWEN4_Q4K_MID_NR"])
                        expected_sg=int(env["DS4_QWEN4_Q4K_MID_NSG"])
                        observed=[x for x in r["pipeline_probe"]["unique_dispatch_signatures"]
                                  if x["kernel"] in ("kernel_qwen4_moe_mid_q4k","kernel_qwen4_moe_mid_q4k_nr1") and x["T"]==1]
                        if not observed or any(x["nr"]!=expected_nr or x["simd_groups"]!=expected_sg for x in observed):
                            raise RuntimeError("requested mid geometry not effective: "+name)
                report["parity"]="bitwise_pass";report["status"]="screening";save()
                rng=random.Random(a.seed)
                order={name:b.orders(a.pairs,a.seed+i) for i,name in enumerate(candidates)}
                for pair in range(1,a.pairs+1):
                    names=list(candidates);rng.shuffle(names)
                    for name in names:
                        for arm in order[name][pair-1]:
                            run(f"p{pair:02}-{name}-{arm}",name,"control" if arm=="A" else "candidate",
                                pair,256,False,{} if arm=="A" else candidates[name])
            report["status"]="measurements_complete_review_required";save()
        except BaseException as e:
            report["status"]="stopped";report["error"]=str(e);save();raise
        finally:
            print("KN_M6_PIPELINE_SUMMARY="+str(out/"summary.json"),flush=True)

if __name__=="__main__":
    main()
