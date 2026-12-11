#!/usr/bin/env python3
"""P0 matched inference campaigns on frozen DS4 vs experimental Korgis.

No release changes. Build isolation, guarded sequential physical runs.
"""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import platform
import random
import re
import statistics
import subprocess
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("wave8",ROOT/"scripts/run-m6-wave8.py")
v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
r,b,w,phase,baseline,screen=v.r,v.b,v.w,v.phase,v.baseline,v.screen
p=r.p
WAVE8={"ds4_metal.m":"b6a4c1c978fe61ab4476270cb112191485ff4c61f0f3b54992ec62821cd21a4e",
       "ds4_bench.c":"8cd2d152e99d9040e5d757dc140e939df24222a0f2c4b3cc3c874918e128df86",
       "kn_recount.h":"fe599547d3631de4ed489a000e9ad0a92294707ef90f7362d68da9f007861573",
       "kn_wave8_gpu.inc":"b668d8c6cd40d8ce389369a57bb3d1660938bc798b301337fe8ea5d07261ef95"}
GDN="DS4_KN_GDN_PAIR"
# Exact bytes for pinned mixed Q4_K routed model: gate/up/down each 589824.
EXPERT=1769472
STAGING=2*256*EXPERT
def slots(gib):return ((gib<<30)-STAGING)//EXPERT
def fixed(sample):
    return v.config(4,4,4,"utility",sample=sample,gpu=sample)

def build_reference(out):
    out.mkdir();source=out/"source";source.mkdir()
    with subprocess.Popen(["git","-C",str(ROOT),"archive",phase.BASE],stdout=subprocess.PIPE) as archive:
        tar=subprocess.run(["tar","-xf","-","-C",str(source)],stdin=archive.stdout)
        archive.stdout.close()
        if tar.returncode or archive.wait():raise RuntimeError("reference archive failed")
    with (out/"build.log").open("w") as log:
        subprocess.run(["make","-j",str(max(1,(os.cpu_count() or 2)-1)),"ds4-bench"],
            cwd=source,stdout=log,stderr=subprocess.STDOUT,check=True)
    if baseline.digest(source/"speed-bench/promessi_sposi.txt")!=w.EXPECTED_FIXTURE:
        raise RuntimeError("reference fixture mismatch")
    return source,{"base_sha":phase.BASE,"binary_sha256":baseline.digest(source/"ds4-bench"),
                   "source_sha256":{k:baseline.digest(source/k) for k in ("ds4.c","ds4_metal.m","ds4_bench.c","metal/qwen4.metal")}}

def modify(source,mode,bitmap_source):
    if v.modify(source)!=WAVE8:raise RuntimeError("Wave 8 source identity mismatch")
    metal=source/"ds4_metal.m";core=source/"ds4.c";bench=source/"ds4_bench.c"
    if mode=="down":
        # Reuse the earlier exact dispatch specialization, but on the
        # qualified worker build; apply only its resident dispatch function.
        with tempfile.TemporaryDirectory() as td:
            td=Path(td)
            for name in ("ds4_metal.m","ds4_bench.c"):
                (td/name).write_bytes((bitmap_source/name).read_bytes())
            p.modify(td,"down")
            base=(bitmap_source/"ds4_metal.m").read_text()
            cand=(td/"ds4_metal.m").read_text()
            def region(s):
                a=s.index("static int qwen4_dispatch_resident(")
                z=s.index("static int qwen4_dispatch(",a)
                return s[a:z]
            changed=w.replace_once(region(cand),"const bool kn_down=kn_policy && kernel==QWEN4_K_MOE_DOWN && addresses",
                "const bool kn_down=kn_policy && __atomic_load_n(&kn_w8_phase,__ATOMIC_ACQUIRE)==1 && kernel==QWEN4_K_MOE_DOWN && addresses")
            metal.write_text(w.replace_once(metal.read_text(),region(base),changed))
    if mode=="gdn":
        # Same existing BF16 paired-row helper and row reduction; one dispatch
        # instead of two independent QKV/Z launches. No new weight layout.
        # Mark decode phase only at existing bench boundary.
        s=core.read_text()
        start=s.index("static bool qwen4_graph_linear(")
        end=s.index("/* Internal dense and sparse ranges",start)
        g=s[start:end]
        g=w.replace_once(g,"    bool paired = false;",
            """    bool paired = false;
#ifdef __APPLE__
    extern int kn_p0_gdn_decode(void);
    if (T==1u && !g->mtp_R && kn_p0_gdn_decode() &&
        l->lin_qkv->type==DS4_TENSOR_BF16 && l->lin_gate->type==DS4_TENSOR_BF16 &&
        l->lin_qkv->dim[0]==2048u && l->lin_gate->dim[0]==2048u &&
        l->lin_qkv->dim[1]==8192u && l->lin_gate->dim[1]==4096u) {
        ds4_gpu_tensor *outs[2]={g->qkv,g->z};
        const uint64_t offs[2]={l->lin_qkv->abs_offset,l->lin_gate->abs_offset};
        const uint32_t types[2]={DS4_TENSOR_BF16,DS4_TENSOR_BF16};
        const uint32_t rows[2]={8192u,4096u};
        if(!ds4_gpu_qwen4_multi_gemv_tensor(g->mixed,1u,2048u,2u,outs,m->map,m->size,offs,types,rows))
            return false;
        paired=true;
        extern void kn_p0_gdn_count(void);
        kn_p0_gdn_count();
    }
#endif""")
        core.write_text(s[:start]+g+s[end:])
        # Upstream multi-output GEMV otherwise falls through to per-row
        # qwen4_row_dot, losing the original paired-row fast path. Preserve
        # the exact qwen4_bf16_rows<true> path for the two aligned matrices.
        shader=source/"metal/qwen4.metal";ms=shader.read_text()
        anchor="    if (args.n_out == 1 && args.types[0] == 30 && r0 + 1 < total) {"
        ms=w.replace_once(ms,anchor,'''    if (args.n_tokens == 1 && args.n_out == 2 &&
        args.in_dim == 2048u && args.types[0] == 30u && args.types[1] == 30u &&
        args.out_rows[0] == 8192u && args.out_rows[1] == 4096u && r0 + 1 < total) {
        const bool second = r0 >= args.out_rows[0];
        const uint row = second ? r0 - args.out_rows[0] : r0;
        device const ushort *w = (device const ushort *)(second ? w1 : w0) + (uint64_t)row * args.in_dim;
        device float *o = second ? o1 : o0;
        const float2 val = qwen4_bf16_rows<true>(w, xt, args.in_dim, tiisg);
        if (tiisg == 0) {
            o[row] = val.x;
            o[row + 1] = val.y;
        }
        return;
    }
'''+anchor)
        shader.write_text(ms)
        s=metal.read_text()
        a="static int ds4_gpu_stream_expert_pread_pool_enabled(void) {"
        s=w.replace_once(s,a,'''static uint64_t kn_p0_gdn_calls;
int kn_p0_gdn_decode(void){
    static int enabled=-1;
    if(enabled<0)enabled=getenv("DS4_KN_GDN_PAIR")!=NULL;
    return enabled && __atomic_load_n(&kn_w8_phase,__ATOMIC_ACQUIRE)==1;
}
void kn_p0_gdn_count(void){kn_p0_gdn_calls++;}
void kn_p0_gdn_dump(void){
    fprintf(stderr,"kn-p0-gdn calls=%llu\\n",(unsigned long long)kn_p0_gdn_calls);
}
'''+a)
        metal.write_text(s)
        s=bench.read_text()
        s=w.replace_once(s,"        kn_r_dump();kn_w8_gpu_dump();kn_w8_pool_dump();",
            "        kn_r_dump();kn_w8_gpu_dump();kn_w8_pool_dump();\n"
            "        {extern void kn_p0_gdn_dump(void);kn_p0_gdn_dump();}")
        bench.write_text(s)
    return {f:baseline.digest(source/f) for f in ("ds4.c","ds4_metal.m","ds4_bench.c","kn_recount.h","kn_wave8_gpu.inc","metal/qwen4.metal")}

def parity(result,ref,native_ref=False):
    hashes=result["decode_hashes"] if native_ref else result["hashes"]
    frontier=result["frontier_logits_sha256"] if native_ref else result["frontier_array_hash"]
    if hashes!=ref["hashes"] or frontier!=ref["frontier_array_hash"]:
        raise RuntimeError("16-token reference logits parity mismatch")

def check_reads(result,target):
    phase.check_budget(result,94,slots(target))
    d=result["decode_delta"]
    if result["tokens"]==256 and (d["hits"]+d["misses"]!=b.EXPECTED_DELTA["hits"]+b.EXPECTED_DELTA["misses"]):
        raise RuntimeError("routing lookup count changed")
    if any(result["cache"][0][k]!=value for k,value in b.EXPECTED_PREFILL.items()):
        raise RuntimeError("prefill workload changed")
    if target==2 and result["tokens"]==256 and d!=b.EXPECTED_DELTA:
        raise RuntimeError("standard cache D workload changed")
    raw=result["plans"][-1]
    if raw["cache_experts"]!=slots(target):raise RuntimeError("requested capacity capped")

def normalize(result,n,reference=False):
    m=result["metrics"] if reference else result["native"]
    return {"prefill_tps":m["prefill_tps"],"decode_tps":m["gen_tps"],
            "first_step_ms":m["gen_first_ms"],"steady_tps":m["gen_steady_tps"],
            "estimated_first_token_ms":512000/m["prefill_tps"]+m["gen_first_ms"],
            "estimated_inference_ms":512000/m["prefill_tps"]+1000*n/m["gen_tps"]}

def aggregate(runs):
    rr=[x for x in runs if not x["diagnostic"]]
    result={}
    for name in sorted({x["candidate"] for x in rr}):
        rows=[x for x in rr if x["candidate"]==name];pairs=[]
        for i in sorted({x["pair"] for x in rows}):
            a=[x for x in rows if x["pair"]==i and x["arm_name"]=="control"]
            z=[x for x in rows if x["pair"]==i and x["arm_name"]=="candidate"]
            if len(a)!=1 or len(z)!=1:continue
            a,z=a[0]["common"],z[0]["common"]
            pairs.append({"pair":i,"control":a,"candidate":z,
                "decode_ratio":z["decode_tps"]/a["decode_tps"],
                "prefill_ratio":z["prefill_tps"]/a["prefill_tps"],
                "inference_time_ratio":z["estimated_inference_ms"]/a["estimated_inference_ms"]})
        if pairs:
            result[name]={"pairs":pairs,**{"median_"+k:statistics.median(x[k] for x in pairs)
                for k in ("decode_ratio","prefill_ratio","inference_time_ratio")},
                "slow_runs":{arm:sum(x["common"]["decode_tps"]<15 for x in rows if x["arm_name"]==arm)
                             for arm in ("control","candidate")}}
    return result

def self_test():
    assert [slots(x) for x in (1,2,4,6,8,12)]==[94,701,1915,3128,4342,6769]
    v.self_test()
    assert aggregate([])=={}
    m={"prefill_tps":256.0,"gen_tps":20.0,"gen_first_ms":50.0,"gen_steady_tps":20.0}
    assert normalize({"native":m},256)["estimated_inference_ms"]==14800
    assert normalize({"metrics":m},16,True)["estimated_inference_ms"]==2800
    print("KN_P0_SELFTEST=PASS (parser only)")

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--self-test",action="store_true");a.add_argument("--mode",choices=("baseline","cache","down","gdn"))
    a.add_argument("--previous",type=Path);a.add_argument("--out",type=Path)
    a.add_argument("--microbench",type=Path);a.add_argument("--target",type=int,choices=(4,6,8,12),default=4)
    a.add_argument("--pairs",type=int,choices=(2,4,6,8),default=6)
    a.add_argument("--candidate",choices=("static","adaptive"),help="select one MoE Down variant")
    a.add_argument("--prior-cache",type=Path,help="completed immediately smaller cache campaign, required above 4 GiB")
    a.add_argument("--unsampled",action="store_true");a.add_argument("--quiet-host",action="store_true")
    args=a.parse_args()
    if args.self_test:return self_test()
    if not(args.mode and args.previous and args.out and args.quiet_host):a.error("mode, previous, out, quiet-host required")
    if args.mode=="down" and not args.microbench:a.error("down requires qualified MoE microbench directory")
    if args.candidate and args.mode!="down":a.error("candidate only applies to down")
    if args.mode=="cache" and args.target>4 and not args.prior_cache:a.error("larger cache requires previous completed smaller cache campaign")
    if (platform.system(),platform.machine())!=("Darwin","arm64") or subprocess.check_output(["sysctl","-n","hw.model"],text=True).strip()!="Mac18,5":
        a.error("Mac18,5 required")
    bitmap,model,ref=screen.identity(args.previous.resolve())
    sample=not args.unsampled and args.mode!="baseline"
    env=fixed(sample);mode=args.mode
    if mode=="baseline":cases={"reference-vs-consolidated":({},env)}
    elif mode=="cache":cases={f"cache-{args.target}-vs-2":(env,env)}
    elif mode=="down":cases={k:(env,{**env,p.DOWN:k}) for k in ("static","adaptive") if not args.candidate or k==args.candidate}
    else:cases={"gdn-pair":(env,{**env,GDN:"1"})}
    out=args.out.resolve()
    with (Path.home()/".korgis-native-baseline.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ("ds4","ds4-server","ds4-bench","ds4-eval","llama-server","llama-cli","powermetrics"):
            if subprocess.run(["pgrep","-x",name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=1:
                raise RuntimeError("busy host: "+name)
        out.mkdir(parents=True,exist_ok=False)
        report={"status":"preflight","mode":mode,"previous":str(args.previous.resolve()),"cases":cases,"runs":[],
            "target_gib":args.target if mode=="cache" else None,"sample":sample,
            "limitations":["reference is rebuilt unmodified frozen source, not a publisher binary",
              "native CSV common metrics; estimated first token/inference excludes startup and HTTP",
              "all pairs including slow regimes, no post-hoc filtering; baseline unsampled both arms",
              "cache target includes staging; admission/pressure/64MiB swap guard unchanged",
              "one requested cache increase per invocation; stop on pressure, mlock/cap or parity failure",
              "16-token teacher-forced parity, not general task quality; no promotion"]}
        def save():
            report["aggregate"]=aggregate(report["runs"])
            baseline.write_json(out/"summary.json",report)
        save()
        try:
            self_test();initial=baseline.host();baseline.guard(initial)
            if mode=="cache" and args.target>4:
                previous=json.loads((args.prior_cache.resolve()/"summary.json").read_text())
                smaller={6:4,8:6,12:8}[args.target]
                if previous.get("status")!="measurements_complete_review_required" or previous.get("parity")!="bitwise_pass" or previous.get("mode")!="cache" or previous.get("target_gib")!=smaller or previous.get("previous")!=str(args.previous.resolve()):
                    raise RuntimeError("immediately smaller cache campaign not qualified")
                report["prior_cache"]=str(args.prior_cache.resolve())
            if sample:r.native_probe(out)
            if mode=="down":report["isolated_moe_gate"]=p.qualify_moe(args.microbench.resolve())
            if mode=="baseline":reference,report["reference_build"]=build_reference(out/"reference-build")
            old=b.modify
            def patch(source,indexed,profile):
                old(source,indexed,profile);return modify(source,mode,bitmap)
            try:b.modify=patch;source,report["candidate_build"]=b.build(out/"native-build",True,False)
            finally:b.modify=old
            baseline.guard(initial);save()
            for _ in range(5):time.sleep(2);baseline.guard(initial)
            workloads={}
            def run(name,arm,pair,n,canary):
                label=("canary" if canary else f"p{pair:02}")+"-"+name+"-"+arm
                directory=out/label;is_ref=mode=="baseline" and arm=="A"
                target=args.target if mode=="cache" and arm=="B" else 2
                extra=cases[name][arm=="B"]
                if is_ref:
                    result=baseline.run_case("reference",reference,model,reference/"speed-bench/promessi_sposi.txt",
                                             directory,512,n,canary,initial,2,128)
                    raw=(directory/"native.log").read_text(errors="replace")
                    if result["cache_plans"][-1]["cache_experts"]!=701 or "could not mlock all buffers" in raw:
                        raise RuntimeError("reference capacity mismatch or mlock")
                    if canary:parity(result,ref,True)
                    result["reference_note"]="frozen unmodified source; cache phase counters and regime unavailable"
                else:
                    old_arm=phase.ARMS["D"];phase.ARMS["D"]=(target,1)
                    try:result=phase.run_case(directory,source,model,"D",n,canary,initial,extra_env=extra)
                    finally:phase.ARMS["D"]=old_arm
                    raw=(directory/"native.log").read_text(errors="replace")
                    result["role_audit"]=r.audit(raw,extra);result["pool_audit"]=v.pool_audit(raw,extra,require_peak=not canary)
                    result["index_audit"]=b.parse_index(raw,result)
                    if canary:
                        phase.check_budget(result,94,slots(target));parity(result,ref)
                        if target==2 and result["decode_delta"]!=ref["decode_delta"]:
                            raise RuntimeError("2 GiB canary workload changed")
                    else:
                        check_reads(result,target)
                        sig=result["decode_delta"]
                        if workloads.setdefault(target,sig)!=sig:raise RuntimeError("same-budget workload changed")
                    if sample:
                        rec=r.parse(raw,n,4,result["role_audit"]["coordinator_tid"])
                        gpu=v.parse_gpu(raw,n,result["decode_delta"]["pread_bytes"],rec)
                        result["recount"]=rec;result["gpu_blocks"]=gpu
                        baseline.write_json(directory/"recount.json",rec)
                        baseline.write_json(directory/"gpu-blocks.json",gpu)
                    if mode=="down":
                        # Canary may not hit both adaptive branches; full runs must.
                        if canary and extra.get(p.DOWN)=="adaptive":
                            rows=re.findall(r"^kn-down slots=(\d+) nr=(\d+) sg=(\d+) dim=(\d+)$",raw,re.M)
                            if not rows or any((int(nr),int(sg),int(dim))!=((4,8,512) if int(sl)>=5 else (2,4,512)) for sl,nr,sg,dim in rows):
                                raise RuntimeError("adaptive canary geometry")
                        else:result["down_audit"]=p.down_audit(raw,extra)
                    if mode=="gdn":
                        calls=re.findall(r"^kn-p0-gdn calls=(\d+)$",raw,re.M)
                        if calls!=[str(30*n if GDN in extra else 0)]:raise RuntimeError("GDN paired projection coverage mismatch")
                        result["gdn_pair_calls"]=int(calls[0])
                result.update(name=label,candidate=name,pair=pair,arm_name="candidate" if arm=="B" else "control",
                              target_gib=target,common=normalize(result,n,is_ref))
                report["runs"].append(result);baseline.write_json(directory/"result.json",result);save()
                time.sleep(2);baseline.guard(initial)
            report["status"]="canary";save()
            for name in cases:
                for arm in "AB":run(name,arm,0,16,True)
            report["parity"]="bitwise_pass";report["status"]="screening";save()
            orders={name:b.orders(args.pairs,20261211+i) for i,name in enumerate(cases)}
            report["orders"]=orders
            rng=random.Random(20261211)
            for i in range(1,args.pairs+1):
                names=list(cases);rng.shuffle(names)
                for name in names:
                    for arm in orders[name][i-1]:run(name,arm,i,256,False)
            report["status"]="measurements_complete_review_required";save()
        except BaseException as e:
            report["status"]="stopped";report["error"]=str(e);save();raise
        finally:print("KN_P0_SUMMARY="+str(out/"summary.json"),flush=True)

if __name__=="__main__":main()
