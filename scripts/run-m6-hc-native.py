#!/usr/bin/env python3
"""Wave 5C.2 native HC candidate A/B; requires passing isolated operator evidence."""
import argparse
import fcntl
import importlib.util
import json
from pathlib import Path
import platform
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("operators",ROOT/"scripts/run-m6-operator-microbench.py")
op=importlib.util.module_from_spec(spec);spec.loader.exec_module(op)
screen=op.g.wave
n,b,w,phase,baseline=screen.n,screen.b,screen.w,screen.phase,screen.baseline
ENV="DS4_KN_HC_REUSE_NSG"

def modify(source):
    metal=source/"ds4_metal.m";shader=source/"metal/qwen4.metal"
    s=metal.read_text()
    if baseline.digest(metal)!=n.BITMAP_METAL or shader.read_text()!=op.pinned("metal/qwen4.metal"):
        raise RuntimeError("bitmap or shader identity mismatch")
    s=w.replace_once(s,"    QWEN4_K_HC_GATE_MIX_BF16,\n",
        "    QWEN4_K_HC_GATE_MIX_BF16,\n    QWEN4_K_KN_HC_BF16_REUSE,\n")
    s=w.replace_once(s,'    "kernel_qwen4_hc_gate_mix_bf16",\n',
        '    "kernel_qwen4_hc_gate_mix_bf16",\n    "kernel_kn_hc_bf16_reuse",\n')
    start=s.index("int ds4_gpu_qwen4_hc_gate_mix_tensor(")
    end=s.index("int ds4_gpu_qwen4_hc_combine_tensor(",start)
    r=s[start:end]
    r=w.replace_once(r,'    const bool pair = n_tokens == 2u && getenv("DS4_QWEN4_NO_HC_PAIR") == NULL;',
        '''    const char *kn_sg=getenv("DS4_KN_HC_REUSE_NSG");
    if (kn_sg && n_tokens==1u && weight_type==30u && n_embd==2048u && n_hc==4u && n_rank==256u) {
        const unsigned sg=!strcmp(kn_sg,"2")?2u:!strcmp(kn_sg,"4")?4u:!strcmp(kn_sg,"8")?8u:0u;
        if(!sg)return 0;
        return qwen4_dispatch(QWEN4_K_KN_HC_BF16_REUSE,&args,sizeof(args),b,4,
            MTLSizeMake((n_embd+sg-1u)/sg,1,1),MTLSizeMake(sg*32u,1,1),0);
    }
    const bool pair = n_tokens == 2u && getenv("DS4_QWEN4_NO_HC_PAIR") == NULL;''')
    s=s[:start]+r+s[end:]
    start=s.index("static int qwen4_dispatch_resident(")
    stop=s.index("        int owned = 0;\n        id<MTLCommandBuffer> cb",start)
    s=s[:stop]+'''        if (kernel==QWEN4_K_KN_HC_BF16_REUSE) {
            if (pipeline.threadExecutionWidth!=32u ||
                tg.width>pipeline.maxTotalThreadsPerThreadgroup ||
                pipeline.staticThreadgroupMemoryLength+tg_mem>[g_device maxThreadgroupMemoryLength]) {
                fprintf(stderr,"kn-hc-reuse pipeline unsupported\\n");
                return 0;
            }
            static bool kn_logged=false;
            if(!kn_logged){
                kn_logged=true;
                fprintf(stderr,"kn-hc-reuse threads=%lu static_mem=%lu\\n",
                    (unsigned long)tg.width,(unsigned long)pipeline.staticThreadgroupMemoryLength);
            }
        }
'''+s[stop:]
    metal.write_text(s);shader.write_text(shader.read_text()+"\n"+op.HC)
    return {p.name:baseline.digest(p) for p in (metal,shader,source/"ds4_bench.c")}

def eligible(e,sg):
    if e.get("status")!="measurements_complete_review_required" or e.get("mode")!="hc" or e.get("base_sha")!=phase.BASE:
        raise RuntimeError("completed matching HC microbenchmark required")
    if len(e.get("checks",[]))!=4:raise RuntimeError("missing HC check evidence")
    v={2:1,4:2,8:3}[sg]
    check=next((x for x in e["checks"] if x["op"]==0 and x["variant"]==v),None)
    result=next((x for x in e["summaries"] if x["op"]==0 and x["variant"]==v),None)
    if not check or not check["bitwise"] or not result or len(result["ratios"])!=4:
        raise RuntimeError("selected HC variant lacks parity/timing")
    if result["median_speedup"]<1.10 or min(result["ratios"])<=1.0:
        raise RuntimeError("selected HC variant lacks consistent >=10% median microbenchmark gain")
    return result

def self_test():
    e={"status":"measurements_complete_review_required","mode":"hc","base_sha":phase.BASE,
       "checks":[{"op":0,"variant":i,"bitwise":True} for i in range(4)],
       "summaries":[{"op":0,"variant":2,"ratios":[1.2]*4,"median_speedup":1.2}]}
    assert eligible(e,4)["median_speedup"]==1.2
    try:eligible(e,8)
    except RuntimeError:pass
    else:raise AssertionError("unqualified candidate admitted")
    print("KN_M6_HC_NATIVE_SELFTEST=PASS")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--self-test",action="store_true")
    p.add_argument("--previous",type=Path);p.add_argument("--microbench",type=Path)
    p.add_argument("--out",type=Path);p.add_argument("--groups",type=int,choices=(2,4,8))
    p.add_argument("--pairs",type=int,choices=(2,4,6),default=6);p.add_argument("--quiet-host",action="store_true")
    a=p.parse_args()
    if a.self_test:return self_test()
    if not(a.previous and a.microbench and a.out and a.groups and a.quiet_host):p.error("previous, microbench, out, groups, quiet-host required")
    if (platform.system(),platform.machine())!=("Darwin","arm64"):p.error("Apple Silicon required")
    prev=a.previous.resolve();_,model,ref=screen.identity(prev)
    evidence=json.loads((a.microbench/"summary.json").read_text())
    if baseline.digest(a.microbench/"operator.metal")!=evidence["source_sha256"] or (a.microbench/"operator.metal").read_text()!=op.metal_source("hc"):
        raise RuntimeError("microbenchmark source identity mismatch")
    selection=eligible(evidence,a.groups)
    out=a.out.resolve()
    with (Path.home()/".korgis-native-baseline.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ("ds4","ds4-server","ds4-bench","ds4-eval","llama-server","llama-cli","powermetrics"):
            if subprocess.run(["pgrep","-x",name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=1:
                raise RuntimeError("busy host: "+name)
        out.mkdir(parents=True,exist_ok=False)
        report={"status":"building","previous":str(prev),"microbench":str(a.microbench.resolve()),"selection":selection,
            "groups":a.groups,"orders":b.orders(a.pairs,20261210),"runs":[],
            "limitations":["only T1 BF16 E2048/hc4/rank256; both arms use same isolated build",
                "short exact teacher-forced logits canary; full runs check cache workload",
                "host regime may vary; no automatic acceptance or default activation"]}
        def save():
            report["aggregate"]=screen.aggregate(report["runs"])
            baseline.write_json(out/"summary.json",report)
        save()
        try:
            self_test();initial=baseline.host();baseline.guard(initial)
            old=b.modify
            def patched(s,indexed,profile):
                old(s,indexed,profile);return modify(s)
            try:
                b.modify=patched;source,report["build"]=b.build(out/"native-build",True,False)
            finally:b.modify=old
            baseline.guard(initial);save()
            for _ in range(5):time.sleep(2);baseline.guard(initial)
            def run(arm,pair,tokens,canary):
                name=("canary" if canary else f"p{pair:02}")+"-"+arm
                env={ENV:str(a.groups)} if arm=="B" else {}
                r=phase.run_case(out/name,source,model,"D",tokens,canary,initial,extra_env=env)
                phase.check_budget(r,94,701)
                raw=(out/name/"native.log").read_text(errors="replace")
                r.update(name=name,candidate=f"hc-sg{a.groups}",arm_name="candidate" if arm=="B" else "control",
                         pair=pair,index_audit=b.parse_index(raw,r))
                expected=f"kn-hc-reuse threads={a.groups*32} "
                if (arm=="B")!=(expected in raw):raise RuntimeError("HC dispatch activation mismatch")
                if canary:
                    if (r["hashes"],r["frontier_array_hash"],r["decode_delta"])!=(ref["hashes"],ref["frontier_array_hash"],ref["decode_delta"]):
                        raise RuntimeError("bitwise canary mismatch")
                elif r["decode_delta"]!=b.EXPECTED_DELTA or any(r["cache"][0][k]!=v for k,v in b.EXPECTED_PREFILL.items()):
                    raise RuntimeError("cache workload changed")
                report["runs"].append(r);baseline.write_json(out/name/"result.json",r);save()
                time.sleep(2);baseline.guard(initial)
            report["status"]="canary";save()
            for arm in "AB":run(arm,0,16,True)
            report["parity"]="bitwise_pass";report["status"]="screening";save()
            for pair,order in enumerate(report["orders"],1):
                for arm in order:run(arm,pair,256,False)
            report["status"]="measurements_complete_review_required";save()
        except BaseException as e:
            report["status"]="stopped";report["error"]=str(e);save();raise
        finally:print("KN_M6_HC_NATIVE_SUMMARY="+str(out/"summary.json"),flush=True)

if __name__=="__main__":main()
