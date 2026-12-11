#!/usr/bin/env python3
"""Wave 9: role causality, six-worker cap and conditional recovery vs sham.

Only isolated benchmark builds, preserving Wave 8 cache, staging and model.
"""
import argparse
import fcntl
import importlib.util
import json
import math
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
r,screen,b,w,phase,baseline=v.r,v.screen,v.b,v.w,v.phase,v.baseline
THREADS,PREFILL,DECODE,QOS,RECOUNT,GPU=v.THREADS,v.PREFILL,v.DECODE,v.QOS,v.RECOUNT,v.GPU
TARGET="DS4_KN_RECOVERY_TARGET"
FORCE="DS4_KN_RECOVERY_FORCE_STEP"
COORD=r.COORD
HEADER=ROOT/"experiments/kn_wave9_control.h"
WAVE8_HASHES={
    "ds4_metal.m":"b6a4c1c978fe61ab4476270cb112191485ff4c61f0f3b54992ec62821cd21a4e",
    "ds4_bench.c":"8cd2d152e99d9040e5d757dc140e939df24222a0f2c4b3cc3c874918e128df86",
    "kn_recount.h":"fe599547d3631de4ed489a000e9ad0a92294707ef90f7362d68da9f007861573",
    "kn_wave8_gpu.inc":"b668d8c6cd40d8ce389369a57bb3d1660938bc798b301337fe8ea5d07261ef95",
}
def fixed(cap,pre,dec,qos="initiated"):
    return v.config(cap,pre,dec,qos,gpu=True)

F4=fixed(4,4,4)
B4=fixed(4,4,4,"background")
N9=fixed(9,9,9)
MODES={
    "cause":{
        "coordinator-background":(F4,{**F4,COORD:"background"}),
        "both-background":(B4,{**B4,COORD:"background"}),
    },
    "static":{
        "decode-6-vs-9":(N9,fixed(9,9,6)),
        "decode-6-vs-4":(fixed(9,9,4),fixed(9,9,6)),
    },
    "recovery":{
        "recover-4":({**N9,TARGET:"9"},{**N9,TARGET:"4"}),
        "recover-6":({**N9,TARGET:"9"},{**N9,TARGET:"6"}),
    },
}
POOL_EXT=r'''
#define KN_W9_POOL_MARKS 65u
static unsigned kn_w9_pool_n;
static struct {unsigned step,cap,busy; uint64_t hist[10];} kn_w9_pool_marks[KN_W9_POOL_MARKS];

void kn_w9_pool_mark(unsigned step){
    unsigned i=kn_w9_pool_n++;
    if(i>=KN_W9_POOL_MARKS || step!=i*16u)abort();
    pthread_mutex_lock(&g_stream_expert_pread_pool_mutex);
    kn_w9_pool_marks[i].step=step;
    kn_w9_pool_marks[i].cap=__atomic_load_n(&kn_w8_active_cap,__ATOMIC_ACQUIRE);
    kn_w9_pool_marks[i].busy=g_stream_expert_pread_pool_remaining_workers!=0 ||
                             g_stream_expert_pread_pool_tasks!=NULL;
    for(unsigned j=2;j<=9;j++)kn_w9_pool_marks[i].hist[j]=kn_w8_hist[1][j];
    pthread_mutex_unlock(&g_stream_expert_pread_pool_mutex);
}
int kn_w9_pool_set(unsigned cap){
    int ok=0;
    pthread_mutex_lock(&g_stream_expert_pread_pool_mutex);
    if((cap==4 || cap==6 || cap==9) &&
       __atomic_load_n(&kn_w8_phase,__ATOMIC_ACQUIRE)==1 &&
       __atomic_load_n(&kn_w8_active_cap,__ATOMIC_ACQUIRE)==9 &&
       g_stream_expert_pread_pool_initialized &&
       g_stream_expert_pread_pool_thread_count==9 &&
       !g_stream_expert_pread_pool_stopping &&
       !g_stream_expert_pread_pool_remaining_workers &&
       g_stream_expert_pread_pool_tasks==NULL){
        __atomic_store_n(&kn_w8_active_cap,cap,__ATOMIC_RELEASE);
        ok=1;
    }
    pthread_mutex_unlock(&g_stream_expert_pread_pool_mutex);
    return ok;
}
void kn_w9_pool_dump(void){
    for(unsigned i=0;i<kn_w9_pool_n;i++){
        fprintf(stderr,"kn-w9-pool-mark %u %u %u",kn_w9_pool_marks[i].step,
            kn_w9_pool_marks[i].cap,kn_w9_pool_marks[i].busy);
        for(unsigned j=2;j<=9;j++)fprintf(stderr," %llu",(unsigned long long)kn_w9_pool_marks[i].hist[j]);
        fputc('\n',stderr);
    }
}
'''

def modify(source):
    if v.modify(source)!=WAVE8_HASHES:raise RuntimeError("qualified Wave 8 source identity mismatch")
    metal=source/"ds4_metal.m";s=metal.read_text()
    anchor="static int ds4_gpu_stream_expert_pread_pool_enabled(void) {"
    s=w.replace_once(s,anchor,POOL_EXT+"\n"+anchor)
    metal.write_text(s)
    bench=source/"ds4_bench.c";s=bench.read_text()
    s=w.replace_once(s,'#include "kn_recount.h"','#include "kn_recount.h"\n#include "kn_wave9_control.h"\n'
        'extern void kn_w9_pool_mark(unsigned),kn_w9_pool_dump(void);')
    s=w.replace_once(s,"(cfg.gen_tokens!=16 && cfg.gen_tokens!=256)","(cfg.gen_tokens!=16 && cfg.gen_tokens!=64 && cfg.gen_tokens!=256 && cfg.gen_tokens!=1024)")
    s=w.replace_once(s,"    kn_w8_pool_config();","    kn_w8_pool_config();\n    kn_w9_init((unsigned)cfg.gen_tokens);")
    s=w.replace_once(s,"        kn_w8_gpu_begin();kn_w8_gpu_mark(0);",
        "        kn_w8_gpu_begin();kn_w8_gpu_mark(0);kn_w9_pool_mark(0);")
    s=w.replace_once(s,"            if (kn_r_on && gen_done>0 && gen_done%16==0)kn_r_snapshot((unsigned)gen_done);",
        "            if (kn_r_on && gen_done>0 && gen_done%16==0){\n"
        "                kn_w9_pool_mark((unsigned)gen_done);\n"
        "                kn_r_snapshot((unsigned)gen_done);\n"
        "                kn_w9_after_snapshot((unsigned)gen_done);\n"
        "            }")
    s=w.replace_once(s,"        kn_r_dump();kn_w8_gpu_dump();kn_w8_pool_dump();",
        "        kn_r_dump();kn_w8_gpu_dump();kn_w8_pool_dump();kn_w9_pool_dump();kn_w9_dump();")
    bench.write_text(s)
    header=source/"kn_recount.h";header.write_text(w.replace_once(header.read_text(),"#define KN_R_SAMPLES 17","#define KN_R_SAMPLES 65"))
    inc=source/"kn_wave8_gpu.inc";s=inc.read_text()
    s=w.replace_once(s,"#define KN_W8_MAX_CB 32768u","#define KN_W8_MAX_CB 131072u")
    s=w.replace_once(s,"#define KN_W8_MARKS 17u","#define KN_W8_MARKS 65u")
    inc.write_text(s)
    control=source/HEADER.name;control.write_bytes(HEADER.read_bytes())
    return {f.name:baseline.digest(f) for f in (metal,bench,header,inc,control)}

def first_trigger(blocks,tokens):
    streak=0
    for block in blocks:
        step=block["end_token"]
        e=block["coordinator"]["efficiency_share"]
        slow=step>16 and block["elapsed_tps"]<15 and e is not None and e>=.8
        streak=streak+1 if slow else 0
        if streak>=2 and step+64<=tokens:return step
    return 0

def recovery_audit(raw,env,rec,tokens):
    rows=re.findall(r"^kn-w9-recovery target=(\d+) step=(\d+) reason=(\d+) ok=(\d+) tps=([0-9.]+) eff=([0-9.]+)$",raw,re.M)
    if TARGET not in env:
        if rows:raise RuntimeError("unexpected recovery activation")
        return None
    if len(rows)!=1:raise RuntimeError("missing recovery event")
    target,step,reason,ok=map(int,rows[0][:4]);tps,eff=map(float,rows[0][4:])
    forced=FORCE in env
    expected=int(env[FORCE]) if forced else first_trigger(rec["blocks"],tokens)
    if target!=int(env[TARGET]) or step!=expected or reason!=(2 if forced else 1 if step else 0) or ok not in (0,1):
        raise RuntimeError("recovery decision mismatch")
    if not step and (ok or tps or eff):raise RuntimeError("unexpected untriggered action")
    if forced and not ok:raise RuntimeError("forced canary could not switch pool")
    event={"target":target,"step":step,"reason":"forced" if forced else "natural" if step else "not_triggered",
           "applied":bool(ok),"trigger_tps":tps if step else None,"trigger_coordinator_efficiency_share":eff if step else None}
    if step:
        block=rec["blocks"][step//16-1]
        if abs(block["elapsed_tps"]-tps)>1e-6 or abs(block["coordinator"]["efficiency_share"]-eff)>1e-6:
            raise RuntimeError("trigger metrics mismatch")
    return event

def audit_pool_blocks(raw,env,tokens,event,pool):
    marks=[]
    for line in raw.splitlines():
        if line.startswith("kn-w9-pool-mark "):
            data=list(map(int,line.split()[1:]))
            if len(data)!=11:raise RuntimeError("pool block schema")
            marks.append(data)
    if [m[0] for m in marks]!=list(range(0,tokens+1,16)) or any(marks[0][3:]):
        raise RuntimeError("pool marker coverage")
    initial=int(env[DECODE]);blocks=[]
    if marks[0][1]!=initial or marks[0][2] not in (0,1):raise RuntimeError("initial pool marker mismatch")
    for a,z in zip(marks,marks[1:]):
        cap=event["target"] if event and event["applied"] and event["step"]<z[0] else initial
        delta=[y-x for x,y in zip(a[3:],z[3:])]
        if z[1]!=cap or z[2] not in (0,1) or any(x<0 for x in delta) or any(delta[j-2] for j in range(cap+1,10)):
            raise RuntimeError("active pool cap violated")
        blocks.append({"start_token":a[0],"end_token":z[0],"cap":cap,
            "busy_at_end":bool(z[2]),"admitted_batches":sum(delta),
            "histogram":dict(zip(range(2,10),delta))})
    hist=pool["phases"]["decode"]["histogram"]
    if list(hist.values())!=marks[-1][3:]:raise RuntimeError("pool block totals mismatch")
    # Marker is before Recount sampling, not the action mutex acquisition.
    # The setter checks quiescence at the actual intervention; a prior busy
    # marker can legitimately drain before that point. Cap audit is decisive.
    if event and event["step"]:
        event["busy_at_pre_action_marker"]=bool(marks[event["step"]//16][2])
    return blocks

def outcome(event,rec,gpu):
    if event is None:return None
    if not event["step"]:return {**event,"recovered":None,"recovered_within64":None,"before":None,"after":None}
    step=event["step"];blocks=rec["blocks"];idx=step//16
    def aggregate(a,z):
        rr=blocks[a:z];gg=gpu["blocks"][a:z]
        if not rr:return None
        cpu=sum(x["coordinator"]["cpu_ms"] for x in rr)
        e=sum(x["coordinator"]["by_level_ms"]["Efficiency"] for x in rr)
        return {"tokens":16*len(rr),"tps":16000*len(rr)/sum(x["elapsed_wall_ms"] for x in rr),
                "coord_efficiency_share":e/cpu if cpu else None,
                "worker_cpu_ms_per_token":sum(x["workers"]["cpu_ms"] for x in rr)/(16*len(rr)),
                "gpu_ms_per_token":sum(x["observed_gpu_union_ms"] for x in gg)/(16*len(rr))}
    # Three consecutive good blocks, not one transient faster token.
    streak=0;recover_at=None
    for x in blocks[idx:]:
        share=x["coordinator"]["efficiency_share"]
        good=x["elapsed_tps"]>=18 and share is not None and share<=.2
        streak=streak+1 if good else 0
        if streak>=3:recover_at=x["end_token"];break
    return {**event,"before":aggregate(max(0,idx-2),idx),
        "after":aggregate(idx,min(idx+4,len(blocks))),
        "recovered":recover_at is not None,
        "recovered_within64":recover_at is not None and recover_at-step<=64,
        "tokens_until_confirmed_recovery":recover_at-step if recover_at is not None else None}

def summarize(runs):
    summary=screen.aggregate(runs)
    for name in summary:
        by={}
        for arm in ("control","candidate"):
            rr=[x for x in runs if not x["diagnostic"] and x["candidate"]==name and x["arm_name"]==arm]
            if not rr:continue
            oo=[x["recovery"] for x in rr if x.get("recovery") is not None]
            ev=[x for x in oo if x["step"]]
            by[arm]={"runs":len(rr),"tps":[x["decode_wall_tps"] for x in rr],
                "slow_blocks":sum(x["elapsed_tps"]<15 for y in rr for x in y["recount"]["blocks"]),
                "total_blocks":sum(len(y["recount"]["blocks"]) for y in rr),
                "triggered":len(ev),"not_triggered":len(oo)-len(ev),"applied":sum(x["applied"] for x in ev),
                "recovered_after_trigger":sum(x["recovered"] is True for x in ev),
                "recovered_within64":sum(x["recovered_within64"] is True for x in ev),
                "events":ev}
        summary[name]["regime_evidence"]=by
    return summary

def self_test():
    v.self_test()
    def block(step,tps,eff):
        return {"end_token":step,"elapsed_tps":tps,"coordinator":{"efficiency_share":eff}}
    assert first_trigger([block(16,10,1),block(32,12,.9),block(48,13,.9)],1024)==48
    assert first_trigger([block(16,10,1),block(32,12,.9),block(48,20,.1),block(64,12,.9)],1024)==0
    assert first_trigger([block(960,10,1),block(976,10,1)],1024)==0
    # Exact C detector with synthetic counters, portable no model/Metal test.
    harness=r'''
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
typedef struct {uint64_t user,system;} counts;
typedef struct {counts c[3];} kn_r_reply;
static struct { unsigned step;uint64_t end;struct {kn_r_reply counts;} t[1];} kn_r_samples[65];
static unsigned kn_r_n,kn_r_workers=9,kn_r_on=1;
static struct {unsigned numer,denom;} kn_r_tb={1,1};
static void kn_r_die(const char *why){fprintf(stderr,"%s\n",why);abort();}
static unsigned requested;
int kn_w9_pool_set(unsigned cap){requested=cap;return 1;}
#include "kn_wave9_control.h"
static void sample(unsigned step,unsigned ms,unsigned fast,unsigned slow){
    unsigned i=kn_r_n++;kn_r_samples[i].step=step;
    if(i){
        kn_r_samples[i]=kn_r_samples[i-1];
        kn_r_samples[i].step=step;kn_r_samples[i].end+=(uint64_t)ms*1000000;
        kn_r_samples[i].t[0].counts.c[0].user+=fast;
        kn_r_samples[i].t[0].counts.c[2].user+=slow;
    }
    kn_w9_after_snapshot(step);
}
int main(void){
    kn_w9_target=4;kn_w9_total=1024;
    sample(0,0,0,0);sample(16,1600,0,100);sample(32,1600,0,100);
    assert(!requested);sample(48,1600,0,100);assert(requested==4 && kn_w9_event_step==48 && kn_w9_event_ok);
    sample(64,1600,0,100);assert(kn_w9_event_step==48);
    kn_r_n=0;kn_w9_streak=kn_w9_event_step=kn_w9_event_ok=kn_w9_event_reason=0;requested=0;
    kn_w9_target=9;sample(0,0,0,0);sample(16,1600,0,100);sample(32,1600,0,100);
    sample(48,800,100,0);sample(64,1600,0,100);assert(!requested);
    sample(80,1600,0,100);assert(requested==9 && kn_w9_event_step==80);
    kn_r_n=0;kn_w9_streak=kn_w9_event_step=kn_w9_event_ok=kn_w9_event_reason=0;requested=0;
    kn_w9_force=16;kn_w9_target=6;kn_w9_total=64;sample(0,0,0,0);sample(16,800,100,0);
    assert(requested==6 && kn_w9_event_reason==2 && kn_w9_event_ok);
    return 0;
}
'''
    with tempfile.TemporaryDirectory() as td:
        path=Path(td);(path/"test.c").write_text(harness)
        subprocess.run(["cc","-std=c99","-O2","-I",str(HEADER.parent),str(path/"test.c"),"-o",str(path/"test")],check=True)
        subprocess.run([str(path/"test")],check=True)
    print("KN_M6_WAVE9_SELFTEST=PASS (parser and portable detector; not native inference)")

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--self-test",action="store_true");a.add_argument("--previous",type=Path)
    a.add_argument("--out",type=Path);a.add_argument("--mode",choices=tuple(MODES),default="cause")
    a.add_argument("--pairs",type=int,choices=(2,4,6));a.add_argument("--candidate")
    a.add_argument("--quiet-host",action="store_true");args=a.parse_args()
    if args.self_test:return self_test()
    if not(args.previous and args.out and args.quiet_host):a.error("previous, out, quiet-host required")
    if args.pairs is None:args.pairs=4 if args.mode=="recovery" else 2
    if (platform.system(),platform.machine())!=("Darwin","arm64") or subprocess.check_output(["sysctl","-n","hw.model"],text=True).strip()!="Mac18,5":
        a.error("Mac18,5 Apple Silicon required")
    cases=MODES[args.mode]
    if args.candidate:
        if args.candidate not in cases:a.error("unknown candidate")
        cases={args.candidate:cases[args.candidate]}
    _,model,ref=screen.identity(args.previous.resolve())
    out=args.out.resolve();long=args.mode=="recovery";tokens=1024 if long else 256
    with (Path.home()/".korgis-native-baseline.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ("ds4","ds4-server","ds4-bench","ds4-eval","llama-server","llama-cli","powermetrics"):
            if subprocess.run(["pgrep","-x",name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=1:
                raise RuntimeError("busy host: "+name)
        out.mkdir(parents=True,exist_ok=False)
        report={"status":"preflight","mode":args.mode,"previous":str(args.previous.resolve()),"cases":cases,"runs":[],
            "tokens":tokens,"qualified_wave8_source_sha256":WAVE8_HASHES,
            "limitations":["diagnostic build; no default activation or physical affinity",
                "one recovery attempt only; sham target nine, candidate target four or six",
                "two consecutive slow blocks (<15 tok/s, coordinator E share >=80%), ignore first block, >=64 tokens remaining",
                "no triggers means recovery untested; conditioned comparisons descriptive; paired whole-run results primary",
                "forced 64-token canary checks transition parity; 1024-token runs match cache workload across arms, not full logits",
                "GPU union and CPU accounting have Wave 8 coverage limitations; no direct frequency sensor"]}
        def save():
            report["aggregate"]=summarize(report["runs"])
            baseline.write_json(out/"summary.json",report)
        save()
        try:
            self_test();initial=baseline.host();baseline.guard(initial);r.native_probe(out)
            old=b.modify
            def patched(source,indexed,profile):
                old(source,indexed,profile);return modify(source)
            try:b.modify=patched;source,report["build"]=b.build(out/"native-build",True,False)
            finally:b.modify=old
            baseline.guard(initial);save()
            for _ in range(5):time.sleep(2);baseline.guard(initial)
            canary_ref=None;long_workload=None
            def run(name,arm,pair,n,canary):
                nonlocal canary_ref,long_workload
                label=("canary" if canary else f"p{pair:02}")+"-"+name+"-"+arm
                env=dict(cases[name][arm=="B"])
                if long and canary:env[FORCE]="16"
                result=phase.run_case(out/label,source,model,"D",n,canary,initial,extra_env=env)
                phase.check_budget(result,94,701)
                raw=(out/label/"native.log").read_text(errors="replace")
                roles=r.audit(raw,env);pool=v.pool_audit(raw,env,require_peak=not canary and not long)
                rec=r.parse(raw,n,int(env[THREADS]),roles["coordinator_tid"])
                gpu=v.parse_gpu(raw,n,result["decode_delta"]["pread_bytes"],rec)
                event=recovery_audit(raw,env,rec,n)
                pool_blocks=audit_pool_blocks(raw,env,n,event,pool)
                result.update(name=label,candidate=name,arm_name="candidate" if arm=="B" else "control",
                    pair=pair,index_audit=b.parse_index(raw,result),role_audit=roles,pool_audit=pool,
                    pool_blocks=pool_blocks,recount=rec,gpu_blocks=gpu,recovery=outcome(event,rec,gpu))
                baseline.write_json(out/label/"recount.json",rec)
                baseline.write_json(out/label/"gpu-blocks.json",gpu)
                baseline.write_json(out/label/"recovery.json",{"event":result["recovery"],"pool_blocks":pool_blocks})
                if canary:
                    if result["hashes"][:16]!=ref["hashes"] or result["frontier_array_hash"]!=ref["frontier_array_hash"]:
                        raise RuntimeError("reference parity mismatch")
                    if n==16 and result["decode_delta"]!=ref["decode_delta"]:raise RuntimeError("reference workload mismatch")
                    signature=(result["hashes"],result["frontier_array_hash"],result["decode_delta"])
                    if canary_ref is None:canary_ref=signature
                    elif signature!=canary_ref:raise RuntimeError("transition canary mismatch")
                else:
                    if any(result["cache"][0][k]!=value for k,value in b.EXPECTED_PREFILL.items()):
                        raise RuntimeError("prefill workload changed")
                    if not long and result["decode_delta"]!=b.EXPECTED_DELTA:raise RuntimeError("decode workload changed")
                    if long:
                        signature=result["decode_delta"]
                        if long_workload is None:
                            long_workload=signature;report["long_workload_reference"]={"run":label,"decode_delta":signature}
                        elif signature!=long_workload:raise RuntimeError("long matched decode workload changed")
                report["runs"].append(result);baseline.write_json(out/label/"result.json",result);save()
                time.sleep(2);baseline.guard(initial)
            report["status"]="canary";save()
            for name in cases:
                for arm in "AB":run(name,arm,0,64 if long else 16,True)
            report["parity"]="bitwise_pass";report["status"]="screening";save()
            orders={name:b.orders(args.pairs,20261212+i) for i,name in enumerate(cases)}
            report["orders"]=orders
            rng=random.Random(20261212)
            for pair in range(1,args.pairs+1):
                names=list(cases);rng.shuffle(names)
                for name in names:
                    for arm in orders[name][pair-1]:run(name,arm,pair,tokens,False)
            report["status"]="measurements_complete_review_required";save()
        except BaseException as e:
            report["status"]="stopped";report["error"]=str(e);save();raise
        finally:print("KN_M6_WAVE9_SUMMARY="+str(out/"summary.json"),flush=True)

if __name__=="__main__":main()
