#!/usr/bin/env python3
"""Direct macOS validation; never run through GitHub Actions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import time
import qwen4_engine as engine

def worker_observation(raw):
    pools = re.findall(r"^kn-pool threads=(\d+)$",raw,re.M)
    workers = re.findall(r"^kn-worker id=(\d+) qos=(\d+) relative=(-?\d+)$",raw,re.M)
    count=engine.PROFILE["workers"]["count"]
    if not pools and not workers:
        return {"status":"unavailable"}
    ok=(pools==[str(count)] and len(workers)==count
        and {int(x[0]) for x in workers}==set(range(count))
        and all(int(x[1])==17 and int(x[2])==0 for x in workers))
    return {"status":"pass" if ok else "mismatch","pool_threads":pools,
            "workers":[{"id":int(i),"qos":int(q),"relative":int(r)} for i,q,r in workers]}

def snapshot(base):
    def command(*args):
        try:
            r=subprocess.run(args,capture_output=True,text=True,timeout=10)
            return r.stdout.strip() if r.returncode==0 else None
        except (OSError,subprocess.TimeoutExpired):
            return None
    return {"time_unix":time.time(),"memory":base.host(),"loadavg":list(os.getloadavg()),
            "vm_stat":command("/usr/bin/vm_stat"),"thermal":command("/usr/bin/pmset","-g","therm"),
            "macos":command("/usr/bin/sw_vers","-productVersion")}

def observed_guard(base, force, journal=None, pressure_gate=None):
    def guard(initial, samples=None):
        h={**base.host(),"time_unix":time.time(),"loadavg":list(os.getloadavg())}
        level=h["pressure_level"]
        swap=h["swap_used_bytes"]
        if journal is not None:
            with journal.open("a") as f: f.write(json.dumps(h)+"\n")
        valid_swap=isinstance(swap,int) and not isinstance(swap,bool) and swap>=0
        allowed_critical=(pressure_gate(h) if pressure_gate is not None
                          and level in (1,2,4) and valid_swap else False)
        if not valid_swap or (level not in (1,2) and not (level==4 and force and allowed_critical)):
            if samples is not None: samples.append(h)
            raise RuntimeError("critical/unknown memory observation: "+str(h))
        warnings=[]
        if level==4: warnings.append("bounded critical-pressure observation")
        if level==2: warnings.append("memory pressure warning")
        if swap-initial["swap_used_bytes"]>base.SWAP_LIMIT:
            warnings.append("swap growth exceeds 64 MiB")
        prev=samples[-1].get("override_warnings",[]) if samples else []
        if samples is not None: samples.append({**h,"override_warnings":warnings})
        if warnings and not force: raise RuntimeError("; ".join(warnings)+": "+str(h))
        if warnings and warnings!=prev: print("KN_LOCAL_WARNING="+json.dumps(h),flush=True)
        return h
    return guard

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path)
    p.add_argument("--build-dir",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--force",action="store_true",help="Allow warning pressure/swap growth, never critical/unknown pressure")
    p.add_argument("--canary-only",action="store_true")
    p.add_argument("--pairs",type=int,choices=(2,3,4,5),default=3)
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        return self_test()
    if not (args.model and args.build_dir and args.out):
        p.error("--model, --build-dir and --out are required")
    if os.environ.get("GITHUB_ACTIONS","").lower()=="true":
        raise RuntimeError("run directly in the Mac terminal, not GitHub Actions")
    os.umask(0o077)
    engine.host_check()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    state={"status":"running","host_policy":"direct_terminal_exploratory",
           "memory_policy":"warning_override_exploratory" if args.force else "strict",
           "performance_qualified":False,"pairs":args.pairs,"cases":{},
           "launcher_revision":engine.git("rev-parse","HEAD").decode().strip(),
           "historical_reference":{"decode_tps_mean":20.093,"context":2048,"comparison":"indicative_only"}}
    def save():
        (out/"report.json").write_text(json.dumps(state,indent=2,allow_nan=False)+"\n")
    save()
    original_load=engine.load_module
    original_env=engine.profile_env
    original_flags=engine.run_flags
    def load(name,path):
        mod=original_load(name,path)
        if path=="scripts/run-local-baseline.py":
            mod.guard=observed_guard(mod,args.force,out/"host-journal.jsonl")
            write=mod.write_json
            def write_json(path,value):
                if path.name=="manifest.json":
                    value={**value,"memory_policy":state["memory_policy"],
                           "host_policy":state["host_policy"],"performance_qualified":False}
                return write(path,value)
            mod.write_json=write_json
        return mod
    engine.load_module=load
    fixture=engine.ROOT/"speed-bench/promessi_sposi.txt"
    def interrupt(signum,frame):
        raise KeyboardInterrupt("local termination")
    signal.signal(signal.SIGTERM,interrupt)
    def case(name,policy,tokens,diagnostic=False):
        state["stage"]=name;save()
        print("KN_LOCAL_START",name,flush=True)
        dest=out/name
        dumps=out/("private-logits-"+name)
        if diagnostic:
            dumps.mkdir()
            def env(cache_policy="static"):
                return {**original_env(cache_policy),"DS4_BENCH_DECODE_LOGITS_HASH":"1"}
            def flags(*a,**kw):
                return original_flags(*a,**kw)+["--dump-frontier-logits-dir",str(dumps)]
            engine.profile_env=env
            engine.run_flags=flags
        try:
            engine.run_native(argparse.Namespace(kind="bench",model=args.model,prompt_file=fixture,
                out=dest,quiet_host=True,max_seconds=600,build_dir=args.build_dir,
                ctx=4096,tokens=tokens,frontier=512,cache_policy=policy))
        finally:
            engine.profile_env=original_env
            engine.run_flags=original_flags
        raw=(dest/"native.log").read_text(errors="replace")
        manifest=json.loads((dest/"manifest.json").read_text())
        result={"policy":policy,"tokens":tokens,"cache":manifest["cache_policy_audit"],
                "worker_audit":worker_observation(raw)}
        base=original_load("kn_csv","scripts/run-local-baseline.py")
        result["metrics"]=base.parse_csv(dest/"native.csv",512,tokens)
        m=result["metrics"]
        result["estimated_prefill_plus_decode_seconds"]=512/m["prefill_tps"]+tokens/m["gen_tps"]
        result["effective_cache_plan"]=manifest["effective_cache"]
        samples=json.loads((dest/"host-samples.json").read_text())
        result["memory"]={"pressure_levels":sorted({h["pressure_level"] for h in samples}),
                          "swap_peak_bytes":max(h["swap_used_bytes"] for h in samples),
                          "swap_peak_growth_bytes":max(h["swap_used_bytes"] for h in samples)-samples[0]["swap_used_bytes"],
                          "loadavg_peak_1m":max(h["loadavg"][0] for h in samples)}
        if diagnostic:
            hashes=re.findall(r"decode-hash frontier=(\d+) step=(\d+) ([0-9a-f]{16})",raw)
            if [(int(x),int(y)) for x,y,_ in hashes]!=[(512,i) for i in range(tokens)]:
                raise RuntimeError("incomplete decode hashes")
            doc=json.loads((dumps/"frontier_000512.logits.json").read_text())
            if doc["frontier_tokens"]!=512 or len(doc["logits"])!=248320:
                raise RuntimeError("unexpected frontier logits shape")
            result["decode_hashes"]=[h for _,_,h in hashes]
            result["frontier_logits_sha256"]=hashlib.sha256(json.dumps(doc["logits"],separators=(",",":")).encode()).hexdigest()
        state["cases"][name]=result;save()
        print("KN_LOCAL_CASE="+json.dumps({"name":name,**result}),flush=True)
    try:
        state["stage"]="preflight";save()
        base=original_load("kn_preflight","scripts/run-local-baseline.py")
        state["host_before"]=snapshot(base);save()
        engine.busy()
        _,state["build"]=engine.verify_build(args.build_dir);save()
        observed_guard(base,args.force,out/"host-journal.jsonl")(state["host_before"]["memory"])
        case("canary-static","static",16,True)
        case("canary-cold-grow","cold-grow",16,True)
        a,b=(state["cases"][x] for x in ("canary-static","canary-cold-grow"))
        for k in ("decode_hashes","frontier_logits_sha256"):
            if a[k]!=b[k]: raise RuntimeError("bitwise parity failed: "+k)
        state["bitwise_canary"]="pass";save()
        if not args.canary_only:
            for i in range(1,args.pairs+1):
                order=("static","cold-grow") if i%2 else ("cold-grow","static")
                for policy in order:
                    case(f"p{i}-{policy}",policy,256)
            state["paired_decode_ratios"]=[
                state["cases"][f"p{i}-cold-grow"]["metrics"]["gen_tps"]/
                state["cases"][f"p{i}-static"]["metrics"]["gen_tps"]
                for i in range(1,args.pairs+1)]
            state["median_paired_decode_ratio"]=statistics.median(state["paired_decode_ratios"])
            state["median_metrics"]={policy:{k:statistics.median(c["metrics"][k] for n,c in state["cases"].items()
                if n.startswith("p") and c["policy"]==policy) for k in ("prefill_tps","gen_tps","gen_first_ms","gen_steady_tps")}
                for policy in ("static","cold-grow")}
        state.update(status="exploratory_complete_review_required" if args.force else "strict_complete_review_required",stage="done")
    except BaseException as exc:
        state.update(status="stopped",error=str(exc),error_type=type(exc).__name__)
        raise
    finally:
        try: state["host_after"]=snapshot(original_load("kn_after","scripts/run-local-baseline.py"))
        except Exception as exc: state["host_after_error"]=str(exc)
        save()
        print("KN_LOCAL_REPORT="+str(out/"report.json"),flush=True)

def self_test():
    class Base:
        SWAP_LIMIT=64*1024*1024
        def __init__(self,level,swap=0): self.value={"pressure_level":level,"swap_used_bytes":swap}
        def host(self): return self.value
    initial={"pressure_level":1,"swap_used_bytes":0}
    assert observed_guard(Base(1),False)(initial)["pressure_level"]==1
    assert observed_guard(Base(2),True)(initial)["pressure_level"]==2
    for level,swap,force in ((2,0,False),(4,0,True),(1,100*1024*1024,False)):
        try: observed_guard(Base(level,swap),force)(initial)
        except RuntimeError: pass
        else: raise AssertionError("guard accepted forbidden observation")
    assert worker_observation("")["status"]=="unavailable"
    raw="kn-pool threads=4\n"+"\n".join(f"kn-worker id={i} qos=17 relative=0" for i in range(4))
    assert worker_observation(raw)["status"]=="pass"
    assert worker_observation(raw.replace("qos=17","qos=0"))["status"]=="mismatch"
    print("KN_LOCAL_PHASE_SELFTEST=PASS")

if __name__=="__main__":
    main()
