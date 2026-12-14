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
import time
import qwen4_engine as engine

def observed_guard(base, force):
    def guard(initial, samples=None):
        h=base.host()
        level=h["pressure_level"]
        swap=h["swap_used_bytes"]
        if level not in (1,2) or not isinstance(swap,int) or swap<0:
            if samples is not None: samples.append(h)
            raise RuntimeError("critical/unknown memory observation: "+str(h))
        warnings=[]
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
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--build-dir",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--force",action="store_true",help="Allow warning pressure/swap growth, never critical/unknown pressure")
    p.add_argument("--canary-only",action="store_true")
    args=p.parse_args()
    if os.environ.get("GITHUB_ACTIONS","").lower()=="true":
        raise RuntimeError("run directly in the Mac terminal, not GitHub Actions")
    os.umask(0o077)
    engine.host_check()
    engine.busy()
    _,build=engine.verify_build(args.build_dir)
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    state={"status":"running","host_policy":"direct_terminal_exploratory",
           "memory_policy":"warning_override_exploratory" if args.force else "strict",
           "performance_qualified":False,"build":build,"cases":{}}
    def save():
        (out/"report.json").write_text(json.dumps(state,indent=2,allow_nan=False)+"\n")
    save()
    original_load=engine.load_module
    original_env=engine.profile_env
    original_flags=engine.run_flags
    def load(name,path):
        mod=original_load(name,path)
        if path=="scripts/run-local-baseline.py":
            mod.guard=observed_guard(mod,args.force)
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
        result={"policy":policy,"tokens":tokens,"cache":manifest["cache_policy_audit"]}
        base=original_load("kn_csv","scripts/run-local-baseline.py")
        result["metrics"]=base.parse_csv(dest/"native.csv",512,tokens)
        samples=json.loads((dest/"host-samples.json").read_text())
        result["memory"]={"pressure_levels":sorted({h["pressure_level"] for h in samples}),
                          "swap_peak_bytes":max(h["swap_used_bytes"] for h in samples),
                          "swap_peak_growth_bytes":max(h["swap_used_bytes"] for h in samples)-samples[0]["swap_used_bytes"]}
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
        case("canary-static","static",16,True)
        case("canary-cold-grow","cold-grow",16,True)
        a,b=(state["cases"][x] for x in ("canary-static","canary-cold-grow"))
        for k in ("decode_hashes","frontier_logits_sha256"):
            if a[k]!=b[k]: raise RuntimeError("bitwise parity failed: "+k)
        state["bitwise_canary"]="pass";save()
        if not args.canary_only:
            for name,policy in (("p1-static","static"),("p1-cold-grow","cold-grow"),
                                ("p2-cold-grow","cold-grow"),("p2-static","static")):
                case(name,policy,256)
            state["median_metrics"]={policy:{k:statistics.median(c["metrics"][k] for n,c in state["cases"].items()
                if n.startswith("p") and c["policy"]==policy) for k in ("prefill_tps","gen_tps","gen_first_ms","gen_steady_tps")}
                for policy in ("static","cold-grow")}
        state.update(status="exploratory_complete_review_required",stage="done")
    except BaseException as exc:
        state.update(status="stopped",error=str(exc),error_type=type(exc).__name__)
        raise
    finally:
        save()
        print("KN_LOCAL_REPORT="+str(out/"report.json"),flush=True)

if __name__=="__main__":
    main()
