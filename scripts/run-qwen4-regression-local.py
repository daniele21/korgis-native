#!/usr/bin/env python3
"""KN-08/17/22: local historical/current/context discrimination; no CI inference."""
import argparse
import fcntl
import platform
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

local=engine.load_module("phase_local","scripts/run-qwen4-phase-local.py")
base=engine.load_module("baseline","scripts/run-local-baseline.py")
ARMS=("historical-2048","native-2048","native-4096")
ORDERS=(ARMS,ARMS[1:]+ARMS[:1],ARMS[2:]+ARMS[:2])
EXPECTED="15ebe4ec961346cdfb2f682ec624d6ba05ae4421709e01a54040cbb61c8b21de"

class CriticalWindow:
    """One bounded observation of transient critical pressure, only in a live child."""
    MAX_SWAP_GROWTH=1<<30
    def __init__(self,seconds,events,notify,clock=time.monotonic):
        self.seconds=seconds
        self.events=events
        self.notify=notify
        self.clock=clock
        self.active=None
        self.started=None

    def observe(self,h,stage,running=True):
        level=h["pressure_level"];now=self.clock()
        if self.active is None:
            if level!=4:return False
            if not running or not self.seconds or self.events:return False
            self.started=now
            self.active={"stage":stage,"status":"observing","started_unix":h["time_unix"],
                         "swap_at_entry_bytes":h["swap_used_bytes"],"peak_swap_bytes":h["swap_used_bytes"],
                         "elapsed_seconds":0}
            self.events.append(self.active);self.notify()
        event=self.active
        elapsed=now-self.started
        event["elapsed_seconds"]=elapsed
        event["peak_swap_bytes"]=max(event["peak_swap_bytes"],h["swap_used_bytes"])
        if elapsed>=self.seconds or event["peak_swap_bytes"]-event["swap_at_entry_bytes"]>=self.MAX_SWAP_GROWTH:
            event["status"]="limit_reached";self.active=None;self.notify()
            raise RuntimeError("bounded critical-pressure observation exhausted")
        if level in (1,2):
            event["status"]="recovered_while_running" if running else "recovered_after_exit"
            event["recovered_level"]=level
            self.active=None;self.notify();return False
        return level==4 and running

    def finish(self):
        if self.active is not None:
            self.active["status"]="stopped_without_observed_recovery"
            self.active["elapsed_seconds"]=self.clock()-self.started
            self.active=None;self.notify()

def signature(st):
    return {k:getattr(st,k) for k in ("st_dev","st_ino","st_size","st_mtime_ns","st_ctime_ns")}

def unchanged(path,identity):
    if signature(path.stat())!=identity:
        raise RuntimeError("model identity changed during campaign")

def verify_model(path,guard,initial,*,nocache=False):
    identity=signature(path.stat())
    if identity["st_size"]!=engine.PROFILE["model"]["bytes"]:
        raise RuntimeError("incorrect model bytes")
    start=time.monotonic();h=hashlib.sha256();n=0;last=start
    with path.open("rb",buffering=0 if nocache else -1) as f:
        if signature(os.fstat(f.fileno()))!=identity: raise RuntimeError("model opened changed")
        if nocache:
            if platform.system()!="Darwin":raise RuntimeError("F_NOCACHE requires macOS")
            # Darwin sys/fcntl.h: F_NOCACHE=48, per-descriptor, not global cache purge.
            # Older Python builds may not export the Darwin constant.
            fcntl.fcntl(f.fileno(),getattr(fcntl,"F_NOCACHE",48),1)
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk);n+=len(chunk)
            if time.monotonic()-last>=1:
                guard(initial);last=time.monotonic()
        if signature(os.fstat(f.fileno()))!=identity: raise RuntimeError("model changed during digest")
    unchanged(path,identity);guard(initial)
    if h.hexdigest()!=engine.PROFILE["model"]["sha256"]: raise RuntimeError("model digest mismatch")
    if n!=identity["st_size"]:raise RuntimeError("incomplete model read")
    return identity,{"sha256":h.hexdigest(),"logical_bytes_hashed":n,"seconds":time.monotonic()-start,
                     "read_mode":"darwin_f_nocache" if nocache else "buffered"}

def parse_vm_stat(raw):
    if not raw:return None,{}
    size=re.search(r"page size of (\d+) bytes",raw)
    rows={k:int(v) for k,v in re.findall(r"^([^:\n]+):\s+(\d+)\.$",raw,re.M)}
    return int(size[1]) if size else None,rows


def vm_occupancy(snapshot):
    page,rows=parse_vm_stat(snapshot.get("vm_stat"))
    if not page:return None
    return {k:rows[k]*page for k in ("Pages wired down","Pages occupied by compressor",
        "Pages free","Pages purgeable","File-backed pages","Anonymous pages") if k in rows}


def vm_delta(before,after):
    size,x=parse_vm_stat(before.get("vm_stat"));size2,y=parse_vm_stat(after.get("vm_stat"))
    if not size or size!=size2:return None
    return {k:(y[k]-x[k])*size for k in ("Compressions","Decompressions","Swapins","Swapouts","Pageins","Pageouts")
            if k in x and k in y and y[k]>=x[k]}

def hash_memory_summary(samples,initial):
    levels={h["pressure_level"] for h in samples}
    swaps=[h["swap_used_bytes"] for h in samples if type(h["swap_used_bytes"]) is int]
    if type(initial["swap_used_bytes"]) is int:
        swaps.append(initial["swap_used_bytes"])
    return {"pressure_levels":sorted(levels,key=lambda x:(x is None,str(x))),
            "swap_start_bytes":initial["swap_used_bytes"],
            "swap_peak_bytes":max(swaps,default=None)}


def historical_build(out,summary):
    # Reuse the actual historical baseline candidate where its receipt survives.
    p0=engine.load_module("historical_p0","scripts/run-m6-p0.py")
    if summary:
        doc=json.loads(summary.read_text())
        if doc.get("mode")!="baseline" or doc.get("status")!="measurements_complete_review_required" or doc.get("parity")!="bitwise_pass":
            raise RuntimeError("historical summary not a completed P0 baseline")
        receipt=doc["candidate_build"]
        source=summary.parent/"native-build/source"
        if engine.digest(source/"ds4-bench")!=receipt["binary_sha256"]:raise RuntimeError("historical binary hash mismatch")
        if any(engine.digest(source/k)!=v for k,v in receipt["source_sha256"].items()):
            raise RuntimeError("historical source receipt mismatch")
        if any(receipt["source_sha256"].get(k)!=v for k,v in p0.WAVE8.items()):
            raise RuntimeError("historical Wave8 source identity mismatch")
        return source,{"kind":"receipt_verified_historical_binary",**receipt},p0
    # Reproduce the exact documented P0 baseline builder, not the frozen DS4 arm.
    old=p0.b.modify
    def patch(source,indexed,profile):
        old(source,indexed,profile)
        return p0.modify(source,"baseline",None)
    try:
        p0.b.modify=patch
        source,receipt=p0.b.build(out/"historical-build",True,False)
    finally:
        p0.b.modify=old
    if any(receipt["source_sha256"].get(k)!=v for k,v in p0.WAVE8.items()):
        raise RuntimeError("reconstructed Wave8 source identity mismatch")
    return source,{"kind":"reconstructed_historical_candidate",**receipt},p0

def comparison(runs,a,b):
    pairs=[]
    for i in range(1,4):
        x=runs[f"p{i}-{a}"];y=runs[f"p{i}-{b}"]
        pairs.append({"pair":i,"decode_ratio":y["metrics"]["gen_tps"]/x["metrics"]["gen_tps"],
                      "prefill_ratio":y["metrics"]["prefill_tps"]/x["metrics"]["prefill_tps"],
                      "estimated_total_ratio":y["estimated_seconds"]/x["estimated_seconds"]})
    return {"control":a,"candidate":b,"pairs":pairs,
            "median_ratios":{k:statistics.median(p[k] for p in pairs) for k in ("decode_ratio","prefill_ratio","estimated_total_ratio")}}

def validate_canary_reference(doc,native_build,fixture_hash):
    """Reuse only a completed strict historical canary, never its timing evidence."""
    def require(ok,message):
        if not ok:raise RuntimeError("invalid historical canary reference: "+message)
    require(doc.get("memory_policy")=="strict","not strict")
    require(doc.get("status") in ("stopped","strict_complete_review_required"),"unexpected report status")
    require(doc.get("fixture_sha256")==fixture_hash,"prompt identity")
    old_build=doc.get("native_build",{})
    require(old_build.get("revision")==native_build.get("revision") and
            old_build.get("binaries")==native_build.get("binaries") and
            bool(native_build.get("binaries",{}).get("ds4-bench")),"native build identity")
    model=doc.get("model_verification",{})
    require(model.get("sha256")==engine.PROFILE["model"]["sha256"] and
            model.get("logical_bytes_hashed")==engine.PROFILE["model"]["bytes"],"model identity")
    historical_build=doc.get("historical_build",{})
    require(historical_build.get("kind") in ("reconstructed_historical_candidate","receipt_verified_historical_binary") and
            bool(historical_build.get("binary_sha256")),"historical build receipt")
    ref=doc.get("cases",{}).get("canary-historical-2048",{})
    require(ref.get("arm")=="historical-2048" and ref.get("context")==2048 and
            ref.get("tokens")==16 and ref.get("diagnostic") is True,"canary configuration")
    require(ref.get("frontier_sha256")==EXPECTED,"known frontier hash")
    hashes=ref.get("hashes")
    require(isinstance(hashes,list) and len(hashes)==16 and
            all(isinstance(h,str) and re.fullmatch(r"[0-9a-f]{16}",h) for h in hashes),"16 decode hashes")
    require(ref.get("worker_audit",{}).get("status")=="pass" and
            ref.get("effective_cache",{}).get("cache_experts")==701,"worker or cache audit")
    memory=ref.get("memory",{})
    require(memory.get("pressure_levels")==[1] and type(memory.get("swap_growth_bytes")) is int and
            memory["swap_growth_bytes"]<=base.SWAP_LIMIT,"memory audit")
    return ref


def check_canary_parity(ref,result,arm):
    if (result["hashes"]!=ref["hashes"] or result["frontier_sha256"]!=ref["frontier_sha256"]
            or result["frontier_sha256"]!=EXPECTED):
        raise RuntimeError("historical/current/context bitwise parity failed: "+arm)


def argument_parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path);p.add_argument("--build-dir",type=Path)
    p.add_argument("--out",type=Path)
    reference=p.add_mutually_exclusive_group()
    reference.add_argument("--historical-summary",type=Path)
    reference.add_argument("--native-canary-reference-report",type=Path,
                           help="Only run native-2048 canary against completed strict historical canary in this report")
    p.add_argument("--native-canary-policy",choices=("static","cold-grow"),default="cold-grow",
                   help="Cache policy for isolated native canary (default cold-grow); static disables phase growth")
    p.add_argument("--native-canary-cache-gib",type=int,choices=(1,2),default=2,
                   help="Isolated static diagnostic cache target (1 GiB reduces expert capacity; default 2 GiB)")
    p.add_argument("--hash-mode",choices=("nocache","buffered"),default="nocache",
                   help="Verify model once using per-descriptor F_NOCACHE (default) or buffered read")
    p.add_argument("--force",action="store_true",help="Exploratory warning override; critical stops unless bounded observation requested")
    p.add_argument("--critical-grace-seconds",type=int,choices=range(1,11),default=0,
                   help="With --force, observe one critical episode in an already running child for at most 10 seconds")
    p.add_argument("--self-test",action="store_true")
    return p


def validate_diagnostic_options(p,args):
    if args.critical_grace_seconds and not args.force:p.error("critical observation requires --force")
    if args.native_canary_reference_report and (args.force or args.critical_grace_seconds):
        p.error("isolated native canary requires strict memory policy")
    if args.native_canary_policy!="cold-grow" and not args.native_canary_reference_report:
        p.error("--native-canary-policy static requires --native-canary-reference-report")
    if args.native_canary_cache_gib!=2 and (not args.native_canary_reference_report or args.native_canary_policy!="static"):
        p.error("--native-canary-cache-gib 1 requires isolated static native canary")


def case_cache_settings(args,historical,model):
    cache=engine.PROFILE["cache"]
    target=cache["target_gib"] if historical else args.native_canary_cache_gib
    expected=cache["effective_experts"] if target==cache["target_gib"] else cache["cold_experts"]
    flags=engine.profile_flags(model)
    flags[flags.index("--ssd-streaming-cache-experts")+1]=f"{target}GB"
    return target,expected,flags


def observe_native_log(raw,ref):
    """Preserve partial observations without promoting an interrupted canary."""
    hashes=re.findall(r"decode-hash frontier=(\d+) step=(\d+) ([0-9a-f]{16})",raw)
    emitted=[h for _,_,h in hashes]
    prefix_match=None if not hashes else (
        [(int(x),int(y)) for x,y,_ in hashes]==[(512,i) for i in range(len(hashes))]
        and emitted==ref["hashes"][:len(emitted)])
    stats=[];parse_errors=0
    for line in raw.splitlines():
        if line.startswith("kn-cache-stats "):
            try:
                fields=dict(part.split("=",1) for part in line.split()[1:])
                stats.append({"phase":fields["phase"],**{k:int(fields[k]) for k in
                    ("budget","resident","slots","hits","misses","evictions","pread_bytes","mlock_failures")}})
            except (ValueError,KeyError):parse_errors+=1
    plans=base.parse_cache_plans(raw)
    return {"decode_hashes_count":len(emitted),"decode_hashes":emitted,
            "historical_prefix_match":prefix_match,"phase_cache_stats":stats,"phase_stats_parse_errors":parse_errors,
            "effective_cache":plans[-1] if plans else None,"worker_audit":local.worker_observation(raw)}


def main():
    p=argument_parser();args=p.parse_args()
    if args.self_test:return self_test()
    validate_diagnostic_options(p,args)
    if not(args.model and args.build_dir and args.out):p.error("model, build-dir, out required")
    if os.environ.get("GITHUB_ACTIONS","").lower()=="true":raise RuntimeError("physical run must be direct terminal")
    engine.host_check();os.umask(0o077)
    model=args.model.resolve();out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    state={"status":"running","qualification":False,"memory_policy":"warning_override_exploratory" if args.force else "strict",
           "source_revision":engine.git("rev-parse","HEAD").decode().strip(),
           "scope":"native-2048-canary-only" if args.native_canary_reference_report else "three-arm-discriminator",
           "orders":[] if args.native_canary_reference_report else ORDERS,
           "native_canary_policy":args.native_canary_policy,"native_canary_cache_gib":args.native_canary_cache_gib,
           "historical_reference_tps":20.09333,"cases":{},"hash_mode":args.hash_mode,
           "critical_observation":{"limit_seconds":args.critical_grace_seconds,
                                   "max_swap_growth_bytes":CriticalWindow.MAX_SWAP_GROWTH,"events":[]},
           "limitations":["host-wide VM counters, not process attribution","no global page-cache flush",
             "new process per case; OS cache not controlled","historical reconstruction is not original binary unless receipt reused",
             "context 2048 diagnostic only; not a new supported profile"]}
    def save():
        (out/"report.json").write_text(json.dumps(state,indent=2,allow_nan=False)+"\n")
    save()
    def stage(name):
        state["stage"]=name;save();print("KN_REGRESSION_STAGE="+name,flush=True)
    def cancel(signum,frame):raise KeyboardInterrupt("local termination")
    signal.signal(signal.SIGTERM,cancel)
    guard=local.observed_guard(base,args.force,out/"host-journal.jsonl")
    def notify():
        save()
        print("KN_CRITICAL_OBSERVATION="+json.dumps(state["critical_observation"]),flush=True)
    window=CriticalWindow(args.critical_grace_seconds,state["critical_observation"]["events"],notify)
    running_guard=local.observed_guard(base,args.force,out/"host-journal.jsonl",
                                      pressure_gate=lambda h:window.observe(h,state["stage"]))
    try:
        with engine.exclusive():
            stage("preflight");state["host_before"]=local.snapshot(base);save()
            guard(state["host_before"]["memory"])
            native,state["native_build"]=engine.verify_build(args.build_dir);save()
            reference_canary=None
            if args.native_canary_reference_report:
                stage("validate_historical_canary_reference")
                raw_reference=args.native_canary_reference_report.read_bytes()
                previous=json.loads(raw_reference)
                hist=p0=None
                fixture=native/"speed-bench/promessi_sposi.txt"
                fixture_hash=engine.digest(fixture)
                reference_canary=validate_canary_reference(previous,state["native_build"],fixture_hash)
                state["historical_canary_reference"]={"report_sha256":hashlib.sha256(raw_reference).hexdigest(),
                    "source_revision":previous.get("source_revision"),"historical_build":previous["historical_build"],
                    "frontier_sha256":reference_canary["frontier_sha256"],"hashes":reference_canary["hashes"]}
            else:
                stage("historical_build")
                hist,state["historical_build"],p0=historical_build(out,args.historical_summary)
                fixture=hist/"speed-bench/promessi_sposi.txt"
                fixture_hash=engine.digest(fixture)
                if fixture_hash!=p0.w.EXPECTED_FIXTURE or fixture_hash!=engine.digest(native/"speed-bench/promessi_sposi.txt"):
                    raise RuntimeError("historical/current prompt identity mismatch")
            state["fixture_sha256"]=fixture_hash;save()
            stage("verify_model_once")
            hash_before=local.snapshot(base);hash_samples=[]
            state["hash_host_before"]=hash_before;save()
            initial=hash_before["memory"]
            try:
                guard(initial,hash_samples)
                identity,state["model_verification"]=verify_model(
                    model,lambda h:guard(h,hash_samples),initial,nocache=args.hash_mode=="nocache")
            finally:
                hash_after=local.snapshot(base);state["hash_host_after"]=hash_after
                state["hash_memory"]=hash_memory_summary(hash_samples,initial)
                state["hash_vm_delta_logical_bytes"]=vm_delta(hash_before,hash_after)
                base.write_json(out/"hash-host-samples.json",hash_samples);save()
            def case(name,arm,tokens,diagnostic):
                stage(name);engine.busy();unchanged(model,identity)
                dest=out/name;dest.mkdir()
                historical=arm=="historical-2048"
                src=hist if historical else native
                context=4096 if arm=="native-4096" else 2048
                policy="cold-grow" if historical else args.native_canary_policy
                env=engine.profile_env("static" if historical else policy)
                if historical:
                    env.pop("DS4_KN_QWEN4_CACHE_POLICY",None)
                    env.update(p0.fixed(False));env["KN_PHASE_CACHE_METRICS"]="1"
                target,expected_experts,flags=case_cache_settings(args,historical,model)
                if reference_canary is not None:
                    env["KN_PHASE_CACHE_METRICS"]="1"
                cmd=["/usr/bin/time","-l",str(src/"ds4-bench"),*flags,
                     "--prompt-file",str(fixture),"--ctx-start","512","--ctx-max","512",
                     "--ctx-alloc",str(context),"--gen-tokens",str(tokens),"--teacher-forced-decode",
                     "--csv",str(dest/"native.csv")]
                if historical:cmd+=["--ssd-prefill-cache-gib","1","--ssd-cache-grow-after","1"]
                if diagnostic:
                    (dest/"logits").mkdir()
                    cmd+=["--dump-frontier-logits-dir",str(dest/"logits")]
                    env["DS4_BENCH_DECODE_LOGITS_HASH"]="1"
                # No per-case GGUF content hash. Identity checked before/after every process.
                before=local.snapshot(base);samples=[];proc=None;start=time.monotonic()
                base.write_json(dest/"config.json",{"arm":arm,"ctx_alloc":context,"tokens":tokens,"diagnostic":diagnostic,
                    "policy":policy,"cache_target_gib":target,"expected_cache_experts":expected_experts,
                    "phase_metrics":historical or reference_canary is not None})
                try:
                    guard(before["memory"],samples)
                    with (dest/"native.log").open("w") as log:
                        proc=subprocess.Popen(cmd,cwd=src,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                        while proc.poll() is None:
                            running_guard(before["memory"],samples)
                            if time.monotonic()-start>600:raise RuntimeError("native timeout")
                            time.sleep(.5)
                        post=guard(before["memory"],samples)
                        window.observe(post,name,running=False)
                        if proc.returncode:raise RuntimeError("native exit "+str(proc.returncode))
                finally:
                    if proc is not None and proc.poll() is None:base.stop(proc)
                    window.finish()
                    base.write_json(dest/"host-samples.json",samples)
                    after=local.snapshot(base)
                    base.write_json(dest/"host-boundaries.json",{"before":before,"after":after})
                    if reference_canary is not None:
                        # Keep stopped-case evidence separate from completed cases.
                        try:
                            log_path=dest/"native.log"
                            raw=log_path.read_text(errors="replace") if log_path.exists() else ""
                            observation=observe_native_log(raw,reference_canary)
                            observation["memory"]=hash_memory_summary(samples,before["memory"])
                            observation["vm_delta_logical_bytes"]=vm_delta(before,after)
                            observation["host_vm_occupancy_bytes"]={"before":vm_occupancy(before),"after":vm_occupancy(after)}
                            state["native_canary_observation"]=observation
                            base.write_json(dest/"observation.json",observation)
                        except Exception as exc:
                            state["native_canary_observation_error"]=str(exc)
                        save()
                unchanged(model,identity)
                raw=(dest/"native.log").read_text(errors="replace")
                if any(x in raw for x in ("could not mlock all buffers","pread pool thread creation failed","pread thread creation failed")):
                    raise RuntimeError("native allocation or worker fallback")
                plans=base.parse_cache_plans(raw)
                if not plans or plans[-1]["cache_experts"]!=expected_experts:raise RuntimeError("cache admission mismatch")
                if reference_canary is not None:
                    observed=observe_native_log(raw,reference_canary)
                    stats=observed["phase_cache_stats"]
                    if observed["phase_stats_parse_errors"] or [row["phase"] for row in stats]!=["prefill","decode"]:
                        raise RuntimeError("missing native phase cache stats")
                    if any(row["mlock_failures"] or row["resident"]>row["budget"] or row["slots"]>row["budget"] for row in stats):
                        raise RuntimeError("native phase cache audit failed")
                    if policy=="static" and any(row["budget"]!=expected_experts for row in stats):
                        raise RuntimeError("static cache capacity mismatch")
                audit=local.worker_observation(raw)
                if audit["status"]!="pass":raise RuntimeError("actual worker audit failed")
                cache=engine.audit_cache_policy(raw,policy,require_growth=(policy=="cold-grow"))
                m=base.parse_csv(dest/"native.csv",512,tokens)
                result={"arm":arm,"context":context,"tokens":tokens,"diagnostic":diagnostic,"policy":policy,"metrics":m,
                        "estimated_seconds":512/m["prefill_tps"]+tokens/m["gen_tps"],
                        "wall_seconds":time.monotonic()-start,"worker_audit":audit,
                        "cache":cache,"effective_cache":plans[-1],"cache_target_gib":target,
                        "memory":{"pressure_levels":sorted({h["pressure_level"] for h in samples}),
                          "swap_peak_bytes":max(h["swap_used_bytes"] for h in samples),
                          "swap_growth_bytes":max(h["swap_used_bytes"] for h in samples)-before["memory"]["swap_used_bytes"],
                          "vm_delta_logical_bytes":vm_delta(before,after)},
                        "time_l":{}}
                for key,label in (("peak_rss_bytes","maximum resident set size"),("peak_footprint_bytes","peak memory footprint")):
                    v=re.findall(r"^\s*(\d+)\s+"+label+r"\s*$",raw,re.M)
                    result["time_l"][key]=int(v[-1]) if v else None
                if historical:
                    evidence=p0.phase.analyze(raw,"D",tokens)
                    result["historical_decode_delta"]=evidence["decode_delta"]
                if diagnostic:
                    hashes=re.findall(r"decode-hash frontier=(\d+) step=(\d+) ([0-9a-f]{16})",raw)
                    if [(int(x),int(y)) for x,y,_ in hashes]!=[(512,i) for i in range(tokens)]:
                        raise RuntimeError("incomplete diagnostic hash sequence")
                    doc=json.loads((dest/"logits/frontier_000512.logits.json").read_text())
                    if doc["frontier_tokens"]!=512 or len(doc["logits"])!=248320:raise RuntimeError("frontier shape mismatch")
                    result["hashes"]=[h for _,_,h in hashes]
                    result["frontier_sha256"]=hashlib.sha256(json.dumps(doc["logits"],separators=(",",":")).encode()).hexdigest()
                state["cases"][name]=result;save()
                base.write_json(dest/"result.json",result)
                print("KN_REGRESSION_CASE="+json.dumps({"name":name,**result}),flush=True)
            if reference_canary is not None:
                case("canary-native-2048","native-2048",16,True)
                check_canary_parity(reference_canary,state["cases"]["canary-native-2048"],"native-2048")
                state["bitwise_canary"]="pass"
                state["status"]="strict_canary_complete_review_required"
                state["stage"]="done"
                return
            for arm in ARMS:case("canary-"+arm,arm,16,True)
            ref=state["cases"]["canary-historical-2048"]
            for arm in ARMS:
                check_canary_parity(ref,state["cases"]["canary-"+arm],arm)
            state["bitwise_canary"]="pass";save()
            for i,order in enumerate(ORDERS,1):
                for arm in order:case(f"p{i}-{arm}",arm,256,False)
            state["comparisons"]={"integration":comparison(state["cases"],ARMS[0],ARMS[1]),
                                  "context":comparison(state["cases"],ARMS[1],ARMS[2])}
            state["status"]="exploratory_complete_review_required" if args.force else "strict_complete_review_required"
            state["stage"]="done"
    except BaseException as exc:
        state.update(status="stopped",error=str(exc),error_type=type(exc).__name__);raise
    finally:
        try:
            state["host_after"]=local.snapshot(base)
            if "host_before" in state:state["host_vm_delta_logical_bytes"]=vm_delta(state["host_before"],state["host_after"])
        except Exception as exc:state["host_after_error"]=str(exc)
        save();print("KN_REGRESSION_REPORT="+str(out/"report.json"),flush=True)

def self_test():
    assert argument_parser().parse_args([]).hash_mode=="nocache"
    assert argument_parser().parse_args(["--hash-mode","buffered"]).hash_mode=="buffered"
    assert argument_parser().parse_args(["--native-canary-reference-report","r.json"]).native_canary_reference_report==Path("r.json")
    parser=argument_parser()
    assert parser.parse_args([]).native_canary_policy=="cold-grow"
    static_args=parser.parse_args(["--native-canary-reference-report","r.json","--native-canary-policy","static"])
    validate_diagnostic_options(parser,static_args)
    assert static_args.native_canary_policy=="static"
    assert static_args.native_canary_cache_gib==2
    reduced=parser.parse_args(["--native-canary-reference-report","r.json","--native-canary-policy","static","--native-canary-cache-gib","1"])
    validate_diagnostic_options(parser,reduced)
    target,expected,flags=case_cache_settings(reduced,False,Path("model.gguf"))
    assert (target,expected)==(1,94) and flags[flags.index("--ssd-streaming-cache-experts")+1]=="1GB"
    assert case_cache_settings(static_args,False,Path("model.gguf"))[:2]==(2,701)
    from unittest.mock import patch
    for opts in (["--native-canary-policy","static"],
                 ["--native-canary-cache-gib","1"],
                 ["--native-canary-reference-report","r.json","--native-canary-cache-gib","1"],
                 ["--native-canary-reference-report","r.json","--force"],
                 ["--native-canary-reference-report","r.json","--native-canary-policy","static","--force"],
                 ["--native-canary-reference-report","r.json","--critical-grace-seconds","1","--force"]):
        with patch.object(parser,"error",side_effect=ValueError("test rejection")):
            try:validate_diagnostic_options(parser,parser.parse_args(opts))
            except ValueError:pass
            else:raise AssertionError("invalid diagnostic options admitted")
    assert engine.profile_env("static")["DS4_KN_QWEN4_CACHE_POLICY"]=="static"
    assert engine.audit_cache_policy("","static",require_growth=False)=={"policy":"static","transitions":[]}
    phase_log=("kn-phase-cache phase=initial low=94 high=701 effective=94 resident=0 slots=0 resize_ms=0.01\n"
               "kn-phase-cache phase=grow low=94 high=701 effective=701 resident=94 slots=94 resize_ms=0.01")
    assert engine.audit_cache_policy(phase_log,"cold-grow",require_growth=True)["growth_observed"]
    try:engine.audit_cache_policy(phase_log,"static",require_growth=False)
    except RuntimeError:pass
    else:raise AssertionError("unexpected growth admitted in static mode")
    import copy
    build={"revision":"native-build","binaries":{"ds4-bench":"fixture-binary"}}
    reference={"arm":"historical-2048","context":2048,"tokens":16,"diagnostic":True,
               "frontier_sha256":EXPECTED,"hashes":["0"*16]*16,"worker_audit":{"status":"pass"},
               "effective_cache":{"cache_experts":701},"memory":{"pressure_levels":[1],"swap_growth_bytes":0}}
    prior={"memory_policy":"strict","status":"stopped","fixture_sha256":"fixture","native_build":build,
           "model_verification":{"sha256":engine.PROFILE["model"]["sha256"],"logical_bytes_hashed":engine.PROFILE["model"]["bytes"]},
           "historical_build":{"kind":"reconstructed_historical_candidate","binary_sha256":"historic-binary"},
           "cases":{"canary-historical-2048":reference}}
    assert validate_canary_reference(prior,build,"fixture")==reference
    partial_log=("kn-cache-stats phase=prefill budget=94 resident=94 slots=94 hits=10 misses=20 evictions=1 pread_bytes=12345 mlock_failures=0\n"
                 "ds4-bench: decode-hash frontier=512 step=0 "+"0"*16+"\n")
    observation=observe_native_log(partial_log,reference)
    assert observation["decode_hashes_count"]==1 and observation["historical_prefix_match"] is True
    assert observation["phase_cache_stats"][0]["pread_bytes"]==12345
    assert observe_native_log("",reference)["historical_prefix_match"] is None
    assert observe_native_log(partial_log+"kn-cache-stats phase=decode",reference)["phase_stats_parse_errors"]==1
    assert observe_native_log(partial_log.replace("step=0","step=1"),reference)["historical_prefix_match"] is False
    check_canary_parity(reference,reference,"native-2048")
    for section,key,bad in (("","memory_policy","warning_override_exploratory"),
                            ("","fixture_sha256","other"),("model_verification","sha256","other"),
                            ("native_build","revision","different"),
                            ("historical_build","binary_sha256",None),
                            ("canary","frontier_sha256","other"),("canary","hashes",["bad"]),
                            ("canary","memory",{"pressure_levels":[2],"swap_growth_bytes":0})):
        invalid=copy.deepcopy(prior)
        target=invalid["cases"]["canary-historical-2048"] if section=="canary" else invalid[section] if section else invalid
        target[key]=bad
        try:validate_canary_reference(invalid,build,"fixture")
        except RuntimeError:pass
        else:raise AssertionError("invalid historical canary admitted: "+key)
    try:check_canary_parity(reference,{**reference,"hashes":["1"*16]*16},"native-2048")
    except RuntimeError:pass
    else:raise AssertionError("decode hash mismatch admitted")
    assert hash_memory_summary([{"pressure_level":1,"swap_used_bytes":0},{"pressure_level":None,"swap_used_bytes":None}],{"swap_used_bytes":0})=={"pressure_levels":[1,None],"swap_start_bytes":0,"swap_peak_bytes":0}
    assert hash_memory_summary([],{"swap_used_bytes":None})["swap_peak_bytes"] is None
    assert all(set(order)==set(ARMS) for order in ORDERS)
    for i in range(3):assert len({order[i] for order in ORDERS})==3
    a={"vm_stat":"Mach Virtual Memory Statistics: (page size of 16384 bytes)\nCompressions: 10.\nSwapins: 7."}
    b={"vm_stat":"Mach Virtual Memory Statistics: (page size of 16384 bytes)\nCompressions: 12.\nSwapins: 8."}
    assert vm_delta(a,b)=={"Compressions":32768,"Swapins":16384}
    assert vm_occupancy({"vm_stat":a["vm_stat"]+"\nPages wired down: 10.\nPages occupied by compressor: 11."})=={"Pages wired down":163840,"Pages occupied by compressor":180224}
    assert vm_occupancy({}) is None
    runs={f"p{i}-{arm}":{"metrics":{"gen_tps":10 if arm==ARMS[0] else 20,"prefill_tps":30},"estimated_seconds":10}
          for i in range(1,4) for arm in ARMS}
    assert comparison(runs,ARMS[0],ARMS[1])["median_ratios"]["decode_ratio"]==2
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        f=Path(td)/"test";f.write_bytes(b"a");identity=signature(f.stat());unchanged(f,identity)
        f.write_bytes(b"bb")
        try:unchanged(f,identity)
        except RuntimeError:pass
        else:raise AssertionError("changed file admitted")
    now=[0.0]
    def obs(level,swap=0):return {"pressure_level":level,"swap_used_bytes":swap,"time_unix":now[0]}
    events=[]
    window=CriticalWindow(10,events,lambda:None,lambda:now[0])
    assert not window.observe(obs(4),"preflight",running=False)
    assert window.observe(obs(4),"canary")
    now[0]=3;assert not window.observe(obs(2),"canary")
    assert events[0]["status"]=="recovered_while_running"
    assert not window.observe(obs(4),"canary2")
    for end,swap in ((10,0),(1,1<<30)):
        now[0]=0;events=[]
        window=CriticalWindow(10,events,lambda:None,lambda:now[0])
        assert window.observe(obs(4),"case")
        now[0]=end
        try:window.observe(obs(4,swap),"case")
        except RuntimeError:pass
        else:raise AssertionError("critical window limit ignored")
        assert events[0]["status"]=="limit_reached"
    assert not CriticalWindow(0,[],lambda:None).observe(obs(4),"case")
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        f=Path(td)/"tiny-model";data=b"hash-verification-test";f.write_bytes(data)
        profile={"bytes":len(data),"sha256":hashlib.sha256(data).hexdigest()}
        with patch.dict(engine.PROFILE,{"model":profile}),patch.object(platform,"system",return_value="Darwin"),patch.object(fcntl,"fcntl",return_value=0) as call:
            identity,receipt=verify_model(f,lambda h:None,{},nocache=True)
            assert receipt["read_mode"]=="darwin_f_nocache" and receipt["sha256"]==profile["sha256"]
            assert call.call_count==1 and call.call_args.args[1:]==(getattr(fcntl,"F_NOCACHE",48),1)
            assert verify_model(f,lambda h:None,{})[1]["read_mode"]=="buffered"
            with patch.object(fcntl,"fcntl",side_effect=OSError("test failure")):
                try:verify_model(f,lambda h:None,{},nocache=True)
                except OSError:pass
                else:raise AssertionError("silent fallback on failed F_NOCACHE")
    print("KN_REGRESSION_LOCAL_SELFTEST=PASS")

if __name__=="__main__":main()
