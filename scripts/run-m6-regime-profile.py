#!/usr/bin/env python3
"""Wave 5B: paired graph/resource traces with and without powermetrics."""
import argparse
import csv
import datetime
import fcntl
import importlib.util
import json
import math
from pathlib import Path
import platform
import plistlib
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("screen",ROOT/"scripts/run-m6-pipeline-screen.py")
screen=importlib.util.module_from_spec(spec);spec.loader.exec_module(screen)
n,b,w,phase,baseline=screen.n,screen.b,screen.w,screen.phase,screen.baseline

def command(interval,count,mode="full"):
    samplers={"gpu":"gpu_power,thermal","cpu":"cpu_power,thermal",
              "minimal":"cpu_power,gpu_power,thermal",
              "full":"tasks,cpu_power,gpu_power,thermal,disk,sfi"}
    cmd=["sudo","-n","/usr/bin/powermetrics","-i",str(interval),"-n",str(count),
         "-f","plist","-b","1","-s",samplers[mode]]
    if mode=="full":
        cmd+=["--show-process-amp","--show-process-ipc","--show-process-qos",
              "--show-process-io","--show-process-gpu","--show-cpu-qos"]
    return cmd

def read_samples(raw,partial=False):
    docs=[]
    for i,chunk in enumerate(raw.split(b"\0")):
        if not chunk.strip():continue
        try: d=plistlib.loads(chunk.strip())
        except Exception:
            if partial and i==len(raw.split(b"\0"))-1:break
            raise RuntimeError("invalid powermetrics plist record")
        if not isinstance(d,dict):raise RuntimeError("non-dictionary sample")
        docs.append(d)
    if not docs:raise RuntimeError("no powermetrics samples")
    return docs

def stamp(d):
    x=d.get("timestamp")
    if isinstance(x,datetime.datetime):
        return x.replace(tzinfo=x.tzinfo or datetime.timezone.utc).timestamp()
    if isinstance(x,str):
        try:
            t=datetime.datetime.fromisoformat(x.replace("Z","+00:00"))
            if t.tzinfo:return t.timestamp()
        except ValueError:pass
    if isinstance(x,(int,float)) and 1e9<x<4e9:return float(x)
    return None

def plain(x):
    if isinstance(x,datetime.datetime):return x.isoformat()
    if isinstance(x,bytes):return {"bytes_length":len(x)}
    if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,list):return [plain(v) for v in x]
    if isinstance(x,float) and not math.isfinite(x):return None
    return x

def shareable_samples(docs):
    # Raw task/process lists stay local. Keep numeric counters and labels of
    # hardware sections only, plus the benchmark task's own numeric counters
    # when the actual plist schema identifies it unambiguously.
    import re
    def private_key(k):
        return bool(re.search(r"task|process(?!or)|command|path|argv|pid|bundle|user",k,re.I))
    def clean(x):
        if isinstance(x,dict):
            return {k:clean(v) for k,v in x.items()
                    if not private_key(k)}
        if isinstance(x,list):return [clean(v) for v in x]
        return plain(x)
    def numeric(x):
        if isinstance(x,dict):return {k:numeric(v) for k,v in x.items() if not re.search(r"pid|path|command|argv|bundle|user|name",k,re.I) and isinstance(v,(dict,list,int,float,bool))}
        if isinstance(x,list):return [numeric(v) for v in x if isinstance(v,(dict,list,int,float,bool))]
        return plain(x)
    def benchmark_tasks(x):
        if isinstance(x,dict):
            if any(isinstance(x.get(k),str) and x[k].rsplit("/",1)[-1]=="ds4-bench" for k in ("name","task_name","process_name","command","comm")):
                yield numeric(x)
            else:
                for v in x.values():yield from benchmark_tasks(v)
        elif isinstance(x,list):
            for v in x:yield from benchmark_tasks(v)
    out=[]
    for i,d in enumerate(docs):
        hw={k:clean(v) for k,v in d.items()
            if re.search(r"cpu|gpu|thermal|disk|sfi|timestamp|elapsed|processor|power|package|cluster",k,re.I)
            and not private_key(k)}
        out.append({"sample_index":i,"timestamp_epoch":stamp(d),"root_keys":sorted(d),"hardware":hw,
                    "benchmark_task_numeric":list(benchmark_tasks(d))})
    return out

def union(intervals):
    total=0.;end=-math.inf
    for a,z in sorted(intervals):
        if z>a:
            total+=max(0.,z-max(a,end));end=max(end,z)
    return total

def token_series(path):
    with path.open() as f:
        h=dict(x.split("=",1) for x in f.readline().strip()[1:].split())
        rows=list(csv.DictReader(f,delimiter="\t"))
    if int(h["dropped"]) or int(h["events"])!=len(rows):raise RuntimeError("invalid graph evidence")
    scale=int(h["numer"])/int(h["denom"])*1e-9
    anchor=int(h["anchor_tick"]);epoch=int(h["anchor_epoch_ns"])*1e-9
    drift=(int(h["end_epoch_ns"])-int(h["anchor_epoch_ns"]))*1e-9-(int(h["end_tick"])-anchor)*scale
    data={}
    for r in rows:
        pos=int(r["pos"])
        if pos<512 or int(r["rows"])!=1:continue
        d=data.setdefault(pos,{"outer":[],"gpu":[],"pread":[],"worker_cpu_ns":0,"logical_bytes":0})
        a,z=int(r["start_tick"])*scale,int(r["end_tick"])*scale
        if r["kind"]=="cpu" and r["label"]==r["stage"]:d["outer"].append((a,z))
        if r["kind"]=="wait":
            ga,gz=float(r["gpu_start_s"]),float(r["gpu_end_s"])
            if ga>0 and gz>=ga:d["gpu"].append((ga,gz))
        if r["kind"]=="io":
            d["worker_cpu_ns"]+=int(r["cpu_ns"]);d["logical_bytes"]+=int(r["logical_bytes"])
        if r["label"]=="ds4_gpu_stream_expert_pread_tasks" and r["kind"]=="cpu":d["pread"].append((a,z))
    result=[]
    for pos,d in sorted(data.items()):
        if not d["outer"]:raise RuntimeError("missing outer spans")
        if d["logical_bytes"] and not d["pread"]:raise RuntimeError("missing pread wall spans")
        a=min(x[0] for x in d["outer"]);z=max(x[1] for x in d["outer"])
        gpu=union((max(a,x),min(z,y)) for x,y in d["gpu"])
        result.append({"pos":pos,"start_epoch":epoch+a-anchor*scale,"end_epoch":epoch+z-anchor*scale,
            "graph_wall_ms":(z-a)*1000,"gpu_union_ms":gpu*1000,"outside_observed_gpu_ms":max(0,z-a-gpu)*1000,
            "pread_union_ms":union(d["pread"])*1000,"worker_cpu_ms":d["worker_cpu_ns"]/1e6,
            "logical_bytes":d["logical_bytes"]})
    if len(result)!=256 or [x["pos"] for x in result]!=list(range(512,768)):raise RuntimeError("token coverage mismatch")
    return result,drift

def correlate(tokens,docs,drift):
    times=[stamp(d) for d in docs]
    def unavailable(reason):return {"status":"unavailable","reason":reason,"samples":len(docs)}
    if abs(drift)>.02 or any(t is None for t in times) or len(times)<2:
        return unavailable("missing timestamps, samples or excessive clock drift")
    if any(b<a for a,b in zip(times,times[1:])):return unavailable("nonmonotonic timestamps")
    durations=[d.get("elapsed_ns") for d in docs]
    if any(not isinstance(x,(int,float)) or not 0<x<1e10 for x in durations):
        return unavailable("missing/invalid elapsed_ns")
    durations=[x/1e9 for x in durations]
    rel=[0.]
    for dt in durations[1:]:rel.append(rel[-1]+dt)
    # Integer wall timestamps are treated as quantized to one second.
    # Intersection of the constraints from every sample gives a feasible
    # origin interval under the floor convention. Report sensitivity, not
    # an artificial nanosecond-accurate timestamp.
    integer=all(t==int(t) for t in times)
    if integer:
        lo=max(t-r for t,r in zip(times,rel))
        hi=min(t+1-r for t,r in zip(times,rel))
        if hi<=lo:return unavailable("elapsed intervals inconsistent with integer timestamps")
        origins=[lo+(hi-lo)*i/20 for i in range(21)]
    else:
        if any(b<=a for a,b in zip(times,times[1:])):return unavailable("duplicate fractional timestamps")
        lo=hi=times[0];origins=[lo]
    scenarios=[]
    for oi,origin in enumerate(origins):
        ends=[origin+r for r in rel] if integer else times
        windows=[]
        for i,z in enumerate(ends):
            a=z-durations[i]
            if a<tokens[0]["start_epoch"] or z>tokens[-1]["end_epoch"]:continue
            r=[t for t in tokens if a<t["end_epoch"]<=z]
            windows.append({"sample_index":i,"start_epoch":a,"end_epoch":z,"completed_tokens":len(r),
                "completed_tps":len(r)/(z-a),"positions":[t["pos"] for t in r]})
        scenarios.append({"origin_epoch":origin,"windows":windows})
    mid=scenarios[len(scenarios)//2]["windows"]
    return {"status":"aligned_approximate" if mid else "unavailable","samples":len(docs),
        "method":"integer timestamp floor constraints + elapsed_ns" if integer else "reported fractional timestamps + elapsed_ns",
        "origin_interval_epoch":[lo,hi],"windows":mid,"sensitivity":scenarios}

def self_test():
    d={"timestamp":datetime.datetime(2026,1,1),"gpu":{"active":1}}
    assert len(read_samples(plistlib.dumps(d)+b"\0"+plistlib.dumps(d)+b"\0"))==2
    assert stamp(d)>1e9 and union([(1,3),(2,5),(7,8)])==5
    private={**d,"tasks":[{"name":"unrelated","pid":77,"cpu":3},{"name":"ds4-bench","pid":99,"cpu":7}]}
    share=shareable_samples([private])[0]
    assert share["benchmark_task_numeric"]==[{"cpu":7}] and "tasks" not in share["hardware"]
    assert correlate([{"start_epoch":0,"end_epoch":1}],[{}],0)["status"]=="unavailable"
    d0=1796933228
    docs=[{"timestamp":d0+i//2,"elapsed_ns":500000000} for i in range(6)]
    q=correlate([{"start_epoch":d0-1,"end_epoch":d0+5}],docs,0)
    assert q["status"]=="aligned_approximate" and len(q["sensitivity"])==21
    assert "processor" in shareable_samples([{"processor":{"clusters":[{"name":"Super","freq":1}]}}])[0]["hardware"]
    print("KN_M6_REGIME_SELFTEST=PASS")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true");p.add_argument("--previous",type=Path)
    p.add_argument("--out",type=Path);p.add_argument("--pairs",type=int,choices=(2,4,6),default=4)
    p.add_argument("--interval",type=int,choices=(250,500,1000,2000),default=1000)
    p.add_argument("--samplers",choices=("gpu","cpu","minimal","full"),default="minimal")
    p.add_argument("--quiet-host",action="store_true")
    a=p.parse_args()
    if a.self_test:return self_test()
    if not(a.previous and a.out and a.quiet_host):p.error("previous completed native-resource result, out and quiet-host required")
    if (platform.system(),platform.machine())!=("Darwin","arm64"):p.error("Apple Silicon required")
    prior=a.previous.resolve();e=json.loads((prior/"summary.json").read_text())
    if e.get("status")!="measurements_complete_review_required" or e.get("parity")!="bitwise_pass":
        raise RuntimeError("completed native-resource report required")
    prev=Path(e["previous"]);_,model,ref=screen.identity(prev)
    source=prior/"diagnostic-build/source";build=e["build"]
    if baseline.digest(source/"ds4-bench")!=build["binary_sha256"]:raise RuntimeError("diagnostic binary changed")
    for name,digest in build["source_sha256"].items():
        if baseline.digest(source/name)!=digest:raise RuntimeError("diagnostic source changed: "+name)
    if baseline.digest(source/"speed-bench/promessi_sposi.txt")!=w.EXPECTED_FIXTURE:raise RuntimeError("fixture changed")
    out=a.out.resolve()
    with (Path.home()/".korgis-native-baseline.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ("ds4","ds4-server","ds4-bench","ds4-eval","llama-server","llama-cli","powermetrics"):
            if subprocess.run(["pgrep","-x",name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=1:
                raise RuntimeError("busy host: "+name)
        out.mkdir(parents=True,exist_ok=False)
        report={"status":"preflight","previous":str(prior),"build":build,"runs":[],
            "interval_ms":a.interval,"samplers":a.samplers,"orders":b.orders(a.pairs,20261210),
            "limitations":["both arms use existing graph/CPU diagnostic build, not production throughput",
                "system-wide counters; task identity retained in private raw plist",
                "approximate window alignment based on sample timestamp; missing timestamps not fabricated",
                "GPU union only covers observed command buffers, outside is not proven idle",
                "sampling can perturb scheduling; balanced unsampled controls",
                "no causal attribution from correlations"]}
        def save():baseline.write_json(out/"summary.json",report)
        save()
        try:
            self_test()
            pre=subprocess.run(command(a.interval,1,a.samplers),capture_output=True,timeout=20)
            (out/"preflight.plist").write_bytes(pre.stdout);(out/"preflight.stderr").write_bytes(pre.stderr)
            if pre.returncode:raise RuntimeError("powermetrics preflight failed; run sudo -v in this SSH session")
            read_samples(pre.stdout)
            initial=baseline.host()
            for _ in range(5):time.sleep(2);baseline.guard(initial)
            report["initial_host"]=initial;report["status"]="screening";save()
            for pair,order in enumerate(report["orders"],1):
                for arm in order:
                    name=f"p{pair:02}-"+("sampled" if arm=="B" else "control")
                    dest=out/name;trace=dest/"graph-trace.tsv"
                    raw=out/(name+".powermetrics.plist")
                    stderr=out/(name+".powermetrics.stderr")
                    proc=None
                    with raw.open("wb") as stream,stderr.open("wb") as err:
                        try:
                            if arm=="B":
                                # Finite maximum sample count even if supervisor is interrupted.
                                proc=subprocess.Popen(command(a.interval,math.ceil(620000/a.interval),a.samplers),
                                    stdout=stream,stderr=err,stdin=subprocess.DEVNULL)
                                time.sleep(2*a.interval/1000)
                                if proc.poll() is not None:raise RuntimeError("sampler exited early")
                            r=phase.run_case(dest,source,model,"D",256,False,initial,
                                extra_env={**w.PROFILE_ENV,"KN_GRAPH_TRACE":str(trace)})
                            if proc is not None and proc.poll() is not None:raise RuntimeError("sampler exited during inference")
                        finally:
                            if proc is not None and proc.poll() is None:
                                # Signal only the owned sudo process; sudo forwards TERM.
                                proc.terminate()
                                try:proc.wait(timeout=10)
                                except subprocess.TimeoutExpired:raise RuntimeError("sampler cleanup not confirmed; stop campaign")
                    if arm=="B" and subprocess.run(["pgrep","-x","powermetrics"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=1:
                        raise RuntimeError("sampler still present; stop campaign")
                    phase.check_budget(r,94,701)
                    if r["decode_delta"]!=b.EXPECTED_DELTA or any(r["cache"][0][k]!=v for k,v in b.EXPECTED_PREFILL.items()):
                        raise RuntimeError("cache workload changed")
                    log=(dest/"native.log").read_text(errors="replace")
                    profile=w.profile_data(log,256);r["graph_trace"]=n.parse(trace,profile,256)
                    if not r["graph_trace"]["pread_coverage"]["full_decode_bytes_match"]:raise RuntimeError("incomplete IO coverage")
                    tokens,drift=token_series(trace);r.update(name=name,pair=pair,arm_name=arm,clock_drift_s=drift)
                    baseline.write_json(dest/"token-series.json",tokens)
                    if arm=="B":
                        docs=read_samples(raw.read_bytes(),partial=True)
                        baseline.write_json(dest/"powermetrics.json",plain(docs))
                        baseline.write_json(dest/"hardware-samples.json",shareable_samples(docs))
                        r["alignment"]=correlate(tokens,docs,drift)
                        baseline.write_json(dest/"alignment.json",r["alignment"])
                    report["runs"].append(r);baseline.write_json(dest/"result.json",r);save()
                    time.sleep(2);baseline.guard(initial)
            report["status"]="measurements_complete_review_required";save()
        except BaseException as e:
            report["status"]="stopped";report["error"]=str(e);save();raise
        finally:print("KN_M6_REGIME_SUMMARY="+str(out/"summary.json"),flush=True)

if __name__=="__main__":main()
