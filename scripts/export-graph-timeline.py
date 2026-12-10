#!/usr/bin/env python3
"""Convert a measured native graph TSV into a common timeline and overlap report."""
import argparse
import csv
import json
import math
from pathlib import Path
from bisect import bisect_right

def union(intervals):
    out=[]
    for a,b in sorted(intervals):
        if b<=a:continue
        if out and a<=out[-1][1]:out[-1]=(out[-1][0],max(out[-1][1],b))
        else:out.append((a,b))
    return out

def intersection(a,b,merged,ends):
    total=0.0
    i=bisect_right(ends,a)
    while i<len(merged) and merged[i][0]<b:
        lo,hi=merged[i];total+=max(0.0,min(b,hi)-max(a,lo));i+=1
    return total

def read(path):
    with path.open() as f:
        schema=dict(x.split("=",1) for x in f.readline().strip()[1:].split())
        rows=list(csv.DictReader(f,delimiter="\t"))
    if schema["schema"]!="korgis.graph.v1" or int(schema["dropped"]) or len(rows)!=int(schema["events"]):
        raise ValueError("invalid/truncated graph trace")
    sec_per_tick=int(schema["numer"])/int(schema["denom"])*1e-9
    for r in rows:
        r.update(pos=int(r["pos"]),rows=int(r["rows"]),layer=int(r["layer"]),
                 start=int(r["start_tick"])*sec_per_tick,end=int(r["end_tick"])*sec_per_tick,
                 gs=float(r["gpu_start_s"]),ge=float(r["gpu_end_s"]),completed=int(r["completed"]))
        if r["end"]<r["start"] or not all(math.isfinite(r[k]) for k in ("start","end","gs","ge")):
            raise ValueError("invalid span")
    return schema,rows,sec_per_tick

def build(rows,pos=None):
    if not rows:raise ValueError("empty trace")
    gpu=[];bad=0;missing=0
    for r in rows:
        if r["kind"]!="wait":continue
        if r["gs"]==r["ge"]==0:missing+=1;continue
        # Both timestamps are host mach seconds according to Metal. Require
        # completion to precede the end of the measured wait (2ms tolerance).
        if not (0<r["gs"]<=r["ge"]<=r["end"]+.002):bad+=1;continue
        gpu.append((r["gs"],r["ge"]))
    if bad:raise ValueError(f"{bad} invalid GPU/CPU clock relationships; refusing timeline alignment")
    gpu_union=union(gpu);gpu_ends=[b for a,b in gpu_union]
    waits=union((r["start"],r["end"]) for r in rows if r["kind"]=="wait")
    wait_ends=[b for a,b in waits]
    selected=[r for r in rows if pos is None or r["pos"]==pos]
    if not selected:raise ValueError("requested position absent")
    lo=min(r["start"] for r in selected);hi=max(r["end"] for r in selected)
    origin=min(lo,min((a for a,b in gpu_union if a<hi and b>lo),default=lo))
    ev=[];stages={}
    def emit(track,name,a,b,args):
        if b<=a:return
        ev.append({"name":name,"cat":"korgis.graph","ph":"X","pid":1,"tid":track,
                   "ts":(a-origin)*1e6,"dur":(b-a)*1e6,"args":args})
    for r in selected:
        a,b=r["start"],r["end"]
        layer=None if r["layer"]==4294967295 else r["layer"]
        args={"position":r["pos"],"rows":r["rows"],"layer":layer,"stage":r["stage"]}
        if r["kind"]=="wait":
            emit(3,r["label"],a,b,dict(args,completed_before_wait=bool(r["completed"])))
        elif r["kind"]=="cpu":
            outer=r["stage"]==r["label"]
            emit(1 if outer else 2,r["label"],a,b,args)
            if outer:
                key=(r["pos"],r["rows"],layer,r["stage"])
                stages[key]={"position":r["pos"],"rows":r["rows"],"layer":layer,"stage":r["stage"],
                  "wall_ms":(b-a)*1000,
                  "observed_wrapper_wait_overlap_ms":intersection(a,b,waits,wait_ends)*1000,
                  "observed_gpu_cb_overlap_ms":intersection(a,b,gpu_union,gpu_ends)*1000,
                  "cpu_core_residency":None,"gpu_occupancy":None,"dram_bandwidth":None,
                  "tensor_utilization":None,"physical_ssd_bandwidth":None,"available_memory_bytes":None}
    for a,b in gpu_union:
        if a<hi and b>lo:emit(4,"Observed GPU CB interval",max(a,lo),min(b,hi),{})
    names=["CPU semantic stages","Nested host operations","Metal wrapper waits","Observed GPU CB activity (union)"]
    for i,name in enumerate(names,1):ev.append({"name":"thread_name","ph":"M","pid":1,"tid":i,"args":{"name":name}})
    report={"schema":"korgis.graph.overlap.v1","position":pos,"stage_rows":list(stages.values()),
            "gpu_timestamp_missing_waits":missing,"gpu_timestamp_valid_waits":len(gpu),
            "limitations":["GPU command-buffer overlap is observed activity, not occupancy, saturation or exclusive kernel time.",
                           "GPU intervals are attributed to time overlap, not to the CPU stage that drains them.",
                           "Wait coverage limited to instrumented wrapper. Missing activity does not prove idle hardware.",
                           "Null resource values mean unmeasured, not zero utilization.",
                           "Stage wall spans include blocked and runnable time; do not sum nested events."]}
    return {"traceEvents":ev,"displayTimeUnit":"ms"},report

def self_test():
    assert union([(1,3),(2,4),(5,6)])==[(1,4),(5,6)]
    assert intersection(2,5,[(1,4),(5,6)],[4,6])==2
    rows=[dict(kind="cpu",pos=512,rows=1,layer=0,stage="moe",label="moe",start=1.,end=2.,gs=0.,ge=0.,completed=-1),
          dict(kind="wait",pos=512,rows=1,layer=0,stage="moe",label="batch",start=1.5,end=1.9,gs=1.2,ge=1.8,completed=0)]
    trace,rep=build(rows,512)
    assert abs(rep["stage_rows"][0]["observed_gpu_cb_overlap_ms"]-600)<1e-6
    assert rep["stage_rows"][0]["gpu_occupancy"] is None
    print("KN_GRAPH_EXPORT_SELFTEST=PASS")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--trace",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--pos",type=int,help="absolute model position, e.g. 512 for first generated evaluation")
    a=p.parse_args()
    if a.self_test:return self_test()
    if not(a.trace and a.out):p.error("trace and out required")
    schema,rows,factor=read(a.trace)
    trace,report=build(rows,a.pos)
    report["source_clock"]=schema
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/"timeline.json").write_text(json.dumps(trace,allow_nan=False))
    (a.out/"resource-overlap.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("KN_GRAPH_TIMELINE="+str(a.out/"timeline.json"))
if __name__=="__main__":main()
