"""Parse upstream B/E timestamp records + producer S tags, without extrapolation."""
from collections import defaultdict
import math
import tempfile
from pathlib import Path

STAGES={"moe":40,"hc_attention":40,"hc_ffn":40,"gdn_qkv_z":30,
        "gdn_front":30,"gdn_scan":30,"gdn_out_norm":30,"gdn_out_projection":30,"attention":10}

def union(xs):
    total=0;end=-1
    for a,z in sorted(xs):
        if z>a:
            total+=max(0,z-max(a,end));end=max(end,z)
    return total

def parse(path,n,raw=""):
    batches={};enc={};tags={};end=None
    with path.open() as f:
        for line in f:
            x=line.split()
            if not x:continue
            if end is not None:raise RuntimeError("records after completion footer")
            if x[:3]==["#","P05","end"]:
                end=tuple(map(int,x[3:]))
            elif x[0]=="B":
                k,count,a,z=map(int,x[1:])
                if k in batches or count<0:raise RuntimeError("invalid batch")
                batches[k]=(count,a,z)
            elif x[0]=="E":
                k,i,a,z=map(int,x[1:5]);key=(k,i)
                if key in enc:raise RuntimeError("duplicate encoder")
                enc[key]=(a,z,x[7],int(x[8]),x[9],x[10]," ".join(x[11:]))
            elif x[0]=="S":
                k,i,pos,layer=map(int,x[1:5]);key=(k,i)
                if key in tags:raise RuntimeError("duplicate producer")
                tags[key]=(pos,layer,x[5])
            elif not line.startswith("#"):raise RuntimeError("unknown timeline record")
    if not end or end!=(len(batches),len(batches)) or not batches or sorted(batches)!=list(range(1,len(batches)+1)):
        raise RuntimeError("incomplete timeline callbacks")
    expected={(k,i) for k,(count,_,_) in batches.items() for i in range(count)}
    if set(enc)!=expected or set(tags)!=expected or not expected:raise RuntimeError("encoder/tag coverage")
    groups={};geometry={};positions=set();stage_layers=defaultdict(set);blocks={}
    by_batch=defaultdict(list);attributed=0;all_duration=0;bad=0;unknown=0
    def add(d,key,dt,count):
        g=d.setdefault(key,{"duration_ns":0,"encoders":0,"dispatches":0,"multi_dispatch_encoders":0})
        g["duration_ns"]+=dt;g["encoders"]+=1;g["dispatches"]+=count;g["multi_dispatch_encoders"]+=count>1
    for key,(a,z,caller,count,tg,tpt,kernel) in enc.items():
        pos,layer,stage=tags[key]
        if not (0<a<=z<2**64-1 and z-a<10**11):
            bad+=1;continue
        if count<0:raise RuntimeError("negative dispatch count")
        dt=z-a;all_duration+=dt;by_batch[key[0]].append((a,z))
        valid=512<=pos<512+n and stage not in ("mixed","unattributed") and count>0
        label=stage if valid else "unattributed_or_mixed"
        if valid:
            positions.add(pos);stage_layers[stage].add((pos,layer));attributed+=dt
            add(blocks,((pos-512)//16,label),dt,count)
        if kernel=="?" or not count:unknown+=1
        add(groups,label,dt,count)
        add(geometry,(label,kernel,caller,tg,tpt),dt,count)
    if bad or positions!=set(range(512,512+n)) or not all_duration:
        raise RuntimeError(f"invalid encoder timestamps or missing token coverage: bad={bad} positions={len(positions)}")
    def row(d):
        return {**d,"ms_per_token":d["duration_ns"]/1e6/n,
                "raw_duration_share":d["duration_ns"]/all_duration}
    valid_batches=[(a,z) for _,a,z in batches.values() if 0<a<=z]
    # Compare observed CB timestamps only, not GPU counter epoch.
    waits=[]
    for line in raw.splitlines():
        if line.startswith("kn-w8-gpu-cb "):
            _,_,a,z=line.split()
            waits.append((round(float(a)*1e9),round(float(z)*1e9)))
    # Printed timestamps rounded to nanoseconds by both observers.
    wait_set=set(waits)
    matched=[(a,z) for a,z in valid_batches if any((a+da,z+dz) in wait_set for da in (-1,0,1) for dz in (-1,0,1))]
    cb_union=union(waits)
    return {"tokens":n,"batches":len(batches),"encoders":len(enc),"unknown_kernel_or_zero_dispatch":unknown,
            "attributed_raw_duration_fraction":attributed/all_duration,
            "stage_layer_coverage":{k:{"observed":len(stage_layers[k]),"expected":n*c,
                "fraction":len(stage_layers[k])/(n*c)} for k,c in STAGES.items()},
            "raw_encoder_ms_per_token":all_duration/1e6/n,
            "within_batch_encoder_union_ms_per_token":sum(union(xs) for xs in by_batch.values())/1e6/n,
            "batch_gpu_duration_sum_ms_per_token":sum(z-a for a,z in valid_batches)/1e6/n,
            "batch_gpu_union_ms_per_token":union(valid_batches)/1e6/n,
            "valid_batch_timestamps":len(valid_batches),"matched_wait_batches":len(matched),
            "matched_observed_wait_union_fraction":union(matched)/cb_union if cb_union else None,
            "stage_rows":[{"stage":k,**row(d)} for k,d in sorted(groups.items(),key=lambda x:-x[1]["duration_ns"])],
            "geometry_rows":[{"stage":k[0],"kernel_group":k[1],"caller_unslid":k[2],
                              "first_dispatch_grid":k[3],"first_dispatch_tpt":k[4],**row(d)}
                             for k,d in sorted(geometry.items(),key=lambda x:-x[1]["duration_ns"])],
            "block_rows":[{"start_token":k[0]*16,"stage":k[1],**d,
                "ms_per_token":d["duration_ns"]/1e6/min(16,n-k[0]*16)}
                for k,d in sorted(blocks.items())],
            "limitations":["only instrumented batch encoders; owned buffers and other paths can be absent",
                "stage tags captured at dispatch producer, mixed passes not split",
                "one pass may contain multiple dispatches; geometry is first dispatch only",
                "raw encoder durations overlap; not native critical path, bandwidth or occupancy",
                "batch timestamps and encoder timestamps not assumed to share an epoch",
                "encoder boundary changes and callback IO perturb observed execution"]}

def self_test():
    assert union([(1,4),(2,6),(8,9)])==6
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/"trace"
        path.write_text("B 1 2 100 200\nE 1 0 100 140 .04 0 0x1 1 1x1x1 32x1x1 kernel\nS 1 0 512 0 moe\nE 1 1 130 160 .03 0 0x2 2 1x1x1 32x1x1 kernel+kernel2\nS 1 1 512 0 mixed\n# P05 end 1 1\n")
        x=parse(path,1,"kn-w8-gpu-cb 0 0.000000100 0.000000200")
        assert x["encoders"]==2 and math.isclose(x["raw_encoder_ms_per_token"],70/1e6)
        assert math.isclose(x["within_batch_encoder_union_ms_per_token"],60/1e6)
        assert x["attributed_raw_duration_fraction"]==40/70 and x["matched_observed_wait_union_fraction"]==1
        path.write_text(path.read_text().replace("# P05 end 1 1","# P05 end 1 0"))
        try:parse(path,1)
        except RuntimeError:pass
        else:raise AssertionError("incomplete trace accepted")
    print("KN_P05_PARSER_SELFTEST=PASS")

if __name__=="__main__":self_test()
