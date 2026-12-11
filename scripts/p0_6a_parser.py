"""P0-6A strict paired parser; logical rates, not physical hardware counters."""
import math
import statistics

def conditions(count):
    repeat=8 if count==1 else ((count+3)//4)*4
    return sorted({(1,1),(1,repeat),(min(4,count),repeat),(count,repeat)})

def parse(raw,g):
    pipes={};loads={};checks=set();runs={}
    count=g["selected_matrix_count"]
    expected={(rot,n,r,a) for rot,n in conditions(count) for r in range(4) for a in range(2)}
    for line in raw.splitlines():
        p=line.split()
        if not p:continue
        if p[0]=="PIPE" and len(p)==5:
            i,width,max_threads,mem=map(int,p[1:])
            if i in pipes or i not in (0,1) or width!=32 or max_threads<(256 if i else 128):
                raise RuntimeError("invalid pipeline")
            pipes[i]={"simd_width":width,"max_threads":max_threads,"static_threadgroup_bytes":mem}
        elif p[0]=="LOAD" and len(p)==3:
            i=int(p[1]);t=float(p[2])
            if i in loads or not math.isfinite(t) or t<0:raise RuntimeError("invalid load")
            loads[i]=t
        elif p[0]=="CHECK" and len(p)==3:
            i=int(p[1])
            if i in checks or p[2]!="PASS":raise RuntimeError("invalid check")
            checks.add(i)
        elif p[0]=="RUN" and len(p)==8:
            rot,n,r,a,order=map(int,p[1:6]);gpu,host=map(float,p[6:])
            key=(rot,n,r,a);first=0 if r in (0,3) else 1
            if key in runs or key not in expected or order!=(a^first) or not all(math.isfinite(x) and x>0 for x in (gpu,host)):
                raise RuntimeError("invalid paired measurement")
            runs[key]=dict(rotation=rot,repeats=n,round=r,arm="gemv" if a==0 else "read",order=order,
                gpu_us=gpu,host_us=host,logical_weight_GBs=g["weight_bytes"]/gpu/1000,
                logical_GFLOPs=g["flops"]/gpu/1000 if a==0 else None)
        elif p[0] in ("PIPE","LOAD","CHECK","RUN"):raise RuntimeError("malformed record")
    if raw.splitlines()[-1:]!=["PASS"] or set(pipes)!={0,1} or checks!=set(range(count)) or set(loads)!=checks or set(runs)!=expected:
        raise RuntimeError("incomplete real-weight microbench")
    summaries=[]
    for rot,n in conditions(count):
        A=[runs[(rot,n,r,0)] for r in range(4)];B=[runs[(rot,n,r,1)] for r in range(4)]
        med=lambda rows,k:statistics.median(x[k] for x in rows)
        ratios=[b["gpu_us"]/a["gpu_us"] for a,b in zip(A,B)]
        summaries.append(dict(rotation=rot,repeats=n,working_set_bytes=rot*g["weight_bytes"],
            gemv_gpu_us=med(A,"gpu_us"),read_gpu_us=med(B,"gpu_us"),
            gemv_host_us=med(A,"host_us"),read_host_us=med(B,"host_us"),
            gemv_logical_GBs=med(A,"logical_weight_GBs"),read_logical_GBs=med(B,"logical_weight_GBs"),
            gemv_logical_GFLOPs=med(A,"logical_GFLOPs"),paired_read_to_gemv_time_ratio=ratios,
            median_read_to_gemv_time_ratio=statistics.median(ratios),
            gemv_gpu_us_range=[min(x["gpu_us"] for x in A),max(x["gpu_us"] for x in A)]))
    return dict(pipelines=pipes,load_seconds=loads,checked_matrices=count,
                measurements=list(runs.values()),summaries=summaries)

def self_test():
    g={"selected_matrix_count":1,"weight_bytes":1024,"flops":1024}
    rows=["PIPE 0 32 1024 0","PIPE 1 32 1024 0","LOAD 0 0.1","CHECK 0 PASS"]
    for rot,n in conditions(1):
        for r in range(4):
            first=0 if r in (0,3) else 1
            for order in range(2):
                a=first^order
                rows.append(f"RUN {rot} {n} {r} {a} {order} {10 if a==0 else 5} 20")
    raw="\n".join(rows+["PASS"])
    assert parse(raw,g)["summaries"][0]["median_read_to_gemv_time_ratio"]==0.5
    try:parse(raw.replace("CHECK 0 PASS","CHECK 0 FAIL"),g)
    except RuntimeError:pass
    else:raise AssertionError("invalid parity accepted")
    print("KN_P06A_PARSER_SELFTEST=PASS")
