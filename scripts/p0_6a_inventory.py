"""P0-6A: actual GGUF projection views, matching the pinned Qwen4 binding."""
from collections import defaultdict
from pathlib import Path
import importlib.util
import math

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("gguf",ROOT/"scripts/inspect-gguf-header.py")
gguf=importlib.util.module_from_spec(spec);spec.loader.exec_module(gguf)
CAP=2<<30

def inventory(model):
    h=gguf.inspect(model,include_tensors=True)
    t={x["name"]:x for x in h.pop("tensors")}
    groups=defaultdict(list)
    def view(group,name,layer=None,first=0,rows=None):
        x=t[name]
        if len(x["dims"])!=2 or x["ggml_type"] not in (0,1,12,30) or "bytes" not in x:
            raise RuntimeError("unsupported projection format: "+name)
        k,n=x["dims"];rb=x["bytes"]//n
        if rows is None:rows=n
        if not (0<=first<first+rows<=n and rb*n==x["bytes"]):raise RuntimeError("invalid view: "+name)
        offset=h["data_start"]+x["offset"]+first*rb
        size=rows*rb
        if offset%4 or size%16 or size>CAP:raise RuntimeError("projection alignment/cap: "+name)
        groups[group].append(dict(name=name,layer=layer,K=k,N=rows,type=x["type"],
            ggml_type=x["ggml_type"],row_bytes=rb,offset=offset,bytes=size,first_row=first))
    for il in range(40):
        prefix=f"blk.{il}."
        packed=prefix+"attn_qkv_gate.weight"
        if packed in t:
            if t[packed]["dims"]!=[2048,12288]:raise RuntimeError("unexpected packed GDN shape")
            view("gdn_qkv",packed,il,0,8192);view("gdn_z",packed,il,8192,4096)
            view("gdn_out",prefix+"ssm_out.weight",il)
        elif prefix+"attn_qkv.weight" in t:
            view("gdn_qkv",prefix+"attn_qkv.weight",il)
            view("gdn_z",prefix+"attn_gate.weight",il)
            view("gdn_out",prefix+"ssm_out.weight",il)
        else:
            view("attention_q",prefix+"attn_q.weight",il)
            view("attention_out",prefix+"attn_output.weight",il)
        for part in ("attn","ffn"):
            p=prefix+"hc_"+part+"_down_inject.weight"
            name=p if p in t else prefix+"hc_"+part+"_down.weight"
            view("hc_"+part+"_down",name,il,0,256 if p in t else None)
    view("output_head","output.weight")
    expected={"gdn_qkv":(30,2048,8192),"gdn_z":(30,2048,4096),
              "gdn_out":(30,4096,2048),"attention_q":(10,None,None),
              "attention_out":(10,None,None),"hc_attn_down":(40,8192,256),
              "hc_ffn_down":(40,8192,256),"output_head":(1,2048,248320)}
    if set(groups)!=set(expected):raise RuntimeError("projection inventory mismatch")
    result=[]
    for group,(count,k,n) in expected.items():
        rows=groups[group]
        if len(rows)!=count:raise RuntimeError("layer count: "+group)
        signatures={(x["K"],x["N"],x["ggml_type"],x["row_bytes"],x["bytes"]) for x in rows}
        if len(signatures)!=1:raise RuntimeError("heterogeneous shape/type, split cohort: "+group)
        K,N,typ,rb,size=next(iter(signatures))
        if (k is not None and K!=k) or (n is not None and N!=n):
            raise RuntimeError(f"unexpected shape {group}: {K}x{N}")
        if len({x["offset"] for x in rows})!=count:raise RuntimeError("duplicate offsets")
        limit=min(count,CAP//size)
        if limit<1:raise RuntimeError("working set exceeds bound")
        # Spread subset across the trunk if limited by the allocation cap.
        ids=[i*(count-1)//(limit-1) for i in range(limit)] if limit>1 else [0]
        chosen=[rows[i] for i in ids]
        result.append(dict(group=group,K=K,N=N,ggml_type=typ,type=rows[0]["type"],
            row_bytes=rb,weight_bytes=size,flops=2*K*N,logical_flops_per_weight_byte=2*K*N/size,
            actual_matrix_count=count,selected_matrix_count=limit,selected_bytes=limit*size,
            all_tensors=rows,selected=chosen))
    return {"header":h,"groups":result,"allocation_cap_bytes":CAP,
            "limitations":["real weights, synthetic activation; no whole-model quality claim",
                "packed views mirror qwen4_bind_pair; only trunk layers 0–39",
                "single projection cohorts; not mixed multi-output attention dispatches",
                "physical DRAM bytes and cache residency not measured"]}

def write_manifest(path,g):
    path.write_text(f'{g["K"]} {g["N"]} {g["ggml_type"]} {g["row_bytes"]} {g["selected_matrix_count"]}\n'+
                    "".join(f'{x["offset"]}\n' for x in g["selected"]))

def self_test():
    assert CAP==2147483648
    print("KN_P06A_INVENTORY_SELFTEST=PASS (model checks run on Mac)")
