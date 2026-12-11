#!/usr/bin/env python3
"""Read GGUF v3 header and tensor directory only. Never read weights."""
import argparse
import collections
import json
import os
import struct
from pathlib import Path

FIXED = {0:("B",1),1:("b",1),2:("H",2),3:("h",2),4:("I",4),5:("i",4),6:("f",4),7:("?",1),10:("Q",8),11:("q",8),12:("d",8)}
TENSOR = {0:("F32",1,4),1:("F16",1,2),12:("Q4_K",256,144),30:("BF16",1,2)}
MAX_HEADER = 512 * 1024 * 1024

class Reader:
    def __init__(self, f):
        self.f = f
        self.limit = min(os.fstat(f.fileno()).st_size, MAX_HEADER)
    def read(self,n):
        if n < 0 or self.f.tell()+n > self.limit:
            raise ValueError("header exceeds bound")
        data=self.f.read(n)
        if len(data)!=n: raise ValueError("truncated header")
        return data
    def skip(self,n):
        if n < 0 or self.f.tell()+n > self.limit:
            raise ValueError("header exceeds bound")
        self.f.seek(n,1)
    def num(self,fmt):
        return struct.unpack("<"+fmt,self.read(struct.calcsize("<"+fmt)))[0]
    def string(self,keep=True):
        n=self.num("Q")
        if keep:
            if n>1024*1024: raise ValueError("string exceeds bound")
            return self.read(n).decode("utf-8")
        self.skip(n)
    def value(self,t,keep=False):
        if t in FIXED:
            fmt,n=FIXED[t]
            if keep: return self.num(fmt)
            self.skip(n)
        elif t==8:
            return self.string(keep)
        elif t==9:
            subtype,n=self.num("I"),self.num("Q")
            if n>10_000_000: raise ValueError("array exceeds bound")
            if subtype in FIXED: self.skip(n*FIXED[subtype][1])
            elif subtype==8:
                for _ in range(n): self.string(False)
            else: raise ValueError("unsupported array element type")
        else: raise ValueError("unsupported metadata type")

def inspect(path, *, include_tensors=False):
    with path.open("rb") as f:
        size=os.fstat(f.fileno()).st_size
        r=Reader(f)
        if r.read(4)!=b"GGUF" or r.num("I")!=3: raise ValueError("expected little-endian GGUF v3")
        nt,nm=r.num("Q"),r.num("Q")
        if nt>100_000 or nm>100_000: raise ValueError("header counts exceed bound")
        meta={}
        for _ in range(nm):
            key=r.string()
            t=r.num("I")
            keep=key in ("general.architecture","general.alignment","general.file_type") or (key.startswith("qwen4exp.") and t in FIXED)
            val=r.value(t,keep)
            if keep: meta[key]=val
        tensors=[]
        for _ in range(nt):
            name=r.string()
            rank=r.num("I")
            if not 1<=rank<=4: raise ValueError("unsupported tensor rank")
            dims=[r.num("Q") for _ in range(rank)]
            if not all(dims): raise ValueError("zero tensor dimension")
            t,offset=r.num("I"),r.num("Q")
            item={"name":name,"dims":dims,"ggml_type":t,"offset":offset}
            if t in TENSOR:
                label,block,bs=TENSOR[t]
                if dims[0]%block: raise ValueError("unaligned block")
                count=1
                for d in dims: count*=d
                item["bytes"]=count//block*bs
                item["type"]=label
            tensors.append(item)
        alignment=meta.get("general.alignment",32)
        if not isinstance(alignment,int) or alignment<=0 or alignment>65536 or alignment & (alignment-1):
            raise ValueError("invalid alignment")
        data_start=(f.tell()+alignment-1)//alignment*alignment
        if data_start>size: raise ValueError("header outside file")
        prev_end=0
        names=set()
        for item in sorted(tensors,key=lambda x:x["offset"]):
            if item["name"] in names: raise ValueError("duplicate tensor name")
            names.add(item["name"])
            offset=item["offset"]
            if offset%alignment or offset<prev_end or data_start+offset>=size:
                raise ValueError("invalid or overlapping tensor offset")
            prev_end=offset+item.get("bytes",0)
            if data_start+prev_end>size: raise ValueError("tensor extends beyond file")
        ngrams=[x for x in tensors if "per_layer_token_embd" in x["name"] or "ngram" in x["name"].lower()]
        unknown=[x["name"] for x in tensors if "bytes" not in x]
        return {**({"tensors":tensors} if include_tensors else {}),"schema_version":1,"file_bytes":size,"tensor_count":nt,"metadata":meta,
                "data_start":data_start,"type_counts":dict(collections.Counter(x.get("type",str(x["ggml_type"])) for x in tensors)),
                "ngram_candidates":ngrams,"unknown_tensor_types_count":len(unknown),
                "known_payload_bytes":sum(x.get("bytes",0) for x in tensors),
                "known_last_tensor_end":data_start+prev_end,"full_span_validation":not unknown,
                "limitations":["header only; no payload checksum or numerical qualification","unknown type spans cannot be fully validated"]}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    a=p.parse_args()
    print(json.dumps(inspect(a.model),indent=2))
