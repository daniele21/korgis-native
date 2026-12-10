#!/usr/bin/env python3
"""Wave 5C.2/5C.3: isolated HC BF16 and Q4_K MoE operator microbenchmarks."""
import argparse
import fcntl
import importlib.util
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("gemv",ROOT/"scripts/run-m6-bf16-gemv.py")
g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
baseline=g.baseline
between,pinned=g.between,g.pinned

HC=r'''
/* T1 BF16 E2048/hc4/rank256: preserve original scalar accumulation and
 * shuffle order; compute the common SiLU once per threadgroup. */
kernel void kernel_kn_hc_bf16_reuse(
        constant ds4_metal_args_qwen4_hc_gate_mix &args,
        device const float *xn, device const float *lo,
        device const char *w_up, device float *mixed,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint hc=args.n_hc,E=args.n_embd,rank=args.n_rank,tok=tgpig.y;
    if (tok>=args.n_tokens || hc!=4 || rank!=256) return;
    threadgroup float activated[256];
    const uint d=tgpig.x*(ntg.x/32)+sgitg;
    device const float *l=lo+(uint64_t)tok*rank;
    for(uint r=tid;r<rank;r+=ntg.x) activated[r]=qwen4_silu(l[r]/(float)hc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(d>=E)return;
    const uint s=tiisg/8,lane=tiisg%8;
    const qwen4_w_bf16 w(w_up);
    const uint64_t row=(uint64_t)(s*E+d)*rank;
    float acc=0.0f;
    for(uint r=lane;r<rank;r+=8) acc+=w.at(row+r)*activated[r];
    acc+=simd_shuffle_xor(acc,1);
    acc+=simd_shuffle_xor(acc,2);
    acc+=simd_shuffle_xor(acc,4);
    float v=qwen4_sigmoid(acc)*xn[(uint64_t)tok*E*hc+s*E+d];
    v+=simd_shuffle_xor(v,8);
    v+=simd_shuffle_xor(v,16);
    if(tiisg==0)mixed[(uint64_t)tok*E+d]=v/(float)hc;
}
'''

def hc_debug_source():
    anchor="    for(uint r=lane;r<rank;r+=8) acc+=w.at(row+r)*activated[r];"
    if HC.count(anchor)!=1:raise RuntimeError("HC accumulator anchor changed")
    variants=[]
    for suffix,expression in (
        ("fma","acc=fma(w.at(row+r),activated[r],acc);"),
        ("no_contract","#pragma clang fp contract(off)\n        acc+=w.at(row+r)*activated[r];"),
        ("no_reassociate","#pragma clang fp reassociate(off)\n        acc+=w.at(row+r)*activated[r];"),
        ("strict_acc","#pragma clang fp reassociate(off)\n#pragma clang fp contract(off)\n        acc+=w.at(row+r)*activated[r];")):
        variants.append(HC.replace("kernel_kn_hc_bf16_reuse","kernel_kn_hc_"+suffix)
            .replace(anchor,"    for(uint r=lane;r<rank;r+=8) {\n        "+expression+"\n    }"))
    # Separate x and sigmoid, allowing the multiply tree to retain the
    # original fast-math reassociation opportunities instead of a stored SiLU.
    factors=HC.replace("kernel_kn_hc_bf16_reuse","kernel_kn_hc_factors")
    factors=factors.replace("threadgroup float activated[256];","threadgroup float2 activated[256];")
    factors=factors.replace("for(uint r=tid;r<rank;r+=ntg.x) activated[r]=qwen4_silu(l[r]/(float)hc);",
        "for(uint r=tid;r<rank;r+=ntg.x) { float x=l[r]/(float)hc; activated[r]=float2(x,qwen4_sigmoid(x)); }")
    factors=factors.replace(anchor,"    for(uint r=lane;r<rank;r+=8) acc+=w.at(row+r)*(activated[r].x*activated[r].y);")
    return "\n".join(variants+[factors])

def metal_source(mode):
    q=pinned("metal/qwen4.metal")
    prefix="#include <metal_stdlib>\nusing namespace metal;\n"
    if mode in ("hc","hc-debug"):
        return prefix+q[:q.index("/* Grouped RMSNorm")]+between(q,
            "struct ds4_metal_args_qwen4_hc_gate_mix {","/* F16 gate/mix with eight terms")+HC+(hc_debug_source() if mode=="hc-debug" else "")
    m=pinned("metal/moe.metal")
    return (prefix+between(m,"static constant float ds4_metal_mxfp4_values[16]","// BEGIN GENERATED MXFP4 HALF LUT")
        +between(m,"static constant uchar ds4_metal_ksigns_iq2xs[128]","#define kmask_iq2xs")
        +between(q,"static inline float qwen4_sigmoid(","/* --- hyper-connections")
        +between(q,"constant bool qwen4_expert_addresses ","/* --- small multi-output GEMV")
        +between(q,"constant uint qwen4_mv_type ","/* mid[t][s][r] =")
        +between(q,"/* Q4_K gate/up input reuse","/* A decode batch over its distinct experts")
        +between(q,"/* part[t][s][r] = down_row","/* Single-token routed down rows"))

HOST=r'''
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
typedef struct {uint32_t T,N,hc,K;} hc_args;
typedef struct {uint32_t T,slots,K,N,type,rb;uint64_t expert_bytes;
    uint32_t shared,shared_type,shared_rb,experts,mask[3],masked,list_cap,hc;} moe_args;
_Static_assert(sizeof(moe_args)==72,"MoE ABI");
typedef struct {const char *name;unsigned nr,sg,special;} variant;
static const variant hc_v[]={{"kernel_qwen4_hc_gate_mix_bf16",1,4,0},
    {"kernel_kn_hc_bf16_reuse",1,2,0},{"kernel_kn_hc_bf16_reuse",1,4,0},{"kernel_kn_hc_bf16_reuse",1,8,0}};
static const variant hc_debug_v[]={
    {"kernel_qwen4_hc_gate_mix_bf16",1,4,0},
    {"kernel_kn_hc_bf16_reuse",1,2,0},{"kernel_kn_hc_bf16_reuse",1,4,0},{"kernel_kn_hc_bf16_reuse",1,8,0},
    {"kernel_kn_hc_fma",1,4,0},{"kernel_kn_hc_no_contract",1,4,0},
    {"kernel_kn_hc_no_reassociate",1,4,0},{"kernel_kn_hc_strict_acc",1,4,0},
    {"kernel_kn_hc_factors",1,4,0}};
static const variant mid_v[]={{"kernel_qwen4_moe_mid_q4k_nr1",1,4,0},
    {"kernel_qwen4_moe_mid_q4k_nr1",1,2,0},{"kernel_qwen4_moe_mid_q4k_nr1",1,8,0},
    {"kernel_qwen4_moe_mid_q4k",2,2,0},{"kernel_qwen4_moe_mid_q4k",2,4,0}};
static const variant down_v[]={{"kernel_qwen4_moe_down",2,4,0},
    {"kernel_qwen4_moe_down",2,4,1},{"kernel_qwen4_moe_down",2,8,1},
    {"kernel_qwen4_moe_down",4,8,1},{"kernel_qwen4_moe_down",4,16,1}};
static void die(const char*s){fprintf(stderr,"FAIL %s\n",s);exit(1);}
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static uint32_t rng(uint32_t*s){*s=*s*1664525u+1013904223u;return *s;}
static id<MTLBuffer> buf(id<MTLDevice>d,size_t n){id<MTLBuffer>b=[d newBufferWithLength:n options:MTLResourceStorageModeShared];if(!b)die("allocation");return b;}
static id<MTLBuffer> floats(id<MTLDevice>d,size_t n,uint32_t*s){
    id<MTLBuffer>b=buf(d,n*4);float*p=b.contents;for(size_t i=0;i<n;i++)p[i]=((int32_t)(rng(s)>>16)-32768)/32768.f;return b;}
static id<MTLBuffer> bf16(id<MTLDevice>d,size_t n,uint32_t*s){
    id<MTLBuffer>b=buf(d,n*2);uint16_t*p=b.contents;for(size_t i=0;i<n;i++){uint32_t z=rng(s)>>16;p[i]=0x3e00|(z&127)|(z&0x8000);}return b;}
static id<MTLBuffer> q4(id<MTLDevice>d,size_t bytes,uint32_t*s){
    id<MTLBuffer>b=buf(d,bytes);uint8_t*p=b.contents;
    for(size_t i=0;i<bytes;i+=144){
        uint16_t scale=0x1800|(rng(s)>>22);memcpy(p+i,&scale,2);
        scale=0x1800|(rng(s)>>22);memcpy(p+i+2,&scale,2);
        for(unsigned j=4;j<144;j++)p[i+j]=rng(s)>>24;
    }return b;}
static id<MTLBuffer> address_table(id<MTLDevice>d,id<MTLBuffer>w,uint64_t stride,unsigned n){
    id<MTLBuffer>b=buf(d,8*n);uint64_t*p=b.contents;for(unsigned i=0;i<n;i++)p[i]=w.gpuAddress+i*stride;return b;}
static id<MTLComputePipelineState> pipeline(id<MTLDevice>d,id<MTLLibrary>lib,variant v,unsigned op){
    NSError*error=nil;id<MTLFunction>fn=nil;
    if(op==0)fn=[lib newFunctionWithName:@(v.name)];
    else {
        MTLFunctionConstantValues*c=[MTLFunctionConstantValues new];
        bool yes=true;[c setConstantValue:&yes type:MTLDataTypeBool atIndex:906];
        if(v.special){
            uint32_t x[]={12,30,512,v.nr};for(unsigned i=0;i<4;i++)[c setConstantValue:&x[i] type:MTLDataTypeUInt atIndex:901+i];
        }
        fn=[lib newFunctionWithName:@(v.name) constantValues:c error:&error];
    }
    id<MTLComputePipelineState>p=fn?[d newComputePipelineStateWithFunction:fn error:&error]:nil;
    if(!p)fprintf(stderr,"pipeline %s: %s\n",v.name,error.localizedDescription.UTF8String);
    return p;
}
static double measure(id<MTLCommandQueue>q,id<MTLComputePipelineState>p,variant v,
        const void*args,size_t len,NSArray<id<MTLBuffer>>*bindings,
        NSArray<id<MTLBuffer>>*resident,unsigned rows,unsigned slots,unsigned repeats,double*host){
    @autoreleasepool{
        double t=now();id<MTLCommandBuffer>cb=[q commandBuffer];id<MTLComputeCommandEncoder>e=[cb computeCommandEncoder];
        if(!cb||!e)die("encoder");
        [e setComputePipelineState:p];[e setBytes:args length:len atIndex:0];
        for(unsigned i=0;i<bindings.count;i++)[e setBuffer:bindings[i] offset:0 atIndex:i+1];
        for(id<MTLBuffer>b in resident)[e useResource:b usage:MTLResourceUsageRead];
        for(unsigned j=0;j<repeats;j++)[e dispatchThreadgroups:MTLSizeMake((rows+v.nr*v.sg-1)/(v.nr*v.sg),slots,1)
            threadsPerThreadgroup:MTLSizeMake(v.sg*32,1,1)];
        [e endEncoding];[cb commit];[cb waitUntilCompleted];*host=(now()-t)*1e6/repeats;
        if(cb.status!=MTLCommandBufferStatusCompleted){fprintf(stderr,"%s\n",cb.error.localizedDescription.UTF8String);die("GPU execution");}
        double dt=cb.GPUEndTime-cb.GPUStartTime;if(!(dt>0)||!isfinite(dt))die("GPU timestamp");return dt*1e6/repeats;
    }
}
static uint32_t ordered(uint32_t u){return (u&0x80000000u)?~u:(u|0x80000000u);}
static void hc_diff(id<MTLBuffer>ref,id<MTLBuffer>out,unsigned N,unsigned v,unsigned fi){
    unsigned different=0,nonfinite=0;uint64_t maxulp=0;double absmax=0,relmax=0,sq=0;
    for(unsigned i=0;i<N;i++){
        uint32_t a=((uint32_t*)ref.contents)[i],b=((uint32_t*)out.contents)[i];
        if(a!=b)different++;
        float x,y;memcpy(&x,&a,4);memcpy(&y,&b,4);
        if(!isfinite(x)||!isfinite(y)){nonfinite++;continue;}
        double e=fabs((double)x-y);absmax=fmax(absmax,e);relmax=fmax(relmax,e/fmax(fabs(x),1e-12));sq+=e*e;
        uint64_t aa=ordered(a),bb=ordered(b),dist=aa>bb?aa-bb:bb-aa;if(dist>maxulp)maxulp=dist;
    }
    printf("DIFF %u %u %u %u %.17g %.17g %.17g %llu\n",v,fi,different,nonfinite,absmax,relmax,sqrt(sq/N),(unsigned long long)maxulp);
    fflush(stdout);
}
static void run(id<MTLDevice>d,id<MTLLibrary>lib,id<MTLCommandQueue>q,unsigned op,unsigned reps,BOOL debug){
    const variant*vs=op==0?(debug?hc_debug_v:hc_v):op==1?mid_v:down_v;unsigned nv=op==0?(debug?9:4):5;
    id<MTLComputePipelineState>ps[9];BOOL valid[9];
    for(unsigned i=0;i<nv;i++){
        ps[i]=pipeline(d,lib,vs[i],op);valid[i]=ps[i]&&ps[i].threadExecutionWidth==32&&ps[i].maxTotalThreadsPerThreadgroup>=vs[i].sg*32&&ps[i].staticThreadgroupMemoryLength<=d.maxThreadgroupMemoryLength;
        printf("PIPE %u %u %u %u %u %lu %d\n",op,i,vs[i].nr,vs[i].sg,vs[i].special,(unsigned long)ps[i].staticThreadgroupMemoryLength,valid[i]);fflush(stdout);
    }
    if(!valid[0])die("baseline unavailable");
    // Active slots explicitly distinguish shared-only from routed-only and mixed.
    const unsigned masks[]={1,3,7,15,31,63,127,255,256,257,259,263,271,287,319,383,511};
    for(unsigned mi=0;mi<(op==0?1:17);mi++){@autoreleasepool{
        unsigned mask=op==0?1:masks[mi],slots=__builtin_popcount(mask),N=op==1?512:2048,K=op==1?2048:512;
        hc_args h={1,2048,4,256};moe_args a={.T=1,.slots=8,.K=K,.N=N,.type=12,.rb=K/256*144,.expert_bytes=(uint64_t)N*(K/256*144),
            .shared=1,.shared_type=30,.shared_rb=K*2,.experts=8,.mask={mask},.masked=1,.hc=4};
        const void*args=op==0?(const void*)&h:(const void*)&a;size_t len=op==0?sizeof(h):sizeof(a);
        size_t bytes=(size_t)(op==0?1:9)*N*4;BOOL ok[9];for(unsigned i=0;i<nv;i++)ok[i]=valid[i];
        id<MTLBuffer>ref=buf(d,bytes),out=buf(d,bytes);
        NSMutableArray<NSArray*>*fixtures=[NSMutableArray array],*resources=[NSMutableArray array];
        for(unsigned fi=0;fi<4;fi++){
            uint32_t seed=0x3f56a9u+fi*191u+mi*13u+op;
            if(op==0){
                [fixtures addObject:@[floats(d,8192,&seed),floats(d,256,&seed),bf16(d,8192*256,&seed),out]];
                [resources addObject:@[]];
            }else{
                id<MTLBuffer>w=q4(d,a.expert_bytes*8,&seed),addr=address_table(d,w,a.expert_bytes,8);
                id<MTLBuffer>sel=buf(d,8*4);int32_t*ids=sel.contents;for(unsigned i=0;i<8;i++)ids[i]=(i+fi)%8;
                if(op==1){
                    id<MTLBuffer>u=q4(d,a.expert_bytes*8,&seed),ua=address_table(d,u,a.expert_bytes,8);
                    [fixtures addObject:@[addr,ua,sel,floats(d,K,&seed),out,bf16(d,N*K,&seed),bf16(d,N*K,&seed)]];
                    [resources addObject:@[w,u]];
                }else{
                    [fixtures addObject:@[addr,sel,floats(d,9*K,&seed),out,bf16(d,N*K,&seed)]];
                    [resources addObject:@[w]];
                }
            }
        }
        unsigned out_index=op==0?3:op==1?4:3;
        double host;
        for(unsigned fi=0;fi<4;fi++){
            NSMutableArray*bind=[fixtures[fi] mutableCopy];bind[out_index]=ref;
            memset(ref.contents,0xA5,bytes);measure(q,ps[0],vs[0],args,len,bind,resources[fi],N,slots,1,&host);
            // Verify selected slots were written to finite values and inactive slots untouched.
            for(unsigned s=0;s<(op==0?1:9);s++)for(unsigned j=0;j<N;j++){
                uint32_t bits=((uint32_t*)ref.contents)[s*N+j];
                if(mask&(1u<<s)){float f;memcpy(&f,&bits,4);if(!isfinite(f)||bits==0xA5A5A5A5u)die("baseline output missing");}
                else if(bits!=0xA5A5A5A5u)die("baseline wrote inactive slot");
            }
            bind[out_index]=out;
            for(unsigned i=1;i<nv;i++)if(valid[i]){
                memset(out.contents,0xA5,bytes);measure(q,ps[i],vs[i],args,len,bind,resources[fi],N,slots,1,&host);
                if(debug && op==0)hc_diff(ref,out,N,i,fi);
                if(memcmp(ref.contents,out.contents,bytes))ok[i]=NO;
            }
        }
        for(unsigned i=0;i<nv;i++){printf("CHECK %u %u %u %d\n",op,mask,i,ok[i]);fflush(stdout);}
        for(unsigned round=0;round<4;round++)for(unsigned j=0;j<nv-1;j++){
            unsigned v=1+(j+round)%(nv-1);if(!ok[v])continue;
            unsigned first=(round==0||round==3)?0:v;unsigned arms[]={first,first==0?v:0};
            for(unsigned ai=0;ai<2;ai++){
                unsigned arm=arms[ai];double gpu=measure(q,ps[arm],vs[arm],args,len,fixtures[round],resources[round],N,slots,reps,&host);
                printf("RUN %u %u %u %u %u %u %.9f %.9f\n",op,mask,round,v,arm,ai,gpu,host);fflush(stdout);
            }
        }
    }}
}
int main(int argc,const char**argv){@autoreleasepool{
    if(argc!=4)die("usage source mode repeats");unsigned reps=atoi(argv[3]);if(reps<4||reps>32)die("repeats");
    id<MTLDevice>d=MTLCreateSystemDefaultDevice();if(!d||![d.name isEqualToString:@"Apple M6"])die("M6 required");
    NSError*error=nil;NSString*s=[NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&error];
    if(!s)die("source");MTLCompileOptions*opt=[MTLCompileOptions new];opt.fastMathEnabled=YES;
    id<MTLLibrary>lib=[d newLibraryWithSource:s options:opt error:&error];
    if(!lib){fprintf(stderr,"%s\n",error.localizedDescription.UTF8String);die("Metal compile");}
    id<MTLCommandQueue>q=[d newCommandQueue];if(!q)die("queue");
    if(!strcmp(argv[2],"hc")||!strcmp(argv[2],"hc-debug"))run(d,lib,q,0,reps,!strcmp(argv[2],"hc-debug"));else{run(d,lib,q,1,reps,NO);run(d,lib,q,2,reps,NO);}
    puts("PASS");return 0;
}}
'''

def parse(raw,mode):
    pipes=[];checks=[];runs=[];diffs=[]
    hc=mode in ("hc","hc-debug");nv=9 if mode=="hc-debug" else 4
    for line in raw.splitlines():
        p=line.split()
        if not p:continue
        if p[0]=="PIPE" and len(p)==8:
            op,v,nr,sg,sp,mem,ok=map(int,p[1:]);pipes.append(dict(op=op,variant=v,nr=nr,sg=sg,special=sp,static_mem=mem,valid=bool(ok)))
        elif p[0]=="CHECK" and len(p)==5:
            op,mask,v,ok=map(int,p[1:]);checks.append(dict(op=op,mask=mask,variant=v,bitwise=bool(ok)))
        elif p[0]=="DIFF" and len(p)==9:
            v,fixture,different,nonfinite=map(int,p[1:5]);absmax,relmax,rms=map(float,p[5:8])
            diffs.append(dict(variant=v,fixture=fixture,different=different,nonfinite=nonfinite,
                max_abs=absmax,max_relative=relmax,rms=rms,max_ulp=int(p[8])))
        elif p[0]=="RUN" and len(p)==9:
            op,mask,rnd,v,arm,order=map(int,p[1:7]);gpu,host=map(float,p[7:])
            if not (0<gpu<1e8 and 0<host<1e8):raise RuntimeError("invalid timing")
            runs.append(dict(op=op,mask=mask,round=rnd,variant=v,arm=arm,order=order,gpu_us=gpu,host_us=host))
    if raw.splitlines()[-1:]!=["PASS"] or len(pipes)!=(nv if hc else 10) or len(checks)!=(nv if hc else 170):
        raise RuntimeError("incomplete operator benchmark")
    if len({(x["op"],x["mask"],x["variant"]) for x in checks})!=len(checks):raise RuntimeError("duplicate checks")
    expected={(0,1,v) for v in range(nv)} if hc else {
        (op,mask,v) for op in (1,2)
        for mask in (1,3,7,15,31,63,127,255,256,257,259,263,271,287,319,383,511)
        for v in range(5)}
    if {(x["op"],x["mask"],x["variant"]) for x in checks}!=expected or any(not x["bitwise"] for x in checks if x["variant"]==0):
        raise RuntimeError("baseline or mask coverage invalid")
    summaries=[]
    for c in checks:
        op,mask,v=c["op"],c["mask"],c["variant"]
        if not v:continue
        rr=[r for r in runs if (r["op"],r["mask"],r["variant"])==(op,mask,v)]
        if not c["bitwise"]:
            if rr:raise RuntimeError("invalid candidate timed")
            continue
        if len(rr)!=8:raise RuntimeError("missing pairs")
        ratios=[];bases=[];cands=[]
        for rnd in range(4):
            rows=[r for r in rr if r["round"]==rnd]
            if len(rows)!=2 or {r["arm"] for r in rows}!={0,v}:raise RuntimeError("pair mismatch")
            a=next(r for r in rows if r["arm"]==0);z=next(r for r in rows if r["arm"]==v)
            ratios.append(a["gpu_us"]/z["gpu_us"]);bases.append(a["gpu_us"]);cands.append(z["gpu_us"])
        summaries.append(dict(op=op,mask=mask,slots=mask.bit_count(),shared=bool(mask&256),variant=v,
            ratios=ratios,median_speedup=statistics.median(ratios),baseline_us=statistics.median(bases),candidate_us=statistics.median(cands)))
    if mode=="hc-debug":
        required={(p["variant"],i) for p in pipes if p["valid"] and p["variant"] for i in range(4)}
        if {(d["variant"],d["fixture"]) for d in diffs}!=required or len(diffs)!=len(required):
            raise RuntimeError("incomplete numerical diagnostics")
        for d in diffs:
            if not (0<=d["different"]<=2048 and 0<=d["nonfinite"]<=2048 and
                    all(math.isfinite(d[k]) and d[k]>=0 for k in ("max_abs","max_relative","rms"))):
                raise RuntimeError("invalid error metric")
    return dict(pipelines=pipes,checks=checks,runs=runs,summaries=summaries,numerical_diagnostics=diffs)

def self_test():
    for mode in ("hc","moe"):
        s=metal_source(mode)
        assert s.count("kernel void kernel_kn_hc_bf16_reuse(")==(1 if mode=="hc" else 0)
        if mode=="moe":assert s.count("kernel void kernel_qwen4_moe_down(")==1
    fixture="\n".join([f"PIPE 0 {i} 1 4 0 0 1" for i in range(4)]
        +[f"CHECK 0 1 {i} {int(i==0)}" for i in range(4)]+["PASS"])
    assert parse(fixture,"hc")["summaries"]==[]
    try:parse(fixture.replace("CHECK 0 1 0 1","CHECK 0 1 0 0"),"hc")
    except RuntimeError:pass
    else:raise AssertionError("failed reference accepted")
    assert metal_source("hc-debug").count("kernel void kernel_kn_hc_")==6
    print("KN_M6_OPERATOR_SELFTEST=PASS (source extraction and parser, not Metal compilation)")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--self-test",action="store_true")
    p.add_argument("--mode",choices=("hc","hc-debug","moe"));p.add_argument("--out",type=Path)
    p.add_argument("--quiet-host",action="store_true");p.add_argument("--repeats",type=int,choices=(4,8,16,32),default=8)
    a=p.parse_args()
    if a.self_test:return self_test()
    if not(a.mode and a.out and a.quiet_host):p.error("mode, out and quiet-host required")
    if (platform.system(),platform.machine())!=("Darwin","arm64"):p.error("Apple Silicon required")
    out=a.out.resolve()
    with (Path.home()/".korgis-native-baseline.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ("ds4","ds4-server","ds4-bench","ds4-eval","llama-server","llama-cli","powermetrics"):
            if subprocess.run(["pgrep","-x",name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=1:
                raise RuntimeError("busy host: "+name)
        out.mkdir(parents=True,exist_ok=False)
        report={"status":"building","mode":a.mode,"base_sha":g.phase.BASE,"repeats":a.repeats,
            "limitations":["synthetic finite weights; GPU bitwise comparisons against original kernel, not task quality",
                "Q4_K addressed expert tables and masks; no actual SSD or concurrent expert loading",
                "repeated dispatch command buffer duration, not per-kernel counters",
                "four independent fixtures, one reused in each paired round; no cold-cache claim",
                "no integrated native graph or physical occupancy claim"]}
        def save():baseline.write_json(out/"summary.json",report)
        save()
        try:
            self_test();initial=baseline.host();baseline.guard(initial);report["initial_host"]=initial
            (out/"operator.metal").write_text(metal_source(a.mode));(out/"host.m").write_text(HOST)
            report["source_sha256"]=baseline.digest(out/"operator.metal")
            report["host_sha256"]=baseline.digest(out/"host.m")
            with (out/"build.log").open("w") as log:
                subprocess.run(["clang","-O2","-Wall","-Wextra","-fobjc-arc","-framework","Foundation","-framework","Metal",
                    str(out/"host.m"),"-o",str(out/"operator-host")],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
            report["binary_sha256"]=baseline.digest(out/"operator-host");baseline.guard(initial);report["status"]="screening";save()
            samples=[];proc=None;t0=time.monotonic()
            with (out/"native.log").open("w") as log:
                try:
                    proc=subprocess.Popen([str(out/"operator-host"),str(out/"operator.metal"),a.mode,str(a.repeats)],
                        stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    while proc.poll() is None:
                        time.sleep(1);baseline.guard(initial,samples)
                        if time.monotonic()-t0>300:raise RuntimeError("microbenchmark timeout")
                    if proc.returncode:raise RuntimeError("native microbenchmark failed")
                    baseline.guard(initial,samples)
                finally:
                    if proc is not None:baseline.stop(proc)
                    baseline.write_json(out/"host-samples.json",samples)
            report.update(parse((out/"native.log").read_text(),a.mode))
            report["status"]="measurements_complete_review_required";save()
        except BaseException as e:
            report["status"]="stopped";report["error"]=str(e);save();raise
        finally:print("KN_M6_OPERATOR_SUMMARY="+str(out/"summary.json"),flush=True)

if __name__=="__main__":main()
