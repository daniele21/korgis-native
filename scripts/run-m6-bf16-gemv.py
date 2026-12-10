#!/usr/bin/env python3
"""Wave 5C.1: standalone BF16 single-token GEMV geometry microbenchmark.

Compile the exact upstream multi-GEMV export and its helpers from the pinned
source; compare six candidates on deterministic synthetic BF16 matrices.
No GGUF, no model inference, no production kernel edits.
"""
import argparse
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import statistics
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("wave5c0",ROOT/"scripts/run-m6-pipeline-screen.py")
wave=importlib.util.module_from_spec(spec);spec.loader.exec_module(wave)
phase,baseline=wave.phase,wave.baseline
SHAPES=((2048,8192),(2048,4096),(4096,2048),(8192,256),(2048,32))
VARIANTS=((1,2),(1,4),(2,2),(2,8),(4,4),(4,8))

def between(s,a,b):
    if s.count(a)!=1 or s.count(b)!=1 or s.index(a)>=s.index(b):
        raise RuntimeError("missing/ambiguous production source anchors")
    return s[s.index(a):s.index(b)]

def pinned(path):
    return subprocess.check_output(["git","-C",str(ROOT),"show",phase.BASE+":"+path],text=True)

# Single-token, one-BF16-projection candidate. Preserve the reference lane
# mapping, four-element dot expression, block order and SIMD reduction.
NEW_KERNEL=r'''
kernel void @NAME@(
        constant ds4_metal_args_qwen4_gemv &args,
        device const float *x,
        device const char *w0, device const char *w1, device const char *w2, device const char *w3,
        device float *o0, device float *o1, device float *o2, device float *o3,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    constexpr uint NR=@NR@, NSG=@SG@;
    const uint r0=(tgpig.x*NSG+(uint)sgitg)*NR;
    const uint K=args.in_dim, N=args.out_rows[0];
    if (r0>=N) return;
    device const ushort *w=(device const ushort *)w0;
    float acc[NR]={0};
    uint i=(uint)tiisg*4;
    for (; i+384<K; i+=512) {
        for (uint j=0;j<4;j++) {
            const uint k=i+j*128;
#pragma unroll
            for (uint r=0;r<NR;r++)
                if (r0+r<N) acc[r]+=qwen4_bf16_dot4(w+(uint64_t)(r0+r)*K+k,x+k);
        }
    }
    for (; i<K; i+=128) {
#pragma unroll
        for (uint r=0;r<NR;r++)
            if (r0+r<N) acc[r]+=qwen4_bf16_dot4(w+(uint64_t)(r0+r)*K+i,x+i);
    }
#pragma unroll
    for (uint r=0;r<NR;r++) {
        const float v=simd_sum(acc[r]);
        if (tiisg==0 && r0+r<N) o0[r0+r]=v;
    }
}
'''

def metal_source():
    q=pinned("metal/qwen4.metal");m=pinned("metal/moe.metal")
    helpers=between(m,"static constant float ds4_metal_mxfp4_values[16]","// BEGIN GENERATED MXFP4 HALF LUT")
    helpers+=between(m,"static constant uchar ds4_metal_ksigns_iq2xs[128]","#define kmask_iq2xs")
    original=between(q,"static inline float qwen4_bf16_dot4(","/* Decode specialization keeps the original per-lane accumulation order. */")
    marker="kernel void kernel_qwen4_multi_gemv("
    if original.count(marker)!=1: raise RuntimeError("original export mismatch")
    kernel=original[original.index(marker):]
    out="#include <metal_stdlib>\nusing namespace metal;\n"+helpers+original
    for nr,sg in VARIANTS:
        name=f"kn_nr{nr}_sg{sg}"
        if nr==2:
            # Change only the static group geometry, retaining the entire
            # original generic kernel including the BF16 pair fast path.
            if kernel.count("tgpig.x * 4")!=2: raise RuntimeError("geometry anchors changed")
            out+=kernel.replace(marker,"kernel void "+name+"(").replace("tgpig.x * 4",f"tgpig.x * {sg}")
        else:
            out+=NEW_KERNEL.replace("@NAME@",name).replace("@NR@",str(nr)).replace("@SG@",str(sg))
    return out,hashlib.sha256(original.encode()).hexdigest()

HOST=r'''
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
typedef struct { uint32_t T,K,nout,pad,rows[4],types[4],rb[4]; } args_t;
_Static_assert(sizeof(args_t)==64,"GEMV ABI");
typedef struct { unsigned K,N; } shape_t;
typedef struct { const char *name; unsigned nr,sg; } variant_t;
static const shape_t shapes[]={{2048,8192},{2048,4096},{4096,2048},{8192,256},{2048,32}};
static const variant_t variants[]={
    {"kernel_qwen4_multi_gemv",2,4},{"kn_nr1_sg2",1,2},{"kn_nr1_sg4",1,4},
    {"kn_nr2_sg2",2,2},{"kn_nr2_sg8",2,8},{"kn_nr4_sg4",4,4},{"kn_nr4_sg8",4,8}
};
#define NV (sizeof(variants)/sizeof(variants[0]))
#define NS (sizeof(shapes)/sizeof(shapes[0]))
static void die(const char *s){fprintf(stderr,"FAIL: %s\n",s);exit(1);}
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static uint32_t rng(uint32_t *s){*s=*s*1664525u+1013904223u;return *s;}
static float bf16(uint16_t v){uint32_t u=(uint32_t)v<<16;float f;memcpy(&f,&u,4);return f;}
static id<MTLBuffer> buf(id<MTLDevice> d,size_t n){
    id<MTLBuffer> b=[d newBufferWithLength:n options:MTLResourceStorageModeShared];
    if(!b)die("allocation");return b;
}
static void dispatch(id<MTLComputeCommandEncoder> e,id<MTLComputePipelineState> p,
                     args_t a,variant_t v,id<MTLBuffer> x,id<MTLBuffer> w,id<MTLBuffer> o){
    [e setComputePipelineState:p];[e setBytes:&a length:sizeof(a) atIndex:0];
    [e setBuffer:x offset:0 atIndex:1];
    for(unsigned i=2;i<=5;i++)[e setBuffer:w offset:0 atIndex:i];
    for(unsigned i=6;i<=9;i++)[e setBuffer:o offset:0 atIndex:i];
    const unsigned rows=v.nr*v.sg;
    [e dispatchThreadgroups:MTLSizeMake((a.rows[0]+rows-1)/rows,1,1)
         threadsPerThreadgroup:MTLSizeMake(v.sg*32,1,1)];
}
static double measure(id<MTLCommandQueue> queue,id<MTLComputePipelineState> p,args_t a,variant_t v,
                      id<MTLBuffer> x,NSArray<id<MTLBuffer>> *weights,id<MTLBuffer> out,
                      unsigned repeats,unsigned rotation,unsigned offset,double *host){
    @autoreleasepool {
        double t=now();
        id<MTLCommandBuffer> cb=[queue commandBuffer];
        if(!cb)die("command buffer");
        id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
        if(!e)die("encoder");
        for(unsigned j=0;j<repeats;j++)dispatch(e,p,a,v,x,weights[(offset+j)%rotation],out);
        [e endEncoding];[cb commit];[cb waitUntilCompleted];
        *host=(now()-t)*1e6/repeats;
        if(cb.status!=MTLCommandBufferStatusCompleted){
            fprintf(stderr,"%s\n",cb.error.localizedDescription.UTF8String);die("GPU execution");
        }
        double dt=cb.GPUEndTime-cb.GPUStartTime;
        if(!(dt>0)||!isfinite(dt))die("invalid GPU command buffer timestamps");
        return dt*1e6/repeats;
    }
}
int main(int argc,const char **argv){@autoreleasepool{
    if(argc!=3)die("usage: host SOURCE REPEATS");
    unsigned repeats=(unsigned)strtoul(argv[2],NULL,10);
    if(repeats<4||repeats>64||repeats%4)die("repeats must be a multiple of four");
    id<MTLDevice> device=MTLCreateSystemDefaultDevice();
    if(!device||![device.name isEqualToString:@"Apple M6"])die("Apple M6 required");
    id<MTLCommandQueue> queue=[device newCommandQueue];if(!queue)die("queue");
    NSError *error=nil;
    NSString *source=[NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&error];
    if(!source)die("read generated source");
    MTLCompileOptions *opt=[MTLCompileOptions new];opt.fastMathEnabled=YES;
    id<MTLLibrary> lib=[device newLibraryWithSource:source options:opt error:&error];
    if(!lib){fprintf(stderr,"%s\n",error.localizedDescription.UTF8String);die("Metal compile");}
    id<MTLComputePipelineState> pipe[NV];
    BOOL valid[NV];
    for(unsigned i=0;i<NV;i++){
        id<MTLFunction> fn=[lib newFunctionWithName:@(variants[i].name)];
        pipe[i]=fn?[device newComputePipelineStateWithFunction:fn error:&error]:nil;
        valid[i]=pipe[i]&&pipe[i].threadExecutionWidth==32&&
                 pipe[i].maxTotalThreadsPerThreadgroup>=variants[i].sg*32&&
                 pipe[i].staticThreadgroupMemoryLength<=device.maxThreadgroupMemoryLength;
        printf("PIPE %u %u %u %lu %lu %lu %d\n",i,variants[i].nr,variants[i].sg,
          (unsigned long)pipe[i].threadExecutionWidth,(unsigned long)pipe[i].maxTotalThreadsPerThreadgroup,
          (unsigned long)pipe[i].staticThreadgroupMemoryLength,valid[i]);fflush(stdout);
    }
    if(!valid[0])die("reference pipeline unsupported");
    for(unsigned si=0;si<NS;si++){@autoreleasepool{
        const unsigned K=shapes[si].K,N=shapes[si].N;
        args_t a={.T=1,.K=K,.nout=1,.rows={N},.types={30},.rb={K*2}};
        id<MTLBuffer> x=buf(device,K*4),ref=buf(device,N*4),out=buf(device,N*4);
        NSMutableArray<id<MTLBuffer>> *weights=[NSMutableArray array];
        uint32_t seed=0x51673u+si;
        float *xp=x.contents;
        for(unsigned k=0;k<K;k++)xp[k]=(float)((int32_t)(rng(&seed)>>16)-32768)/32768.0f;
        for(unsigned wi=0;wi<4;wi++){
            id<MTLBuffer> w=buf(device,(size_t)K*N*2);
            uint16_t *wp=w.contents;
            for(size_t k=0;k<(size_t)K*N;k++){
                const uint32_t z=rng(&seed);
                wp[k]=(uint16_t)(0x3e00u|((z>>16)&127u)|((z>>16)&0x8000u));
            }
            [weights addObject:w];
        }
        BOOL ok[NV];for(unsigned i=0;i<NV;i++)ok[i]=valid[i];
        double host;
        // Full bitwise comparisons for each of the four independent matrices.
        // Sample the original against a double-precision independent CPU dot.
        for(unsigned wi=0;wi<4;wi++){
            NSArray *one=@[weights[wi]];
            measure(queue,pipe[0],a,variants[0],x,one,ref,1,1,0,&host);
            const uint16_t *wp=[weights[wi] contents];
            const float *rp=ref.contents;
            for(unsigned j=0;j<16;j++){
                unsigned r=(unsigned)((uint64_t)j*(N-1)/15);
                double sum=0;for(unsigned k=0;k<K;k++)sum+=(double)bf16(wp[(size_t)r*K+k])*xp[k];
                if(!isfinite(rp[r])||fabs(rp[r]-sum)>0.0002*(1+fabs(sum)))die("reference CPU dot mismatch");
            }
            for(unsigned v=1;v<NV;v++)if(valid[v]){
                memset(out.contents,0xA5,N*4);
                measure(queue,pipe[v],a,variants[v],x,one,out,1,1,0,&host);
                if(memcmp(ref.contents,out.contents,N*4))ok[v]=NO;
            }
        }
        for(unsigned v=0;v<NV;v++){
            printf("CHECK %u %u %u %d\n",K,N,v,ok[v]);fflush(stdout);
        }
        for(unsigned rot=1;rot<=4;rot+=3){
            for(unsigned round=0;round<4;round++){
                // Rotate candidate order; each comparison has two AB and two BA.
                for(unsigned j=0;j<NV-1;j++){
                    unsigned v=1+(j+round)%(NV-1);
                    if(!ok[v])continue;
                    unsigned first=(round==0||round==3)?0:v;
                    unsigned second=first==0?v:0;
                    unsigned arms[2]={first,second};
                    for(unsigned ai=0;ai<2;ai++){
                        unsigned arm=arms[ai];
                        double gpu=measure(queue,pipe[arm],a,variants[arm],x,weights,out,repeats,rot,round%rot,&host);
                        printf("RUN %u %u %u %u %u %u %u %.9f %.9f\n",
                              K,N,rot,round,v,arm,ai,gpu,host);fflush(stdout);
                    }
                }
            }
        }
    }}
    puts("PASS");fflush(stdout);return 0;
}}
'''

def parse(raw):
    pipelines=[];checks=[];runs=[]
    for line in raw.splitlines():
        p=line.split()
        if not p: continue
        if p[0]=="PIPE" and len(p)==8:
            i,nr,sg,width,max_threads,mem,valid=map(int,p[1:])
            pipelines.append(dict(variant=i,nr=nr,sg=sg,width=width,max_threads=max_threads,static_mem=mem,valid=bool(valid)))
        elif p[0]=="CHECK" and len(p)==5:
            k,n,v,ok=map(int,p[1:]);checks.append(dict(K=k,N=n,variant=v,bitwise=bool(ok)))
        elif p[0]=="RUN" and len(p)==10:
            k,n,rot,round_,candidate,arm,order=map(int,p[1:8])
            gpu,host=map(float,p[8:])
            if not (0<gpu<1e8 and 0<host<1e8):raise RuntimeError("invalid timings")
            runs.append(dict(K=k,N=n,rotation=rot,round=round_,candidate=candidate,arm=arm,order=order,
                gpu_us=gpu,host_us=host,logical_weight_GBs=k*n*2/gpu/1000))
    if raw.splitlines()[-1:]!=["PASS"] or len(pipelines)!=7 or len(checks)!=len(SHAPES)*7:
        raise RuntimeError("incomplete microbenchmark")
    if len({x["variant"] for x in pipelines})!=7 or len({(x["K"],x["N"],x["variant"]) for x in checks})!=len(checks):
        raise RuntimeError("duplicate pipeline/check evidence")
    summaries=[]
    for check in checks:
        k,n,v=check["K"],check["N"],check["variant"]
        if not v: continue
        for rot in (1,4):
            rr=[r for r in runs if (r["K"],r["N"],r["rotation"],r["candidate"])==(k,n,rot,v)]
            if not check["bitwise"]:
                if rr:raise RuntimeError("failed candidate benchmarked")
                continue
            if len(rr)!=8:raise RuntimeError("missing paired measurements")
            pairs=[]
            for rnd in range(4):
                ar=[r for r in rr if r["round"]==rnd]
                if len(ar)!=2 or {r["arm"] for r in ar}!={0,v} or {r["order"] for r in ar}!={0,1}:
                    raise RuntimeError("invalid pair")
                a=next(r for r in ar if r["arm"]==0);c=next(r for r in ar if r["arm"]==v)
                pairs.append(a["gpu_us"]/c["gpu_us"])
            summaries.append(dict(K=k,N=n,variant=v,rotation=rot,paired_gpu_speedup=pairs,
                median_gpu_speedup=statistics.median(pairs),
                median_baseline_us=statistics.median(r["gpu_us"] for r in rr if r["arm"]==0),
                median_candidate_us=statistics.median(r["gpu_us"] for r in rr if r["arm"]==v)))
    return dict(pipelines=pipelines,checks=checks,runs=runs,summaries=summaries)

def self_test():
    src,h=metal_source()
    assert len(h)==64 and src.count("kernel void kernel_qwen4_multi_gemv(")==1
    assert all(src.count(f"kernel void kn_nr{nr}_sg{sg}(")==1 for nr,sg in VARIANTS)
    assert "@NAME@" not in src and "@NR@" not in src and "@SG@" not in src
    # This is a source-generation self-test, not a Metal compile.
    print("KN_M6_BF16_SELFTEST=PASS",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--out",type=Path)
    p.add_argument("--quiet-host",action="store_true")
    p.add_argument("--repeats",type=int,choices=(4,8,16,32,64),default=8)
    a=p.parse_args()
    if a.self_test:return self_test()
    if not(a.out and a.quiet_host):p.error("out and quiet-host required")
    if (platform.system(),platform.machine())!=("Darwin","arm64") or subprocess.check_output(["sysctl","-n","hw.model"],text=True).strip()!="Mac18,5":
        p.error("Mac18,5 Apple Silicon required")
    out=a.out.resolve()
    with (Path.home()/".korgis-native-baseline.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ("ds4","ds4-server","ds4-bench","ds4-eval","llama-server","llama-cli","powermetrics"):
            if subprocess.run(["pgrep","-x",name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=1:
                raise RuntimeError("busy host: "+name)
        out.mkdir(parents=True,exist_ok=False)
        report={"status":"building","base_sha":phase.BASE,"repeats":a.repeats,
            "shapes":SHAPES,"variants":[(2,4),*VARIANTS],
            "limitations":["synthetic finite weights; no GGUF or model-level quality claim",
                "original production kernel/helper source extracted; standalone fast-math library, not engine pipeline",
                "NR2 variants alter only group geometry; NR1/NR4 specialize T1 BF16 one-projection",
                "GPU command buffer duration includes repeated dispatch overhead, not hardware counters",
                "rotation=4 distinct matrices; cache residency not measured or forcibly evicted",
                "no expert loading or powermetrics during this isolated screening"]}
        def save():baseline.write_json(out/"summary.json",report)
        save()
        try:
            self_test()
            initial=baseline.host();baseline.guard(initial)
            report["initial_host"]=initial
            src,h=metal_source();report["original_source_sha256"]=h
            (out/"gemv.metal").write_text(src);(out/"host.m").write_text(HOST)
            report["generated_source_sha256"]=baseline.digest(out/"gemv.metal")
            report["host_source_sha256"]=baseline.digest(out/"host.m")
            with (out/"build.log").open("w") as log:
                subprocess.run(["clang","-O2","-Wall","-Wextra","-fobjc-arc","-framework","Foundation","-framework","Metal",
                    str(out/"host.m"),"-o",str(out/"gemv-host")],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
            report["binary_sha256"]=baseline.digest(out/"gemv-host")
            baseline.guard(initial)
            report["status"]="screening";save()
            samples=[];proc=None;t0=time.monotonic()
            with (out/"native.log").open("w") as log:
                try:
                    proc=subprocess.Popen([str(out/"gemv-host"),str(out/"gemv.metal"),str(a.repeats)],
                        stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    while proc.poll() is None:
                        time.sleep(1);baseline.guard(initial,samples)
                        if time.monotonic()-t0>300:raise RuntimeError("microbenchmark timeout")
                    if proc.returncode:raise RuntimeError("native microbenchmark failed")
                    baseline.guard(initial,samples)
                finally:
                    if proc is not None:baseline.stop(proc)
                    baseline.write_json(out/"host-samples.json",samples)
            report.update(parse((out/"native.log").read_text()))
            report["status"]="measurements_complete_review_required";save()
        except BaseException as e:
            report["status"]="stopped";report["error"]=str(e);save();raise
        finally:print("KN_M6_BF16_SUMMARY="+str(out/"summary.json"),flush=True)

if __name__=="__main__":main()
