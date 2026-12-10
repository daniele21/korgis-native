// Bounded standalone hardware probe. No model mapping, no private APIs.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach_time.h>
#include <sys/sysctl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <stdint.h>
static double now(void) {
    return NSProcessInfo.processInfo.systemUptime;
}
static void fail(NSString *why) {
    fprintf(stderr,"%s\n",why.UTF8String); exit(1);
}
static const NSUInteger bytes=64u*1024u*1024u;
static const NSUInteger count=bytes/sizeof(float);
static const unsigned repeats=9;
static _Atomic int stop_copy,copy_ready;
static _Atomic uint64_t copied;
typedef struct { void *a,*b; } copy_args;
static void *copy_worker(void *arg) {
    copy_args *p=arg;
    atomic_store(&copy_ready,1);
    while (!atomic_load(&stop_copy)) {
        memcpy(p->b,p->a,bytes);
        atomic_fetch_add(&copied,2*bytes);
        void *t=p->a;p->a=p->b;p->b=t;
    }
    return NULL;
}
static NSDictionary *row(NSString *name, double wall, double gpu, uint64_t logical, uint64_t ops,
                         uint64_t cpu_bytes, double cpu_sec) {
    return @{@"test":name,@"wall_ms":@(wall*1000),@"gpu_ms":gpu>0?@(gpu*1000):NSNull.null,
      @"logical_bytes":@(logical),@"estimated_flops":@(ops),
      @"gpu_logical_GB_s":gpu>0 && logical?@(logical/gpu/1e9):NSNull.null,
      @"gpu_estimated_GFLOP_s":gpu>0 && ops?@(ops/gpu/1e9):NSNull.null,
      @"cpu_logical_bytes":@(cpu_bytes),@"cpu_window_ms":@(cpu_sec*1000),
      @"cpu_logical_GB_s":cpu_sec>0 && cpu_bytes?@(cpu_bytes/cpu_sec/1e9):NSNull.null};
}
static id<MTLComputePipelineState> pipeline(id<MTLDevice>d,id<MTLLibrary>lib,NSString*n) {
    NSError *err=nil;
    id<MTLFunction> f=[lib newFunctionWithName:n];
    if(!f)fail(n);
    id<MTLComputePipelineState> p=[d newComputePipelineStateWithFunction:f error:&err];
    if(!p)fail(err.localizedDescription ?: n);
    return p;
}
static NSDictionary *gpu_run(id<MTLCommandQueue> q,id<MTLComputePipelineState> p,
    id<MTLBuffer>a,id<MTLBuffer>b,NSString *name,NSUInteger n,unsigned loops,
    unsigned dispatches,BOOL concurrent,copy_args *cpu) {
    pthread_t thread;
    atomic_store(&copied,0);atomic_store(&stop_copy,0);atomic_store(&copy_ready,0);
    double cpu_start=0,cpu_end=0;
    if(concurrent) {
        cpu_start=now();
        if(pthread_create(&thread,NULL,copy_worker,cpu)) fail(@"pthread_create");
        while(!atomic_load(&copy_ready)) usleep(100);
    }
    id<MTLCommandBuffer> cb=[q commandBuffer];
    id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
    if(!cb || !e) fail(@"command buffer/encoder");
    [e setComputePipelineState:p];
    [e setBytes:&loops length:sizeof(loops) atIndex:2];
    NSUInteger width=MIN((NSUInteger)256,p.maxTotalThreadsPerThreadgroup);
    for(unsigned i=0;i<dispatches;i++) {
        [e setBuffer:(i&1)?b:a offset:0 atIndex:0];
        [e setBuffer:(i&1)?a:b offset:0 atIndex:1];
        [e dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(width,1,1)];
        if(i+1<dispatches)[e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    [e endEncoding];
    double t=now();
    [cb commit];[cb waitUntilCompleted];
    double wall=now()-t;
    if(concurrent) {atomic_store(&stop_copy,1);pthread_join(thread,NULL);cpu_end=now();}
    if(cb.status!=MTLCommandBufferStatusCompleted)fail(cb.error.localizedDescription ?: @"GPU execution");
    const double gpu=cb.GPUEndTime-cb.GPUStartTime;
    return row(name,wall,gpu,2ull*n*sizeof(float)*dispatches,8ull*n*loops*dispatches,
               atomic_load(&copied),concurrent?cpu_end-cpu_start:0);
}
int main(int argc,const char *argv[]) {
 @autoreleasepool {
    if(argc>2)fail(@"usage: probe [read-only-model-path]");
    id<MTLDevice>d=MTLCreateSystemDefaultDevice();
    if(!d)fail(@"Metal unavailable");
    NSMutableArray *sets=[NSMutableArray array];
    NSMutableDictionary *boundaries=[NSMutableDictionary dictionary];
    if(@available(macOS 11.0,*)) {
        for(id<MTLCounterSet>s in d.counterSets) {
            NSMutableArray *names=[NSMutableArray array];
            for(id<MTLCounter>c in s.counters)[names addObject:c.name];
            [sets addObject:@{@"name":s.name,@"counters":names}];
        }
        boundaries[@"stage"] = @([d supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]);
        boundaries[@"dispatch"] = @([d supportsCounterSampling:MTLCounterSamplingPointAtDispatchBoundary]);
        boundaries[@"blit"] = @([d supportsCounterSampling:MTLCounterSamplingPointAtBlitBoundary]);
    }
    id<MTLCommandQueue>q=[d newCommandQueue];
    if(!q)fail(@"Metal queue unavailable");
    NSString *src=@"#include <metal_stdlib>\nusing namespace metal;\n"
      @"kernel void kn_copy(device const float*a [[buffer(0)]],device float*b [[buffer(1)]],constant uint&loops [[buffer(2)]],uint i [[thread_position_in_grid]]) {b[i]=a[i];}\n"
      @"kernel void kn_fma(device const float*a [[buffer(0)]],device float*b [[buffer(1)]],constant uint&loops [[buffer(2)]],uint i [[thread_position_in_grid]]) {float x=a[i],y=x+0.1f,z=x+0.2f,w=x+0.3f;for(uint j=0;j<loops;j++){x=fma(x,0.99999f,0.00001f);y=fma(y,0.99998f,0.00002f);z=fma(z,0.99997f,0.00003f);w=fma(w,0.99996f,0.00004f);} b[i]=(x+y+z+w)*0.25f;}\n";
    NSError *err=nil;
    MTLCompileOptions *opts=[MTLCompileOptions new];opts.fastMathEnabled=NO;
    id<MTLLibrary>lib=[d newLibraryWithSource:src options:opts error:&err];
    if(!lib)fail(err.localizedDescription ?: @"MSL compilation");
    id<MTLComputePipelineState>copy=pipeline(d,lib,@"kn_copy"),fma=pipeline(d,lib,@"kn_fma");
    id<MTLBuffer>a=[d newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer>b=[d newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    copy_args cpu={malloc(bytes),malloc(bytes)};
    if(!a || !b || !cpu.a || !cpu.b)fail(@"bounded buffer allocation");
    memset(cpu.a,1,bytes);memset(cpu.b,0,bytes);
    float *ap=a.contents,*bp=b.contents;
    for(NSUInteger i=0;i<count;i++){ap[i]=(float)(i%97)*0.01f;bp[i]=0;}
    NSMutableArray *rows=[NSMutableArray array];
    // Warm up outside measured repetitions.
    (void)gpu_run(q,copy,a,b,@"warmup",count,0,4,NO,&cpu);
    (void)gpu_run(q,fma,a,b,@"warmup",1u<<20,256,1,NO,&cpu);
    for(unsigned r=0;r<repeats;r++) @autoreleasepool {
        double t=now();
        for(unsigned j=0;j<8;j++){memcpy(cpu.b,cpu.a,bytes);void *tmp=cpu.a;cpu.a=cpu.b;cpu.b=tmp;}
        double dt=now()-t;
        [rows addObject:row(@"cpu_copy_1thread",dt,0,0,0,16ull*bytes,dt)];
        // Alternate ordering to limit drift; concurrent test is not a GPU capacity ceiling.
        for(unsigned j=0;j<2;j++) {
            BOOL concurrent=(r+j)&1;
            [rows addObject:gpu_run(q,copy,a,b,concurrent?@"gpu_copy_with_cpu":@"gpu_copy",count,0,8,concurrent,&cpu)];
            [rows addObject:gpu_run(q,fma,a,b,concurrent?@"gpu_fma_with_cpu":@"gpu_fma",1u<<20,256,1,concurrent,&cpu)];
        }
        for(unsigned j=0;j<8;j++){
            id<MTLCommandBuffer>cb=[q commandBuffer];double t0=now();
            [cb commit];[cb waitUntilCompleted];
            if(cb.status!=MTLCommandBufferStatusCompleted)fail(@"empty command buffer");
            [rows addObject:row(@"empty_submit_wait",now()-t0,0,0,0,0,0)];
        }
    }
    // Read-only, bounded logical reads from a supplied model, no cache flush or root.
    if(argc==2) {
        int fd=open(argv[1],O_RDONLY);if(fd<0)fail(@"open read-only model");
        off_t end=lseek(fd,0,SEEK_END);
        if(end<256*1024*1024)fail(@"model too small for I/O probe");
        const size_t chunk=1024*1024;
        for(unsigned r=0;r<3;r++) {
            double t=now();
            for(unsigned i=0;i<64;i++){
                off_t off=(off_t)((((uint64_t)i*7919+r*101)%((uint64_t)end/chunk))*chunk);
                ssize_t n=pread(fd,cpu.a,chunk,off);if(n!=(ssize_t)chunk)fail(@"short model pread");
            }
            double dt=now()-t;
            [rows addObject:@{@"test":@"logical_pread_1MiB", @"wall_ms":@(dt*1000),@"logical_bytes":@(64ull*chunk),@"logical_GB_s":@(64ull*chunk/dt/1e9)}];
        }
        close(fd);
    }
    free(cpu.a);free(cpu.b);
    uint64_t host_ns=mach_absolute_time();
    NSDictionary *report=@{@"schema":@"korgis.hardware.v1",@"device":d.name,
        @"physical_memory_bytes":@(NSProcessInfo.processInfo.physicalMemory),
        @"recommended_max_working_set_bytes":@(d.recommendedMaxWorkingSetSize),
        @"unified_memory":@(d.hasUnifiedMemory),@"counter_sets":sets,@"sampling_boundaries":boundaries,
        @"host_mach_absolute_time":@(host_ns),@"epoch_seconds":@(NSDate.date.timeIntervalSince1970),
        @"buffer_bytes":@(bytes),@"samples":rows,
        @"limitations":@[@"Logical copy bytes, not measured DRAM bus traffic; cache effects possible.",
          @"Synthetic FP32 FMA estimated operations, not tensor-core peak or quantized Qwen throughput.",
          @"Concurrent CPU copy includes launch/join window; no core pinning or CPU residency measurement.",
          @"Logical pread includes OS cache; no physical SSD throughput claim.",
          @"Counter names and sampling support are inventory only, no counter values sampled.",
          @"Recommended working set is a driver hint, not free memory or safe allocation budget."]};
    NSData *json=[NSJSONSerialization dataWithJSONObject:report options:NSJSONWritingPrettyPrinted|NSJSONWritingSortedKeys error:&err];
    if(!json)fail(err.localizedDescription ?: @"JSON");
    fwrite(json.bytes,1,json.length,stdout);puts("");
 } return 0;
}
