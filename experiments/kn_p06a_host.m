#include "kn_p06a_host.inc"

int main(int argc,const char **argv){@autoreleasepool{
    if(argc!=4)die("usage: host SOURCE MODEL MANIFEST");
    FILE*f=fopen(argv[3],"r");if(!f)die("manifest");
    unsigned K,N,typ,rb,count;
    if(fscanf(f,"%u %u %u %u %u",&K,&N,&typ,&rb,&count)!=5||
       !K||!N||!rb||!count||count>40||K%128||N<16)die("manifest dimensions");
    const size_t bytes=(size_t)rb*N;
    if(bytes%16||bytes>2147483648ull/count)die("allocation cap");
    if((typ==30||typ==1)?rb!=K*2u:typ==0?rb!=K*4u:typ==12?(K%256||rb!=(K/256)*144u):1)die("row bytes");
    args_t a={.T=1,.K=K,.nout=1,.rows={N},.types={typ},.rb={rb}};
    id<MTLDevice>d=MTLCreateSystemDefaultDevice();
    if(!d||![d.name isEqualToString:@"Apple M6"])die("M6 required");
    id<MTLCommandQueue>q=[d newCommandQueue];if(!q)die("queue");
    NSError*error=nil;
    NSString*src=[NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&error];
    if(!src)die("read shader");
    MTLCompileOptions*opt=[MTLCompileOptions new];opt.fastMathEnabled=YES;
    id<MTLLibrary>lib=[d newLibraryWithSource:src options:opt error:&error];
    if(!lib){fprintf(stderr,"%s\n",error.localizedDescription.UTF8String);die("Metal compile");}
    id<MTLComputePipelineState>pipe[2];
    const char*names[]={"kernel_qwen4_multi_gemv","kn_p06a_read"};
    for(unsigned i=0;i<2;i++){
        id<MTLFunction>fn=[lib newFunctionWithName:@(names[i])];
        pipe[i]=fn?[d newComputePipelineStateWithFunction:fn error:&error]:nil;
        if(!pipe[i]||pipe[i].threadExecutionWidth!=32||pipe[i].maxTotalThreadsPerThreadgroup<(i?256:128))die("pipeline geometry");
        printf("PIPE %u %lu %lu %lu\n",i,(unsigned long)pipe[i].threadExecutionWidth,
            (unsigned long)pipe[i].maxTotalThreadsPerThreadgroup,(unsigned long)pipe[i].staticThreadgroupMemoryLength);
    }
    id<MTLBuffer>x=buf(d,K*4),ref=buf(d,(size_t)N*4),out=buf(d,(size_t)N*4),sink=buf(d,read_groups(bytes)*8*4);
    float*xp=x.contents;uint32_t seed=0x51673u;
    for(unsigned k=0;k<K;k++){seed=seed*1664525u+1013904223u;xp[k]=(float)((int32_t)(seed>>16)-32768)/32768.0f;}
    NSMutableArray<id<MTLBuffer>>*weights=[NSMutableArray array];
    int fd=open(argv[2],O_RDONLY);if(fd<0)die("model open");
    for(unsigned i=0;i<count;i++){@autoreleasepool{
        unsigned long long offset;
        if(fscanf(f,"%llu",&offset)!=1)die("manifest offset");
        id<MTLBuffer>w=buf(d,bytes);double t=now();
        read_slice(fd,w.contents,bytes,offset);
        printf("LOAD %u %.9f\n",i,now()-t);fflush(stdout);
        parity(q,pipe[0],pipe[1],a,x,w,ref,out,sink);
        printf("CHECK %u PASS\n",i);fflush(stdout);
        [weights addObject:w];
    }}
    fclose(f);close(fd);
    unsigned repeat=count==1?8:((count+3)/4)*4;
    unsigned rots[]={1,1,count>=4?4:count,count},reps[]={1,repeat,repeat,repeat};
    for(unsigned ci=0;ci<4;ci++){
        unsigned rot=rots[ci],nr=reps[ci];
        if(ci>=2&&rot==1)continue;
        if(ci==3&&rot==rots[2])continue;
        for(unsigned round=0;round<4;round++){
            unsigned first=(round==0||round==3)?0:1;
            for(unsigned order=0;order<2;order++){
                unsigned arm=first^order;double host;
                id<MTLBuffer>dst=arm?sink:out;
                // Both arms get the same explicit warmup rotation before each sample.
                measure(q,pipe[arm],a,arm,x,weights,dst,rot,rot,round%rot,&host);
                double gpu=measure(q,pipe[arm],a,arm,x,weights,dst,rot,nr,round%rot,&host);
                printf("RUN %u %u %u %u %u %.9f %.9f\n",rot,nr,round,arm,order,gpu,host);
                fflush(stdout);
            }
        }
    }
    puts("PASS");fflush(stdout);return 0;
}}
