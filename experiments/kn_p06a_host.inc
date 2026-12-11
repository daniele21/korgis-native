/* Standalone host: exact pinned GEMV export, read-only reference, real GGUF slices. */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>

typedef struct {uint32_t T,K,nout,pad,rows[4],types[4],rb[4];} args_t;
_Static_assert(sizeof(args_t)==64,"GEMV ABI");
static void die(const char *s){fprintf(stderr,"FAIL: %s\n",s);exit(1);}
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static id<MTLBuffer> buf(id<MTLDevice>d,size_t n){
    if(n>d.maxBufferLength)die("maxBufferLength");
    id<MTLBuffer>b=[d newBufferWithLength:n options:MTLResourceStorageModeShared];
    if(!b)die("allocation");return b;
}
static void read_slice(int fd,void *dst,size_t bytes,uint64_t offset){
    char *p=dst;
    while(bytes){
        size_t chunk=bytes>8*1024*1024?8*1024*1024:bytes;
        ssize_t got=pread(fd,p,chunk,(off_t)offset);
        if(got<0&&errno==EINTR)continue;
        if(got<=0)die("GGUF pread");
        p+=got;bytes-=got;offset+=got;
    }
}
static float halfval(const void *p){__fp16 v;memcpy(&v,p,2);return (float)v;}
static float value(const uint8_t *row,unsigned k,unsigned type){
    if(type==30){uint16_t v;memcpy(&v,row+2*k,2);uint32_t u=(uint32_t)v<<16;float f;memcpy(&f,&u,4);return f;}
    if(type==1)return halfval(row+2*k);
    if(type==0){float f;memcpy(&f,row+4*k,4);return f;}
    if(type==12){
        const uint8_t*b=row+(k/256)*144;unsigned g=(k%256)/32,l=k%32;
        const uint8_t*s=b+4;unsigned sc,m;
        if(g<4){sc=s[g]&63;m=s[g+4]&63;}
        else{sc=(s[g+4]&15)|((s[g-4]&192)>>2);m=(s[g+4]>>4)|((s[g]&192)>>2);}
        unsigned q=(b[16+(g/2)*32+l]>>((g&1)*4))&15;
        return halfval(b)*sc*q-halfval(b+2)*m;
    }
    die("unsupported type");return 0;
}
static unsigned read_groups(size_t bytes){return (unsigned)((bytes/16+2047)/2048);}
static double measure(id<MTLCommandQueue>q,id<MTLComputePipelineState>p,args_t a,int arm,
                      id<MTLBuffer>x,NSArray<id<MTLBuffer>>*weights,id<MTLBuffer>out,
                      unsigned rot,unsigned repeats,unsigned offset,double *host){
    @autoreleasepool{
        size_t bytes=(size_t)a.rows[0]*a.rb[0];
        double t=now();
        id<MTLCommandBuffer>cb=[q commandBuffer];if(!cb)die("CB");
        id<MTLComputeCommandEncoder>e=[cb computeCommandEncoder];if(!e)die("encoder");
        [e setComputePipelineState:p];
        for(unsigned j=0;j<repeats;j++){
            id<MTLBuffer>w=weights[(offset+j)%rot];
            if(arm==0){
                [e setBytes:&a length:sizeof(a) atIndex:0];[e setBuffer:x offset:0 atIndex:1];
                for(unsigned i=2;i<=5;i++)[e setBuffer:w offset:0 atIndex:i];
                for(unsigned i=6;i<=9;i++)[e setBuffer:out offset:0 atIndex:i];
                [e dispatchThreadgroups:MTLSizeMake((a.rows[0]+7)/8,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            }else{
                uint32_t vectors=(uint32_t)(bytes/16);
                [e setBytes:&vectors length:sizeof(vectors) atIndex:0];
                [e setBuffer:w offset:0 atIndex:1];[e setBuffer:out offset:0 atIndex:2];
                [e dispatchThreadgroups:MTLSizeMake(read_groups(bytes),1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            }
        }
        [e endEncoding];[cb commit];[cb waitUntilCompleted];
        *host=(now()-t)*1e6/repeats;
        if(cb.status!=MTLCommandBufferStatusCompleted){
            fprintf(stderr,"%s\n",cb.error.localizedDescription.UTF8String);die("GPU execution");
        }
        double dt=cb.GPUEndTime-cb.GPUStartTime;
        if(!(dt>0)||!isfinite(dt))die("GPU timestamp");
        return dt*1e6/repeats;
    }
}
static void parity(id<MTLCommandQueue>q,id<MTLComputePipelineState>gemv,id<MTLComputePipelineState>read,
                   args_t a,id<MTLBuffer>x,id<MTLBuffer>w,id<MTLBuffer>ref,id<MTLBuffer>out,id<MTLBuffer>sink){
    NSArray*one=@[w];double host;
    measure(q,gemv,a,0,x,one,ref,1,1,0,&host);
    measure(q,gemv,a,0,x,one,out,1,1,0,&host);
    if(memcmp(ref.contents,out.contents,(size_t)a.rows[0]*4))die("nonrepeatable GEMV");
    const float *xp=x.contents,*rp=ref.contents;const uint8_t *wp=w.contents;
    for(unsigned j=0;j<16;j++){
        unsigned r=(unsigned)((uint64_t)j*(a.rows[0]-1)/15);
        double sum=0,absum=0;
        for(unsigned k=0;k<a.K;k++){
            double v=(double)value(wp+(size_t)r*a.rb[0],k,a.types[0])*xp[k];sum+=v;absum+=fabs(v);
        }
        if(!isfinite(rp[r])||fabs(rp[r]-sum)>0.00002*(1+absum))die("CPU dot mismatch");
    }
    const size_t bytes=(size_t)a.rows[0]*a.rb[0];
    const uint32_t *words=w.contents;uint32_t expected=0,actual=0;
    for(size_t i=0;i<bytes/4;i++)expected+=words[i];
    memset(sink.contents,0xA5,read_groups(bytes)*8*4);
    measure(q,read,a,1,x,one,sink,1,1,0,&host);
    const uint32_t *sp=sink.contents;
    for(unsigned i=0;i<read_groups(bytes)*8;i++)actual+=sp[i];
    if(expected!=actual)die("read checksum mismatch");
}
