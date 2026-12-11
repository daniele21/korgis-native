/* Experimental bench-only Recount instrumentation. No private kernel controls.
 * ABI: XNU proc_info_private.h, PROC_PIDTHREADCOUNTS=34. Validated at runtime.
 * This header is copied into an isolated Wave 3B source tree, included once
 * by ds4_bench.c; ds4_metal.m registers its persistent pread worker IDs.
 */
#ifndef KN_RECOUNT_H
#define KN_RECOUNT_H
#include <dlfcn.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <unistd.h>

#define KN_R_LEVELS 3
#define KN_R_WORKERS 9
#define KN_R_THREADS (KN_R_WORKERS+1)
#define KN_R_SAMPLES 17
typedef struct { uint64_t instructions,cycles,user,system,energy; } kn_r_counts;
typedef struct { uint16_t len,reserved0; uint32_t reserved1; kn_r_counts c[KN_R_LEVELS]; } kn_r_reply;
_Static_assert(sizeof(kn_r_reply)==128,"Recount ABI size");
typedef int (*kn_r_query_fn)(int,int,uint64_t,void*,int);
static _Atomic uint64_t kn_r_ids[KN_R_THREADS];
static kn_r_query_fn kn_r_query;
static mach_timebase_info_data_t kn_r_tb;
static unsigned kn_r_workers,kn_r_n;
static int kn_r_on;
static struct {
    unsigned step;
    uint64_t start,end;
    struct { uint64_t tid,start,end; kn_r_reply counts; } t[KN_R_THREADS];
} kn_r_samples[KN_R_SAMPLES];

static void kn_r_die(const char *why) {
    fprintf(stderr,"kn-recount failure: %s\n",why);
    abort();
}
static uint64_t kn_r_tid(void) {
    uint64_t tid=0;
    if(pthread_threadid_np(pthread_self(),&tid)!=0 || !tid)kn_r_die("thread ID");
    return tid;
}
void kn_recount_register_worker(unsigned index) {
    if(index>=KN_R_WORKERS)kn_r_die("worker index");
    atomic_store_explicit(&kn_r_ids[index+1],kn_r_tid(),memory_order_release);
}
static qos_class_t kn_r_class(const char *s) {
    if(!strcmp(s,"interactive"))return QOS_CLASS_USER_INTERACTIVE;
    if(!strcmp(s,"initiated"))return QOS_CLASS_USER_INITIATED;
    if(!strcmp(s,"utility"))return QOS_CLASS_UTILITY;
    if(!strcmp(s,"background"))return QOS_CLASS_BACKGROUND;
    kn_r_die("invalid QoS");return QOS_CLASS_UNSPECIFIED;
}
static void kn_r_decode_begin(void) {
    // Change the coordinator only after prefill and worker creation.
    const char *q=getenv("DS4_KN_COORD_QOS");
    if(q && pthread_set_qos_class_self_np(kn_r_class(q),0)!=0)kn_r_die("coordinator QoS");
    qos_class_t cls=QOS_CLASS_UNSPECIFIED;int rel=0;
    if(pthread_get_qos_class_np(pthread_self(),&cls,&rel)!=0)kn_r_die("coordinator class");
    fprintf(stderr,"kn-coordinator tid=%llu qos=%u relative=%d\n",
            (unsigned long long)atomic_load(&kn_r_ids[0]),(unsigned)cls,rel);
}
static void kn_r_init(void) {
    atomic_store(&kn_r_ids[0],kn_r_tid());
    const char *count=getenv("DS4_METAL_STREAMING_EXPERT_PREAD_THREADS");
    kn_r_workers=count?(unsigned)atoi(count):9;
    if(kn_r_workers<2 || kn_r_workers>KN_R_WORKERS)kn_r_die("worker count outside experiment");
    kn_r_on=getenv("DS4_KN_RECOUNT")!=NULL;
    if(!kn_r_on)return;
    unsigned levels=0;size_t len=sizeof(levels);
    if(sysctlbyname("hw.nperflevels",&levels,&len,NULL,0)!=0 || levels!=3)kn_r_die("perf levels");
    const char *expected[]={"Super","Performance","Efficiency"};
    for(unsigned i=0;i<levels;i++){
        char key[64],name[64]={0};len=sizeof(name);
        snprintf(key,sizeof(key),"hw.perflevel%u.name",i);
        if(sysctlbyname(key,name,&len,NULL,0)!=0 || strcmp(name,expected[i]))kn_r_die("perf level order");
    }
    void *lib=dlopen("/usr/lib/libproc.dylib",RTLD_LOCAL|RTLD_LAZY);
    if(!lib)kn_r_die("libproc unavailable");
    kn_r_query=(kn_r_query_fn)dlsym(lib,"proc_pidinfo");
    if(!kn_r_query || mach_timebase_info(&kn_r_tb)!=KERN_SUCCESS || !kn_r_tb.denom)kn_r_die("Recount init");
}
static void kn_r_read(uint64_t tid,kn_r_reply *out) {
    memset(out,0,sizeof(*out));
    int n=kn_r_query(getpid(),34,tid,out,sizeof(*out));
    if(n!=(int)sizeof(*out) || out->len!=KN_R_LEVELS)kn_r_die("proc_pidinfo ABI or access");
}
static void kn_r_probe(void) {
    kn_r_reply a,b;
    uint64_t tid=kn_r_tid();
    kn_r_read(tid,&a);
    volatile uint32_t x=1;
    for(unsigned i=0;i<10000000;i++)x=x*1664525u+1013904223u;
    kn_r_read(tid,&b);
    uint64_t ticks=0;
    for(unsigned i=0;i<KN_R_LEVELS;i++){
        if(b.c[i].user<a.c[i].user || b.c[i].system<a.c[i].system)kn_r_die("nonmonotonic CPU count");
        ticks+=b.c[i].user-a.c[i].user+b.c[i].system-a.c[i].system;
    }
    if(!ticks)kn_r_die("no CPU time");
    fprintf(stderr,"KN_RECOUNT_NATIVE_PROBE=PASS\n");
}
static void kn_r_snapshot(unsigned step) {
    if(!kn_r_on)return;
    if(kn_r_n>=KN_R_SAMPLES || step!=kn_r_n*16u)kn_r_die("sample sequence");
    unsigned k=kn_r_n++;
    kn_r_samples[k].step=step;kn_r_samples[k].start=mach_absolute_time();
    for(unsigned i=0;i<=kn_r_workers;i++){
        uint64_t tid=atomic_load_explicit(&kn_r_ids[i],memory_order_acquire);
        if(!tid)kn_r_die("worker not registered before decode");
        kn_r_samples[k].t[i].tid=tid;
        kn_r_samples[k].t[i].start=mach_absolute_time();
        kn_r_read(tid,&kn_r_samples[k].t[i].counts);
        kn_r_samples[k].t[i].end=mach_absolute_time();
    }
    kn_r_samples[k].end=mach_absolute_time();
}
static void kn_r_dump(void) {
    if(!kn_r_on)return;
    fprintf(stderr,"kn-recount-meta numer=%u denom=%u workers=%u samples=%u\n",
            kn_r_tb.numer,kn_r_tb.denom,kn_r_workers,kn_r_n);
    for(unsigned k=0;k<kn_r_n;k++){
        fprintf(stderr,"kn-recount-window step=%u start=%llu end=%llu\n",kn_r_samples[k].step,
            (unsigned long long)kn_r_samples[k].start,(unsigned long long)kn_r_samples[k].end);
        for(unsigned i=0;i<=kn_r_workers;i++){
            for(unsigned l=0;l<KN_R_LEVELS;l++){
                kn_r_counts c=kn_r_samples[k].t[i].counts.c[l];
                fprintf(stderr,"kn-recount-row %u %u %llu %u %llu %llu %llu %llu %llu %llu %llu\n",
                    kn_r_samples[k].step,i,(unsigned long long)kn_r_samples[k].t[i].tid,l,
                    (unsigned long long)kn_r_samples[k].t[i].start,
                    (unsigned long long)kn_r_samples[k].t[i].end,
                    (unsigned long long)c.instructions,(unsigned long long)c.cycles,
                    (unsigned long long)c.user,(unsigned long long)c.system,(unsigned long long)c.energy);
            }
        }
    }
}
#endif
