/* Wave 8, isolated ds4_metal.m insertion after existing pread counters.
 * GPU samples from existing waits only. No new waits, encoders or submissions.
 * All collection and printing by benchmark main thread. */
#include <mach/mach_time.h>
static mach_timebase_info_data_t kn_w8_gpu_tb;
#define KN_W8_MAX_CB 32768u
#define KN_W8_MARKS 17u
static int kn_w8_gpu_on;
static unsigned kn_w8_gpu_n,kn_w8_gpu_invalid,kn_w8_gpu_marks;
static struct { double a,z; } kn_w8_gpu_cb[KN_W8_MAX_CB];
static struct { unsigned step,n,invalid; double host_ms,pread_ms; uint64_t bytes; } kn_w8_gpu_markers[KN_W8_MARKS];

void kn_w8_gpu_begin(void) {
    __atomic_store_n(&kn_w8_gpu_on,getenv("DS4_KN_GPU_BLOCKS")!=NULL,__ATOMIC_RELEASE);
    if(__atomic_load_n(&kn_w8_gpu_on,__ATOMIC_ACQUIRE) && (mach_timebase_info(&kn_w8_gpu_tb)!=KERN_SUCCESS || !kn_w8_gpu_tb.denom))abort();
}
static void kn_w8_gpu_observe(id<MTLCommandBuffer> cb) {
    if(!__atomic_load_n(&kn_w8_gpu_on,__ATOMIC_ACQUIRE) || !pthread_main_np())return;
    if(cb.status!=MTLCommandBufferStatusCompleted)return;
    const double a=cb.GPUStartTime,z=cb.GPUEndTime;
    if(!(a>0 && z>=a)){kn_w8_gpu_invalid++;return;}
    if(kn_w8_gpu_n>=KN_W8_MAX_CB){fprintf(stderr,"kn-w8 GPU capacity exceeded\n");abort();}
    kn_w8_gpu_cb[kn_w8_gpu_n].a=a;
    kn_w8_gpu_cb[kn_w8_gpu_n++].z=z;
}
void kn_w8_gpu_mark(unsigned step) {
    if(!__atomic_load_n(&kn_w8_gpu_on,__ATOMIC_ACQUIRE))return;
    unsigned i=kn_w8_gpu_marks++;
    if(i>=KN_W8_MARKS || step!=i*16u)abort();
    kn_w8_gpu_markers[i].step=step;
    kn_w8_gpu_markers[i].n=kn_w8_gpu_n;
    kn_w8_gpu_markers[i].invalid=kn_w8_gpu_invalid;
    kn_w8_gpu_markers[i].host_ms=(double)mach_absolute_time()*kn_w8_gpu_tb.numer/kn_w8_gpu_tb.denom/1e6;
    kn_w8_gpu_markers[i].bytes=g_stream_expert_cache_pread_bytes;
    kn_w8_gpu_markers[i].pread_ms=g_stream_expert_cache_pread_ms;
}
void kn_w8_gpu_dump(void) {
    if(!__atomic_load_n(&kn_w8_gpu_on,__ATOMIC_ACQUIRE))return;
    __atomic_store_n(&kn_w8_gpu_on,0,__ATOMIC_RELEASE);
    for(unsigned i=0;i<kn_w8_gpu_marks;i++)
        fprintf(stderr,"kn-w8-gpu-mark %u %u %u %.9f %llu %.9f\n",
            kn_w8_gpu_markers[i].step,kn_w8_gpu_markers[i].n,kn_w8_gpu_markers[i].invalid,
            kn_w8_gpu_markers[i].host_ms,(unsigned long long)kn_w8_gpu_markers[i].bytes,
            kn_w8_gpu_markers[i].pread_ms);
    for(unsigned i=0;i<kn_w8_gpu_n;i++)
        fprintf(stderr,"kn-w8-gpu-cb %u %.9f %.9f\n",i,kn_w8_gpu_cb[i].a,kn_w8_gpu_cb[i].z);
}
