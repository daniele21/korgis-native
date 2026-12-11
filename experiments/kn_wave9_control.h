/* Wave 9 bench-only controller. Include in ds4_bench.c after kn_recount.h.
 * One intervention at most. No artificial load, no affinity or global QoS.
 * Decision uses the same Recount snapshot deltas for sham and candidate. */
#ifndef KN_WAVE9_CONTROL_H
#define KN_WAVE9_CONTROL_H
extern int kn_w9_pool_set(unsigned cap);
static unsigned kn_w9_target,kn_w9_force,kn_w9_total;
static unsigned kn_w9_streak,kn_w9_event_step,kn_w9_event_reason,kn_w9_event_ok;
static double kn_w9_event_tps,kn_w9_event_eff;
static unsigned kn_w9_uint(const char *key){
    const char *s=getenv(key);
    if(!s)return 0;
    char *end=NULL;unsigned long v=strtoul(s,&end,10);
    if(end==s||*end||v>1024ul)kn_r_die("invalid Wave 9 option");
    return (unsigned)v;
}
static void kn_w9_init(unsigned total){
    kn_w9_total=total;
    kn_w9_target=kn_w9_uint("DS4_KN_RECOVERY_TARGET");
    kn_w9_force=kn_w9_uint("DS4_KN_RECOVERY_FORCE_STEP");
    if(!kn_w9_target && !kn_w9_force)return;
    if(!kn_r_on || kn_r_workers!=9 ||
       (kn_w9_target!=4 && kn_w9_target!=6 && kn_w9_target!=9) ||
       (kn_w9_force && (kn_w9_force!=16 || total!=64)) ||
       (!kn_w9_force && total!=1024))
        kn_r_die("unsupported Wave 9 recovery shape");
}
static void kn_w9_after_snapshot(unsigned step){
    if(!kn_w9_target || kn_w9_event_step || !step)return;
    if(kn_r_n<2 || kn_r_samples[kn_r_n-1].step!=step)kn_r_die("recovery sample");
    unsigned i=kn_r_n-1;
    const kn_r_reply *a=&kn_r_samples[i-1].t[0].counts;
    const kn_r_reply *z=&kn_r_samples[i].t[0].counts;
    uint64_t ticks[3];
    for(unsigned l=0;l<3;l++){
        if(z->c[l].user<a->c[l].user || z->c[l].system<a->c[l].system)
            kn_r_die("recovery counter regression");
        ticks[l]=z->c[l].user-a->c[l].user+z->c[l].system-a->c[l].system;
    }
    const double cpu=(double)ticks[0]+ticks[1]+ticks[2];
    const double wall=(kn_r_samples[i].end-kn_r_samples[i-1].end)*
        ((double)kn_r_tb.numer/kn_r_tb.denom/1e9);
    if(!(wall>0))kn_r_die("recovery wall");
    const double eff=cpu>0?ticks[2]/cpu:0.,tps=16./wall;
    // Ignore the first block (cache growth); require two consecutive slow
    // blocks with high coordinator E-share and >=64 tokens of follow-up.
    if(step>16 && tps<15. && eff>=.8)kn_w9_streak++;
    else kn_w9_streak=0;
    const int forced=kn_w9_force && step==kn_w9_force;
    const int natural=!kn_w9_force && kn_w9_streak>=2 && step+64<=kn_w9_total;
    if(!forced && !natural)return;
    kn_w9_event_step=step;kn_w9_event_reason=forced?2:1;
    kn_w9_event_tps=tps;kn_w9_event_eff=eff;
    kn_w9_event_ok=kn_w9_pool_set(kn_w9_target);
}
static void kn_w9_dump(void){
    if(kn_w9_target)
        fprintf(stderr,"kn-w9-recovery target=%u step=%u reason=%u ok=%u tps=%.9f eff=%.9f\n",
            kn_w9_target,kn_w9_event_step,kn_w9_event_reason,kn_w9_event_ok,
            kn_w9_event_tps,kn_w9_event_eff);
}
#endif
