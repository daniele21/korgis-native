"""P0-5 isolated source instrumentation. Off by default; no timed GPU waits."""

CORE=r'''
static _Thread_local uint32_t kn_p05_pos=UINT32_MAX,kn_p05_layer=UINT32_MAX;
static _Thread_local const char *kn_p05_stage="unattributed";
static void kn_p05_set(uint32_t pos,uint32_t layer,const char *stage){
    kn_p05_pos=pos;kn_p05_layer=layer;kn_p05_stage=stage;
}
static void kn_p05_sub(const char *stage){kn_p05_stage=stage;}
void kn_p05_producer(uint32_t *pos,uint32_t *layer,const char **stage){
    *pos=kn_p05_pos;*layer=kn_p05_layer;*stage=kn_p05_stage;
}
'''
METAL=r'''
extern void kn_p05_producer(uint32_t *,uint32_t *,const char **);
static void kn_p05_tag(ds4_timeline_rec *rec){
    uint32_t pos,layer;const char *stage;
    kn_p05_producer(&pos,&layer,&stage);
    if(!rec->n_dispatch){
        rec->pos=pos;rec->layer=layer;rec->stage=stage;
    }else if(rec->pos!=pos || rec->layer!=layer || strcmp(rec->stage,stage)){
        rec->stage="mixed";
        if(rec->pos!=pos)rec->pos=UINT32_MAX;
        if(rec->layer!=layer)rec->layer=UINT32_MAX;
    }
}
static unsigned kn_p05_active,kn_p05_attached,kn_p05_resolved;
void kn_p05_begin(void){
    if(g_timeline_enabled)__atomic_store_n(&kn_p05_active,1u,__ATOMIC_RELEASE);
}
/* Callback drain after measured decode, not a GPU synchronization in graph. */
void kn_p05_finish(void){
    if(!g_timeline_enabled)return;
    __atomic_store_n(&kn_p05_active,0u,__ATOMIC_RELEASE);
    for(unsigned i=0;i<5000 && __atomic_load_n(&kn_p05_resolved,__ATOMIC_ACQUIRE)!=kn_p05_attached;i++)usleep(1000);
    pthread_mutex_lock(&g_timeline_mutex);
    fprintf(g_timeline_file,"# P05 end %u %u\n",kn_p05_attached,
        __atomic_load_n(&kn_p05_resolved,__ATOMIC_ACQUIRE));
    fflush(g_timeline_file);
    pthread_mutex_unlock(&g_timeline_mutex);
    g_timeline_batch=nil;
}
'''

def once(s,a,z):
    if s.count(a)!=1:raise RuntimeError("P05 anchor: "+a[:100])
    return s.replace(a,z)

def patch_core(s):
    anchor="static bool qwen4_graph_linear("
    s=once(s,anchor,CORE+"\n"+anchor)
    i=s.index(anchor);j=s.index("/* Internal dense and sparse ranges",i)
    q=s[i:j]
    for a,z in (
        ("    bool paired = false;","    kn_p05_sub(\"gdn_qkv_z\");\n    bool paired = false;"),
        ("    bool ok;\n    if (qwen4_graph_fused(g, T))","    kn_p05_sub(\"gdn_front\");\n    bool ok;\n    if (qwen4_graph_fused(g, T))"),
        ("        ok = ds4_gpu_qwen4_gdn_scan_tensor","        kn_p05_sub(\"gdn_scan\");\n        ok = ds4_gpu_qwen4_gdn_scan_tensor"),
        ("        ok = ds4_gpu_qwen4_gdn_out_tensor","        kn_p05_sub(\"gdn_out_norm\");\n        ok = ds4_gpu_qwen4_gdn_out_tensor"),
        ("    if (ok) ok = qwen4_gemv(g->blk, m, l->lin_out","    kn_p05_sub(\"gdn_out_projection\");\n    if (ok) ok = qwen4_gemv(g->blk, m, l->lin_out"),
    ):q=once(q,a,z)
    s=s[:i]+q+s[j:]
    i=s.index("static bool qwen4_graph_forward_tokens_impl(")
    j=s.index("static bool qwen4_graph_forward_tokens(",i)
    q=s[i:j]
    a="    const uint32_t pos0 = g->pos;"
    q=once(q,a,a+'\n    kn_p05_set(pos0,UINT32_MAX,"input");')
    a="        const ds4_layer_weights *l = &w->layer[il];"
    q=once(q,a,a+'\n        kn_p05_set(pos0,il,"ple");')
    for idx,tag in (("0",'"hc_attention"'),("1",'ds4_qwen4_layer_is_linear(il)?"gdn":"attention"'),
                    ("ds4_qwen4_layer_is_linear(il) ? 2 : 3",'"hc_ffn"'),("4",'"moe"'),("5",'"layer_flush"')):
        a="        QWEN4_PROF("+idx+");"
        q=once(q,a,a+"\n        kn_p05_set(pos0,il,"+tag+");")
    a="            /* GDN and full attention both project"
    q=once(q,a,'            kn_p05_sub(ds4_qwen4_layer_is_linear(il)?"gdn_post":"attention_post");\n'+a)
    a="    if (ok && logits_out && all_rows) {"
    q=once(q,a,'    kn_p05_set(pos0,UINT32_MAX,"output");\n'+a)
    a="    if (!ds4_gpu_end_commands()) ok = false;"
    q=once(q,a,'    kn_p05_sub("output_drain");\n'+a)
    a="    if (ok && logits_out) {\n        const uint64_t rows"
    q=once(q,a,'    kn_p05_sub("logits_read");\n'+a)
    a="    return ok;\n}"
    q=once(q,a,'    kn_p05_set(UINT32_MAX,UINT32_MAX,"unattributed");\n'+a)
    return s[:i]+q+s[j:]

def patch_metal(s):
    a="    uintptr_t caller;\n    uint32_t n_dispatch;"
    s=once(s,a,"    uintptr_t caller,encoder;\n    uint32_t pos,layer;\n    const char *stage;\n    uint32_t n_dispatch;")
    a="static BOOL g_timeline_encoder_hooked;"
    s=once(s,a,a+"\n"+METAL)
    s=once(s,"static ds4_timeline_rec *ds4_gpu_timeline_current_rec(void) {",
                     "static ds4_timeline_rec *ds4_gpu_timeline_current_rec(id encoder) {\n    if(!pthread_main_np())return NULL;")
    s=once(s,"    return &b->recs[b->count - 1];",
                     "    ds4_timeline_rec *rec=&b->recs[b->count-1];\n    return rec->encoder==(uintptr_t)encoder?rec:NULL;")
    a="ds4_gpu_timeline_current_rec();"
    if s.count(a)!=3:raise RuntimeError("timeline hook count changed")
    s=s.replace(a,"ds4_gpu_timeline_current_rec(self);")
    a="    rec->n_dispatch++;"
    if s.count(a)!=2:raise RuntimeError("timeline dispatch count changed")
    s=s.replace(a,"    kn_p05_tag(rec);\n"+a)
    a="    rec->caller = caller;"
    s=once(s,a,a+"\n    rec->encoder=(uintptr_t)enc;\n    rec->pos=rec->layer=UINT32_MAX;rec->stage=\"unattributed\";")
    a="    rec->n_dispatch = n_ops;"
    s=once(s,a,"    kn_p05_tag(rec);\n"+a)
    a="        if (end) prev_end = end;"
    s=once(s,a,r'''        fprintf(g_timeline_file,"S %llu %u %u %u %s\n",(unsigned long long)b->seq,i,
            r->pos,r->layer,r->stage?r->stage:"unattributed");
'''+a)
    # Scope the completion hook to resolve, not other mutex users.
    i=s.index("static void ds4_gpu_timeline_resolve(")
    j=s.index("/* Attach to a freshly created batch",i)
    q=s[i:j]
    a="    pthread_mutex_unlock(&g_timeline_mutex);\n}"
    q=once(q,a,"    pthread_mutex_unlock(&g_timeline_mutex);\n    __atomic_fetch_add(&kn_p05_resolved,1u,__ATOMIC_RELEASE);\n}")
    s=s[:i]+q+s[j:]
    a="    if (!g_timeline_enabled || !cb) return;"
    s=once(s,a,a+"\n    if(!__atomic_load_n(&kn_p05_active,__ATOMIC_ACQUIRE)){g_timeline_batch=nil;return;}\n    kn_p05_attached++;")
    return s

def modify(source):
    core=source/"ds4.c";metal=source/"ds4_metal.m";bench=source/"ds4_bench.c"
    core.write_text(patch_core(core.read_text()))
    metal.write_text(patch_metal(metal.read_text()))
    s=bench.read_text()
    a="extern void kn_w8_gpu_begin(void),kn_w8_gpu_mark(unsigned),kn_w8_gpu_dump(void);"
    s=once(s,a,a+"\nextern void kn_p05_begin(void),kn_p05_finish(void);")
    s=once(s,"kn_w8_gpu_begin();kn_w8_gpu_mark(0);","kn_p05_begin();kn_w8_gpu_begin();kn_w8_gpu_mark(0);")
    s=once(s,"kn_r_dump();kn_w8_gpu_dump();kn_w8_pool_dump();","kn_r_dump();kn_w8_gpu_dump();kn_w8_pool_dump();kn_p05_finish();")
    bench.write_text(s)
