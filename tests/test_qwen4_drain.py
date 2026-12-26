"""Model-free KN-19 checks. Exercise the Metal host control flow with C spies."""
from pathlib import Path
import subprocess
import tempfile
import unittest

SOURCE = (Path(__file__).resolve().parents[1] / "ds4_metal.m").read_text()


def section(first, after):
    start = SOURCE.index(first)
    return SOURCE[start:SOURCE.index(after, start)]


class Drain(unittest.TestCase):
    def test_completion_and_dispatch(self):
        # Compile the actual decision and completion order. Substitute the
        # ObjC calls and omit the existing optional Metal diagnostic prints.
        finish = section("typedef int (*kn_drain_prepare_fn)", "static int ds4_gpu_finish_command_buffer(")
        finish = finish.replace("id<MTLCommandBuffer>", "int").replace("[cb commit];","mark('C');")
        debug = '    if (getenv("DS4_METAL_CB_TIMES"))'
        finish = (finish[:finish.index(debug)] +
                  finish[finish.index("    ds4_gpu_stream_expert_cache_note_owned_completed();"):finish.rindex(debug)] +
                  finish[finish.index("    [g_transient_buffers removeAllObjects];"):])
        finish = finish.replace("[g_transient_buffers removeAllObjects];", "mark('T');")
        dispatch = section("static int kn_drain_control(", "static int qwen4_stream_mid_before_read(")
        fixture = r'''
#include <assert.h>
#include <stdbool.h>
#include <string.h>
static char trace[64];
static int count, enabled, layer_cost, fail_setup, fail_pending, fail_owned;
static struct { unsigned eligible; double wait_ms; } g_kn_drain;
typedef struct { void *lists; unsigned n_tokens; } qwen4_stream_mid_overlap;
static void mark(char c) { trace[count++] = c; trace[count] = 0; }
static double ds4_gpu_now_ms(void) { return 1; }
static bool kn_drain_enabled(void) { return enabled; }
static bool kn_layer_cost_enabled(void) { return layer_cost; }
static int ds4_gpu_synchronize(void) { mark('S'); return 1; }
static int kn_prepare_empty_tables(void *ctx) { assert(ctx); mark('A'); return !fail_setup; }
static int ds4_gpu_wait_pending_command_buffers(const char *label) { mark('P'); return !fail_pending; }
static int ds4_gpu_wait_command_buffer(int cb,const char *label) { mark('W'); return !fail_owned; }
static void ds4_gpu_invalidate_zero_prefix_prefill_block_maps(void) { mark('I'); }
static void ds4_gpu_stream_expert_cache_note_owned_completed(void) { mark('D'); }
static void ds4_gpu_model_buffer_cache_maybe_evict(const char *label) { mark('E'); }
''' + finish + '''
static int ds4_gpu_end_with_prepare(kn_drain_prepare_fn prepare,void *ctx) {
    return ds4_gpu_finish_with_prepare(1,1,"test",prepare,ctx);
}
''' + dispatch + '''
static void run(int batch,int work,int mm,unsigned tokens,int expected,const char *events) {
    qwen4_stream_mid_overlap p = {mm ? (void*)trace : NULL, tokens};
    count = 0;
    assert(kn_qwen4_entry_drain(&p,batch,work)==expected);
    assert(strcmp(trace,events)==0);
}
int main(void) {
    run(1,1,0,1,1,"S");
    layer_cost=1;
    run(1,1,0,2,1,"CPWDTE");
    enabled=1;
    run(0,1,0,1,1,"S");
    run(1,0,0,2,1,"S");
    run(1,1,1,2,1,"S");
    run(1,1,0,4,1,"S");
    for (unsigned t=1;t<=3;t++) run(1,1,0,t,1,"CAPWDTE");
    fail_setup=1;
    run(1,1,0,1,0,"CAPWDTE");
    fail_setup=0; fail_pending=1;
    run(1,1,0,2,0,"CAPWDTE");
    fail_pending=0; fail_owned=1;
    run(1,1,0,3,0,"CAPWIDTE");
    return 0;
}'''
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td)/"test"
            subprocess.run(["cc","-std=c11","-x","c","-","-o",str(exe)],
                           input=fixture,text=True,check=True)
            subprocess.run([str(exe)],check=True)

    def test_drain_boundaries(self):
        prepare = section("static int kn_prepare_empty_tables(", "static int kn_drain_control(")
        self.assertEqual(prepare.count("newBufferWithLength:"),3)
        self.assertEqual(prepare.count("memset("),3)
        for word in ("selected", "cache", "stream.entries", "p->ids", "g_transient_buffers"):
            self.assertNotIn(word,prepare)
        body = section("int ds4_gpu_qwen4_moe_stream_tensor(", "int ds4_gpu_qwen4_matmul_q8_0_weights_tensor(")
        wait = body.index("kn_qwen4_entry_drain(")
        end = body.index("if (!ok) goto done;",wait)
        for item in ("ds4_gpu_tensor_read(selected", "ds4_gpu_stream_expert_pending_load_clear()",
                     "ds4_gpu_stream_expert_cache_note_token("):
            self.assertLess(end,body.index(item))
        snapshot = section("static int qwen4_stream_mid_before_read(", "static int qwen4_stream_missing_gate_up_ready(")
        for key in ("gate", "up", "down"):
            self.assertIn(f"snapshot.{key} = p->empty_{key};", snapshot)
            self.assertIn(f"[g_transient_buffers addObject:snapshot.{key}]", snapshot)


if __name__ == "__main__":
    unittest.main()
