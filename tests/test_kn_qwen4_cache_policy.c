#include "../kn_qwen4_cache_policy.h"
#include <assert.h>
#include <stdio.h>
typedef struct { int low, high; bool reject_low, reject_high; } fixture;
static bool resize(void *owner, bool initial) {
    fixture *f = owner;
    if (initial) { f->low++; return !f->reject_low; }
    f->high++; return !f->reject_high;
}
int main(void) {
    fixture f = {0};
    kn_qwen4_cache_state s = KN_QWEN4_CACHE_OFF;
    assert(kn_qwen4_cache_begin(&s, resize, &f));
    assert(kn_qwen4_cache_decoded(&s, resize, &f));
    assert(f.low == 0 && f.high == 0);
    s = KN_QWEN4_CACHE_PENDING;
    assert(kn_qwen4_cache_begin(&s, resize, &f) && s == KN_QWEN4_CACHE_LOW);
    assert(kn_qwen4_cache_begin(&s, resize, &f) && f.low == 1 && f.high == 0);
    assert(kn_qwen4_cache_decoded(&s, resize, &f) && s == KN_QWEN4_CACHE_HIGH);
    for (int i = 0; i < 100; ++i) {
        assert(kn_qwen4_cache_begin(&s, resize, &f));
        assert(kn_qwen4_cache_decoded(&s, resize, &f));
    }
    assert(f.low == 1 && f.high == 1);
    f = (fixture){.reject_low=true}; s = KN_QWEN4_CACHE_PENDING;
    assert(!kn_qwen4_cache_begin(&s, resize, &f));
    assert(!kn_qwen4_cache_begin(&s, resize, &f));
    assert(!kn_qwen4_cache_decoded(&s, resize, &f));
    assert(s == KN_QWEN4_CACHE_FAILED && f.low == 1 && f.high == 0);
    f = (fixture){.reject_high=true}; s = KN_QWEN4_CACHE_PENDING;
    assert(kn_qwen4_cache_begin(&s, resize, &f));
    assert(!kn_qwen4_cache_decoded(&s, resize, &f));
    assert(!kn_qwen4_cache_begin(&s, resize, &f));
    assert(!kn_qwen4_cache_decoded(&s, resize, &f));
    assert(s == KN_QWEN4_CACHE_FAILED && f.low == 1 && f.high == 1);
    s = KN_QWEN4_CACHE_PENDING; f = (fixture){0};
    assert(!kn_qwen4_cache_decoded(&s, resize, &f) && s == KN_QWEN4_CACHE_FAILED);
    puts("KN_QWEN4_CACHE_POLICY_TEST=PASS");
    return 0;
}
