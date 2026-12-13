#ifndef KN_QWEN4_CACHE_POLICY_H
#define KN_QWEN4_CACHE_POLICY_H
#include <stdbool.h>
/* Engine lifetime, not request lifetime. Serialized single-session owner.
 * This policy never shrinks a populated cache. */
typedef enum {
    KN_QWEN4_CACHE_OFF = 0, KN_QWEN4_CACHE_PENDING, KN_QWEN4_CACHE_LOW,
    KN_QWEN4_CACHE_HIGH, KN_QWEN4_CACHE_FAILED
} kn_qwen4_cache_state;
typedef bool (*kn_qwen4_cache_resize_fn)(void *owner, bool initial);
static inline bool kn_qwen4_cache_begin(kn_qwen4_cache_state *state,
                                       kn_qwen4_cache_resize_fn resize, void *owner) {
    if (*state == KN_QWEN4_CACHE_PENDING)
        *state = resize(owner, true) ? KN_QWEN4_CACHE_LOW : KN_QWEN4_CACHE_FAILED;
    return *state != KN_QWEN4_CACHE_FAILED;
}
static inline bool kn_qwen4_cache_decoded(kn_qwen4_cache_state *state,
                                         kn_qwen4_cache_resize_fn resize, void *owner) {
    if (*state == KN_QWEN4_CACHE_LOW)
        *state = resize(owner, false) ? KN_QWEN4_CACHE_HIGH : KN_QWEN4_CACHE_FAILED;
    else if (*state == KN_QWEN4_CACHE_PENDING)
        *state = KN_QWEN4_CACHE_FAILED;
    return *state != KN_QWEN4_CACHE_FAILED;
}
#endif
