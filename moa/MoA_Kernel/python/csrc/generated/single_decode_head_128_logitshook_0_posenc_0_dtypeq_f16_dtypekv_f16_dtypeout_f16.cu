#include <flashinfer/attention_impl.cuh>

namespace flashinfer {

template cudaError_t SingleDecodeWithKVCacheDispatched<128, LogitsPostHook::kNone, PosEncodingMode::kNone, half, half, half>(
    half* q, half* k, half* v, half* o,
    half* tmp, uint32_t num_qo_heads, uint32_t num_kv_heads, uint32_t seq_len,
    QKVLayout kv_layout, int32_t window_left, float logits_soft_cap, float sm_scale, float rope_scale,
    float rope_theta, cudaStream_t stream);

}
    