#include <flashinfer/attention_impl.cuh>

namespace flashinfer {

template cudaError_t SinglePrefillWithKVCacheDispatched<128, LogitsPostHook::kNone, PosEncodingMode::kNone, 1, MaskMode::kCausal, half, half, half>(
    half* q, half* k, half* v, uint8_t* custom_mask, half* o,
    half* tmp, float* lse, uint32_t num_qo_heads, uint32_t num_kv_heads, uint32_t qo_len, uint32_t kv_len,
    uint32_t q_stride_n, uint32_t q_stride_h, uint32_t kv_stride_n, uint32_t kv_stride_h, int32_t window_left,
    float logits_soft_cap, float sm_scale, float rope_scale, float rope_theta, cudaStream_t stream);

}
    