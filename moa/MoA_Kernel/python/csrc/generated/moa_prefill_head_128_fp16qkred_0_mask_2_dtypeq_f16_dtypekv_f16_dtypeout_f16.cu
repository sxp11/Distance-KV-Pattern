#include <flashinfer/attention_impl.cuh>

namespace flashinfer {

template cudaError_t PrefillMoADispatched<128, 0, MaskMode::kCustom, half, half, half>(
    half* q, half* k, half* v, long* num_global_blocks, long* num_band_blocks, long* left_padding_lengths,
    uint8_t* custom_mask, half* o,
    uint32_t num_qo_heads, uint32_t num_kv_heads, uint32_t qo_len, uint32_t kv_len, uint32_t bz,
    uint32_t q_stride_bz, uint32_t q_stride_n, uint32_t q_stride_h, uint32_t kv_stride_bz, uint32_t kv_stride_n, uint32_t kv_stride_h, int32_t window_left,
    float sm_scale, cudaStream_t stream);

}
    