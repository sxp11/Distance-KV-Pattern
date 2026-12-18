#include <flashinfer/attention_impl.cuh>

namespace flashinfer {

constexpr PageStorage page_storage = PageStorage::kIndices;

template cudaError_t BatchDecodeWithPagedKVCacheDispatched<128, page_storage, LogitsPostHook::kNone, PosEncodingMode::kNone, half, __nv_fp8_e5m2, half, int32_t>(
    half* q, int32_t* q_offset,
    paged_kv_t<page_storage, __nv_fp8_e5m2, int32_t> paged_kv,
    kv_partition_info_t<int32_t> kv_partition_info,
    half* o, half* tmp_v, float* tmp_s, float* lse,
    bool* block_valid_mask, uint32_t padded_batch_size, uint32_t num_qo_heads,
    int32_t window_left, float logits_soft_cap, float sm_scale, float rope_scale,
    float rope_theta, cudaStream_t stream);

}
    