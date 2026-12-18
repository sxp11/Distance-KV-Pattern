#include <flashinfer/attention_impl.cuh>

namespace flashinfer {

template cudaError_t SingleDecodeWithKVCacheDispatchedMoA<128, half, half, half>(
    half* q, half* k, half* v, half* o,
    uint32_t batch_size, uint32_t num_heads,
    uint32_t q_stride_bz, uint32_t q_stride_h,
    uint32_t kv_stride_bz, uint32_t kv_stride_n,
    uint32_t o_stride_bz, uint32_t o_stride_h,
    long* Start, long* Length,
    float sm_scale,
    cudaStream_t stream);

}
    