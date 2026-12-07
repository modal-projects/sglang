/// Indexer node-2 prepare for verify rows above the fused indexer's 48-row cap,
/// bit-exact against the standard ROCm chain it replaces:
///   aiter rope (in place on q[..., :64] and k[..., :64]), fast_hadamard_transform
///   on q and k, tilelang act_quant(q) (ue8m0), aiter indexer_k_quant_and_cache(k)
///   (ue8m0, preshuffled pages).  It also writes act_quant's q scale, which the
///   caller hands to the standard compiled head gate unchanged.
/// The inputs are what that chain starts from: the layers' own wq_b / wk GEMM
/// outputs and the k_norm (aiter LayerNorm) output, so the GEMMs and the norm
/// stay the same kernels and only the five launches after them fold into this
/// one.  Every stage keeps the standard chain's rounding points and formulas;
/// see the per-stage notes.

#pragma once

#ifndef USE_ROCM
#error "prepare_exact.cuh targets gfx950; it folds a head onto one wave64"
#endif

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include "hip_reduce.h"
#include "opus/opus.hpp"
#include <algorithm>
#include <cstdint>

namespace sglang {

namespace dsa_gfx950::prepare_exact {

using cache_t = opus::fp8_t;
using scalar_t = opus::bf16_t;

constexpr int HEAD_DIM = 128;
constexpr int ROPE_DIM = 64;
constexpr int HALF_DIM = HEAD_DIM / 2;  // 64 == one wavefront; lane t owns dims t and t + 64

template <typename F>
__device__ __forceinline__ float wred64(float v, F op) {
  return wave_reduce<float, F, 64, true>(v, op);
}

__device__ __forceinline__ float round_bf16(float v) {
  return static_cast<float>(static_cast<scalar_t>(v));
}

// aiter rope (interleaved pairs on the low 64 dims): out0 = x0*cos - x1*sin,
// out1 = x1*cos + x0*sin in fp32, stored bf16.  The caller skips it where aiter
// does (position outside [0, max_position)).
__device__ __forceinline__ float
rope_lo(float v, int t, const scalar_t* __restrict__ cos_ptr, const scalar_t* __restrict__ sin_ptr) {
  const float pair_val = __shfl_xor(v, 1, 64);
  const float cos_v = static_cast<float>(cos_ptr[t / 2]);
  const float sin_v = static_cast<float>(sin_ptr[t / 2]);
  v = (t % 2 == 0) ? (v * cos_v - pair_val * sin_v) : (v * cos_v + pair_val * sin_v);
  return round_bf16(v);
}

// fast_hadamard_transform for N = 128 (16 threads x 8 elements): strides 1, 2, 4
// inside a thread, then 8 .. 64 across lanes, each stage (a + b, a - b) in fp32;
// the scale is applied once at the store.  Same stage order and operands here.
__device__ __forceinline__ void hadamard128_wave(float& lo, float& hi, int t, float scale) {
#pragma unroll
  for (int s = 0; s < 6; ++s) {  // strides 1, 2, 4, 8, 16, 32
    const int d = 1 << s;
    const float plo = __shfl_xor(lo, d, 64);
    const float phi = __shfl_xor(hi, d, 64);
    const bool a = ((t & d) == 0);
    lo = a ? (lo + plo) : (plo - lo);
    hi = a ? (hi + phi) : (phi - hi);
  }
  const float nlo = lo + hi;  // stride 64: both partners in this lane
  const float nhi = lo - hi;
  lo = nlo * scale;
  hi = nhi * scale;
}

// tilelang act_quant round_scale: 2 ** ceil(log2(v)) from the float's bits
// (exponent, +1 if any mantissa bit is set) -- exact, unlike exp2f(ceilf(log2f())).
__device__ __forceinline__ float pow2_ceil_bits(float v) {
  const uint32_t b = __float_as_uint(v);
  const int e = static_cast<int>((b >> 23) & 0xFF) - 127 + ((b & 0x7FFFFF) != 0 ? 1 : 0);
  return __uint_as_float(static_cast<uint32_t>(e + 127) << 23);
}

__global__ __launch_bounds__(HALF_DIM) void prepare_exact_kernel(
    const scalar_t* __restrict__ q,
    cache_t* __restrict__ q_out,
    float* __restrict__ q_scale_out,
    const scalar_t* __restrict__ k,
    cache_t* __restrict__ kv_cache,
    const int64_t* __restrict__ slot_mapping,
    const int64_t* __restrict__ positions,
    const scalar_t* __restrict__ cos_cache,
    const scalar_t* __restrict__ sin_cache,
    const int n_heads,
    const int cache_block_size,
    const int cache_stride,
    const int q_stride_t,
    const int q_stride_h,
    const int q_out_stride_t,
    const int q_out_stride_h,
    const int q_scale_out_stride_t,
    const int k_stride_t,
    const int cos_stride0,
    const int sin_stride0,
    const float hadamard_scale,
    const int max_position) {
  const int64_t token_idx = blockIdx.x;
  const int head_idx = blockIdx.y;  // n_heads + 1 of them: the last is the k side
  const int t = threadIdx.x;
  const bool do_q = head_idx < n_heads;

  const int64_t pos = positions[token_idx];
  const bool do_rope = pos >= 0 && pos < max_position;
  const int64_t pos_c = do_rope ? pos : 0;
  const scalar_t* cos_ptr = cos_cache + pos_c * cos_stride0;
  const scalar_t* sin_ptr = sin_cache + pos_c * sin_stride0;

  auto max_func = [](float a, float b) { return fmaxf(a, b); };
  constexpr float FP8_MAX = 448.0f;

  // ------------------------------- q side ---------------------------------
  if (do_q) {
    const scalar_t* q_row = q + token_idx * q_stride_t + head_idx * q_stride_h;
    float lo = static_cast<float>(q_row[t]);
    float hi = static_cast<float>(q_row[t + HALF_DIM]);
    if (do_rope) lo = rope_lo(lo, t, cos_ptr, sin_ptr);

    hadamard128_wave(lo, hi, t, hadamard_scale);
    lo = round_bf16(lo);
    hi = round_bf16(hi);

    // act_quant: amax over the 128-wide group, max(amax, 1e-4), scale =
    // pow2ceil(amax * (1 / 448)), y = clamp(x / scale, -448, 448).
    const float amax = fmaxf(max_func(wred64(fabsf(lo), max_func), wred64(fabsf(hi), max_func)), 1e-4f);
    const float q_scale = pow2_ceil_bits(amax * (1.0f / FP8_MAX));
    cache_t* qo = q_out + token_idx * q_out_stride_t + head_idx * q_out_stride_h;
    qo[t] = opus::cast<cache_t>(fminf(fmaxf(lo / q_scale, -FP8_MAX), FP8_MAX));
    qo[t + HALF_DIM] = opus::cast<cache_t>(fminf(fmaxf(hi / q_scale, -FP8_MAX), FP8_MAX));
    if (t == 0) q_scale_out[token_idx * q_scale_out_stride_t + head_idx] = q_scale;
    return;
  }

  // ------------------------------- k side ---------------------------------
  const int64_t slot_idx = slot_mapping[token_idx];
  if (slot_idx < 0) return;  // padded token: indexer_k_quant_and_cache skips it too
  const scalar_t* k_row = k + token_idx * k_stride_t;
  float klo = static_cast<float>(k_row[t]);
  float khi = static_cast<float>(k_row[t + HALF_DIM]);
  if (do_rope) klo = rope_lo(klo, t, cos_ptr, sin_ptr);

  hadamard128_wave(klo, khi, t, hadamard_scale);
  klo = round_bf16(klo);
  khi = round_bf16(khi);

  // indexer_k_quant_and_cache: scale = fmaxf(amax, 1e-4) / 448, ue8m0 via
  // exp2f(ceilf(log2f(scale))), one fp32 scale per token after the page's K bytes.
  const float k_amax = max_func(wred64(fabsf(klo), max_func), wred64(fabsf(khi), max_func));
  const float k_scale = exp2f(ceilf(log2f(fmaxf(k_amax, 1e-4f) / FP8_MAX)));

  const int64_t block_idx = slot_idx / cache_block_size;
  const int64_t block_offset = slot_idx % cache_block_size;
  const int64_t page_base = block_idx * cache_block_size * cache_stride;
  if (t == 0) {
    const int64_t dst_scale_idx = page_base + cache_block_size * HEAD_DIM + block_offset * 4;
    reinterpret_cast<float*>(kv_cache)[dst_scale_idx / 4] = k_scale;
  }
  constexpr int TILE = 16;  // preshuffled page layout: 16x16 (token x dim) tiles
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int dim = t + h * HALF_DIM;
    const int64_t dst_offset = page_base + (block_offset / TILE) * (TILE * HEAD_DIM) + (dim / TILE) * (TILE * TILE) +
                               (block_offset % TILE) * TILE + dim % TILE;
    kv_cache[dst_offset] = opus::cast<cache_t>((h == 0 ? klo : khi) / k_scale);
  }
}

}  // namespace dsa_gfx950::prepare_exact

struct PrepareExactKernel {
  static void
  run(const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView q_out,
      const tvm::ffi::TensorView q_scale_out,
      const tvm::ffi::TensorView k,
      const tvm::ffi::TensorView kv_cache,
      const tvm::ffi::TensorView slot_mapping,
      const tvm::ffi::TensorView positions,
      const tvm::ffi::TensorView cos_cache,
      const tvm::ffi::TensorView sin_cache,
      double hadamard_scale) {
    using namespace host;
    namespace impl = dsa_gfx950::prepare_exact;

    const auto byte_width = [](DLDataType dtype) -> int64_t { return (int64_t{dtype.bits} * dtype.lanes + 7) / 8; };
    const int num_tokens = static_cast<int>(std::min(k.size(0), slot_mapping.size(0)));
    RuntimeCheck(
        q.size(0) >= num_tokens && q_out.size(0) >= num_tokens && q_scale_out.size(0) >= num_tokens &&
            positions.size(0) >= num_tokens,
        "every per-token tensor must have at least num_tokens rows");
    const int n_heads = static_cast<int>(q.size(1));
    RuntimeCheck(k.size(1) == impl::HEAD_DIM && q.size(2) == impl::HEAD_DIM, "head_dim must be 128");
    RuntimeCheck(cos_cache.dim() == 2 && sin_cache.dim() == 2, "cos/sin must be 2-D");
    RuntimeCheck(cos_cache.size(1) * 2 == impl::ROPE_DIM, "rope_dim must be 64");
    RuntimeCheck(is_type<bf16_t>(q.dtype()) && is_type<bf16_t>(k.dtype()), "q/k must be bf16");
    RuntimeCheck(is_type<bf16_t>(cos_cache.dtype()) && is_type<bf16_t>(sin_cache.dtype()), "cos/sin must be bf16");
    RuntimeCheck(byte_width(q_out.dtype()) == 1 && byte_width(kv_cache.dtype()) == 1, "q_out/kv_cache must be fp8");
    RuntimeCheck(is_type<fp32_t>(q_scale_out.dtype()), "q_scale_out must be fp32");
    RuntimeCheck(q_scale_out.size(1) == n_heads, "q_scale_out must be [tokens, heads(, 1)]");
    RuntimeCheck(cos_cache.stride(1) == 1 && sin_cache.stride(1) == 1, "cos/sin last dim must be contiguous");
    RuntimeCheck(is_type<int64_t>(slot_mapping.dtype()) && is_type<int64_t>(positions.dtype()), "int64 indices");
    RuntimeCheck(q.stride(2) == 1 && q_out.stride(2) == 1 && k.stride(1) == 1, "contiguous head dim");
    RuntimeCheck(q_scale_out.stride(1) == 1, "contiguous head axis on q_scale_out");
    if (num_tokens == 0) return;

    LaunchKernel(dim3(num_tokens, n_heads + 1), dim3(impl::HALF_DIM), q.device())(
        impl::prepare_exact_kernel,
        reinterpret_cast<const impl::scalar_t*>(q.data_ptr()),
        reinterpret_cast<impl::cache_t*>(q_out.data_ptr()),
        static_cast<fp32_t*>(q_scale_out.data_ptr()),
        reinterpret_cast<const impl::scalar_t*>(k.data_ptr()),
        reinterpret_cast<impl::cache_t*>(kv_cache.data_ptr()),
        static_cast<const int64_t*>(slot_mapping.data_ptr()),
        static_cast<const int64_t*>(positions.data_ptr()),
        reinterpret_cast<const impl::scalar_t*>(cos_cache.data_ptr()),
        reinterpret_cast<const impl::scalar_t*>(sin_cache.data_ptr()),
        n_heads,
        static_cast<int>(kv_cache.size(1)),
        static_cast<int>(kv_cache.size(2)),
        static_cast<int>(q.stride(0)),
        static_cast<int>(q.stride(1)),
        static_cast<int>(q_out.stride(0)),
        static_cast<int>(q_out.stride(1)),
        static_cast<int>(q_scale_out.stride(0)),
        static_cast<int>(k.stride(0)),
        static_cast<int>(cos_cache.stride(0)),
        static_cast<int>(sin_cache.stride(0)),
        static_cast<float>(hadamard_scale),  // rotate_activation passes hidden ** -0.5 as a float
        static_cast<int>(cos_cache.size(0)));
  }
};

}  // namespace sglang
