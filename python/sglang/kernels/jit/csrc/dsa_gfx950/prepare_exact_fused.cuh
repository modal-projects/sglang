/// prepare_exact (see prepare_exact.cuh) with the two launches around it folded in, bit-exact against the
/// standard chain:
///   * k_norm: aiter layernorm2d_fwd (ck_tile Layernorm2dFwd, N = 128 bf16 instance: 16 lanes x 8 contiguous
///     elements per row, fast-fdiv Welford, butterfly merge over lane xor 1, 2, 4, 8) on the wk GEMM output, which
///     this kernel reads instead of the norm kernel's output.
///   * the compiled head gate (_get_logits_head_gate's triton_poi_fused_mul_unsqueeze): weights_proj output (bf16)
///     -> fp32, * n_heads ** -0.5, * q scale, * softmax_scale, in that order in fp32 with no intermediate rounding,
///     written next to the q scale it uses.
/// The rope / Hadamard / act_quant / index-K quant + store stages are prepare_exact's, unchanged.

#pragma once

#include "prepare_exact.cuh"

namespace sglang {

namespace dsa_gfx950::prepare_exact {

// The ck_tile N = 128 norm kernel's arithmetic, op for op as its ISA has it (hipcc fuses some steps and not others):
// Welford mean updates fused (fma), var updates mul + add; merges fma(delta, cbc, mean) and
// var + fma(delta^2 * count, cbc, var_b); inv_std = rsq(fma(var, rcp(n), eps)).
__device__ __forceinline__ float mul_nc(float a, float b) {
#pragma clang fp contract(off)
  return a * b;
}
__device__ __forceinline__ float add_nc(float a, float b) {
#pragma clang fp contract(off)
  return a + b;
}
__device__ __forceinline__ float sub_nc(float a, float b) {
#pragma clang fp contract(off)
  return a - b;
}

// mean / inv_std of ck lane (t & 15), which owns row elements [8 (t & 15), 8 (t & 15) + 8)
__device__ __forceinline__ void ck_layernorm128_stats(const scalar_t* __restrict__ row, int t, float eps, float& mean,
                                                      float& inv_std) {
  const int c = t & 15;
  float x[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) x[i] = static_cast<float>(row[8 * c + i]);
  // __builtin_amdgcn_rcpf(i) of the constant counts folds to the correctly rounded reciprocal
  constexpr float kRcp[8] = {1.0f, 1.0f / 2, 1.0f / 3, 1.0f / 4, 1.0f / 5, 1.0f / 6, 1.0f / 7, 1.0f / 8};
  mean = add_nc(0.0f, x[0]);
  float var = add_nc(0.0f, mul_nc(x[0], sub_nc(x[0], mean)));
#pragma unroll
  for (int i = 1; i < 8; ++i) {
    const float delta = sub_nc(x[i], mean);
    mean = __builtin_fmaf(delta, kRcp[i], mean);
    var = add_nc(var, mul_nc(delta, sub_nc(x[i], mean)));
  }
  int count = 8;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const int d = 1 << s;
    const float mean_b = __shfl_xor(mean, d, 64);
    const float var_b = __shfl_xor(var, d, 64);
    const int count_b = __shfl_xor(count, d, 64);
    const int n = count + count_b;
    const float cbc =
        n == 0 ? 0.0f : mul_nc(static_cast<float>(count_b), __builtin_amdgcn_rcpf(static_cast<float>(n)));
    const float delta = sub_nc(mean_b, mean);
    mean = __builtin_fmaf(delta, cbc, mean);
    var = add_nc(var, __builtin_fmaf(mul_nc(mul_nc(delta, delta), static_cast<float>(count)), cbc, var_b));
    count = n;
  }
  inv_std = __builtin_amdgcn_rsqf(__builtin_fmaf(var, __builtin_amdgcn_rcpf(static_cast<float>(count)), eps));
}

// y = (x - mean) * inv_std * gamma + beta, the last step fused, bf16 round to nearest even
__device__ __forceinline__ float ck_layernorm_out(float x, float mean, float inv_std, float gamma, float beta) {
  return round_bf16(__builtin_fmaf(mul_nc(sub_nc(x, mean), inv_std), gamma, beta));
}

template <bool kNorm, bool kGate>
__global__ __launch_bounds__(HALF_DIM) void prepare_exact_fused_kernel(
    const scalar_t* __restrict__ q,
    cache_t* __restrict__ q_out,
    float* __restrict__ q_scale_out,
    const scalar_t* __restrict__ k,
    cache_t* __restrict__ kv_cache,
    const int64_t* __restrict__ slot_mapping,
    const int64_t* __restrict__ positions,
    const scalar_t* __restrict__ cos_cache,
    const scalar_t* __restrict__ sin_cache,
    const scalar_t* __restrict__ norm_weight,
    const scalar_t* __restrict__ norm_bias,
    const float norm_eps,
    const scalar_t* __restrict__ gate_in,
    float* __restrict__ gate_out,
    const float gate_head_scale,
    const float gate_softmax_scale,
    const int gate_in_stride_t,
    const int gate_out_stride_t,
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

    const float amax = fmaxf(max_func(wred64(fabsf(lo), max_func), wred64(fabsf(hi), max_func)), 1e-4f);
    const float q_scale = pow2_ceil_bits(amax * (1.0f / FP8_MAX));
    cache_t* qo = q_out + token_idx * q_out_stride_t + head_idx * q_out_stride_h;
    qo[t] = opus::cast<cache_t>(fminf(fmaxf(lo / q_scale, -FP8_MAX), FP8_MAX));
    qo[t + HALF_DIM] = opus::cast<cache_t>(fminf(fmaxf(hi / q_scale, -FP8_MAX), FP8_MAX));
    if (t == 0) {
      q_scale_out[token_idx * q_scale_out_stride_t + head_idx] = q_scale;
      if constexpr (kGate) {
        const float w = static_cast<float>(gate_in[token_idx * gate_in_stride_t + head_idx]);
        const float g = w * gate_head_scale;
        const float gq = g * q_scale;
        gate_out[token_idx * gate_out_stride_t + head_idx] = gq * gate_softmax_scale;
      }
    }
    return;
  }

  // ------------------------------- k side ---------------------------------
  const int64_t slot_idx = slot_mapping[token_idx];
  if (slot_idx < 0) return;  // padded token: indexer_k_quant_and_cache skips it too
  const scalar_t* k_row = k + token_idx * k_stride_t;
  float klo, khi;
  if constexpr (kNorm) {
    float mean, inv_std;
    ck_layernorm128_stats(k_row, t, norm_eps, mean, inv_std);
    // dim t belongs to ck lane t / 8, dim t + 64 to ck lane 8 + t / 8; the lanes' butterflies are not symmetric
    klo = ck_layernorm_out(static_cast<float>(k_row[t]), __shfl(mean, t >> 3, 64), __shfl(inv_std, t >> 3, 64),
                           static_cast<float>(norm_weight[t]), static_cast<float>(norm_bias[t]));
    khi = ck_layernorm_out(static_cast<float>(k_row[t + HALF_DIM]), __shfl(mean, 8 + (t >> 3), 64),
                           __shfl(inv_std, 8 + (t >> 3), 64), static_cast<float>(norm_weight[t + HALF_DIM]),
                           static_cast<float>(norm_bias[t + HALF_DIM]));
  } else {
    klo = static_cast<float>(k_row[t]);
    khi = static_cast<float>(k_row[t + HALF_DIM]);
  }
  if (do_rope) klo = rope_lo(klo, t, cos_ptr, sin_ptr);

  hadamard128_wave(klo, khi, t, hadamard_scale);
  klo = round_bf16(klo);
  khi = round_bf16(khi);

  const float k_amax = max_func(wred64(fabsf(klo), max_func), wred64(fabsf(khi), max_func));
  const float k_scale = exp2f(ceilf(log2f(fmaxf(k_amax, 1e-4f) / FP8_MAX)));

  const int64_t block_idx = slot_idx / cache_block_size;
  const int64_t block_offset = slot_idx % cache_block_size;
  const int64_t page_base = block_idx * cache_block_size * cache_stride;
  if (t == 0) {
    const int64_t dst_scale_idx = page_base + cache_block_size * HEAD_DIM + block_offset * 4;
    reinterpret_cast<float*>(kv_cache)[dst_scale_idx / 4] = k_scale;
  }
  constexpr int TILE = 16;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int dim = t + h * HALF_DIM;
    const int64_t dst_offset = page_base + (block_offset / TILE) * (TILE * HEAD_DIM) + (dim / TILE) * (TILE * TILE) +
                               (block_offset % TILE) * TILE + dim % TILE;
    kv_cache[dst_offset] = opus::cast<cache_t>((h == 0 ? klo : khi) / k_scale);
  }
}

}  // namespace dsa_gfx950::prepare_exact

struct PrepareExactFusedKernel {
  // k: the wk GEMM output (k_norm folded in) when norm_weight is given, else the k_norm output. gate_in / gate_out:
  // the weights_proj GEMM output [tokens, heads] bf16 and the head-gate weights [tokens, heads(, 1)] fp32, or empty
  // tensors to skip the gate.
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
      const tvm::ffi::TensorView norm_weight,
      const tvm::ffi::TensorView norm_bias,
      double norm_eps,
      const tvm::ffi::TensorView gate_in,
      const tvm::ffi::TensorView gate_out,
      double gate_head_scale,
      double gate_softmax_scale,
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
    const bool norm = norm_weight.numel() > 0;
    const bool gate = gate_in.numel() > 0;
    if (norm) {
      RuntimeCheck(
          norm_weight.numel() == impl::HEAD_DIM && norm_bias.numel() == impl::HEAD_DIM &&
              is_type<bf16_t>(norm_weight.dtype()) && is_type<bf16_t>(norm_bias.dtype()) &&
              norm_weight.stride(0) == 1 && norm_bias.stride(0) == 1,
          "k_norm weight / bias must be contiguous bf16 [128]");
    }
    if (gate) {
      RuntimeCheck(
          gate_in.size(0) >= num_tokens && gate_out.size(0) >= num_tokens && gate_in.size(1) == n_heads &&
              gate_out.size(1) == n_heads && is_type<bf16_t>(gate_in.dtype()) && is_type<fp32_t>(gate_out.dtype()) &&
              gate_in.stride(1) == 1 && gate_out.stride(1) == 1,
          "gate_in must be bf16 [tokens, heads], gate_out fp32 [tokens, heads(, 1)]");
    }
    if (num_tokens == 0) return;

    auto launch = [&](auto kernel) {
      LaunchKernel(dim3(num_tokens, n_heads + 1), dim3(impl::HALF_DIM), q.device())(
          kernel,
          reinterpret_cast<const impl::scalar_t*>(q.data_ptr()),
          reinterpret_cast<impl::cache_t*>(q_out.data_ptr()),
          static_cast<fp32_t*>(q_scale_out.data_ptr()),
          reinterpret_cast<const impl::scalar_t*>(k.data_ptr()),
          reinterpret_cast<impl::cache_t*>(kv_cache.data_ptr()),
          static_cast<const int64_t*>(slot_mapping.data_ptr()),
          static_cast<const int64_t*>(positions.data_ptr()),
          reinterpret_cast<const impl::scalar_t*>(cos_cache.data_ptr()),
          reinterpret_cast<const impl::scalar_t*>(sin_cache.data_ptr()),
          norm ? reinterpret_cast<const impl::scalar_t*>(norm_weight.data_ptr()) : nullptr,
          norm ? reinterpret_cast<const impl::scalar_t*>(norm_bias.data_ptr()) : nullptr,
          static_cast<float>(norm_eps),
          gate ? reinterpret_cast<const impl::scalar_t*>(gate_in.data_ptr()) : nullptr,
          gate ? static_cast<fp32_t*>(gate_out.data_ptr()) : nullptr,
          static_cast<float>(gate_head_scale),
          static_cast<float>(gate_softmax_scale),
          gate ? static_cast<int>(gate_in.stride(0)) : 0,
          gate ? static_cast<int>(gate_out.stride(0)) : 0,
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
          static_cast<float>(hadamard_scale),
          static_cast<int>(cos_cache.size(0)));
    };
    if (norm && gate) {
      launch(impl::prepare_exact_fused_kernel<true, true>);
    } else if (norm) {
      launch(impl::prepare_exact_fused_kernel<true, false>);
    } else if (gate) {
      launch(impl::prepare_exact_fused_kernel<false, true>);
    } else {
      launch(impl::prepare_exact_fused_kernel<false, false>);
    }
  }
};

}  // namespace sglang
