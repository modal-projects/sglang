// One-kernel TP4 all-reduce + residual add + RMSNorm for GLM-5.3 decode (hidden 6144, bf16) on MI355X, over the
// JIT custom all-reduce v2 (carv2) storage plane. Bit-identical to AITER's two-kernel fused path
// (reduce_scatter_cross_device_store + local_device_load_rmsnorm<bf16, 512, 2>, what
// CustomAllreduce.custom_fused_ar_rms(..., use_1stage=False) launches).
//
// Storage: every rank's carv2 pull-plane workspace (symmetric HIP VMM memory, zero-filled at creation) holds this
// kernel's region. Peers access it uncached, but its owner caches it in L2, so data a peer reads within the same
// kernel (slices, MoE staging rows) is stored with system scope, which writes through that L2. Layout:
//   [0, 64 KiB)        Flags: start[row][rank] and end[row][rank] call epochs
//   [64 KiB, 832 KiB)  reduced slices, [kMaxRows][kSlice] packs: rank r's reduced columns of each row
//   [1 MiB, 4 MiB)     staging rows, [kMaxRows][kPacks] packs: eager inputs and the MoE combine's rows
// Peer inputs: inside a graph, the row of peer pointers carv2 registered for the captured input (each rank reads
// its peers' own buffers, as AITER's registered graph inputs); eagerly, the input is first copied into the own
// staging rows. The per-row call epochs live in an ordinary device tensor that only this rank touches.
//
// One block per row (<= 256 rows). Rank r owns columns [1536 r, 1536 (r + 1)) of every row.
//   0. (MoE combine only) block `row` computes its row of the Gluon MoE output, bf16(sum_j part_j * w_j +
//      f32(shared)) with the Gluon kernel's fp32 multiplies and adds in its order, into the own staging row;
//      every thread waits for its (write-through) stores to complete before the block barrier, so the start
//      flag (1.) publishes the row.
//   1. start flag to every rank (relaxed: the input was completed by an earlier kernel or by step 0), prefetch
//      residual and weight, wait for the peers' start flags
//   2. pull the own column slice of the row from the 4 inputs, fp32 sum in rank order 0..3, one bf16 round
//      (reduce_scatter_cross_device_store), store it in the own slice buffer
//   3. slice barrier, by kRelaxedSync:
//      false (v1): RELEASE end flag to every rank, ACQUIRE wait for the peers' (AITER's end_sync protocol)
//      true  (v2): every thread waits for its own write-through slice store to complete (s_waitcnt vmcnt(0))
//                  before the block barrier, then relaxed flags. The slice is then in memory and readers never
//                  held its lines (L2 non-coherent lines are dropped at kernel start), so the release's L2
//                  write-back and the acquire's invalidate protect nothing; the peer-input pulls after the
//                  relaxed start flag rely on the same ordering.
//   4. residual add + RMSNorm of the row with AITER's thread->pack map, loading the three remote slices
//      directly (the all-gather is folded into the norm's loads); the block reduction's warp-synchronous tail
//      is done with shuffles that add the same operands in the same order as AITER's smemReduceSum.
// Flags carry a per-call epoch E that is the same on every rank: block b reads epoch[b] at start and at the end
// writes E + 1 to slots b, b + grid, ..., so every slot advances on every call whatever the row count. Flags
// only increase. Reuse is safe without a final barrier: a peer can overwrite its slice, its staging row or its
// graph input only after passing a later barrier that this rank's block reaches after finishing this call.
// Both sync modes and both input kinds share the flags, epochs and slices (one call sequence advances them).
#pragma once

#ifndef USE_ROCM
#error "one_kernel_ar_rms_hip.cuh is the ROCm (gfx942 / gfx950) one-kernel all-reduce + RMSNorm"
#endif

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/distributed/communicator.cuh>

#include <dlpack/dlpack.h>
#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <array>
#include <cstdint>
// AITER csrc/include, for the reference arithmetic only (upcast_s, downcast_s, packReduce, the opus vector
// types): the kernel uses none of AITER's communicator state, buffers or signals.
#include <custom_all_reduce.cuh>

namespace sglang {
namespace one_kernel_ar_rms_hip {

constexpr int kWorldSize = 4;
constexpr int kThreads = 512;  // local_device_load_rmsnorm<bf16, 512, 2>
constexpr int kNLoop = 2;
constexpr int kPack = 8;  // bf16 per 16-byte pack
constexpr int kHidden = 6144;
constexpr int kPacks = kHidden / kPack;     // 768
constexpr int kSlice = kPacks / kWorldSize;  // 192 packs per rank
constexpr int kMaxRows = 256;
constexpr int kWave = 64;
static_assert(kPacks <= kThreads * kNLoop && kPacks > kThreads * (kNLoop - 1), "norm covers the row in 2 loops");
static_assert(kSlice <= kThreads, "one slice pack per thread in the reduce step");

using T = opus::bf16_t;
using P = opus::vector_t<T, kPack>;
using A = opus::vector_t<opus::fp32_t, kPack>;

struct Flags {
  alignas(128) uint32_t start[kMaxRows][8];
  alignas(128) uint32_t end[kMaxRows][8];
};
constexpr size_t kFlagBytes = 64 * 1024;
constexpr size_t kSliceOffset = kFlagBytes;
constexpr size_t kSliceBytes = static_cast<size_t>(kMaxRows) * kSlice * sizeof(P);
constexpr size_t kStageOffset = 1 << 20;
constexpr size_t kStageBytes = static_cast<size_t>(kMaxRows) * kPacks * sizeof(P);
constexpr size_t kRegionBytes = kStageOffset + kStageBytes;  // 4 MiB
static_assert(sizeof(Flags) <= kFlagBytes, "flags fit their region");
static_assert(kSliceOffset + kSliceBytes <= kStageOffset, "slices end before the staging rows");

using Workspaces = std::array<uint8_t*, kWorldSize>;

__device__ __forceinline__ Flags* flags_of(uint8_t* region) {
  return reinterpret_cast<Flags*>(region);
}
__device__ __forceinline__ P* slices_of(uint8_t* region) {
  return reinterpret_cast<P*>(region + kSliceOffset);
}
__device__ __forceinline__ P* stage_of(uint8_t* region) {
  return reinterpret_cast<P*>(region + kStageOffset);
}

// aiter::smemReduceSum<kThreads> with its warp-synchronous tail done by shuffles: lane 0 computes
// v[0] + v[32], then + (v[16] + v[48]), ... exactly as the volatile LDS steps do.
__device__ __forceinline__ void smem_reduce_sum(float* smem) {
#pragma unroll
  for (int stride = kThreads / 2; stride > 32; stride >>= 1) {
    if (threadIdx.x < stride) smem[threadIdx.x] += smem[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x < kWave) {
    float v = smem[threadIdx.x];
#pragma unroll
    for (int s = 32; s >= 1; s >>= 1)
      v = v + __shfl_down(v, s, kWave);
    if (threadIdx.x == 0) smem[0] = v;
  }
  __syncthreads();
}

// A store peers read within this kernel: system scope (sc0 sc1) writes through the local L2. carv2's workspace is
// uncached for peers, but its owner caches it in L2, so a plain store could still be in L2 when a peer reads HBM.
__device__ __forceinline__ void store_for_peers(P* ptr, const P& val) {
#if defined(__HIP_DEVICE_COMPILE__)
  using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
  const u32x4_t bits = __builtin_bit_cast(u32x4_t, val);
#if __has_builtin(__builtin_amdgcn_global_store_b128)
  using global_u32x4_t = __attribute__((address_space(1))) u32x4_t;
  __builtin_amdgcn_global_store_b128((global_u32x4_t*)ptr, bits, "");
#else
  asm volatile("global_store_dwordx4 %0, %1, off sc0 sc1" ::"v"(ptr), "v"(bits) : "memory");
#endif
#endif
}

// fp32 -> bf16 round to nearest even, as the Gluon kernel's conversion (v_cvt_pk_bf16_f32) for finite values;
// aiter::downcast_s rounds ties away from zero.
__device__ __forceinline__ T bf16_rne(float v) {
  uint32_t u = __float_as_uint(v);
  u += 0x7fffu + ((u >> 16) & 1u);
  return __builtin_bit_cast(T, static_cast<uint16_t>(u >> 16));
}

constexpr int kChunkPacks = 128 / kPack;  // the Gluon MoE's parts are [H / 128][M * 8][128] bf16
constexpr int kTopK = 8;

struct Params {
  Workspaces ws;                      // every rank's region (carv2 pull-plane workspace)
  const uint64_t* peer_inputs;        // graph: the captured input's peer-pointer row; null: staging rows
  const P* parts;                     // MoE combine only: [H / 128][M * 8][128] bf16
  const uint64_t* records;            //   [M][8] (dense row, fp32 weight bits << 32)
  const P* shared;                    //   [M][H] bf16, the shared expert's rows
  const T* __restrict__ residual_inp;
  T* __restrict__ residual_out;
  T* __restrict__ results;
  const T* __restrict__ weight;
  uint32_t* __restrict__ epoch;       // [kMaxRows] call epochs, this rank only
  float eps;
  int rank;
};

template <bool kRelaxedSync, bool kMoeCombine>
__global__ void __launch_bounds__(kThreads, 1) one_kernel_ar_rms_kernel(const Params p) {
  __shared__ float smem[kThreads];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int rank = p.rank;
  constexpr int n = kHidden;
  constexpr int in_pack_count = n / kPack;
  Flags* self = flags_of(p.ws[rank]);
  const uint32_t flag = p.epoch[row] + 1;
  P* slices[kWorldSize];
  const P* peer_inputs[kWorldSize];  // loaded before the barriers, off the critical path
#pragma unroll
  for (int i = 0; i < kWorldSize; ++i) {
    slices[i] = slices_of(p.ws[i]) + static_cast<size_t>(row) * kSlice;
    if constexpr (kMoeCombine) {
      peer_inputs[i] = stage_of(p.ws[i]);
    } else {
      peer_inputs[i] = p.peer_inputs != nullptr ? reinterpret_cast<const P*>(p.peer_inputs[i]) : stage_of(p.ws[i]);
    }
  }

  P w_arr[kNLoop], res_arr[kNLoop];
  if constexpr (kMoeCombine) {
    // 0. the MoE combine of this row into the own staging row. The records' address is uniform (scalar
    //    loads); every part, shared and residual load is issued before any of them is used.
    const int rows = gridDim.x;
    const uint64_t* row_record = p.records + static_cast<size_t>(row) * kTopK;
    uint64_t rec[kTopK];
#pragma unroll
    for (int j = 0; j < kTopK; ++j) rec[j] = row_record[j];
    P part[kNLoop][kTopK], sh[kNLoop];
#pragma unroll
    for (int n_iter = 0; n_iter < kNLoop; ++n_iter) {
      const int c = n_iter * kThreads + tid;
      if (c < in_pack_count) {
        const size_t chunk_base =
            static_cast<size_t>(c / kChunkPacks) * rows * kTopK * kChunkPacks + c % kChunkPacks;
#pragma unroll
        for (int j = 0; j < kTopK; ++j)
          part[n_iter][j] = p.parts[chunk_base + static_cast<size_t>(static_cast<uint32_t>(rec[j])) * kChunkPacks];
        sh[n_iter] = p.shared[static_cast<size_t>(row) * kPacks + c];
      }
    }
#pragma unroll
    for (int n_iter = 0; n_iter < kNLoop; ++n_iter) {
      if (n_iter * kThreads + tid < in_pack_count) {
        w_arr[n_iter] = reinterpret_cast<const P*>(p.weight)[n_iter * kThreads + tid];
        res_arr[n_iter] = reinterpret_cast<const P*>(p.residual_inp)[row * in_pack_count + n_iter * kThreads + tid];
      }
    }
    P* own_stage = stage_of(p.ws[rank]) + static_cast<size_t>(row) * kPacks;
#pragma unroll
    for (int n_iter = 0; n_iter < kNLoop; ++n_iter) {
      const int c = n_iter * kThreads + tid;
      if (c < in_pack_count) {
        // separate fp32 multiplies and adds, as the Gluon kernel compiles them (enable_fp_fusion=False)
#pragma clang fp contract(off)
        A total;
#pragma unroll
        for (int i = 0; i < kPack; ++i) total[i] = 0.0f;
#pragma unroll
        for (int j = 0; j < kTopK; ++j) {
          const float w = __uint_as_float(static_cast<uint32_t>(rec[j] >> 32));
#pragma unroll
          for (int i = 0; i < kPack; ++i)
            total[i] = total[i] + aiter::upcast_s(part[n_iter][j][i]) * w;
        }
        P combined;
#pragma unroll
        for (int i = 0; i < kPack; ++i)
          combined[i] = bf16_rne(total[i] + aiter::upcast_s(sh[n_iter][i]));
        store_for_peers(own_stage + c, combined);
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    // 1. start flag: publishes the staging row (acknowledged in uncached memory above)
    if (tid < kWorldSize)
      __scoped_atomic_store_n(&flags_of(p.ws[tid])->start[row][rank], flag, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  } else {
    // 1. start flag. It publishes nothing (the input was completed by an earlier kernel or copy), so it is
    //    RELAXED like AITER's start_sync and goes out before the prefetch.
    if (tid < kWorldSize)
      __scoped_atomic_store_n(&flags_of(p.ws[tid])->start[row][rank], flag, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
#pragma unroll
    for (int n_iter = 0; n_iter < kNLoop; ++n_iter) {
      if (n_iter * kThreads + tid < in_pack_count) {
        w_arr[n_iter] = reinterpret_cast<const P*>(p.weight)[n_iter * kThreads + tid];
        res_arr[n_iter] = reinterpret_cast<const P*>(p.residual_inp)[row * in_pack_count + n_iter * kThreads + tid];
      }
    }
  }
  if (tid < kWorldSize)
    while (__scoped_atomic_load_n(&self->start[row][tid], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < flag)
      ;
  __syncthreads();

  // 2. reduce the own slice: fp32 sum in rank order, one bf16 round
  if (tid < kSlice) {
    P v[kWorldSize];
#pragma unroll
    for (int s = 0; s < kWorldSize; ++s)
      v[s] = peer_inputs[s][static_cast<size_t>(row) * kPacks + rank * kSlice + tid];
    A add_reg;
#pragma unroll
    for (int j = 0; j < kPack; ++j)
      add_reg[j] = aiter::upcast_s(v[0][j]);
#pragma unroll
    for (int s = 1; s < kWorldSize; ++s)
#pragma unroll
      for (int j = 0; j < kPack; ++j)
        add_reg[j] += aiter::upcast_s(v[s][j]);
    P reduced;
#pragma unroll
    for (int j = 0; j < kPack; ++j)
      reduced[j] = aiter::downcast_s<T>(add_reg[j]);
    store_for_peers(slices[rank] + tid, reduced);
  }

  // 3. slice barrier
  if constexpr (kRelaxedSync) {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    if (tid < kWorldSize) {
      __scoped_atomic_store_n(&flags_of(p.ws[tid])->end[row][rank], flag, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
      while (__scoped_atomic_load_n(&self->end[row][tid], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < flag)
        ;
    }
    asm volatile("" ::: "memory");
  } else {
    __syncthreads();
    if (tid < kWorldSize) {
      __scoped_atomic_store_n(&flags_of(p.ws[tid])->end[row][rank], flag, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
      while (__scoped_atomic_load_n(&self->end[row][tid], __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) < flag)
        ;
    }
  }
  __syncthreads();

  // 4. local_device_load_rmsnorm<bf16, 512, 2> for this row, all-reduced packs read from the slices.
  //    Both loads go out before any use: computing on the first one first serializes two xGMI reads.
  P ar_arr[kNLoop];
#pragma unroll
  for (int n_iter = 0; n_iter < kNLoop; ++n_iter) {
    const int c = n_iter * kThreads + tid;
    if (c < in_pack_count) {
      const int s = c / kSlice;
      ar_arr[n_iter] = slices[s][c - s * kSlice];
    }
  }
  float square_sum = 0.0f;
  A rms_inp_f32[kNLoop];
#pragma unroll
  for (int n_iter = 0; n_iter < kNLoop; ++n_iter) {
    if (n_iter * kThreads + tid < in_pack_count) {
      const P& reduce_out_pack = ar_arr[n_iter];
      A reduce_pack;
#pragma unroll
      for (int i = 0; i < kPack; ++i) {
        float ar_out = aiter::upcast_s(reduce_out_pack[i]);
        float res_inp = aiter::upcast_s(res_arr[n_iter][i]);
        float rms_inp = ar_out + res_inp;
        rms_inp_f32[n_iter][i] = rms_inp;
        reduce_pack[i] = rms_inp * rms_inp;
      }
      square_sum += aiter::packReduce<aiter::AddFunctor, float, kPack>(reduce_pack);
    }
  }
  smem[tid] = square_sum;
  __syncthreads();
  smem_reduce_sum(&smem[0]);
  square_sum = smem[0];
  float denom = rsqrtf(square_sum / n + p.eps);
#pragma unroll
  for (int n_iter = 0; n_iter < kNLoop; ++n_iter) {
    if (n_iter * kThreads + tid < in_pack_count) {
      P rmsnorm_rslt;
      P rmsnorm_inp;
#pragma unroll
      for (int i = 0; i < kPack; ++i) {
        float x_f32 = rms_inp_f32[n_iter][i];
        float w_f32 = aiter::upcast_s(w_arr[n_iter][i]);
        rmsnorm_inp[i] = aiter::downcast_s<T>(x_f32);
        rmsnorm_rslt[i] = aiter::downcast_s<T>(x_f32 * w_f32 * denom);
      }
      const int idx = row * in_pack_count + n_iter * kThreads + tid;
      reinterpret_cast<P*>(p.results)[idx] = rmsnorm_rslt;
      reinterpret_cast<P*>(p.residual_out)[idx] = rmsnorm_inp;
    }
  }
  if (tid == 0)
    for (int e = row; e < kMaxRows; e += gridDim.x)
      p.epoch[e] = flag;
}

struct OneKernelArRms {
  using CommunicatorRef = host::distributed::CommunicatorRef;
  using TensorView = tvm::ffi::TensorView;

  // `comm` is the carv2 Communicator whose pull-plane workspace (>= kRegionBytes per rank) holds the region.
  // `peer_inputs`: inside a graph, the captured input's [kWorldSize] uint64 peer-pointer row (registered by
  // carv2 when the capture scope exits); absent, the input is first copied into the own staging rows.
  // `epoch`: [kMaxRows] int32, zero before the first call. `relaxed` picks the v2 slice barrier.
  static void
  run(const CommunicatorRef comm,
      const TensorView input,
      const TensorView residual,
      const TensorView weight,
      const TensorView output,
      const TensorView residual_out,
      double eps,
      const TensorView epoch,
      const tvm::ffi::Optional<TensorView> peer_inputs,
      bool relaxed) {
    using namespace host;
    auto M = SymbolicSize{"num_rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, kHidden}).with_dtype<bf16_t>().with_device(device).verify(input);
    TensorMatcher({M, kHidden}).with_dtype<bf16_t>().with_device(device).verify(residual);
    TensorMatcher({M, kHidden}).with_dtype<bf16_t>().with_device(device).verify(output).verify(residual_out);
    TensorMatcher({kHidden}).with_dtype<bf16_t>().with_device(device).verify(weight);
    TensorMatcher({kMaxRows}).with_dtype<int32_t>().with_device(device).verify(epoch);
    const int64_t rows = M.unwrap();
    RuntimeCheck(1 <= rows && rows <= kMaxRows, "one_kernel_ar_rms takes 1-", kMaxRows, " rows, got ", rows);
    const auto stream = LaunchKernel::resolve_device(device.unwrap());
    Params p = params(*comm.get(), residual, weight, output, residual_out, eps, epoch);
    if (peer_inputs.has_value()) {
      TensorMatcher({kWorldSize}).with_dtype<uint64_t>().with_device(device).verify(peer_inputs.value());
      p.peer_inputs = static_cast<const uint64_t*>(peer_inputs.value().data_ptr());
    } else {
      const int64_t bytes = rows * kHidden * static_cast<int64_t>(sizeof(bf16_t));
      RuntimeDeviceCheck(hipMemcpyAsync(
          p.ws[p.rank] + kStageOffset, input.data_ptr(), bytes, hipMemcpyDeviceToDevice, stream));
    }
    LaunchKernel(static_cast<uint32_t>(rows), kThreads, stream)(
        relaxed ? one_kernel_ar_rms_kernel<true, false> : one_kernel_ar_rms_kernel<false, false>, p);
  }

  // The Gluon MoE combine + all-reduce + RMSNorm (v2 sync). parts [H / 128, M * 8, 128] bf16, records [M, 8]
  // int64 (dense row, fp32 weight bits << 32) and shared [M, H] bf16 come from fused_moe(..., defer_combine=True).
  static void run_moe(
      const CommunicatorRef comm,
      const TensorView parts,
      const TensorView records,
      const TensorView shared,
      const TensorView residual,
      const TensorView weight,
      const TensorView output,
      const TensorView residual_out,
      double eps,
      const TensorView epoch) {
    using namespace host;
    auto M = SymbolicSize{"num_rows"};
    auto R = SymbolicSize{"num_routes"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, kHidden}).with_dtype<bf16_t>().with_device(device).verify(shared);
    TensorMatcher({M, kHidden}).with_dtype<bf16_t>().with_device(device).verify(residual);
    TensorMatcher({M, kHidden}).with_dtype<bf16_t>().with_device(device).verify(output).verify(residual_out);
    TensorMatcher({kHidden / 128, R, 128}).with_dtype<bf16_t>().with_device(device).verify(parts);
    TensorMatcher({M, kTopK}).with_dtype<int64_t>().with_device(device).verify(records);
    TensorMatcher({kHidden}).with_dtype<bf16_t>().with_device(device).verify(weight);
    TensorMatcher({kMaxRows}).with_dtype<int32_t>().with_device(device).verify(epoch);
    const int64_t rows = M.unwrap();
    RuntimeCheck(1 <= rows && rows <= kMaxRows, "one_kernel_moe_ar_rms takes 1-", kMaxRows, " rows, got ", rows);
    RuntimeCheck(R.unwrap() == rows * kTopK, "parts must hold M * 8 dense rows");
    const auto stream = LaunchKernel::resolve_device(device.unwrap());
    Params p = params(*comm.get(), residual, weight, output, residual_out, eps, epoch);
    p.parts = static_cast<const P*>(parts.data_ptr());
    p.records = static_cast<const uint64_t*>(records.data_ptr());
    p.shared = static_cast<const P*>(shared.data_ptr());
    LaunchKernel(static_cast<uint32_t>(rows), kThreads, stream)(one_kernel_ar_rms_kernel<true, true>, p);
  }

  static int64_t region_bytes() {
    return static_cast<int64_t>(kRegionBytes);
  }

 private:
  static Params params(
      const host::distributed::CommunicatorObj& comm,
      const TensorView residual,
      const TensorView weight,
      const TensorView output,
      const TensorView residual_out,
      double eps,
      const TensorView epoch) {
    using namespace host;
    const auto& pull = comm.get_pull_obj();
    RuntimeCheck(pull.world_size == kWorldSize, "one_kernel_ar_rms requires TP", kWorldSize);
    const auto ws = pull.get_workspace<kWorldSize>(static_cast<int64_t>(kRegionBytes));
    Params p{};
    for (int i = 0; i < kWorldSize; ++i) p.ws[i] = ws.workspaces[i];
    p.peer_inputs = nullptr;
    p.parts = nullptr;
    p.records = nullptr;
    p.shared = nullptr;
    p.residual_inp = static_cast<const T*>(residual.data_ptr());
    p.residual_out = static_cast<T*>(residual_out.data_ptr());
    p.results = static_cast<T*>(output.data_ptr());
    p.weight = static_cast<const T*>(weight.data_ptr());
    p.epoch = static_cast<uint32_t*>(epoch.data_ptr());
    p.eps = static_cast<float>(eps);
    p.rank = static_cast<int>(pull.rank);
    return p;
  }
};

}  // namespace one_kernel_ar_rms_hip
}  // namespace sglang
