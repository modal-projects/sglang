// Context-balanced target-verify indexer split (TP4, ROCm): every rank scores a count-capped LPT share of the
// verify requests (largest context first, onto the least-loaded rank with room), and one all-gather on AITER's
// custom all-reduce IPC buffers writes each gathered top-k row straight to its request's row.
//
// prep: once per forward. Every block recomputes the (identical) assignment from the requests' last-row lengths,
// block 0 writes the small per-rank tensors and the gathered-row -> output-row map, and all blocks copy this rank's
// page-table rows. The assignment depends only on the lengths, so all ranks agree on it.
// allgather_rows: AITER's allgather_vec (same start / end barriers on the same Signal flags) with a destination row
// map; a rank's unused slots go to a trash row past the B * next_n output rows.
#pragma once

#ifndef USE_ROCM
#error "dsa_verify_balanced_split_hip.cuh runs on AITER's ROCm custom all-reduce"
#endif

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <custom_all_reduce.cuh>  // AITER csrc/include: CustomAllreduce, RankData, Signal, start_sync / end_sync

namespace sglang {
namespace dsa_verify_balanced_split {

constexpr int kMaxReqs = 256;
constexpr int kMaxWorld = 8;
constexpr int kPrepThreads = 256;
constexpr int kAgThreads = 512;  // allgather_vec's block

__global__ void __launch_bounds__(kPrepThreads) prep_kernel(
    const int32_t* __restrict__ seqlens_rows,  // [B * next_n]
    const int32_t* __restrict__ block_tables,  // [B * next_n, nblk], row stride bt_stride
    int64_t bt_stride,
    int B,
    int next_n,
    int world,
    int rank,
    int cap,
    int nblk,
    int32_t* __restrict__ req_ids,        // [cap], -1 for an unused slot
    int32_t* __restrict__ ctx_local,      // [cap], last-row length (0 unused)
    int32_t* __restrict__ seqlens_local,  // [cap * next_n] (0 unused)
    int32_t* __restrict__ pt_req_local,   // [cap, nblk]
    int64_t pt_req_stride,
    int32_t* __restrict__ pt_rows_local,  // [cap * next_n, nblk]
    int64_t pt_rows_stride,
    int32_t* __restrict__ dst_rows) {     // [world * cap * next_n], unused slots -> trash row B * next_n
  __shared__ int s_len[kMaxReqs];
  __shared__ int s_sorted[kMaxReqs];
  __shared__ int s_at[kMaxWorld * kMaxReqs];  // (rank, slot) -> request, -1 if unused
  const int tid = threadIdx.x;
  for (int i = tid; i < B; i += kPrepThreads) s_len[i] = seqlens_rows[i * next_n + next_n - 1];
  for (int i = tid; i < world * cap; i += kPrepThreads) s_at[i] = -1;
  __syncthreads();
  // descending by length, ties by batch position
  for (int i = tid; i < B; i += kPrepThreads) {
    const int li = s_len[i];
    int pos = 0;
    for (int j = 0; j < B; ++j) {
      const int lj = s_len[j];
      pos += (lj > li) || (lj == li && j < i);
    }
    s_sorted[pos] = i;
  }
  __syncthreads();
  if (tid == 0) {
    int64_t load[kMaxWorld];
    int cnt[kMaxWorld];
    for (int r = 0; r < world; ++r) load[r] = 0, cnt[r] = 0;
    for (int p = 0; p < B; ++p) {
      const int i = s_sorted[p];
      int best = -1;
      for (int r = 0; r < world; ++r)
        if (cnt[r] < cap && (best < 0 || load[r] < load[best])) best = r;
      s_at[best * cap + cnt[best]] = i;
      ++cnt[best];
      load[best] += s_len[i];
    }
  }
  __syncthreads();
  const int* mine = s_at + rank * cap;
  if (blockIdx.x == 0) {
    for (int s = tid; s < cap; s += kPrepThreads) {
      const int i = mine[s];
      req_ids[s] = i;
      ctx_local[s] = i >= 0 ? s_len[i] : 0;
    }
    for (int e = tid; e < cap * next_n; e += kPrepThreads) {
      const int i = mine[e / next_n];
      seqlens_local[e] = i >= 0 ? seqlens_rows[i * next_n + e % next_n] : 0;
    }
    const int per_rank = cap * next_n;
    for (int g = tid; g < world * per_rank; g += kPrepThreads) {
      const int r = g / per_rank, e = g % per_rank;
      const int i = s_at[r * cap + e / next_n];
      dst_rows[g] = i >= 0 ? i * next_n + e % next_n : B * next_n;
    }
  }
  // page-table rows: [0, cap) per request, [cap, cap + cap * next_n) per verify row
  const int n_copy = cap + cap * next_n;
  for (int q = blockIdx.x; q < n_copy; q += gridDim.x) {
    int i, t;
    int32_t* dst;
    if (q < cap) {
      i = mine[q], t = 0;
      dst = pt_req_local + q * pt_req_stride;
    } else {
      const int e = q - cap;
      i = mine[e / next_n], t = e % next_n;
      dst = pt_rows_local + e * pt_rows_stride;
    }
    if (i < 0) {
      for (int k = tid; k < nblk; k += kPrepThreads) dst[k] = 0;
    } else {
      const int32_t* src = block_tables + (static_cast<int64_t>(i) * next_n + t) * bt_stride;
      for (int k = tid; k < nblk; k += kPrepThreads) dst[k] = src[k];
    }
  }
}

// AITER allgather_vec<float, 4> with the destination row of every gathered row taken from dst_rows.
// kPacks > 0: compile-time 16-byte packs per row (512 for 2048 int32 top-k slots), else packs_per_row.
template <int ngpus, int kPacks>
__global__ void __launch_bounds__(kAgThreads, 1) allgather_rows_kernel(
    aiter::RankData* _dp,
    aiter::RankSignals sg,
    aiter::Signal* self_sg,
    int4* __restrict__ result,
    const int32_t* __restrict__ dst_rows,
    int rank,
    int size,            // 16-byte packs per rank
    int packs_per_row) {
  constexpr int tnum_gpu = kAgThreads / ngpus;
  const int warp_id = threadIdx.x / tnum_gpu;
  const int lane_id = threadIdx.x % tnum_gpu;
  const int tid = blockIdx.x * tnum_gpu + lane_id;
  const int stride = gridDim.x * tnum_gpu;
  const int4* ptrs[ngpus];
#pragma unroll
  for (int i = 0; i < ngpus; ++i) ptrs[i] = reinterpret_cast<const int4*>(_dp->ptrs[i]);
  const int ppr = kPacks > 0 ? kPacks : packs_per_row;
  const int32_t* dst_of = dst_rows + warp_id * (size / ppr);
  aiter::start_sync<ngpus>(sg, self_sg, rank);
  // dst_rows maps unused slots to the trash row past the output rows, so the copy has no branch
  for (int idx = tid; idx < size; idx += stride) {
    result[static_cast<int64_t>(dst_of[idx / ppr]) * ppr + idx % ppr] = ptrs[warp_id][idx];
  }
  aiter::end_sync<ngpus, true>(sg, self_sg, rank);
}

}  // namespace dsa_verify_balanced_split

struct DsaVerifyBalancedSplit {
  static void prep(
      const tvm::ffi::TensorView seqlens_rows,
      const tvm::ffi::TensorView block_tables,
      int64_t next_n,
      int64_t world,
      int64_t rank,
      int64_t cap,
      const tvm::ffi::TensorView req_ids,
      const tvm::ffi::TensorView ctx_local,
      const tvm::ffi::TensorView seqlens_local,
      const tvm::ffi::TensorView pt_req_local,
      const tvm::ffi::TensorView pt_rows_local,
      const tvm::ffi::TensorView dst_rows) {
    using namespace host;
    namespace impl = dsa_verify_balanced_split;
    const int64_t rows = seqlens_rows.size(0);
    const int64_t B = rows / next_n;
    const int64_t nblk = block_tables.size(1);
    RuntimeCheck(B * next_n == rows && 1 <= B && B <= impl::kMaxReqs, "verify rows must be B * next_n, B <= 256");
    RuntimeCheck(2 <= world && world <= impl::kMaxWorld && 0 <= rank && rank < world, "bad world / rank");
    RuntimeCheck(cap * world >= B && cap <= impl::kMaxReqs, "per-rank capacity too small");
    RuntimeCheck(block_tables.size(0) >= rows && block_tables.stride(1) == 1, "block_tables must be [rows, nblk]");
    RuntimeCheck(
        pt_req_local.size(0) == cap && pt_req_local.size(1) == nblk && pt_req_local.stride(1) == 1 &&
            pt_rows_local.size(0) == cap * next_n && pt_rows_local.size(1) == nblk && pt_rows_local.stride(1) == 1,
        "local page tables must be [cap(, * next_n), nblk]");
    RuntimeCheck(
        req_ids.numel() == cap && ctx_local.numel() == cap && seqlens_local.numel() == cap * next_n &&
            dst_rows.numel() == world * cap * next_n,
        "local tensor sizes");
    const int grid = static_cast<int>(std::min<int64_t>(cap * (next_n + 1), 64));
    LaunchKernel(dim3(grid), dim3(impl::kPrepThreads), seqlens_rows.device())(
        impl::prep_kernel,
        static_cast<const int32_t*>(seqlens_rows.data_ptr()),
        static_cast<const int32_t*>(block_tables.data_ptr()),
        static_cast<int64_t>(block_tables.stride(0)),
        static_cast<int>(B),
        static_cast<int>(next_n),
        static_cast<int>(world),
        static_cast<int>(rank),
        static_cast<int>(cap),
        static_cast<int>(nblk),
        static_cast<int32_t*>(req_ids.data_ptr()),
        static_cast<int32_t*>(ctx_local.data_ptr()),
        static_cast<int32_t*>(seqlens_local.data_ptr()),
        static_cast<int32_t*>(pt_req_local.data_ptr()),
        static_cast<int64_t>(pt_req_local.stride(0)),
        static_cast<int32_t*>(pt_rows_local.data_ptr()),
        static_cast<int64_t>(pt_rows_local.stride(0)),
        static_cast<int32_t*>(dst_rows.data_ptr()));
  }

  // `comm` is AITER's CustomAllreduce*; `registered` is its registered input pool, into which the input is staged
  // outside graph capture (0 while capturing: capture registers the input itself).
  static void allgather_rows(
      int64_t comm,
      const tvm::ffi::TensorView input,
      const tvm::ffi::TensorView output,
      const tvm::ffi::TensorView dst_rows,
      int64_t registered,
      int64_t registered_bytes) {
    using namespace host;
    namespace impl = dsa_verify_balanced_split;
    auto* communicator = reinterpret_cast<aiter::CustomAllreduce*>(comm);
    const int world = communicator->world_size_;
    RuntimeCheck(world == 4, "allgather_rows is built for TP4");
    RuntimeCheck(input.dim() == 2 && output.dim() == 2 && input.size(1) == output.size(1), "2-D rows");
    RuntimeCheck(input.stride(1) == 1 && output.stride(1) == 1 && input.stride(0) == input.size(1) &&
                     output.stride(0) == output.size(1),
                 "contiguous rows");
    const int64_t row_bytes = input.size(1) * ((input.dtype().bits + 7) / 8);
    RuntimeCheck(row_bytes % 16 == 0, "row bytes must be a multiple of 16");
    RuntimeCheck(dst_rows.numel() == world * input.size(0), "one destination per gathered row");
    RuntimeCheck(output.size(0) >= 1, "output carries the trash row last");
    const int64_t bytes = input.size(0) * row_bytes;
    const auto stream = LaunchKernel::resolve_device(input.device());
    void* values = input.data_ptr();
    if (registered != 0) {
      RuntimeCheck(bytes <= registered_bytes, "all-gather input pool is too small");
      values = reinterpret_cast<void*>(registered);
      RuntimeDeviceCheck(hipMemcpyAsync(values, input.data_ptr(), bytes, hipMemcpyDeviceToDevice, stream));
    }
    aiter::RankData* peers = communicator->get_buffer_RD(stream, values);
    const int size = static_cast<int>(bytes / 16);
    const int tnum_per_block = impl::kAgThreads / world;
    const int grid = std::min((size + tnum_per_block - 1) / tnum_per_block, 80);
    auto launch = [&](auto kernel) {
      LaunchKernel(dim3(grid), dim3(impl::kAgThreads), stream)(
          kernel,
          peers,
          communicator->sg_,
          communicator->self_sg_,
          static_cast<int4*>(output.data_ptr()),
          static_cast<const int32_t*>(dst_rows.data_ptr()),
          communicator->rank_,
          size,
          static_cast<int>(row_bytes / 16));
    };
    if (row_bytes == 512 * 16) {
      launch(impl::allgather_rows_kernel<4, 512>);
    } else {
      launch(impl::allgather_rows_kernel<4, 0>);
    }
  }
};

}  // namespace sglang
