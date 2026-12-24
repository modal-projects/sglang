#pragma once

#include "custom_all_reduce.cuh"

namespace sglang {

struct BlockLayout {
  uint32_t peer_stride;
  uint32_t row_stride;
  SGL_DEVICE uint32_t operator()(uint32_t peer, uint32_t row) const {
    return peer * peer_stride + row * row_stride;
  }
};

template <uint32_t kWorldSize>
struct AllToAllPushParams {
  const void* __restrict__ input;
  void* __restrict__ output;
  BlockLayout source;
  BlockLayout target;
  uint32_t rows;
  uint32_t width;
  uint32_t rank;
  PushWorkSpace<kWorldSize> ws;
};

template <uint32_t kWorldSize, bool kUsePDL>
ALL_REDUCE_KERNEL void all_to_all_push_kernel(const __grid_constant__ AllToAllPushParams<kWorldSize> params) {
  using namespace device;
  using vec_t = AlignedVector<packed_t<bf16_t>, 4>;
  const auto r = params.rank;
  const auto width = params.width;
  const auto slot_vecs = params.rows * width;
  const auto num_vecs = kWorldSize * slot_vecs;
  const auto num_threads = blockDim.x * gridDim.x;
  const auto global_warp_id = blockIdx.x + gridDim.x * (threadIdx.x / kWarpThreads);
  const auto global_tid = global_warp_id * kWarpThreads + threadIdx.x % kWarpThreads;
  PDLWaitPrimary<kUsePDL>();
  const auto epoch = distributed::PushEpoch<kWorldSize>{params.ws};

  for (auto vid = global_tid; vid < num_vecs; vid += num_threads) {
    const auto peer = vid / slot_vecs;
    const auto j = vid % slot_vecs;
    vec_t vec;
    vec.load(params.input, params.source(peer, j / width) * width + j % width);
    PushLamport<bf16_t, true>::encode(vec.data());
    if (peer == r) {
      PushLamport<bf16_t, true>::decode(vec.data());
      vec.store(params.output, params.target(peer, j / width) * width + j % width);
    } else {
      ptx::st_relaxed_16B(vec, epoch.slot_ptr(/*dst=*/peer, /*src=*/r), j);
    }
  }

  vec_t empty;
  PushLamport<bf16_t, true>::fill_pos_zero(empty.data());
  for (auto vid = global_tid; vid < num_vecs; vid += num_threads) {
    const auto peer = vid / slot_vecs;
    const auto j = vid % slot_vecs;
    if (peer == r) continue;
    const auto slot = epoch.slot_ptr(/*dst=*/r, /*src=*/peer);
    vec_t vec;
    do {
      ptx::ld_relaxed_16B(vec, slot, j);
    } while (PushLamport<bf16_t, true>::has_pos_zero(vec.data()));
    PushLamport<bf16_t, true>::decode(vec.data());
    vec.store(params.output, params.target(peer, j / width) * width + j % width);
    ptx::st_global_16B(empty, slot, j);
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  epoch.commit();
}

template <uint32_t kWorldSize, bool kUsePDL>
struct AllToAllPushKernel {
  using Tensor = tvm::ffi::Tensor;

  static void
  run(const CommunicatorRef comm_ref,
      const Tensor in,
      const Tensor out,
      int64_t rows,
      int64_t source_peer,
      int64_t source_row,
      int64_t target_peer,
      int64_t target_row) {
    using namespace host;
    const auto& push = comm_ref.get()->get_push_obj();
    for (const auto& x : {in, out}) {
      CHECK_HOST(x.IsContiguous() && is_type<bf16_t>(x.dtype()) && x.device().device_type == kDLGPU);
      CHECK_HOST(reinterpret_cast<intptr_t>(x.data_ptr()) % 16 == 0);
    }
    const int64_t blocks = rows * kWorldSize;
    const int64_t out_vecs = out.numel() / 8;
    CHECK_HOST(rows > 0 && out_vecs > 0 && out.numel() % 8 == 0 && out_vecs % blocks == 0) << out.numel();
    const int64_t width = out_vecs / blocks;
    CHECK_HOST(source_peer >= 0 && source_row >= 0);
    const auto last_source = (kWorldSize - 1) * source_peer + (rows - 1) * source_row;
    CHECK_HOST((last_source + 1) * width * 8 <= in.numel());
    CHECK_HOST((target_peer == rows && target_row == 1) || (target_peer == 1 && target_row == kWorldSize))
        << "Expected dense target strides (rows, 1) or (1, world_size)";
    const auto params = AllToAllPushParams<kWorldSize>{
        .input = in.data_ptr(),
        .output = out.data_ptr(),
        .source = {static_cast<uint32_t>(source_peer), static_cast<uint32_t>(source_row)},
        .target = {static_cast<uint32_t>(target_peer), static_cast<uint32_t>(target_row)},
        .rows = static_cast<uint32_t>(rows),
        .width = static_cast<uint32_t>(width),
        .rank = push.rank,
        .ws = push.template get_workspace<kWorldSize>(rows * width * 16),
    };
    LaunchKernel(push.default_blocks, choose_block_size(out_vecs), LaunchKernel::resolve_device(in.device()))
        .enable_pdl(kUsePDL)(all_to_all_push_kernel<kWorldSize, kUsePDL>, params);
  }
};

}  // namespace sglang
