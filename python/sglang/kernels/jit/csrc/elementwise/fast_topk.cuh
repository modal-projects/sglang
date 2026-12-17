// Radix-select fast top-k: for each row b, select the kTopK largest scores in
// [row_starts[b], row_starts[b] + lengths[b]) and write their indices relative to
// row_starts[b] in ascending order. Equal scores keep the smaller index.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

namespace sglang {

namespace fast_topk_detail {

constexpr uint32_t kThreadsPerBlock = 1024;
// A radix pass buffers the candidates of its threshold bin: 4K entries per round
// (2 rounds = 8K entries = 32KB). A bin with more candidates is scanned from the row.
constexpr size_t kSmemBytes = 8 * 1024 * sizeof(uint32_t);  // 32KB

struct FastTopKParams {
  const float* __restrict__ input;         // [B, input_stride]
  const int32_t* __restrict__ row_starts;  // [B]
  int32_t* __restrict__ indices;           // [B, kTopK]
  const int32_t* __restrict__ lengths;     // [B]
  int64_t input_stride;
};

// -0.0 equals +0.0, so both get the key of +0.0.
SGL_DEVICE auto fold_zero(float x) -> float {
  return __float_as_uint(x) == 0x80000000u ? 0.0f : x;
}

SGL_DEVICE auto convert_to_uint8(float x) -> uint8_t {
  const __half h = __float2half_rn(fold_zero(x));
  const uint16_t bits = __half_as_ushort(h);
  const uint16_t key = (bits & 0x8000) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits | 0x8000);
  return static_cast<uint8_t>(key >> 8);
}

SGL_DEVICE auto convert_to_uint32(float x) -> uint32_t {
  const uint32_t bits = __float_as_uint(fold_zero(x));
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

constexpr int kRefineRounds = 8;

// Score bits, then the inverted index, so equal scores keep the smaller index.
SGL_DEVICE auto refine_key(float x, int idx) -> uint64_t {
  return (static_cast<uint64_t>(convert_to_uint32(x)) << 32) | ~static_cast<uint32_t>(idx);
}

SGL_DEVICE auto refine_bin(uint64_t key, int round) -> int {
  return static_cast<int>((key << (8 * round)) >> 56);
}

// When length <= kTopK, write the indices directly.
template <int kTopK>
SGL_DEVICE void naive_topk(int32_t* __restrict__ indice, int32_t length) {
  const auto tid = threadIdx.x;
  for (int i = tid; i < kTopK; i += kThreadsPerBlock) {
    indice[i] = (i < length) ? i : -1;
  }
}

// Radix-select top-k. Assumes length > kTopK (checked by the caller).
template <int kTopK>
SGL_DEVICE void radix_select_topk(const float* __restrict__ input, int* __restrict__ index, int row_start, int length) {
  int topk = kTopK;
  constexpr auto BLOCK_SIZE = kThreadsPerBlock;
  constexpr auto RADIX = 256;
  constexpr auto SMEM_INPUT_SIZE = kSmemBytes / (2 * sizeof(int));

  alignas(128) __shared__ int s_histogram_buf[2][RADIX + 128];
  alignas(128) __shared__ int s_counter;
  alignas(128) __shared__ int s_threshold_bin_id;
  alignas(128) __shared__ int s_num_input[2];

  auto& s_histogram = s_histogram_buf[0];
  // allocate for two rounds
  extern __shared__ int s_input_idx[][SMEM_INPUT_SIZE];

  const int tx = threadIdx.x;

  // stage 1: 8bit coarse histogram
  if (tx < RADIX + 1) s_histogram[tx] = 0;
  __syncthreads();

  for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
    const auto bin = convert_to_uint8(input[idx + row_start]);
    ::atomicAdd(&s_histogram[bin], 1);
  }
  __syncthreads();

  const auto run_cumsum = [&] {
#pragma unroll 8
    for (int i = 0; i < 8; ++i) {
      static_assert(1 << 8 == RADIX);
      if (tx < RADIX) {
        const auto j = 1 << i;
        const auto k = i & 1;
        auto value = s_histogram_buf[k][tx];
        if (tx < RADIX - j) {
          value += s_histogram_buf[k][tx + j];
        }
        s_histogram_buf[k ^ 1][tx] = value;
      }
      __syncthreads();
    }
  };

  run_cumsum();
  if (tx < RADIX && s_histogram[tx] > topk && s_histogram[tx + 1] <= topk) {
    s_threshold_bin_id = tx;
    s_num_input[0] = 0;
    s_counter = 0;
  }
  __syncthreads();

  const auto coarse_bin = s_threshold_bin_id;
  topk -= s_histogram[coarse_bin + 1];
  const auto fits_buffer = [&](int bin) { return s_histogram[bin] - s_histogram[bin + 1] <= int(SMEM_INPUT_SIZE); };
  bool buffered = fits_buffer(coarse_bin);

  const auto keep_for_round = [&](int idx, uint64_t key, int round) {
    if (buffered) {
      const auto pos = ::atomicAdd(&s_num_input[round % 2], 1);
      s_input_idx[round % 2][pos] = idx;
    }
    // fuse the histogram computation here
    ::atomicAdd(&s_histogram[refine_bin(key, round)], 1);
  };

  if (topk == 0) {
    for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
      const auto bin = static_cast<int>(convert_to_uint8(input[idx + row_start]));
      if (bin > coarse_bin) {
        const auto pos = ::atomicAdd(&s_counter, 1);
        index[pos] = idx;
      }
    }
    __syncthreads();
    return;
  } else {
    __syncthreads();
    if (tx < RADIX + 1) {
      s_histogram[tx] = 0;
    }
    __syncthreads();

    for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
      const auto raw_input = input[idx + row_start];
      const auto bin = static_cast<int>(convert_to_uint8(raw_input));
      if (bin > coarse_bin) {
        const auto pos = ::atomicAdd(&s_counter, 1);
        index[pos] = idx;
      } else if (bin == coarse_bin) {
        keep_for_round(idx, refine_key(raw_input, idx), 0);
      }
    }
    __syncthreads();
  }

  // stage 2: refine with 8bit radix passes
  uint64_t prefix = 0;
#pragma unroll 4
  for (int round = 0; round < kRefineRounds; ++round) {
    const bool from_buffer = buffered;

    run_cumsum();
    if (tx < RADIX && s_histogram[tx] > topk && s_histogram[tx + 1] <= topk) {
      s_threshold_bin_id = tx;
      s_num_input[(round + 1) % 2] = 0;
    }
    __syncthreads();

    const auto threshold_bin = s_threshold_bin_id;
    topk -= s_histogram[threshold_bin + 1];
    buffered = fits_buffer(threshold_bin);
    // Keys are unique, so the last round always reaches topk == 0; the round test
    // keeps refine_bin's shift below 64.
    const bool done = topk == 0 || round == kRefineRounds - 1;

    if (!done) {
      __syncthreads();
      if (tx < RADIX + 1) {
        s_histogram[tx] = 0;
      }
      __syncthreads();
    }
    const auto visit = [&](int idx, uint64_t key) {
      const auto bin = refine_bin(key, round);
      if (bin > threshold_bin) {
        const auto pos = ::atomicAdd(&s_counter, 1);
        index[pos] = idx;
      } else if (bin == threshold_bin && !done) {
        keep_for_round(idx, key, round + 1);
      }
    };
    if (from_buffer) {
      const auto num_input = s_num_input[round % 2];
      for (int i = tx; i < num_input; i += BLOCK_SIZE) {
        const auto idx = s_input_idx[round % 2][i];
        visit(idx, refine_key(input[idx + row_start], idx));
      }
    } else {
      for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
        const auto raw_input = input[idx + row_start];
        const auto key = refine_key(raw_input, idx);
        const bool in_prefix = round == 0 || (key >> (64 - 8 * round)) == prefix;
        if (static_cast<int>(convert_to_uint8(raw_input)) == coarse_bin && in_prefix) {
          visit(idx, key);
        }
      }
    }
    __syncthreads();
    if (done) {
      break;
    }
    prefix = (prefix << 8) | static_cast<uint64_t>(threshold_bin);
  }
}

// Bitonic sort in the dynamic shared memory radix_select_topk used for candidates.
template <int kTopK>
SGL_DEVICE void sort_ascending(int32_t* __restrict__ index) {
  static_assert((kTopK & (kTopK - 1)) == 0 && kTopK * sizeof(int32_t) <= kSmemBytes);
  extern __shared__ int32_t s_sorted[];
  const int tx = threadIdx.x;

  for (int i = tx; i < kTopK; i += kThreadsPerBlock) {
    s_sorted[i] = index[i];
  }
  __syncthreads();
  for (int run = 2; run <= kTopK; run <<= 1) {
    for (int gap = run >> 1; gap > 0; gap >>= 1) {
      for (int pair = tx; pair < kTopK / 2; pair += kThreadsPerBlock) {
        const int low = ((pair & ~(gap - 1)) << 1) | (pair & (gap - 1));
        const int high = low | gap;
        const auto a = s_sorted[low];
        const auto b = s_sorted[high];
        const bool ascending = (low & run) == 0;
        if ((a > b) == ascending) {
          s_sorted[low] = b;
          s_sorted[high] = a;
        }
      }
      __syncthreads();
    }
  }
  for (int i = tx; i < kTopK; i += kThreadsPerBlock) {
    index[i] = s_sorted[i];
  }
}

template <int kTopK, bool kUsePDL>
__global__ __launch_bounds__(fast_topk_detail::kThreadsPerBlock) void fast_topk_kernel(
    const fast_topk_detail::FastTopKParams __grid_constant__ params) {
  using namespace fast_topk_detail;
  device::PDLWaitPrimary<kUsePDL>();

  const auto bid = static_cast<uint64_t>(blockIdx.x);
  const auto row_start = params.row_starts[bid];
  const auto length = params.lengths[bid];
  const auto indice = params.indices + bid * kTopK;
  const auto score = params.input + bid * params.input_stride;
  if (length <= kTopK) {
    naive_topk<kTopK>(indice, length);
  } else {
    radix_select_topk<kTopK>(score, indice, row_start, length);
    sort_ascending<kTopK>(indice);
  }

  device::PDLTriggerSecondary<kUsePDL>();
}

}  // namespace fast_topk_detail

/**
 * \brief Per-row top-k selection over ragged rows of a fp32 score matrix.
 *
 * Row b selects the kTopK largest values in
 * score[b, row_starts[b] : row_starts[b] + lengths[b]) and writes their
 * indices (relative to row_starts[b]) into indices[b]. Unfilled slots are
 * -1 when lengths[b] < kTopK.
 */
template <int kTopK, bool kUsePDL>
struct FastTopKKernel {
  static constexpr auto kernel = fast_topk_detail::fast_topk_kernel<kTopK, kUsePDL>;

  static void
  run(const tvm::ffi::TensorView score,
      const tvm::ffi::TensorView row_starts,
      const tvm::ffi::TensorView indices,
      const tvm::ffi::TensorView lengths) {
    using namespace host;
    auto B = SymbolicSize{"batch"};
    auto L = SymbolicSize{"length"};
    auto S = SymbolicSize{"input_stride"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({B, L})  // score
        .with_strides({S, 1})
        .with_dtype<fp32_t>()
        .with_device(device)
        .verify(score);
    TensorMatcher({B})  // row_starts
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(row_starts);
    TensorMatcher({B, kTopK})  // indices
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(indices);
    TensorMatcher({B})  // lengths
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(lengths);

    const auto params = fast_topk_detail::FastTopKParams{
        .input = static_cast<const float*>(score.data_ptr()),
        .row_starts = static_cast<const int32_t*>(row_starts.data_ptr()),
        .indices = static_cast<int32_t*>(indices.data_ptr()),
        .lengths = static_cast<const int32_t*>(lengths.data_ptr()),
        .input_stride = S.unwrap(),
    };

    const auto num_rows = static_cast<uint32_t>(B.unwrap());
    LaunchKernel(num_rows, fast_topk_detail::kThreadsPerBlock, device.unwrap(), fast_topk_detail::kSmemBytes)
        .enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace sglang
