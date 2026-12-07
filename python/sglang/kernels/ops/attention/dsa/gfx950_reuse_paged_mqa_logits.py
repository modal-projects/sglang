"""K-reuse DSA indexer logits for gfx950 (Gluon), for target-verify batches (next_n draft tokens per request).

SGLang flattens verify rows (q.unsqueeze(1)) and launches aiter's preshuffle kernel with one program per (row, KV split),
so every draft token of a request streams that request's K cache. This kernel keeps aiter's gfx950 two-stage pipeline
and preshuffled page addressing unchanged but launches one program per (request, KV split): each K half-tile is loaded
once and scored against all NN token query tiles, which are staged once in LDS. Per token the math is the production
math (q.k * k_scale, relu, * head weight, sum over 32 heads); token t sees positions <= ctx_len - NN + t.

Work is split context-proportionally (balanced=True, default): the batch's ChunkK chunks are cut into ~num_programs equal
ranges, each inside one request, so one long request in a mixed batch does not set the kernel's tail (an equal split per
request runs ~1.05-1.5x the production call on live-like context mixes vs ~2.3x when balanced).

reuse_paged_mqa_logits(q[bs*NN, H, D] fp8, kv_cache[pages, 64, 1, 132] u8 (preshuffled), w[bs*NN, H] f32,
                       ctx_len_req[bs] i32 (length of the request's last verify row), block_table_req[bs, nblk] i32,
                       max_model_len, NN) -> logits[bs*NN, max_model_len] f32
"""
import functools

import torch
import triton
import triton.language as tl
from aiter.ops.triton.gluon.pa_decode_gluon import get_cdna_version
from aiter.ops.triton.gluon.pa_mqa_logits import _Use_2d_instr_shape_mfma_layout, _sum_combine
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def _score_tokens(q_smem, w_smem, mfma_k, k_scale_f, zero, out_ptr, stride_out, row0, cols, store_lo, max_model_len,
                  context_length, NN: gl.constexpr, mfma_layout_a: gl.constexpr, layout_scale: gl.constexpr):
    for t in tl.static_range(NN):
        q_t = q_smem.index(t).load(layout=mfma_layout_a)
        w_t = w_smem.index(t).load(layout=layout_scale)
        o = gl.amd.cdna3.mfma(q_t, mfma_k, zero)
        o = o * k_scale_f[None, :]
        o = gl.maximum(o, 0.0)
        o = o * w_t[:, None]
        logits = gl.reduce(o, axis=0, combine_fn=_sum_combine)
        logits = tl.where(cols <= context_length - NN + t, logits, float("-inf"))
        gl.amd.cdna3.buffer_store(logits, ptr=out_ptr + (row0 + t).to(tl.int64) * stride_out, offsets=cols,
                                  mask=(cols >= store_lo) & (cols < max_model_len))


@gluon.jit
def _reuse_paged_mqa_logits_gfx950(
    batch_size, Q_buffer, stride_q_row, stride_q_heads, KV_buffer, stride_k_seq, scale_buffer, stride_scale_seq,
    context_len_ptr, kv_indices, weights, stride_w_row, OutLogits_buffer, stride_out_batch, max_model_len, max_block_len,
    SplitKV,
    req_idx,
    NN: gl.constexpr, NN_ALLOC: gl.constexpr, ChunkQ: gl.constexpr, ChunkK: gl.constexpr, HiddenDim: gl.constexpr,
    KVBlockSize: gl.constexpr, CDNA_VERSION: gl.constexpr, BALANCED: gl.constexpr = False, BS_PAD: gl.constexpr = 16,
    INDIRECT: gl.constexpr = False,
):
    NumWarps: gl.constexpr = 4
    ThreadsPerWarp: gl.constexpr = 64
    ValQMPerThread: gl.constexpr = ChunkQ // (NumWarps * ThreadsPerWarp // (HiddenDim // 16))
    layout_q: gl.constexpr = gl.BlockedLayout(size_per_thread=[ValQMPerThread, 16],
                                              threads_per_warp=[ThreadsPerWarp // (HiddenDim // 16), HiddenDim // 16],
                                              warps_per_cta=[NumWarps, 1], order=[1, 0])
    ChunkKPerStage: gl.constexpr = ChunkK // 2
    MFMAPerWarp: gl.constexpr = ChunkKPerStage // 16 // NumWarps
    if _Use_2d_instr_shape_mfma_layout:
        mfma_layout: gl.constexpr = gl.amd.AMDMFMALayout(version=CDNA_VERSION, instr_shape=[16, 16], transposed=False,
                                                         warps_per_cta=[1, NumWarps], tiles_per_warp=[1, MFMAPerWarp])
    else:
        mfma_layout: gl.constexpr = gl.amd.AMDMFMALayout(version=CDNA_VERSION, instr_shape=[16, 16, 32], transposed=False,
                                                         warps_per_cta=[1, NumWarps], tiles_per_warp=[1, MFMAPerWarp])
    mfma_layout_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma_layout, k_width=16)
    mfma_layout_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma_layout, k_width=16)
    layout_scale: gl.constexpr = gl.SliceLayout(1, mfma_layout)
    layout_w: gl.constexpr = gl.BlockedLayout(size_per_thread=[1], threads_per_warp=[ThreadsPerWarp],
                                              warps_per_cta=[NumWarps], order=[0])
    SMEM: gl.constexpr = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
    SMEM_W: gl.constexpr = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[0])

    ContextBlockPerChunkK: gl.constexpr = ChunkK // KVBlockSize
    ShuffleRows: gl.constexpr = min(KVBlockSize, 16)
    slice_b: gl.constexpr = gl.SliceLayout(0, mfma_layout_b)
    slice_o: gl.constexpr = gl.SliceLayout(0, mfma_layout)

    pid = tl.program_id(0)
    if BALANCED:
        # context-proportional schedule: the batch's ChunkK chunks are cut into ranges of cpp chunks (cpp chosen so there
        # are ~SplitKV ranges in total) and each program takes one range inside one request, so a long request no longer
        # sets the kernel's tail. Request r owns ceil(chunks_r / cpp) consecutive program ids.
        # all scalar (unrolled scalar loads + SALU) so the request id / range stay wave-uniform; a cross-lane reduction
        # here makes the compiler treat every later buffer address as divergent
        total_chunks = pid * 0
        for i in tl.static_range(BS_PAD):
            total_chunks += tl.cdiv(gl.load(context_len_ptr + i, mask=i < batch_size, other=0), ChunkK)
        cpp = max(tl.cdiv(total_chunks, SplitKV), 1)
        acc = pid * 0
        pid_batch = pid * 0
        local = pid * 0
        for i in tl.static_range(BS_PAD):
            n_i = tl.cdiv(tl.cdiv(gl.load(context_len_ptr + i, mask=i < batch_size, other=0), ChunkK), cpp)
            hit = (pid >= acc) & (pid < acc + n_i)
            pid_batch = tl.where(hit, i, pid_batch)
            local = tl.where(hit, pid - acc, local)
            acc += n_i
        if pid >= acc:
            return
        context_length = gl.load(context_len_ptr + pid_batch)
        split_context_start = local * cpp * ChunkK
        split_context_length = min(context_length - split_context_start, cpp * ChunkK)
    else:
        pid_batch = pid % batch_size
        pid_split_kv = pid // batch_size
        context_length = gl.load(context_len_ptr + pid_batch)

        context_chunk_num = tl.cdiv(context_length, ChunkK)
        split_context_chunk_num = context_chunk_num // SplitKV
        residual_context_chunks = context_chunk_num % SplitKV
        split_context_start = (pid_split_kv * split_context_chunk_num * ChunkK
                               + min(pid_split_kv, residual_context_chunks) * ChunkK)
        split_context_length = min(context_length - split_context_start,
                                   split_context_chunk_num * ChunkK + (ChunkK if pid_split_kv < residual_context_chunks else 0))
    if split_context_length <= 0:
        return
    split_context_block = tl.cdiv(split_context_length, KVBlockSize)
    split_context_length = split_context_block * KVBlockSize
    residual_context_blocks = (ContextBlockPerChunkK - split_context_block % ContextBlockPerChunkK) % ContextBlockPerChunkK
    residual_context = residual_context_blocks * KVBlockSize
    end = split_context_start + split_context_length

    # stage the request's NN query tiles and head weights in LDS once
    q_smem = gl.allocate_shared_memory(Q_buffer.type.element_ty, [NN_ALLOC, ChunkQ, HiddenDim], SMEM)
    w_smem = gl.allocate_shared_memory(weights.type.element_ty, [NN_ALLOC, ChunkQ], SMEM_W)
    row0 = pid_batch * NN
    # INDIRECT: request pid_batch's q / head-weight rows sit at request req_idx[pid_batch] of the full batch
    q_row0 = gl.load(req_idx + pid_batch) * NN if INDIRECT else row0
    for t in tl.static_range(NN):
        q_t = gl.amd.cdna3.buffer_load(
            ptr=Q_buffer,
            offsets=(q_row0 + t) * stride_q_row
            + (gl.arange(0, ChunkQ, layout=gl.SliceLayout(1, layout_q)) * stride_q_heads)[:, None]
            + gl.arange(0, HiddenDim, layout=gl.SliceLayout(0, layout_q))[None, :])
        q_smem.index(t).store(q_t)
        w_t = gl.amd.cdna3.buffer_load(ptr=weights, offsets=(q_row0 + t) * stride_w_row + gl.arange(0, ChunkQ, layout=layout_w))
        w_smem.index(t).store(w_t)
    gl.barrier()

    offset_k_fixed = (
        gl.arange(0, HiddenDim, layout=gl.SliceLayout(1, mfma_layout_b)) % 16
        + gl.arange(0, HiddenDim, layout=gl.SliceLayout(1, mfma_layout_b)) // 16 * (ShuffleRows * 16)
    )[:, None] + (
        gl.arange(0, ChunkKPerStage, layout=slice_b) % ShuffleRows * 16
        + gl.arange(0, ChunkKPerStage, layout=slice_b) % KVBlockSize // ShuffleRows * ShuffleRows * HiddenDim
    )[None, :]
    col_b = gl.arange(0, ChunkKPerStage, layout=slice_b)
    col_o = gl.arange(0, ChunkKPerStage, layout=slice_o)
    zero = gl.zeros((ChunkQ, ChunkKPerStage), dtype=tl.float32, layout=mfma_layout)

    context_idx = split_context_start - residual_context
    mask0 = (context_idx // KVBlockSize + col_b // KVBlockSize) >= split_context_start // KVBlockSize
    idx0 = gl.amd.cdna3.buffer_load(ptr=kv_indices, offsets=pid_batch * max_block_len + context_idx // KVBlockSize
                                    + col_b // KVBlockSize, mask=mask0)
    mask1 = ((context_idx + ChunkKPerStage) // KVBlockSize + col_b // KVBlockSize) >= split_context_start // KVBlockSize
    idx1 = gl.amd.cdna3.buffer_load(ptr=kv_indices, offsets=pid_batch * max_block_len
                                    + (context_idx + ChunkKPerStage) // KVBlockSize + col_b // KVBlockSize, mask=mask1)
    idx0 = tl.where(mask0, idx0, 0)
    k_next_0 = gl.load(KV_buffer + offset_k_fixed + idx0.to(gl.int64)[None, :] * stride_k_seq)
    ks_next_0 = gl.load(scale_buffer + idx0.to(gl.int64) * stride_scale_seq + col_b % KVBlockSize)
    if context_idx + ChunkK < end:
        idx0 = gl.amd.cdna3.buffer_load(ptr=kv_indices, offsets=pid_batch * max_block_len
                                        + (context_idx + ChunkK) // KVBlockSize + col_b // KVBlockSize)
    k = k_next_0
    ks = ks_next_0
    idx1 = tl.where(mask1, idx1, 0)
    k_next_1 = gl.load(KV_buffer + offset_k_fixed + idx1.to(gl.int64)[None, :] * stride_k_seq)
    ks_next_1 = gl.load(scale_buffer + idx1.to(gl.int64) * stride_scale_seq + col_b % KVBlockSize)
    _score_tokens(q_smem, w_smem, gl.convert_layout(k, mfma_layout_b), gl.convert_layout(ks, slice_o), zero,
                  OutLogits_buffer, stride_out_batch, row0, context_idx + col_o, split_context_start, max_model_len,
                  context_length, NN, mfma_layout_a, layout_scale)

    for context_idx in range(split_context_start - residual_context, end - ChunkK, ChunkK):
        k = k_next_1
        ks = ks_next_1
        idx1 = gl.amd.cdna3.buffer_load(ptr=kv_indices, offsets=pid_batch * max_block_len
                                        + (context_idx + ChunkK + ChunkKPerStage) // KVBlockSize + col_b // KVBlockSize)
        k_next_0 = gl.load(KV_buffer + offset_k_fixed + idx0.to(gl.int64)[None, :] * stride_k_seq)
        ks_next_0 = gl.load(scale_buffer + idx0.to(gl.int64) * stride_scale_seq + col_b % KVBlockSize)
        _score_tokens(q_smem, w_smem, gl.convert_layout(k, mfma_layout_b), gl.convert_layout(ks, slice_o), zero,
                      OutLogits_buffer, stride_out_batch, row0, context_idx + ChunkKPerStage + col_o, split_context_start,
                      max_model_len, context_length, NN, mfma_layout_a, layout_scale)
        k = k_next_0
        ks = ks_next_0
        if context_idx + ChunkK + ChunkK < end:
            idx0 = gl.amd.cdna3.buffer_load(ptr=kv_indices, offsets=pid_batch * max_block_len
                                            + (context_idx + ChunkK + ChunkK) // KVBlockSize + col_b // KVBlockSize)
        k_next_1 = gl.load(KV_buffer + offset_k_fixed + idx1.to(gl.int64)[None, :] * stride_k_seq)
        ks_next_1 = gl.load(scale_buffer + idx1.to(gl.int64) * stride_scale_seq + col_b % KVBlockSize)
        _score_tokens(q_smem, w_smem, gl.convert_layout(k, mfma_layout_b), gl.convert_layout(ks, slice_o), zero,
                      OutLogits_buffer, stride_out_batch, row0, context_idx + ChunkK + col_o, split_context_start,
                      max_model_len, context_length, NN, mfma_layout_a, layout_scale)

    context_idx = end - ChunkK
    _score_tokens(q_smem, w_smem, gl.convert_layout(k_next_1, mfma_layout_b), gl.convert_layout(ks_next_1, slice_o), zero,
                  OutLogits_buffer, stride_out_batch, row0, context_idx + ChunkKPerStage + col_o, split_context_start,
                  max_model_len, context_length, NN, mfma_layout_a, layout_scale)


@functools.lru_cache(maxsize=None)
def _num_cus(device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def reuse_paged_mqa_logits(q_fp8, kv_cache, weights, ctx_len_req, block_table_req, max_model_len, NN, ChunkK=256,
                           split_kv=None, waves_per_eu=2, out=None, balanced=True, num_programs=None, req_idx=None):
    """balanced: context-proportional schedule over ~num_programs programs (default 2 x CUs x waves_per_eu).
    req_idx: [bs] int32; scores request req_idx[i] of the full-batch q_fp8 / weights as output request i (its context
    length and block table at ctx_len_req[i] / block_table_req[i]); -1 entries need a zero context length."""
    rows, heads, hidden = q_fp8.shape
    bs = rows // NN if req_idx is None else req_idx.shape[0]
    rows = bs * NN
    num_block, block_size, _, index_dim = kv_cache.shape
    flat = kv_cache.view(-1, block_size * index_dim)
    kv_fp8 = flat[..., : block_size * hidden].view(q_fp8.dtype)
    kv_scale = flat[..., block_size * hidden:].view(torch.float32)
    if split_kv is None:
        split_kv = max(1, (2 * _num_cus(q_fp8.device) * waves_per_eu) // bs)
    if out is None:
        out = torch.empty((rows, max_model_len), device=q_fp8.device, dtype=torch.float32)
    nn_alloc = 1 << (NN - 1).bit_length()
    if balanced:
        if num_programs is None:
            num_programs = 2 * _num_cus(q_fp8.device) * waves_per_eu
        grid, split_arg = num_programs + bs, num_programs  # sum_r ceil(chunks_r / cpp) <= num_programs + bs
    else:
        grid, split_arg = bs * split_kv, split_kv
    _reuse_paged_mqa_logits_gfx950[(grid,)](
        bs, q_fp8, q_fp8.stride(0), q_fp8.stride(1), kv_fp8, kv_fp8.stride(0), kv_scale, kv_scale.stride(0),
        ctx_len_req, block_table_req, weights, weights.stride(0), out, out.stride(0), max_model_len,
        block_table_req.shape[1], split_arg, ctx_len_req if req_idx is None else req_idx,
        NN=NN, NN_ALLOC=nn_alloc, ChunkQ=heads, ChunkK=ChunkK, HiddenDim=hidden, KVBlockSize=block_size,
        CDNA_VERSION=get_cdna_version(), BALANCED=balanced, BS_PAD=bs, INDIRECT=req_idx is not None,
        num_warps=4, waves_per_eu=waves_per_eu)
    return out
