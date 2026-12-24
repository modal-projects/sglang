"""Prepare masked rows, pair maps and both GEMM schedules in one launch.

Admission is limited to small batches with one token cluster per expert.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.lora.moe.cutedsl.schedule_builder import (
    OUTPUT_CLUSTER_SHIFT,
)
from sglang.kernels.ops.lora.moe.dispatch_checks import check_source_rows
from sglang.kernels.ops.lora.moe.quant_blockscaled import (
    BlockScaledRows,
    quant_column_chunk,
    quantize_tile,
    store_quantized_rows,
)

_SMALL_PREPARE_MAX_PAIRS = 32
# The narrowest decode token tile: with at most this many tokens every expert
# fits one token cluster whatever tile the provider picks.
_SMALL_PREPARE_MAX_TOKENS = 8
# Pairs per program: the row-copy tile is [_PPP, BLOCK_H] with at most 8192 elements.
_PPP = 8
_BLOCKSCALED_MAX_COUNT_TILE = 1 << 13


def small_masked_prepare_applies(num_tokens: int, num_pairs: int) -> bool:
    return (
        0 < num_pairs <= _SMALL_PREPARE_MAX_PAIRS
        and num_tokens <= _SMALL_PREPARE_MAX_TOKENS
    )


@triton.jit
def _small_masked_prepare_kernel(
    input_ptr,  # bf16 [num_tokens, hidden]
    rows_ptr,  # bf16 [E, m_max, hidden]
    topk_ids_ptr,  # int32 [num_tokens * TOPK]; < 0 = no expert
    pair_to_row_ptr,  # int32 [num_tokens * TOPK] out
    masked_m_ptr,  # int32 [E] out: the per-expert counts
    scratch_ptr,  # int32 [2 * E_P2]: the stage begins per expert
    schedule1_ptr,
    tiles1_ptr,
    schedule2_ptr,
    tiles2_ptr,
    num_pairs,
    m_max,
    hidden,
    token_width,
    out_clusters1,
    out_clusters2,
    E: tl.constexpr,
    E_P2: tl.constexpr,
    PAIRS: tl.constexpr,
    PPP: tl.constexpr,  # pairs whose rows one program moves
    TOPK: tl.constexpr,
    OC_P2: tl.constexpr,
    BLOCK_H: tl.constexpr,
    OUTPUT_SHIFT: tl.constexpr,
):
    # A pair's slot in its expert is its rank among the expert's pairs (stable
    # by pair id), so every program derives the same placement without atomics.
    pid = tl.program_id(0)
    p = tl.arange(0, PAIRS)
    pmask = p < num_pairs
    expert = tl.load(topk_ids_ptr + p, mask=pmask, other=-1)
    live = pmask & (expert >= 0)
    if pid == 0:
        same = (expert[None, :] == expert[:, None]) & live[None, :] & live[:, None]
        rank = tl.sum((same & (p[None, :] < p[:, None])).to(tl.int32), axis=1)
        count = tl.sum(same.to(tl.int32), axis=1)
        head = live & (rank == 0)
        e_safe = tl.where(live, expert, 0)
        dst = e_safe.to(tl.int64) * m_max + rank
        bins = tl.arange(0, E_P2)
        tl.store(masked_m_ptr + bins, tl.zeros([E_P2], dtype=tl.int32), mask=bins < E)
        tl.debug_barrier()
        tl.store(masked_m_ptr + e_safe, count, mask=head)
        tl.debug_barrier()
        counts = tl.load(
            masked_m_ptr + bins, mask=bins < E, other=0, cache_modifier=".cg"
        )
        clusters = (counts + token_width - 1) // token_width  # one per touched expert
        ent1 = clusters * out_clusters1
        ent2 = clusters * out_clusters2
        tl.store(scratch_ptr + bins, tl.cumsum(ent1, axis=0) - ent1)
        tl.store(scratch_ptr + E_P2 + bins, tl.cumsum(ent2, axis=0) - ent2)
        tl.store(tiles1_ptr, tl.sum(ent1, axis=0))
        tl.store(tiles2_ptr, tl.sum(ent2, axis=0))
        tl.debug_barrier()
        tl.store(pair_to_row_ptr + p, tl.where(live, dst, -1).to(tl.int32), mask=pmask)
        # The first row of each touched expert writes the expert's entries:
        # one token cluster (index 0) times the stage's output clusters.
        begin1 = tl.load(scratch_ptr + e_safe, cache_modifier=".cg")
        begin2 = tl.load(scratch_ptr + E_P2 + e_safe, cache_modifier=".cg")
        oc = tl.arange(0, OC_P2)
        packed = (
            expert.to(tl.int64)[:, None] | (oc.to(tl.int64) << OUTPUT_SHIFT)[None, :]
        )
        tl.store(
            schedule1_ptr + begin1[:, None] + oc[None, :],
            packed,
            mask=head[:, None] & (oc < out_clusters1)[None, :],
        )
        tl.store(
            schedule2_ptr + begin2[:, None] + oc[None, :],
            packed,
            mask=head[:, None] & (oc < out_clusters2)[None, :],
        )
    # Rows: this program moves pairs [pid * PPP, (pid + 1) * PPP) as one
    # [PPP, BLOCK_H] tile per column chunk.
    q = pid * PPP + tl.arange(0, PPP)
    qmask = q < num_pairs
    my_expert = tl.load(topk_ids_ptr + q, mask=qmask, other=-1)
    my_live = qmask & (my_expert >= 0)
    my_rank = tl.sum(
        (
            (expert[None, :] == my_expert[:, None])
            & live[None, :]
            & (p[None, :] < q[:, None])
        ).to(tl.int32),
        axis=1,
    )
    my_dst = tl.where(my_live, my_expert, 0).to(tl.int64) * m_max + my_rank
    src = input_ptr + (q // TOPK).to(tl.int64)[:, None] * hidden
    out = rows_ptr + my_dst[:, None] * hidden
    for off in tl.range(0, hidden, BLOCK_H):
        cols = off + tl.arange(0, BLOCK_H)
        m = my_live[:, None] & (cols < hidden)[None, :]
        tl.store(out + cols[None, :], tl.load(src + cols[None, :], mask=m), mask=m)


def small_masked_prepare(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    top_k: int,
    *,
    masked_m_out: torch.Tensor,
    pair_to_row_out: torch.Tensor,
    rows_out: torch.Tensor,
    scratch: torch.Tensor,
    token_width: int,
    out_clusters1: int,
    out_clusters2: int,
    schedule1_out: torch.Tensor,
    tiles1_out: torch.Tensor,
    schedule2_out: torch.Tensor,
    tiles2_out: torch.Tensor,
) -> None:
    check_source_rows(hidden_states, topk_ids, top_k)
    hidden = hidden_states.size(1)
    num_pairs = topk_ids.numel()
    num_experts = masked_m_out.numel()
    e_p2 = max(16, triton.next_power_of_2(num_experts))
    if scratch.numel() < 2 * e_p2:
        raise ValueError("the small prepare needs a 2 x E_P2 int32 scratch")
    pairs = max(16, triton.next_power_of_2(num_pairs))
    block_h = max(128, triton.next_power_of_2(min(hidden, 8192 // _PPP)))
    _small_masked_prepare_kernel[(triton.cdiv(num_pairs, _PPP),)](
        hidden_states,
        rows_out,
        topk_ids.view(-1),
        pair_to_row_out,
        masked_m_out,
        scratch,
        schedule1_out,
        tiles1_out,
        schedule2_out,
        tiles2_out,
        num_pairs,
        rows_out.size(1),
        hidden,
        token_width,
        out_clusters1,
        out_clusters2,
        E=num_experts,
        E_P2=e_p2,
        PAIRS=pairs,
        PPP=_PPP,
        TOPK=top_k,
        OC_P2=max(2, triton.next_power_of_2(max(out_clusters1, out_clusters2))),
        BLOCK_H=block_h,
        OUTPUT_SHIFT=OUTPUT_CLUSTER_SHIFT,
        num_warps=8,
    )


def _count_tile(num_pairs: int, num_experts: int) -> tuple[int, int]:
    return (
        max(16, triton.next_power_of_2(num_experts)),
        max(16, triton.next_power_of_2(num_pairs)),
    )


def small_masked_mxfp8_prepare_applies(
    num_tokens: int, num_pairs: int, num_experts: int, token_width: int
) -> bool:
    if num_pairs == 0 or num_tokens > token_width:
        return False
    experts, pairs = _count_tile(num_pairs, num_experts)
    return experts <= 128 and experts * pairs <= _BLOCKSCALED_MAX_COUNT_TILE


@triton.jit
def _small_masked_mxfp8_prepare_kernel(
    input_ptr,  # bf16 [num_tokens, K]
    out_ptr,  # [E * m_max, K] E4M3
    sf_ptr,  # uint8 scale atoms
    topk_ids_ptr,  # int32 [num_tokens * TOPK]; < 0 = no expert
    pair_to_row_ptr,  # int32 [num_tokens * TOPK] out
    masked_m_ptr,  # int32 [E] out: the per-expert counts
    schedule1_ptr,
    tiles1_ptr,
    schedule2_ptr,
    tiles2_ptr,
    num_pairs,
    stride_out_row,
    rows_per_slab,
    row_atoms,
    k_atoms,
    out_clusters1,
    out_clusters2,
    E: tl.constexpr,
    E_P2: tl.constexpr,
    PAIRS: tl.constexpr,
    TOPK: tl.constexpr,
    TOPK_P2: tl.constexpr,
    OC_P2: tl.constexpr,
    OUTPUT_SHIFT: tl.constexpr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    p = tl.arange(0, PAIRS)
    expert = tl.load(topk_ids_ptr + p, mask=p < num_pairs, other=-1)
    if pid == 0:
        bins = tl.arange(0, E_P2)
        counts = tl.sum((expert[None, :] == bins[:, None]).to(tl.int32), axis=1)
        tl.store(masked_m_ptr + bins, counts, mask=bins < E)
        touched = (counts > 0) & (bins < E)
        order = tl.cumsum(touched.to(tl.int32), axis=0) - 1
        total = tl.sum(touched.to(tl.int32), axis=0)
        tl.store(tiles1_ptr, total * out_clusters1)
        tl.store(tiles2_ptr, total * out_clusters2)
        oc = tl.arange(0, OC_P2)
        packed = bins.to(tl.int64)[:, None] | (oc.to(tl.int64) << OUTPUT_SHIFT)[None, :]
        tl.store(
            schedule1_ptr + (order * out_clusters1)[:, None] + oc[None, :],
            packed,
            mask=touched[:, None] & (oc < out_clusters1)[None, :],
        )
        tl.store(
            schedule2_ptr + (order * out_clusters2)[:, None] + oc[None, :],
            packed,
            mask=touched[:, None] & (oc < out_clusters2)[None, :],
        )
    else:
        chunks: tl.constexpr = K // BLOCK_K
        token = (pid - 1) // chunks
        chunk = (pid - 1) % chunks
        lanes = tl.arange(0, TOPK_P2)
        q = token * TOPK + lanes
        own = tl.load(topk_ids_ptr + q, mask=lanes < TOPK, other=-1)
        live = own >= 0
        slot = tl.sum(
            ((expert[None, :] == own[:, None]) & (p[None, :] < q[:, None])).to(
                tl.int32
            ),
            axis=1,
        )
        rows = tl.where(live, own.to(tl.int64) * rows_per_slab + slot, -1)
        if chunk == 0:
            tl.store(pair_to_row_ptr + q, rows.to(tl.int32), mask=lanes < TOPK)
        col0 = chunk * BLOCK_K
        x = tl.load(input_ptr + token.to(tl.int64) * K + col0 + tl.arange(0, BLOCK_K))
        codes, sf_bytes = quantize_tile(
            x.to(tl.float32)[None, :],
            global_scale=0.0,
            row_scale=tl.zeros((1,), tl.float32),
            VEC=32,
            PACK_E2M1=False,
            NVFP4=False,
            PER_ROW=False,
        )
        store_quantized_rows(
            tl.broadcast_to(codes, (TOPK_P2, codes.shape[1])),
            tl.broadcast_to(sf_bytes, (TOPK_P2, sf_bytes.shape[1])),
            rows=rows,
            live=live,
            col0=col0,
            valid_cols=K,
            out_ptr=out_ptr,
            stride_out_row=stride_out_row,
            sf_ptr=sf_ptr,
            rows_per_slab=rows_per_slab,
            row_atoms=row_atoms,
            k_atoms=k_atoms,
            VEC=32,
            PACK_E2M1=False,
        )


def small_masked_mxfp8_prepare(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    top_k: int,
    *,
    masked_m_out: torch.Tensor,
    pair_to_row_out: torch.Tensor,
    rows_out: BlockScaledRows,
    out_clusters1: int,
    out_clusters2: int,
    schedule1_out: torch.Tensor,
    tiles1_out: torch.Tensor,
    schedule2_out: torch.Tensor,
    tiles2_out: torch.Tensor,
) -> None:
    check_source_rows(hidden_states, topk_ids, top_k)
    num_tokens, k = hidden_states.shape
    assert k == rows_out.k and not rows_out.per_row
    num_pairs = topk_ids.numel()
    num_experts = masked_m_out.numel()
    experts, pairs = _count_tile(num_pairs, num_experts)
    block_k = quant_column_chunk(k)
    assert rows_out.data.dtype == torch.float8_e4m3fn and rows_out.sf_vec_size == 32
    _small_masked_mxfp8_prepare_kernel[(1 + num_tokens * (k // block_k),)](
        hidden_states,
        rows_out.data,
        rows_out.scales,
        topk_ids.view(-1),
        pair_to_row_out,
        masked_m_out,
        schedule1_out,
        tiles1_out,
        schedule2_out,
        tiles2_out,
        num_pairs,
        out_clusters1=out_clusters1,
        out_clusters2=out_clusters2,
        E=num_experts,
        E_P2=experts,
        PAIRS=pairs,
        TOPK=top_k,
        TOPK_P2=max(2, triton.next_power_of_2(top_k)),
        OC_P2=max(2, triton.next_power_of_2(max(out_clusters1, out_clusters2))),
        OUTPUT_SHIFT=OUTPUT_CLUSTER_SHIFT,
        K=k,
        BLOCK_K=block_k,
        num_warps=4,
        stride_out_row=rows_out.data.stride(-2),
        rows_per_slab=rows_out.rows_per_slab,
        row_atoms=triton.cdiv(rows_out.rows_per_slab, 128),
        k_atoms=k // 128,
    )
