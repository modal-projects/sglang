from __future__ import annotations

import torch
import triton
import triton.language as tl

_DRAFT_TOPK1_BLOCK = 8192


@triton.jit
def _draft_topk1_partial_argmax_kernel(
    logits,
    partial_vals,
    partial_indices,
    logits_row_stride,
    vocab_size: tl.constexpr,
    num_splits: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # int64 row base: row * stride overflows int32 once bs * vocab reaches 2^31.
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    offsets = split * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < vocab_size
    vals = tl.load(
        logits + row * logits_row_stride + offsets,
        mask=mask,
        other=-float("inf"),
    ).to(tl.float32)
    # Keep NaNs on valid lanes from selecting the masked tail.
    vals = tl.where(vals == vals, vals, -1e30)

    max_val = tl.max(vals, axis=0)
    local_index = tl.argmax(vals, axis=0)
    out_offset = row * num_splits + split
    tl.store(partial_vals + out_offset, max_val)
    tl.store(partial_indices + out_offset, split * BLOCK + local_index)


@triton.jit
def _draft_topk1_finalize_kernel(
    partial_vals,
    partial_indices,
    topk_p,
    topk_index,
    positions,
    draft_tokens,
    draft_tokens_stride,
    draft_token_column,
    num_splits: tl.constexpr,
    WRITE_DRAFT_TOKEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < num_splits
    vals = tl.load(
        partial_vals + row * num_splits + offsets,
        mask=mask,
        other=-float("inf"),
    )

    split = tl.argmax(vals, axis=0)
    index = tl.load(partial_indices + row * num_splits + split).to(tl.int64)
    tl.store(topk_index + row, index)
    tl.store(topk_p + row, 1.0)
    if WRITE_DRAFT_TOKEN:
        tl.store(draft_tokens + row * draft_tokens_stride + draft_token_column, index)

    position = tl.load(positions + row)
    tl.store(positions + row, position + 1)


def draft_topk1_postprocess(
    next_token_logits: torch.Tensor,
    positions: torch.Tensor,
    draft_tokens: torch.Tensor | None = None,
    draft_token_column: int = 0,
):
    """Argmax draft logits for topk=1 and advance positions.

    PyTorch eager argmax reduces each row with too little parallelism for the
    GLM/DSV4 vocab widths in CUDA graph replay. This split reduction exposes
    the vocab dimension across CTAs, then finalizes one token per row.

    If ``draft_tokens`` is given, the finalize kernel also stores the argmax
    into ``draft_tokens[:, draft_token_column]``, mutating the caller-owned
    buffer in place. ``topk_p`` is returned as constant 1.0: topk=1 drafting
    is greedy and the chain probabilities are unused downstream.
    """
    assert next_token_logits.ndim == 2
    assert next_token_logits.stride(1) == 1
    assert positions.ndim == 1
    assert positions.is_contiguous()
    assert positions.shape[0] == next_token_logits.shape[0]
    assert positions.device == next_token_logits.device
    write_draft_token = draft_tokens is not None
    if write_draft_token:
        assert draft_tokens.ndim == 2
        assert draft_tokens.dtype == torch.long
        assert draft_tokens.device == next_token_logits.device
        assert draft_tokens.shape[0] == next_token_logits.shape[0]
        assert draft_tokens.stride(1) == 1
        assert 0 <= draft_token_column < draft_tokens.shape[1]

    bs, vocab_size = next_token_logits.shape
    topk_p = torch.empty((bs, 1), dtype=torch.float32, device=next_token_logits.device)
    topk_index = torch.empty(
        (bs, 1), dtype=torch.int64, device=next_token_logits.device
    )
    if bs == 0:
        return topk_p, topk_index

    block = _DRAFT_TOPK1_BLOCK
    num_splits = triton.cdiv(vocab_size, block)
    partial_vals = torch.empty(
        (bs, num_splits), dtype=torch.float32, device=next_token_logits.device
    )
    partial_indices = torch.empty(
        (bs, num_splits), dtype=torch.int32, device=next_token_logits.device
    )

    _draft_topk1_partial_argmax_kernel[(bs, num_splits)](
        next_token_logits,
        partial_vals,
        partial_indices,
        next_token_logits.stride(0),
        vocab_size,
        num_splits,
        BLOCK=block,
        num_warps=8,
    )
    # Dummy operand for the disabled draft-token slot: the pointer must be
    # valid even though the kernel never dereferences it (gated off by
    # WRITE_DRAFT_TOKEN).
    _draft_topk1_finalize_kernel[(bs,)](
        partial_vals,
        partial_indices,
        topk_p,
        topk_index,
        positions,
        draft_tokens if write_draft_token else topk_index,
        draft_tokens.stride(0) if write_draft_token else 0,
        draft_token_column,
        num_splits,
        WRITE_DRAFT_TOKEN=write_draft_token,
        BLOCK=triton.next_power_of_2(num_splits),
        num_warps=1,
    )
    return topk_p, topk_index


@triton.jit
def _draft_topk1_local_reduce_kernel(
    partial_vals,
    partial_indices,
    local_pair,
    col_offset,
    num_splits: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < num_splits
    vals = tl.load(
        partial_vals + row * num_splits + offsets,
        mask=mask,
        other=-float("inf"),
    )
    split = tl.argmax(vals, axis=0)
    best_val = tl.load(partial_vals + row * num_splits + split)
    best_idx = tl.load(partial_indices + row * num_splits + split) + col_offset
    tl.store(local_pair + row * 2, best_val)
    tl.store(local_pair + row * 2 + 1, best_idx.to(tl.float32))


@triton.jit
def _draft_topk1_tp_finalize_kernel(
    gathered_pair,
    topk_p,
    topk_index,
    positions,
    draft_tokens,
    draft_tokens_stride,
    draft_token_column,
    bs,
    TP_SIZE: tl.constexpr,
    WRITE_DRAFT_TOKEN: tl.constexpr,
    ADVANCE_POS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    best_val = -float("inf")
    best_idx = 0
    for r in tl.static_range(TP_SIZE):
        base = (r * bs + row) * 2
        v = tl.load(gathered_pair + base)
        idx = tl.load(gathered_pair + base + 1).to(tl.int32)
        take = v > best_val
        best_val = tl.where(take, v, best_val)
        best_idx = tl.where(take, idx, best_idx)
    out_idx = best_idx.to(tl.int64)
    tl.store(topk_index + row, out_idx)
    tl.store(topk_p + row, 1.0)
    if WRITE_DRAFT_TOKEN:
        tl.store(draft_tokens + row * draft_tokens_stride + draft_token_column, out_idx)
    if ADVANCE_POS:
        pos = tl.load(positions + row)
        tl.store(positions + row, pos + 1)


def draft_topk1_sharded_postprocess(
    shard_logits: torch.Tensor,
    *,
    col_offset: int,
    valid_width: int,
    tp_group,
    positions: torch.Tensor | None = None,
    draft_tokens: torch.Tensor | None = None,
    draft_token_column: int = 0,
):
    """Distributed topk=1 argmax over a TP vocab shard (all-gathers 8 bytes/row instead of full vocab logits)."""
    assert shard_logits.ndim == 2 and shard_logits.stride(1) == 1
    bs = shard_logits.shape[0]
    dev = shard_logits.device
    topk_p = torch.empty((bs, 1), dtype=torch.float32, device=dev)
    topk_index = torch.empty((bs, 1), dtype=torch.int64, device=dev)
    if bs == 0:
        return topk_p, topk_index

    block = _DRAFT_TOPK1_BLOCK
    local_pair = torch.empty((bs, 2), dtype=torch.float32, device=dev)
    if valid_width <= 0:
        local_pair[:, 0] = -float("inf")
        local_pair[:, 1] = 0.0
    else:
        num_splits = triton.cdiv(valid_width, block)
        partial_vals = torch.empty((bs, num_splits), dtype=torch.float32, device=dev)
        partial_indices = torch.empty((bs, num_splits), dtype=torch.int32, device=dev)
        _draft_topk1_partial_argmax_kernel[(bs, num_splits)](
            shard_logits,
            partial_vals,
            partial_indices,
            shard_logits.stride(0),
            valid_width,
            num_splits,
            BLOCK=block,
            num_warps=8,
        )
        _draft_topk1_local_reduce_kernel[(bs,)](
            partial_vals,
            partial_indices,
            local_pair,
            col_offset,
            num_splits,
            BLOCK=triton.next_power_of_2(num_splits),
            num_warps=1,
        )
    tp_size = tp_group.world_size
    gathered = torch.empty((tp_size, bs, 2), dtype=torch.float32, device=dev)
    tp_group.all_gather_into_tensor(gathered.view(-1, 2), local_pair)
    write_draft = draft_tokens is not None
    advance_pos = positions is not None
    _draft_topk1_tp_finalize_kernel[(bs,)](
        gathered,
        topk_p,
        topk_index,
        positions if advance_pos else topk_index,
        draft_tokens if write_draft else topk_index,
        draft_tokens.stride(0) if write_draft else 0,
        draft_token_column,
        bs,
        TP_SIZE=tp_size,
        WRITE_DRAFT_TOKEN=write_draft,
        ADVANCE_POS=advance_pos,
        num_warps=1,
    )
    return topk_p, topk_index


def draft_topk1_argmax_only(next_token_logits: torch.Tensor):
    """Select top-k=1 without mutating caller-owned positions."""
    # The upstream finalizer always advances positions. Draft-extend has already
    # consumed its positions, so absorb that side effect in a discarded buffer.
    scratch_positions = torch.zeros(
        next_token_logits.shape[0],
        dtype=torch.long,
        device=next_token_logits.device,
    )
    return draft_topk1_postprocess(next_token_logits, scratch_positions)
