"""Vocab-sharded EAGLE draft proposal and the chain verify that consumes it (TP, vocab-parallel lm_head).

Draft side. ``fused_draft_proposal`` reduces the full-vocabulary row over 64 fixed splits of ``cdiv(V, 64)`` columns.
When those splits tile every TP shard exactly (GLM-5.3: V = 154,880, TP4 shards of 38,720 = 16 splits of 2,420), each
rank can run the partial pass over its own 16 splits straight from its lm_head shard (a bf16 -> fp32 upcast is exact)
and all-gather only the per-split statistics (7 values x 16 splits per row). Every rank then runs the unchanged 64-lane
combine over the same values in the same lane order, so the row max, row sum, proposed token X and q(X) are
bit-identical to the gathered path on every rank, and the probs pass writes q for the rank's own columns only, again
bit-identical. The Exp(1) draws stay the full-width tensor the gathered path draws, read at the rank's columns.

The sharded draft distribution is laid out ``[bs, steps, S + QX_PAD]``: columns [0, S) are the rank's slice of q for
that step, column S holds q(X) for the token proposed from it (the same value as q[X], computed by the same
expression on every rank).

Verify side. The chain rejection sampler is split at its natural seam:
  * accept pass: per request, the same accept test ``coin * q(X) < p(X)`` with q(X) read from column S;
  * the rank-0 accept count is all-gathered (ranks normally agree; rank 0's result is what the caller broadcasts),
    every rank all-gathers its slice of q at that row, and the slices are laid out vocab-major;
  * final pass: the original final-sampling code (same BLOCK_V tiles, same fp32 sums and cumsums) over the full p row
    and the gathered q row.
The target probabilities are computed exactly as before (vocab-width logits gather in the verify graph).
"""

import torch
import triton
import triton.language as tl

_NEG_FLOOR = tl.constexpr(-1e30)
SPLITS = 64  # = draft_proposal._SPLITS
BLOCK = 2048  # = draft_proposal._BLOCK
NFIELD = 7  # max, sum, greedy_val, greedy_idx, sample_val, sample_idx, sample_x
QX_PAD = 4  # column S holds q(X); padded to keep rows 16-byte aligned


def shard_splits(vocab: int, shard_width: int, world: int):
    """Splits per rank when the 64 global splits tile every shard exactly, else None."""
    per = triton.cdiv(vocab, SPLITS)
    if world <= 1 or SPLITS % world or world * shard_width != vocab:
        return None
    if shard_width % per or shard_width // per != SPLITS // world:
        return None
    return SPLITS // world


@triton.jit
def _shard_partial_kernel(
    LOGITS,
    TEMP,
    Q,
    STATS_F,
    STATS_I,
    N,
    col_offset,
    split_base,
    stride_logits,
    stride_q,
    q_tiny,
    SPLITS: tl.constexpr,
    SPL: tl.constexpr,
    NFIELD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Body identical to draft_proposal._draft_proposal_partial_kernel for global split `split_base + k`; only the
    # logits address is shard-local.
    row = tl.program_id(0)
    k = tl.program_id(1)
    part = split_base + k
    temp = tl.load(TEMP + row).to(tl.float32)
    per = tl.cdiv(N, SPLITS)
    start = part * per
    end = tl.minimum(start + per, N)

    run_max = _NEG_FLOOR
    run_sum = 0.0
    greedy_val = float("-inf")
    greedy_idx = N
    sample_val = float("-inf")
    sample_idx = N
    sample_x = float("-inf")

    for off in tl.range(start, end, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < end
        x = tl.load(
            LOGITS + row * stride_logits + (idx - col_offset), mask, float("-inf")
        ).to(tl.float32)
        x = x / temp

        tile_max = tl.max(x, 0)
        new_max = tl.maximum(run_max, tile_max)
        run_sum = run_sum * tl.exp(run_max - new_max) + tl.sum(
            tl.where(mask, tl.exp(x - new_max), 0.0), 0
        )
        run_max = new_max

        tile_idx = tl.min(tl.where(x == tile_max, idx, N), 0)
        take = (tile_max > greedy_val) | (
            (tile_max == greedy_val) & (tile_idx < greedy_idx)
        )
        greedy_idx = tl.where(take, tile_idx, greedy_idx)
        greedy_val = tl.where(take, tile_max, greedy_val)

        q = tl.load(Q + row * stride_q + idx, mask, 1.0).to(tl.float32)
        gumbel = x - tl.log(tl.maximum(q, q_tiny))
        gumbel = tl.where(mask, gumbel, float("-inf"))
        tile_gumbel = tl.max(gumbel, 0)
        tile_gumbel_idx = tl.min(tl.where(gumbel == tile_gumbel, idx, N), 0)
        tile_gumbel_x = tl.sum(tl.where(idx == tile_gumbel_idx, x, 0.0), 0)
        take_sample = (tile_gumbel > sample_val) | (
            (tile_gumbel == sample_val) & (tile_gumbel_idx < sample_idx)
        )
        sample_idx = tl.where(take_sample, tile_gumbel_idx, sample_idx)
        sample_x = tl.where(take_sample, tile_gumbel_x, sample_x)
        sample_val = tl.where(take_sample, tile_gumbel, sample_val)

    base = row * (NFIELD * SPL) + k
    tl.store(STATS_F + base + 0 * SPL, run_max)
    tl.store(STATS_F + base + 1 * SPL, run_sum)
    tl.store(STATS_F + base + 2 * SPL, greedy_val)
    tl.store(STATS_I + base + 3 * SPL, greedy_idx)
    tl.store(STATS_F + base + 4 * SPL, sample_val)
    tl.store(STATS_I + base + 5 * SPL, sample_idx)
    tl.store(STATS_F + base + 6 * SPL, sample_x)


@triton.jit
def _shard_combine_kernel(
    GSTATS_F,
    GSTATS_I,
    TOP_KS,
    ROW_MAX,
    ROW_SUM,
    OUT_IDX,
    OUT_P,
    rows,
    stride_out_p,
    HAS_TOP_KS: tl.constexpr,
    SPLITS: tl.constexpr,
    SPL: tl.constexpr,
    NFIELD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Body identical to draft_proposal._draft_proposal_combine_kernel; lane i still holds global split i, which the
    # all-gather left on rank i // SPL at local split i % SPL.
    row = tl.program_id(0)
    off = tl.arange(0, BLOCK)
    mask = off < SPLITS
    base = (off // SPL) * (rows * NFIELD * SPL) + row * (NFIELD * SPL) + (off % SPL)

    part_max = tl.load(GSTATS_F + base + 0 * SPL, mask, _NEG_FLOOR)
    part_sum = tl.load(GSTATS_F + base + 1 * SPL, mask, 0.0)
    row_max = tl.max(part_max, 0)
    row_sum = tl.sum(tl.where(mask, part_sum * tl.exp(part_max - row_max), 0.0), 0)

    greedy_val = tl.load(GSTATS_F + base + 2 * SPL, mask, float("-inf"))
    greedy_idx = tl.load(GSTATS_I + base + 3 * SPL, mask, 0x7FFFFFFF)
    best_greedy = tl.max(greedy_val, 0)
    win_greedy = tl.min(tl.where(greedy_val == best_greedy, greedy_idx, 0x7FFFFFFF), 0)

    sample_val = tl.load(GSTATS_F + base + 4 * SPL, mask, float("-inf"))
    sample_idx = tl.load(GSTATS_I + base + 5 * SPL, mask, 0x7FFFFFFF)
    sample_x = tl.load(GSTATS_F + base + 6 * SPL, mask, float("-inf"))
    best_sample = tl.max(sample_val, 0)
    win_sample = tl.min(tl.where(sample_val == best_sample, sample_idx, 0x7FFFFFFF), 0)
    win_sample_x = tl.sum(tl.where(sample_idx == win_sample, sample_x, 0.0), 0)

    if HAS_TOP_KS:
        is_greedy = tl.load(TOP_KS + row) <= 1
        win_idx = tl.where(is_greedy, win_greedy, win_sample)
        win_x = tl.where(is_greedy, best_greedy, win_sample_x)
    else:
        win_idx = win_sample
        win_x = win_sample_x

    tl.store(ROW_MAX + row, row_max)
    tl.store(ROW_SUM + row, row_sum)
    tl.store(OUT_IDX + row, win_idx.to(tl.int64))
    tl.store(
        OUT_P + row * stride_out_p,
        (tl.exp(win_x - row_max) / row_sum).to(OUT_P.dtype.element_ty),
    )


@triton.jit
def _shard_probs_kernel(
    LOGITS,
    TEMP,
    ROW_MAX,
    ROW_SUM,
    OUT,
    N,
    col_offset,
    split_base,
    stride_logits,
    stride_out,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Body identical to draft_proposal._draft_proposal_probs_kernel for the rank's splits.
    row = tl.program_id(0)
    part = split_base + tl.program_id(1)
    temp = tl.load(TEMP + row).to(tl.float32)
    row_max = tl.load(ROW_MAX + row)
    row_sum = tl.load(ROW_SUM + row)
    per = tl.cdiv(N, SPLITS)
    start = part * per
    end = tl.minimum(start + per, N)

    for off in tl.range(start, end, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < end
        x = tl.load(
            LOGITS + row * stride_logits + (idx - col_offset), mask, float("-inf")
        ).to(tl.float32)
        p = tl.exp(x / temp - row_max) / row_sum
        tl.store(
            OUT + row * stride_out + (idx - col_offset),
            p.to(OUT.dtype.element_ty),
            mask=mask,
        )


def sharded_draft_proposal(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks,
    vocab: int,
    rank: int,
    world: int,
    all_gather_into_tensor,
    probs_out: torch.Tensor = None,
    qx_out: torch.Tensor = None,
    draws: torch.Tensor = None,
):
    """Sharded ``fused_draft_proposal``: returns ``(q_shard [rows, S], q(X) [rows, 1], X [rows, 1], draws)``.

    ``logits`` is this rank's lm_head shard ``[rows, S]``. ``probs_out`` / ``qx_out`` may be strided views (one step
    of the ``[bs, steps, S + QX_PAD]`` layout). ``draws`` are the full-width Exp(1) draws (drawn here when None, the
    same call the gathered path makes).
    """
    rows, shard_width = logits.shape
    spl = shard_splits(vocab, shard_width, world)
    assert spl is not None and logits.stride(1) == 1
    device = logits.device
    if draws is None:
        draws = torch.empty((rows, vocab), dtype=torch.float32, device=device).exponential_(1.0)
    stats = torch.empty((rows, NFIELD, spl), dtype=torch.float32, device=device)
    _shard_partial_kernel[(rows, spl)](
        logits, temperatures, draws, stats, stats.view(torch.int32), vocab, rank * shard_width, rank * spl,
        logits.stride(0), draws.stride(0), torch.finfo(torch.float32).tiny,
        SPLITS=SPLITS, SPL=spl, NFIELD=NFIELD, BLOCK=BLOCK, num_warps=8,
    )
    gstats = torch.empty((world, rows, NFIELD, spl), dtype=torch.float32, device=device)
    all_gather_into_tensor(gstats.view(world * rows, NFIELD * spl), stats.view(rows, NFIELD * spl))

    row_max = torch.empty((rows,), dtype=torch.float32, device=device)
    row_sum = torch.empty((rows,), dtype=torch.float32, device=device)
    out_idx = torch.empty((rows, 1), dtype=torch.int64, device=device)
    if qx_out is None:
        qx_out = torch.empty((rows, 1), dtype=torch.float32, device=device)
    _shard_combine_kernel[(rows,)](
        gstats, gstats.view(torch.int32), top_ks if top_ks is not None else gstats, row_max, row_sum, out_idx,
        qx_out, rows, qx_out.stride(0), HAS_TOP_KS=top_ks is not None, SPLITS=SPLITS, SPL=spl, NFIELD=NFIELD,
        BLOCK=triton.next_power_of_2(SPLITS), num_warps=2,
    )
    if probs_out is None:
        probs_out = torch.empty((rows, shard_width), dtype=torch.float32, device=device)
    assert probs_out.stride(1) == 1
    _shard_probs_kernel[(rows, spl)](
        logits, temperatures, row_max, row_sum, probs_out, vocab, rank * shard_width, rank * spl,
        logits.stride(0), probs_out.stride(0), SPLITS=SPLITS, BLOCK=BLOCK, num_warps=8,
    )
    return probs_out, qx_out, out_idx, draws


def reference_draft_proposal(logits: torch.Tensor, temperatures, top_ks, draws: torch.Tensor):
    """``fused_draft_proposal`` with the Exp(1) draws passed in (same kernels and launch configs); check mode only."""
    from sglang.kernels.ops.speculative import draft_proposal as dp

    rows, n = logits.shape
    device = logits.device
    shape = (rows, dp._SPLITS)
    pm, ps, pgv, psv, psx = (torch.empty(shape, dtype=torch.float32, device=device) for _ in range(5))
    pgi, psi = (torch.empty(shape, dtype=torch.int32, device=device) for _ in range(2))
    dp._draft_proposal_partial_kernel[(rows, dp._SPLITS)](
        logits, temperatures, draws, pm, ps, pgv, pgi, psv, psi, psx, n, logits.stride(0), draws.stride(0),
        torch.finfo(torch.float32).tiny, SPLITS=dp._SPLITS, BLOCK=dp._BLOCK, num_warps=8,
    )
    row_max = torch.empty((rows,), dtype=torch.float32, device=device)
    row_sum = torch.empty((rows,), dtype=torch.float32, device=device)
    out_idx = torch.empty((rows, 1), dtype=torch.int64, device=device)
    out_p = torch.empty((rows, 1), dtype=logits.dtype, device=device)
    dp._draft_proposal_combine_kernel[(rows,)](
        pm, ps, pgv, pgi, psv, psi, psx, top_ks if top_ks is not None else pm, row_max, row_sum, out_idx, out_p,
        HAS_TOP_KS=top_ks is not None, SPLITS=dp._SPLITS, BLOCK=triton.next_power_of_2(dp._SPLITS), num_warps=2,
    )
    probs = torch.empty_like(logits)
    dp._draft_proposal_probs_kernel[(rows, dp._SPLITS)](
        logits, temperatures, row_max, row_sum, probs, n, logits.stride(0), probs.stride(0), SPLITS=dp._SPLITS,
        BLOCK=dp._BLOCK, num_warps=8,
    )
    return probs, out_p, out_idx


# ---------------------------------------------------------------------------------------------------------------------
# Verify: reject_sampling.speculative_sampling_classic_kernel (chain, non-block verification) split into an accept pass
# and a final-sampling pass. The final-sampling code below is the original's, unchanged.
# ---------------------------------------------------------------------------------------------------------------------


@triton.jit
def _chain_accept_kernel(
    Predicts,
    AcceptIndex,
    AcceptTokenNum,
    AcceptTokenNumPad,
    LastIdx,
    Candidates,
    RetriveIndex,
    UniformSamples,
    TargetProbs,
    DraftQX,
    stride_cand_b,
    stride_cand_s,
    stride_idx_b,
    stride_idx_s,
    stride_uni_b,
    stride_uni_s,
    stride_tp_b,
    stride_tp_s,
    stride_tp_v,
    stride_qx_b,
    stride_qx_s,
    NUM_SLOTS: tl.constexpr,
):
    pid = tl.program_id(0)
    cur_prob_row = 0

    cand_ptr_base = Candidates + pid * stride_cand_b
    idx_ptr_base = RetriveIndex + pid * stride_idx_b
    uni_ptr_base = UniformSamples + pid * stride_uni_b

    root_global_idx = tl.load(idx_ptr_base + 0 * stride_idx_s)
    tl.store(AcceptIndex + pid * stride_idx_b + 0 * stride_idx_s, root_global_idx)
    last_accepted_global_idx = root_global_idx

    num_accept = 0
    step = 1
    continue_verifying = 1
    while (step < NUM_SLOTS) and (continue_verifying == 1):
        draft_token = tl.load(cand_ptr_base + step * stride_cand_s)
        p = tl.load(
            TargetProbs
            + pid * stride_tp_b
            + cur_prob_row * stride_tp_s
            + draft_token * stride_tp_v
        )
        # q(X) of the token proposed from draft row cur_prob_row (== DraftProbs[pid, cur_prob_row, draft_token]).
        q = tl.load(DraftQX + pid * stride_qx_b + cur_prob_row * stride_qx_s)
        coin = tl.load(uni_ptr_base + (step - 1) * stride_uni_s)
        q_is_prob = (q > 0.0) & (q <= 1.0)
        if q_is_prob & (coin * q < p):
            num_accept += 1
            cur_prob_row = step
            tl.store(Predicts + last_accepted_global_idx, draft_token)
            last_accepted_global_idx = tl.load(idx_ptr_base + step * stride_idx_s)
            tl.store(
                AcceptIndex + pid * stride_idx_b + num_accept * stride_idx_s,
                last_accepted_global_idx,
            )
            step += 1
        else:
            continue_verifying = 0

    tl.store(AcceptTokenNum + pid, num_accept)
    tl.store(AcceptTokenNumPad + pid, num_accept)
    tl.store(LastIdx + pid, last_accepted_global_idx)


@triton.jit
def _select_q_row_kernel(
    DraftProbs,
    AcceptTokenNumRank0,
    Out,
    shard_width,
    stride_dp_b,
    stride_dp_s,
    stride_out_b,
    STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Out[b, :] = DraftProbs[b, min(rank-0 accept count, STEPS - 1), :shard_width]
    b = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < shard_width
    row = tl.minimum(tl.load(AcceptTokenNumRank0 + b), STEPS - 1)
    x = tl.load(DraftProbs + b.to(tl.int64) * stride_dp_b + row * stride_dp_s + cols, mask=mask)
    tl.store(Out + b.to(tl.int64) * stride_out_b + cols, x, mask=mask)


@triton.jit
def _chain_final_kernel(
    Predicts,
    AcceptTokenNum,
    LastIdx,
    UniformSamplesFinal,
    TargetProbs,
    DraftProbs,
    stride_tp_b,
    stride_tp_s,
    stride_tp_v,
    stride_dp_b,
    stride_dp_s,
    stride_dp_v,
    NUM_SLOTS: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    pid = tl.program_id(0)
    num_accept = tl.load(AcceptTokenNum + pid)
    cur_prob_row = num_accept
    last_accepted_global_idx = tl.load(LastIdx + pid)
    residual_scale = 1.0
    norm_sum = -1.0

    # ---- from here on: speculative_sampling_classic_kernel's final sampling, unchanged ----
    # Final Sampling
    all_drafts_accepted = num_accept == NUM_SLOTS - 1
    coin_final = tl.load(UniformSamplesFinal + pid)

    tp_base_ptr = TargetProbs + (pid * stride_tp_b) + (cur_prob_row * stride_tp_s)
    # DraftProbs has only num_steps rows (TargetProbs has num_steps + 1). When
    # all drafts are accepted cur_prob_row == num_steps is out of bounds for
    # DraftProbs, but the all-accepted branch samples pure target p and never
    # dereferences this pointer; on rejection cur_prob_row <= num_steps - 1.
    dp_base_ptr_safe = DraftProbs + (pid * stride_dp_b) + (cur_prob_row * stride_dp_s)

    # Reuse the selected prefix mass as the correction normalizer.
    if norm_sum < 0.0:
        norm_sum = 0.0
        # Pass 1: Sum
        for v_start in range(0, VOCAB_SIZE, BLOCK_V):
            v_offsets = v_start + tl.arange(0, BLOCK_V)
            mask = v_offsets < VOCAB_SIZE

            p_ptr = tp_base_ptr + v_offsets * stride_tp_v
            p_val = tl.load(p_ptr, mask=mask, other=0.0)

            if all_drafts_accepted:
                val = p_val
            else:
                q_ptr = dp_base_ptr_safe + v_offsets * stride_dp_v
                q_val = tl.load(q_ptr, mask=mask, other=0.0)
                # Treat any non-probability q (NaN, +-inf, negative) as 0: the
                # residual falls back to p. A comparison against NaN is false, so
                # the range test rejects it along with the infinities.
                q_val = tl.where((q_val >= 0.0) & (q_val <= 1.0), q_val, 0.0)
                diff = residual_scale * p_val - q_val
                val = tl.where(diff > 0.0, diff, 0.0)

            norm_sum += tl.sum(val)

    # Pass 2: CDF. Degenerate residual (norm_sum == 0, i.e. p == q everywhere on
    # rejection) leaves the cumsum at 0 <= target_u, so final_token falls back to
    # VOCAB_SIZE - 1; acceptable since this case is numerically near-impossible.
    target_u = coin_final * norm_sum
    cum_sum = 0.0
    final_token = VOCAB_SIZE - 1
    found = 0

    for v_start in range(0, VOCAB_SIZE, BLOCK_V):
        if found == 0:
            v_offsets = v_start + tl.arange(0, BLOCK_V)
            mask = v_offsets < VOCAB_SIZE

            p_ptr = tp_base_ptr + v_offsets * stride_tp_v
            p_val = tl.load(p_ptr, mask=mask, other=0.0)

            if all_drafts_accepted:
                val = p_val
            else:
                q_ptr = dp_base_ptr_safe + v_offsets * stride_dp_v
                q_val = tl.load(q_ptr, mask=mask, other=0.0)
                # Same guard as pass 1.
                q_val = tl.where((q_val >= 0.0) & (q_val <= 1.0), q_val, 0.0)
                diff = residual_scale * p_val - q_val
                val = tl.where(diff > 0.0, diff, 0.0)

            block_cumsum = tl.cumsum(val, axis=0)
            total_cumsum = cum_sum + block_cumsum

            candidates_mask = total_cumsum > target_u
            has_match = tl.max(candidates_mask, axis=0)

            if has_match:
                match_idx = tl.argmax(candidates_mask.to(tl.int32), axis=0)
                final_token = v_start + match_idx
                found = 1

            cum_sum += tl.sum(val)

    tl.store(Predicts + last_accepted_global_idx, final_token)


def chain_speculative_sampling_sharded(
    predicts,
    accept_index,
    accept_token_num,
    candidates,
    retrive_index,
    uniform_samples,
    uniform_samples_for_final_sampling,
    target_probs,
    draft_probs_sharded,
    shard_width: int,
    rank: int,
    world: int,
    all_gather_into_tensor,
):
    """``chain_speculative_sampling_triton`` (non-block) with a vocab-sharded draft distribution ``[bs, steps, S+pad]``.

    Returns the rank-0 accept counts this rank used for the gathered q row (for the caller's checks).
    """
    batch_size, num_slots = candidates.shape
    vocab_size = target_probs.shape[-1]
    steps = draft_probs_sharded.shape[1]
    assert vocab_size == world * shard_width and steps == num_slots - 1
    device = target_probs.device
    last_idx = torch.empty((batch_size,), dtype=torch.int32, device=device)
    # Accept counts padded to 16 bytes for the custom all-gather.
    pad = triton.cdiv(batch_size, 4) * 4
    acc = torch.zeros((pad,), dtype=torch.int32, device=device) if pad != batch_size else torch.empty(
        (pad,), dtype=torch.int32, device=device)
    qx = draft_probs_sharded[:, :, shard_width]
    _chain_accept_kernel[(batch_size,)](
        predicts, accept_index, accept_token_num, acc, last_idx, candidates, retrive_index, uniform_samples,
        target_probs,
        qx, candidates.stride(0), candidates.stride(1), retrive_index.stride(0), retrive_index.stride(1),
        uniform_samples.stride(0), uniform_samples.stride(1), target_probs.stride(0), target_probs.stride(1),
        target_probs.stride(2), qx.stride(0), qx.stride(1), NUM_SLOTS=num_slots, num_warps=1,
    )
    # Rank 0's accept counts pick the q row every rank contributes (the caller broadcasts rank 0's results).
    acc_all = torch.empty((world, pad), dtype=torch.int32, device=device)
    all_gather_into_tensor(acc_all.view(torch.float32).view(world, pad), acc.view(torch.float32).view(1, pad))
    acc0 = acc_all[0, :batch_size]
    q_local = torch.empty((batch_size, shard_width), dtype=torch.float32, device=device)
    _select_q_row_kernel[(batch_size, triton.cdiv(shard_width, 4096))](
        draft_probs_sharded, acc0, q_local, shard_width, draft_probs_sharded.stride(0), draft_probs_sharded.stride(1),
        q_local.stride(0), STEPS=steps, BLOCK=4096, num_warps=4,
    )
    q_all = torch.empty((world, batch_size, shard_width), dtype=torch.float32, device=device)
    all_gather_into_tensor(q_all.view(world * batch_size, shard_width), q_local)
    q_rows = q_all.permute(1, 0, 2).reshape(batch_size, vocab_size)  # vocab-major copy
    _chain_final_kernel[(batch_size,)](
        predicts, accept_token_num, last_idx, uniform_samples_for_final_sampling, target_probs, q_rows,
        target_probs.stride(0), target_probs.stride(1), target_probs.stride(2), q_rows.stride(0), 0,
        q_rows.stride(1), NUM_SLOTS=num_slots, VOCAB_SIZE=vocab_size, BLOCK_V=4096, num_warps=4,
    )
    return acc0
