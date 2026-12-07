"""Exact sort-free top-p filter with the pytorch sampler's semantics (shared by the sampler and speculative verify).

The sampler sorts descending and keeps token j while the mass before it is <= top_p, so it keeps every token above a
boundary value v* and the first m tokens tied at v*. Here v* is found by searching fp32 bit patterns (non-negative
floats order like their bits) with fp64 sums, ties are taken in index order (a stable descending sort), and the kept
mass is renormalized.
"""

import os

import torch
import triton
import triton.language as tl

_PASSES = 14
_THRESHOLDS = 4
_ROW_BLOCK = 4096
_ROW_WARPS = 16
_OUT_BLOCK = 1024


@triton.jit
def _top_p_boundary_kernel(
    probs_ptr,
    top_p_ptr,
    t_ptr,
    m_ptr,
    sum_ptr,
    tie_prefix_ptr,
    vocab_size,
    num_chunks,
    PASSES: tl.constexpr,
    T: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    base = probs_ptr + row.to(tl.int64) * vocab_size
    p = tl.load(top_p_ptr + row).to(tl.float64)
    offs = tl.arange(0, BLOCK)

    # Bracket on bit patterns: mass strictly above lo exceeds p, mass strictly above hi does not.
    hi_max = tl.zeros([BLOCK], dtype=tl.int32)
    total_acc = tl.zeros([BLOCK], dtype=tl.float64)
    for off in range(0, vocab_size, BLOCK):
        idx = off + offs
        x = tl.load(base + idx, mask=idx < vocab_size, other=0.0)
        hi_max = tl.maximum(hi_max, x.to(tl.int32, bitcast=True))
        total_acc += x.to(tl.float64)
    total = tl.sum(total_acc, axis=0)
    lo = tl.full([], -1, tl.int64)
    hi = tl.max(hi_max, axis=0).to(tl.int64)
    keep_all = total <= p

    j = tl.arange(0, T) + 1
    for _ in range(PASSES):
        thr = lo + ((hi - lo) * j) // (T + 1)
        thr32 = thr.to(tl.int32)
        acc = tl.zeros([T, BLOCK], dtype=tl.float64)
        for off in range(0, vocab_size, BLOCK):
            idx = off + offs
            x = tl.load(base + idx, mask=idx < vocab_size, other=0.0)
            b = x.to(tl.int32, bitcast=True)
            acc += tl.where(b[None, :] > thr32[:, None], x.to(tl.float64)[None, :], 0.0)
        above = tl.sum(acc, axis=1)
        # Mass above a threshold falls as it rises, so the thresholds still above p form a prefix.
        n_lo = tl.sum((above > p).to(tl.int32), axis=0)
        lo = tl.max(tl.where(j <= n_lo, thr, lo), axis=0)
        hi = tl.min(tl.where(j > n_lo, thr, hi), axis=0)

    # Boundary value v* = bits hi; mass strictly above it, the tie count, and per-chunk tie prefixes (index order).
    above_acc = tl.zeros([BLOCK], dtype=tl.float64)
    ties_before = tl.full([], 0, tl.int32)
    hi32 = hi.to(tl.int32)
    for off in range(0, vocab_size, BLOCK):
        idx = off + offs
        x = tl.load(base + idx, mask=idx < vocab_size, other=0.0)
        b = x.to(tl.int32, bitcast=True)
        above_acc += tl.where(b > hi32, x.to(tl.float64), 0.0)
        tl.store(tie_prefix_ptr + row * num_chunks + off // BLOCK, ties_before)
        ties_before += tl.sum(((b == hi32) & (idx < vocab_size)).to(tl.int32), axis=0)
    mass_above = tl.sum(above_acc, axis=0)
    v = hi.to(tl.int32).to(tl.float32, bitcast=True).to(tl.float64)
    # The t-th tied token (1-based) has mass mass_above + (t - 1) * v before it.
    m = tl.minimum(ties_before.to(tl.float64), tl.floor((p - mass_above) / v) + 1.0).to(tl.int64)
    kept = mass_above + m.to(tl.float64) * v
    tl.store(t_ptr + row, tl.where(keep_all, -1, hi))
    tl.store(m_ptr + row, tl.where(keep_all, 0, m))
    tl.store(sum_ptr + row, tl.where(keep_all, total, kept))


@triton.jit
def _top_p_apply_kernel(
    probs_ptr,
    out_ptr,
    t_ptr,
    m_ptr,
    sum_ptr,
    tie_prefix_ptr,
    vocab_size,
    num_chunks,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    idx = chunk * BLOCK + tl.arange(0, BLOCK)
    valid = idx < vocab_size
    offs = row.to(tl.int64) * vocab_size + idx
    x = tl.load(probs_ptr + offs, mask=valid, other=0.0)
    b = x.to(tl.int32, bitcast=True).to(tl.int64)
    t = tl.load(t_ptr + row)
    m = tl.load(m_ptr + row)
    denom = tl.load(sum_ptr + row)
    tie = (b == t) & valid
    rank = tl.load(tie_prefix_ptr + row * num_chunks + chunk) + tl.cumsum(tie.to(tl.int32), axis=0) - tie.to(tl.int32)
    keep = (b > t) | (tie & (rank < m))
    tl.store(out_ptr + offs, tl.where(keep, (x.to(tl.float64) / denom).to(tl.float32), 0.0), mask=valid)


# Opt-in (SGLANG_ROCM_EXACT_TOP_P_SPLIT_MAX_ROWS=N): below N rows the single-block kernel leaves most of the GPU idle
# (one block per row walking the whole vocabulary 16 times), so each row is instead cut into a fixed number of chunks:
# 6 search passes of 31 thresholds, each one launch over (rows, chunks) whose blocks first sum the previous pass's
# per-chunk partials in a fixed order, then one launch for the boundary mass / tie counts and one that applies the
# filter. Same support, same fp64 sums up to order; bit-equal to the single-block kernel on 1768 checked rows.
_SPLIT_MAX_ROWS = int(os.environ.get("SGLANG_ROCM_EXACT_TOP_P_SPLIT_MAX_ROWS", "0"))

_SPLIT_CHUNKS = 32  # per row, fixed (results do not depend on the batch size)
_SPLIT_COLS = 32  # 31 thresholds per pass + one spare column (pass 0: total mass)
_SPLIT_PASSES = 6  # bracket (-1, bits(1.0) + 1] shrinks to width 1 in 6 passes of 32x
_SPLIT_LO0 = -1
_SPLIT_HI0 = 0x3F800001
_SPLIT_INF_BITS = 0x7F800000
_SPLIT_BLOCK = 512
_SPLIT_WARPS = 8


@triton.jit
def _split_bracket(part_ptr, state_ptr, top_p_ptr, row, rows, nchunks, PASS_PREV: tl.constexpr, NPASS: tl.constexpr,
             COLS: tl.constexpr, CB: tl.constexpr):
    """(lo, hi) after pass PASS_PREV: its bracket from state and the fixed-order sum of its per-chunk partials."""
    j = tl.arange(0, COLS)
    c = tl.arange(0, CB)
    p = tl.load(top_p_ptr + row).to(tl.float64)
    lo = tl.load(state_ptr + (row * NPASS + PASS_PREV) * 2)
    hi = tl.load(state_ptr + (row * NPASS + PASS_PREV) * 2 + 1)
    base = part_ptr + ((PASS_PREV * rows + row) * nchunks).to(tl.int64) * COLS
    prev = tl.load(base + c[:, None] * COLS + j[None, :], mask=c[:, None] < nchunks, other=0.0)
    above = tl.sum(prev, axis=0)
    valid = j < COLS - 1
    thr = lo + ((hi - lo) * (j + 1)) // COLS
    n_lo = tl.sum(((above > p) & valid).to(tl.int32), axis=0)
    new_lo = tl.max(tl.where(valid & (j + 1 <= n_lo), thr, lo), axis=0)
    new_hi = tl.min(tl.where(valid & (j + 1 > n_lo), thr, hi), axis=0)
    return new_lo, new_hi


@triton.jit
def _search_pass_kernel(probs_ptr, top_p_ptr, part_ptr, state_ptr, rows, vocab, chunk, nchunks,
                        PASS: tl.constexpr, NPASS: tl.constexpr, LO0: tl.constexpr, HI0: tl.constexpr,
                        INF_BITS: tl.constexpr, COLS: tl.constexpr, CB: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    ch = tl.program_id(1)
    j = tl.arange(0, COLS)
    if PASS == 0:
        lo = tl.full([], LO0, tl.int64)
        hi = tl.full([], HI0, tl.int64)
    else:
        lo, hi = _split_bracket(part_ptr, state_ptr, top_p_ptr, row, rows, nchunks, PASS - 1, NPASS, COLS, CB)
    if ch == 0:
        tl.store(state_ptr + (row * NPASS + PASS) * 2, lo)
        tl.store(state_ptr + (row * NPASS + PASS) * 2 + 1, hi)
    thr = lo + ((hi - lo) * (j + 1)) // COLS
    # Spare column: pass 0 sums the whole chunk (threshold -1), later passes nothing.
    spare: tl.constexpr = INF_BITS - (PASS == 0) * (INF_BITS + 1)
    thr = tl.where(j < COLS - 1, thr, spare).to(tl.int32)
    base = probs_ptr + row.to(tl.int64) * vocab
    start = ch * chunk
    stop = tl.minimum(start + chunk, vocab)
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([COLS, BLOCK], dtype=tl.float64)
    for off in range(start, stop, BLOCK):
        idx = off + offs
        x = tl.load(base + idx, mask=idx < stop, other=0.0)
        b = x.to(tl.int32, bitcast=True)
        acc += tl.where(b[None, :] > thr[:, None], x.to(tl.float64)[None, :], 0.0)
    part = tl.sum(acc, axis=1)
    tl.store(part_ptr + ((PASS * rows + row) * nchunks + ch).to(tl.int64) * COLS + j, part)


@triton.jit
def _boundary_stats_kernel(probs_ptr, top_p_ptr, part_ptr, state_ptr, hi_ptr, mass_ptr, ties_ptr, rows, vocab, chunk,
                           nchunks, NPASS: tl.constexpr, COLS: tl.constexpr, CB: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    ch = tl.program_id(1)
    _, hi = _split_bracket(part_ptr, state_ptr, top_p_ptr, row, rows, nchunks, NPASS - 1, NPASS, COLS, CB)
    if ch == 0:
        tl.store(hi_ptr + row, hi)
    hi32 = hi.to(tl.int32)
    base = probs_ptr + row.to(tl.int64) * vocab
    start = ch * chunk
    stop = tl.minimum(start + chunk, vocab)
    offs = tl.arange(0, BLOCK)
    above = tl.zeros([BLOCK], dtype=tl.float64)
    ties = tl.zeros([BLOCK], dtype=tl.int32)
    for off in range(start, stop, BLOCK):
        idx = off + offs
        valid = idx < stop
        x = tl.load(base + idx, mask=valid, other=0.0)
        b = x.to(tl.int32, bitcast=True)
        above += tl.where(b > hi32, x.to(tl.float64), 0.0)
        ties += ((b == hi32) & valid).to(tl.int32)
    tl.store(mass_ptr + row * nchunks + ch, tl.sum(above, axis=0))
    tl.store(ties_ptr + row * nchunks + ch, tl.sum(ties, axis=0))


@triton.jit
def _split_apply_kernel(probs_ptr, out_ptr, top_p_ptr, part_ptr, hi_ptr, mass_ptr, ties_ptr, rows, vocab, chunk, nchunks,
                  COLS: tl.constexpr, CB: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    ch = tl.program_id(1)
    c = tl.arange(0, CB)
    p = tl.load(top_p_ptr + row).to(tl.float64)
    cm = c < nchunks
    mass_above = tl.sum(tl.load(mass_ptr + row * nchunks + c, mask=cm, other=0.0), axis=0)
    tie_counts = tl.load(ties_ptr + row * nchunks + c, mask=cm, other=0)
    ties_total = tl.sum(tie_counts, axis=0)
    ties_before = tl.sum(tl.where(c < ch, tie_counts, 0), axis=0)
    # Total mass: spare column of pass 0.
    total = tl.sum(tl.load(part_ptr + (row * nchunks + c).to(tl.int64) * COLS + (COLS - 1), mask=cm, other=0.0), axis=0)
    hi = tl.load(hi_ptr + row)
    v = hi.to(tl.int32).to(tl.float32, bitcast=True).to(tl.float64)
    m = tl.minimum(ties_total.to(tl.float64), tl.floor((p - mass_above) / v) + 1.0).to(tl.int64)
    kept = mass_above + m.to(tl.float64) * v
    keep_all = total <= p
    t = tl.where(keep_all, -1, hi)
    m = tl.where(keep_all, 0, m)
    denom = tl.where(keep_all, total, kept)
    base = row.to(tl.int64) * vocab
    start = ch * chunk
    stop = tl.minimum(start + chunk, vocab)
    offs = tl.arange(0, BLOCK)
    rank0 = ties_before.to(tl.int64)
    for off in range(start, stop, BLOCK):
        idx = off + offs
        valid = idx < stop
        x = tl.load(probs_ptr + base + idx, mask=valid, other=0.0)
        b = x.to(tl.int32, bitcast=True).to(tl.int64)
        tie = (b == t) & valid
        ti = tie.to(tl.int32)
        rank = rank0 + (tl.cumsum(ti, axis=0) - ti).to(tl.int64)
        keep = (b > t) | (tie & (rank < m))
        tl.store(out_ptr + base + idx, tl.where(keep, (x.to(tl.float64) / denom).to(tl.float32), 0.0), mask=valid)
        rank0 += tl.sum(ti, axis=0).to(tl.int64)


def _top_p_normalize_probs_split(probs: torch.Tensor, top_ps: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    rows, vocab = probs.shape
    dev = probs.device
    chunk = triton.cdiv(triton.cdiv(vocab, _SPLIT_CHUNKS), _SPLIT_BLOCK) * _SPLIT_BLOCK
    nchunks = triton.cdiv(vocab, chunk)
    cb = triton.next_power_of_2(nchunks)
    part = torch.empty((_SPLIT_PASSES, rows, nchunks, _SPLIT_COLS), device=dev, dtype=torch.float64)
    state = torch.empty((rows, _SPLIT_PASSES, 2), device=dev, dtype=torch.int64)
    hi = torch.empty(rows, device=dev, dtype=torch.int64)
    mass = torch.empty((rows, nchunks), device=dev, dtype=torch.float64)
    ties = torch.empty((rows, nchunks), device=dev, dtype=torch.int32)
    grid = (rows, nchunks)
    for k in range(_SPLIT_PASSES):
        _search_pass_kernel[grid](
            probs, top_ps, part, state, rows, vocab, chunk, nchunks, PASS=k, NPASS=_SPLIT_PASSES, LO0=_SPLIT_LO0,
            HI0=_SPLIT_HI0, INF_BITS=_SPLIT_INF_BITS, COLS=_SPLIT_COLS, CB=cb, BLOCK=_SPLIT_BLOCK, num_warps=_SPLIT_WARPS,
        )
    _boundary_stats_kernel[grid](
        probs, top_ps, part, state, hi, mass, ties, rows, vocab, chunk, nchunks, NPASS=_SPLIT_PASSES, COLS=_SPLIT_COLS,
        CB=cb, BLOCK=_SPLIT_BLOCK, num_warps=4,
    )
    _split_apply_kernel[grid](
        probs, out, top_ps, part, hi, mass, ties, rows, vocab, chunk, nchunks, COLS=_SPLIT_COLS, CB=cb,
        BLOCK=_SPLIT_BLOCK, num_warps=4,
    )
    return out


def top_p_normalize_probs_exact(probs: torch.Tensor, top_ps: torch.Tensor) -> torch.Tensor:
    """Renormalized probabilities over the sampler's top-p support (stable tie order), without a vocabulary sort."""
    probs = probs.float().contiguous()
    rows, vocab = probs.shape
    out = torch.empty_like(probs)
    if rows == 0:
        return out
    if rows < _SPLIT_MAX_ROWS:
        return _top_p_normalize_probs_split(probs, top_ps.to(device=probs.device, dtype=torch.float32).contiguous(), out)
    dev = probs.device
    num_chunks = triton.cdiv(vocab, _ROW_BLOCK)
    t = torch.empty(rows, device=dev, dtype=torch.int64)
    m = torch.empty(rows, device=dev, dtype=torch.int64)
    s = torch.empty(rows, device=dev, dtype=torch.float64)
    tie_prefix = torch.empty((rows, num_chunks), device=dev, dtype=torch.int32)
    _top_p_boundary_kernel[(rows,)](
        probs, top_ps.to(device=dev, dtype=torch.float32).contiguous(), t, m, s, tie_prefix, vocab, num_chunks,
        PASSES=_PASSES, T=_THRESHOLDS, BLOCK=_ROW_BLOCK, num_warps=_ROW_WARPS,
    )
    _top_p_apply_kernel[(rows, num_chunks)](
        probs, out, t, m, s, tie_prefix, vocab, num_chunks, BLOCK=_ROW_BLOCK, num_warps=4,
    )
    return out
