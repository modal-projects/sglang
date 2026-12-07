"""Bit-identical replacement for decode-sized bf16 linears on gfx950 (GLM-5.3 verify: qkv_a / q_b / o_proj per TP4
rank), packaged as one module for sglang (python/sglang/srt/layers/skinny_bf16_gemm.py). Generated from
runs/gemm/skinny_gemm.py (Triton kernels) + runs/gemm/skinny_dispatch.py (dispatch table); see those for history.

Entry point: maybe_skinny(x, w) -> x @ w.T (bf16) or None (use the existing path).

Kernels: skinny bf16 GEMM for decode-sized M (y = x @ w.T, x [M, K], w [N, K], y [M, N] bf16) on gfx950.

Each CTA owns BM rows (default: all M rows, padded to a power of two) and a BN-wide slice of N, and walks K in
ascending order with fp32 MFMA accumulators, so every weight element is streamed from HBM once per M tile.

Bitwise reproduction of the aiter kernels. Every output element's value depends only on its own K accumulation:
  * MFMA v_mfma_f32_16x16x32_bf16 (matrix_instr_nonkdim=16), fp32 accumulator starting at 0, 32-wide K chunks
    accumulated in ascending K order, one RNE round to bf16 at the end.  This is what FlyDSL `..._ks1_wMxNx1_...`
    and the aiter Triton a16w16 kernel (BLOCK_K 256, nonkdim 16, NUM_KSPLIT 1) do, whatever their BM/BN/BK.
  * KW > 1 reproduces FlyDSL slice-K (`_w?x?xKW_`): within each reference K tile of BK_REF, chunk j goes to
    accumulator j // (BK_REF / KW / 32)...; i.e. accumulator w gets the K range [w*BK_REF/KW, (w+1)*BK_REF/KW) of
    every BK_REF tile. The KW partials are rounded to bf16 and summed in bf16 in wave order.
  * KSPLIT > 1 reproduces FlyDSL split-K (`_ks{KSPLIT}_`): K is cut into KSPLIT contiguous parts (working_k =
    ceil(K / KSPLIT) aligned to 8), each part's partial is rounded to bf16 and added into a zero-initialised bf16
    output in ascending part order. FlyDSL adds the parts with unordered bf16 atomics, so for KSPLIT >= 3 its own
    output is run-to-run nondeterministic; ascending order is one of the outputs it can produce.
"""
import functools
from sglang.srt.environ import envs

import torch
import triton
import triton.language as tl


@triton.jit
def _skinny_kernel(
    X, W, Y, M, N,
    stride_xm, stride_wn, stride_ym,
    K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    KSPLIT: tl.constexpr, WORK_K: tl.constexpr, KW: tl.constexpr,
    M_TILES: tl.constexpr, NUM_XCDS: tl.constexpr, EVEN_N: tl.constexpr, CACHE_B: tl.constexpr = "",
    SUM_FP32: tl.constexpr = False,
):
    pid = tl.program_id(0)
    # CTAs pid, pid + NUM_XCDS, ... run on one XCD. Give the M tiles of one N slice consecutive ids within an XCD so
    # the slice is fetched into that XCD's L2 once and the other M tiles hit it.
    if M_TILES > 1:
        xcd = pid % NUM_XCDS
        local = pid // NUM_XCDS
        pid_m = local % M_TILES
        pid_n = (local // M_TILES) * NUM_XCDS + xcd
    else:
        pid_m = 0
        pid_n = pid
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    m_mask = rm[:, None] < M
    if EVEN_N:
        n_mask = rn[None, :] >= 0
    else:
        n_mask = rn[None, :] < N
    rn_safe = tl.where(rn < N, rn, 0)
    x_ptrs = X + rm[:, None] * stride_xm + rk[None, :]
    w_ptrs = W + rn_safe[None, :] * stride_wn + rk[:, None]  # [BK, BN] view of w[N, K]

    out = tl.zeros((BM, BN), dtype=tl.float32)
    for s in tl.static_range(KSPLIT):
        k_lo = s * WORK_K
        k_hi = K if s == KSPLIT - 1 else k_lo + WORK_K
        acc0 = tl.zeros((BM, BN), dtype=tl.float32)
        if KW == 1:
            for k0 in range(k_lo, k_hi, BK):
                a = tl.load(x_ptrs + k0, mask=m_mask, other=0.0)
                b = tl.load(w_ptrs + k0, cache_modifier=CACHE_B)
                acc0 = tl.dot(a, b, acc0)
            part = acc0.to(tl.bfloat16)
        else:
            acc1 = tl.zeros((BM, BN), dtype=tl.float32)
            for k0 in range(k_lo, k_hi, 2 * BK):
                a0 = tl.load(x_ptrs + k0, mask=m_mask, other=0.0)
                b0 = tl.load(w_ptrs + k0, cache_modifier=CACHE_B)
                a1 = tl.load(x_ptrs + k0 + BK, mask=m_mask, other=0.0)
                b1 = tl.load(w_ptrs + k0 + BK, cache_modifier=CACHE_B)
                acc0 = tl.dot(a0, b0, acc0)
                acc1 = tl.dot(a1, b1, acc1)
            if SUM_FP32:
                acc0 = acc0 + acc1
            else:
                part = (acc0.to(tl.bfloat16).to(tl.float32) + acc1.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        if SUM_FP32:
            # experimental: fp32 partials summed in fp32 (hipBLASLt-style), one bf16 round at the end
            out = acc0 if s == 0 else out + acc0
        elif KSPLIT == 1:
            out = part.to(tl.float32)
        else:
            out = (out + part.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    y_ptrs = Y + rm[:, None] * stride_ym + rn[None, :]
    tl.store(y_ptrs, out.to(tl.bfloat16), mask=m_mask & n_mask)


def _working_k(k, ksplit):
    wk = -(-k // ksplit)
    return -(-wk // 8) * 8


def skinny_gemm(x, w, out=None, *, bm=None, bn=16, bk=64, ksplit=1, kw=1, bk_ref=None, num_warps=4,
                num_stages=2, nonkdim=16, waves_per_eu=0, num_xcds=8, cache_b="", sum_fp32=False):
    """y = x @ w.T. ksplit/kw/bk_ref select the reference accumulation structure (see module doc).

    For kw == 2 the kernel's K step is the reference slice width: bk is forced to bk_ref // 2.
    """
    m, k = x.shape
    n = w.shape[0]
    assert w.shape[1] == k and x.stride(1) == 1 and w.stride(1) == 1
    if bm is None:
        bm = max(16, triton.next_power_of_2(m))
    if kw == 2:
        assert bk_ref is not None
        bk = bk_ref // 2
    work_k = _working_k(k, ksplit) if ksplit > 1 else k
    assert work_k % (bk * kw) == 0 and (k - (ksplit - 1) * work_k) % (bk * kw) == 0
    if out is None:
        out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    m_tiles = triton.cdiv(m, bm)
    n_tiles = triton.cdiv(n, bn)
    if m_tiles > 1:
        n_tiles = triton.cdiv(n_tiles, num_xcds) * num_xcds  # surplus CTAs have pid_n beyond N: masked out
    grid = (m_tiles * n_tiles,)
    _skinny_kernel[grid](
        x, w, out, m, n, x.stride(0), w.stride(0), out.stride(0),
        K=k, BM=bm, BN=bn, BK=bk, KSPLIT=ksplit, WORK_K=work_k, KW=kw, M_TILES=m_tiles, NUM_XCDS=num_xcds,
        EVEN_N=(n % bn == 0 and m_tiles == 1), CACHE_B=cache_b, SUM_FP32=sum_fp32,
        num_warps=num_warps, num_stages=num_stages, matrix_instr_nonkdim=nonkdim, waves_per_eu=waves_per_eu,
    )
    return out


# --- two same-shape GEMMs on one A in one launch (q_b + the DSA indexer's wq_b, both 4096 x 2048 per TP4 rank):
# the _skinny_kernel body with a GEMM selector, so every output element runs the K chain skinny_gemm runs. -----
@triton.jit
def _skinny_pair_kernel(
    X, W1, W2, Y1, Y2, M, N,
    stride_xm, stride_wn, stride_ym,
    K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    KSPLIT: tl.constexpr, WORK_K: tl.constexpr, KW: tl.constexpr,
    M_TILES: tl.constexpr, NUM_XCDS: tl.constexpr, EVEN_N: tl.constexpr, GRID1: tl.constexpr,
    CACHE_B: tl.constexpr = "",
):
    pid_all = tl.program_id(0)
    second = pid_all >= GRID1
    pid = tl.where(second, pid_all - GRID1, pid_all)
    W = tl.where(second, W2, W1)
    Y = tl.where(second, Y2, Y1)
    if M_TILES > 1:
        xcd = pid % NUM_XCDS
        local = pid // NUM_XCDS
        pid_m = local % M_TILES
        pid_n = (local // M_TILES) * NUM_XCDS + xcd
    else:
        pid_m = 0
        pid_n = pid
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    m_mask = rm[:, None] < M
    if EVEN_N:
        n_mask = rn[None, :] >= 0
    else:
        n_mask = rn[None, :] < N
    rn_safe = tl.where(rn < N, rn, 0)
    x_ptrs = X + rm[:, None] * stride_xm + rk[None, :]
    w_ptrs = W + rn_safe[None, :] * stride_wn + rk[:, None]

    out = tl.zeros((BM, BN), dtype=tl.float32)
    for s in tl.static_range(KSPLIT):
        k_lo = s * WORK_K
        k_hi = K if s == KSPLIT - 1 else k_lo + WORK_K
        acc0 = tl.zeros((BM, BN), dtype=tl.float32)
        if KW == 1:
            for k0 in range(k_lo, k_hi, BK):
                a = tl.load(x_ptrs + k0, mask=m_mask, other=0.0)
                b = tl.load(w_ptrs + k0, cache_modifier=CACHE_B)
                acc0 = tl.dot(a, b, acc0)
            part = acc0.to(tl.bfloat16)
        else:
            acc1 = tl.zeros((BM, BN), dtype=tl.float32)
            for k0 in range(k_lo, k_hi, 2 * BK):
                a0 = tl.load(x_ptrs + k0, mask=m_mask, other=0.0)
                b0 = tl.load(w_ptrs + k0, cache_modifier=CACHE_B)
                a1 = tl.load(x_ptrs + k0 + BK, mask=m_mask, other=0.0)
                b1 = tl.load(w_ptrs + k0 + BK, cache_modifier=CACHE_B)
                acc0 = tl.dot(a0, b0, acc0)
                acc1 = tl.dot(a1, b1, acc1)
            part = (acc0.to(tl.bfloat16).to(tl.float32) + acc1.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        if KSPLIT == 1:
            out = part.to(tl.float32)
        else:
            out = (out + part.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    y_ptrs = Y + rm[:, None] * stride_ym + rn[None, :]
    tl.store(y_ptrs, out.to(tl.bfloat16), mask=m_mask & n_mask)


def skinny_gemm_pair(x, w1, w2, *, bm=None, bn=16, bk=64, ksplit=1, kw=1, bk_ref=None, num_warps=4,
                     num_stages=2, nonkdim=16, waves_per_eu=0, num_xcds=8, cache_b=""):
    """(x @ w1.T, x @ w2.T) for w1, w2 of one shape, as two skinny_gemm calls with the same arguments would."""
    m, k = x.shape
    n = w1.shape[0]
    assert w1.shape == w2.shape and w1.stride() == w2.stride() and x.stride(1) == 1 and w1.stride(1) == 1
    if bm is None:
        bm = max(16, triton.next_power_of_2(m))
    if kw == 2:
        assert bk_ref is not None
        bk = bk_ref // 2
    work_k = _working_k(k, ksplit) if ksplit > 1 else k
    assert work_k % (bk * kw) == 0 and (k - (ksplit - 1) * work_k) % (bk * kw) == 0
    y1 = torch.empty((m, n), dtype=x.dtype, device=x.device)
    y2 = torch.empty((m, n), dtype=x.dtype, device=x.device)
    m_tiles = triton.cdiv(m, bm)
    n_tiles = triton.cdiv(n, bn)
    if m_tiles > 1:
        n_tiles = triton.cdiv(n_tiles, num_xcds) * num_xcds
    grid1 = m_tiles * n_tiles
    _skinny_pair_kernel[(2 * grid1,)](
        x, w1, w2, y1, y2, m, n, x.stride(0), w1.stride(0), y1.stride(0),
        K=k, BM=bm, BN=bn, BK=bk, KSPLIT=ksplit, WORK_K=work_k, KW=kw, M_TILES=m_tiles, NUM_XCDS=num_xcds,
        EVEN_N=(n % bn == 0 and m_tiles == 1), GRID1=grid1, CACHE_B=cache_b,
        num_warps=num_warps, num_stages=num_stages, matrix_instr_nonkdim=nonkdim, waves_per_eu=waves_per_eu,
    )
    return y1, y2


# --- reference structure of the current dispatch, parsed from the kernel it runs ---------------------------------
def ref_structure(desc):
    """(ksplit, kw, bk_ref) of the accumulation the current kernel uses, from dispatch.current_call's description.

    Returns None when the backend is not one we model (torch/hipBLASLt).
    """
    import re
    if desc.startswith("triton"):
        return (1, 1, None)
    mt = re.search(r"_t(\d+)x(\d+)x(\d+)x(\d+)_ks(\d+)_w(\d+)x(\d+)x(\d+)_", desc)
    if desc.startswith("flydsl") and mt:
        bk, ks, kw = int(mt.group(3)), int(mt.group(5)), int(mt.group(8))
        return (ks, kw, bk)
    return None


# --- Parallel split-K variant (Triton): one CTA per (tile, K part), bf16 partials to a workspace, then an ordered
# bf16 reduction (part 0, 1, 2, ...). Same bits as skinny_gemm(ksplit=KS) and as FlyDSL `_ks{KS}_` when its atomics
# land in ascending order. -------------------------------------------------------------------------------------------
@triton.jit
def _splitk_part_kernel(
    X, W, P, M, N, stride_xm, stride_wn,
    K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, KSPLIT: tl.constexpr,
    WORK_K: tl.constexpr, KW: tl.constexpr, M_TILES: tl.constexpr, N_TILES: tl.constexpr,
    SUM_FP32: tl.constexpr = False,
):
    pid = tl.program_id(0)
    s = tl.program_id(1)
    pid_m = pid % M_TILES
    pid_n = pid // M_TILES
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    m_mask = rm[:, None] < M
    rn_safe = tl.where(rn < N, rn, 0)
    x_ptrs = X + rm[:, None] * stride_xm + rk[None, :]
    w_ptrs = W + rn_safe[None, :] * stride_wn + rk[:, None]
    k_lo = s * WORK_K
    k_hi = tl.minimum(k_lo + WORK_K, K)
    acc0 = tl.zeros((BM, BN), dtype=tl.float32)
    if KW == 1:
        for k0 in range(k_lo, k_hi, BK):
            a = tl.load(x_ptrs + k0, mask=m_mask, other=0.0)
            b = tl.load(w_ptrs + k0)
            acc0 = tl.dot(a, b, acc0)
        if SUM_FP32:
            part = acc0
        else:
            part = acc0.to(tl.bfloat16)
    else:
        acc1 = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(k_lo, k_hi, 2 * BK):
            a0 = tl.load(x_ptrs + k0, mask=m_mask, other=0.0)
            b0 = tl.load(w_ptrs + k0)
            a1 = tl.load(x_ptrs + k0 + BK, mask=m_mask, other=0.0)
            b1 = tl.load(w_ptrs + k0 + BK)
            acc0 = tl.dot(a0, b0, acc0)
            acc1 = tl.dot(a1, b1, acc1)
        part = (acc0.to(tl.bfloat16).to(tl.float32) + acc1.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    p_ptrs = P + s * M * N + rm[:, None] * N + rn[None, :]
    tl.store(p_ptrs, part, mask=m_mask & (rn[None, :] < N))


@triton.jit
def _splitk_reduce_kernel(P, Y, MN, N, stride_ym, KSPLIT: tl.constexpr, BLOCK: tl.constexpr,
                          SUM_FP32: tl.constexpr = False):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < MN
    out = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(KSPLIT):
        p = tl.load(P + s * MN + offs, mask=mask, other=0.0)
        if SUM_FP32:
            # hipBLASLt split-K: fp32 partials summed in fp32, part 0 first
            out = p if s == 0 else out + p
        else:
            out = (out + p.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    row = offs // N
    col = offs % N
    tl.store(Y + row * stride_ym + col, out.to(tl.bfloat16), mask=mask)


def skinny_gemm_splitk(x, w, out=None, *, bm=None, bn=32, bk=64, ksplit=2, kw=1, bk_ref=None, num_warps=4,
                       num_stages=3, waves_per_eu=0, reduce_block=1024, sum_fp32=False):
    m, k = x.shape
    n = w.shape[0]
    assert ksplit > 1
    if bm is None:
        bm = max(16, triton.next_power_of_2(m))
    if kw == 2:
        bk = bk_ref // 2
    work_k = _working_k(k, ksplit)
    assert work_k % (bk * kw) == 0 and (k - (ksplit - 1) * work_k) % (bk * kw) == 0
    if out is None:
        out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    assert not (sum_fp32 and kw > 1)
    parts = torch.empty((ksplit, m, n), dtype=torch.float32 if sum_fp32 else torch.bfloat16, device=x.device)
    m_tiles = triton.cdiv(m, bm)
    n_tiles = triton.cdiv(n, bn)
    _splitk_part_kernel[(m_tiles * n_tiles, ksplit)](
        x, w, parts, m, n, x.stride(0), w.stride(0),
        K=k, BM=bm, BN=bn, BK=bk, KSPLIT=ksplit, WORK_K=work_k, KW=kw, M_TILES=m_tiles, N_TILES=n_tiles,
        SUM_FP32=sum_fp32,
        num_warps=num_warps, num_stages=num_stages, matrix_instr_nonkdim=16, waves_per_eu=waves_per_eu,
    )
    _splitk_reduce_kernel[(triton.cdiv(m * n, reduce_block),)](
        parts, out, m * n, n, out.stride(0), KSPLIT=ksplit, BLOCK=reduce_block, SUM_FP32=sum_fp32, num_warps=4)
    return out


# ======================= dispatch =======================
# Drop-in dispatch for the GLM-5.3 verify bf16 linears: run the bit-identical Triton replacement when it is faster.
#
# Integration (sglang/srt/layers/quantization/unquant.py, UnquantizedLinearMethod.apply, aiter branch):
#
#     elif _use_aiter and type(layer.weight.data) is torch.Tensor:
#         if _SKINNY_MAX_M and bias is None and x.dim() == 2 and x.shape[0] <= _SKINNY_MAX_M:
#             y = skinny_dispatch.maybe_skinny(x, layer.weight)
#             if y is not None:
#                 return y
#         if _is_gfx95 and _prefer_triton_a16w16(x, layer.weight): ...
#
# with _SKINNY_MAX_M = envs.SGLANG_SKINNY_BF16_GEMM_MAX_M.get() (0 = off).
#
# Bit-identity is kept for every M by construction: the accumulation structure (split-K parts, slice-K accumulators)
# is read at call time from the kernel the current dispatch would run for this exact (M, N, K) (same aiter lookup), and
# only the output tiling changes. Shapes whose current backend is not modelled (torch/hipBLASLt with no tuned row,
# except the o_proj Ms whose hipBLASLt structure was measured: HIPBLASLT_STRUCTURE) fall through to the current path.
#
# CUDA-graph capturable: yes. The decision and config are host-side Python at capture time (M is fixed per graph);
# the kernels are plain Triton launches with no host sync; the split-K workspace is a torch.empty inside the call
# (allocated from the graph pool under capture).


# (N, K) -> list of (max_m, {(ksplit, kw) or "*": (kind, tiling)}); the first row with M <= max_m whose structure
# key matches the current kernel's accumulation structure wins. Tilings from the cold sweeps (bench_cold.py sweep,
# sweep_splitk.py) on MI355X / ROCm 7.2; rows only where the replacement measured faster (validate_dispatch.py).
_SPLITK_A = dict(bm=64, bn=64, bk=128, num_stages=3)
TABLE = {
    # qkv_a is left on the current FlyDSL split-K: its bf16-atomic partial sums are nondeterministic, so no
    # replacement can be bit-identical to it (an ordered split-K is a different, reordered result).
    # q_b
    (4096, 2048): [
        (64, {"*": ("seq", dict(bm=64, bn=16, bk=256, num_stages=3))}),
        (128, {(1, 2): ("seq", dict(bm=64, bn=32, bk=64, num_stages=4)),
               (1, 1): ("seq", dict(bm=64, bn=32, bk=256, num_stages=3))}),
        (224, {(1, 1): ("seq", dict(bm=64, bn=64, bk=128, num_stages=4))}),
    ],
    # o_proj: current FlyDSL is as fast or faster from M=126 up (140/154 slice-K replacement measured slower)
    (6144, 4096): [
        (64, {"*": ("seq", dict(bm=64, bn=32, bk=256, num_stages=3))}),
        (128, {(2, 1): ("splitk", dict(bm=128, bn=64, bk=128, num_stages=3)),
               (1, 1): ("seq", dict(bm=64, bn=64, bk=128, num_stages=4)),
               (8, 1, "fp32"): ("splitk", dict(bm=128, bn=64, bk=64, num_stages=3))}),
    ],
}
# hipBLASLt (torch F.linear) picks its algorithm per M. Measured structures (bitwise on 3 seeds):
#   o_proj M=112, 126: plain chain (126 not used: the replacement is slower there)
#   o_proj M=98: split-K 8 (K parts of 512) with fp32 partials summed in fp32 in part order, one bf16 round
HIPBLASLT_STRUCTURE = {(6144, 4096, 112): (1, 1, None), (6144, 4096, 98): (8, 1, None, "fp32")}


def _prefer_triton(m, k):
    max_m = 512 if k <= 512 else 64
    return 0 < k <= 2048 and 0 < m <= max_m


def _structure(m, n, k):
    """(ksplit, kw, bk_ref) of the kernel the current dispatch runs for this shape, or None if not modelled."""
    if _prefer_triton(m, k):
        return (1, 1, None)  # aiter Triton a16w16: BLOCK_K 256, nonkdim 16, NUM_KSPLIT 1 -> plain chain
    from aiter.tuned_gemm import get_GEMM_A16W16_config
    cfg = get_GEMM_A16W16_config(m, n, k, False, "torch.bfloat16", "torch.bfloat16")
    lib = cfg.get("libtype")
    if lib == "flydsl":
        return ref_structure("flydsl:" + (cfg.get("kernelName") or ""))
    if lib == "triton":
        return (1, 1, None)
    if lib in ("torch", "hipblaslt"):
        return HIPBLASLT_STRUCTURE.get((n, k, m))
    return None


@functools.lru_cache(maxsize=1024)
def _plan(m, n, k):
    rows = TABLE.get((n, k))
    if not rows:
        return None
    st = _structure(m, n, k)
    if st is None:
        return None
    ks, kw, bkr = st[:3]
    fp32 = len(st) > 3
    for max_m, by_struct in rows:
        if m <= max_m:
            break
    else:
        return None
    entry = by_struct.get((ks, kw, "fp32")) if fp32 else (by_struct.get((ks, kw)) or by_struct.get("*"))
    if entry is None:
        return None
    kind, tiling = entry
    if kind == "seq" and ks > 1:
        return None  # sequential split loops are slow; only the parallel split-K form is worth running
    args = dict(tiling, ksplit=ks, kw=kw)
    if fp32:
        args["sum_fp32"] = True
    bk = args["bk"]
    if kw > 1:
        args["bk_ref"] = bkr
        bk = bkr // 2
        args.pop("bk")
    step = bk * kw
    work_k = _working_k(k, ks) if ks > 1 else k
    if work_k % step or k - (ks - 1) * work_k <= 0 or (k - (ks - 1) * work_k) % step:
        return None
    if args["num_stages"] * (args["bm"] + args["bn"]) * bk * 2 > 160 * 1024:
        return None
    return kind, args


def maybe_skinny(x, w):
    """x @ w.T with the bit-identical replacement, or None to use the current path."""
    if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16 or x.stride(-1) != 1 or w.stride(-1) != 1:
        return None
    m, k = x.shape
    n = w.shape[0]
    plan = _plan(m, n, k)
    if plan is None:
        return None
    kind, args = plan
    if kind == "splitk":
        return skinny_gemm_splitk(x, w, **args)
    return skinny_gemm(x, w, **args)



def maybe_skinny_pair(x, w1, w2):
    """(x @ w1.T, x @ w2.T) in one launch, bit-identical to two maybe_skinny calls, or None when maybe_skinny would
    not run its sequential kernel for this shape (or the two weights differ in shape / layout)."""
    if (
        x.dtype != torch.bfloat16 or x.stride(-1) != 1 or x.dim() != 2
        or w1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16
        or w1.shape != w2.shape or w1.stride() != w2.stride() or w1.stride(-1) != 1
    ):
        return None
    m, k = x.shape
    n = w1.shape[0]
    if (n, k) in REORDERED_TABLE:
        return None
    plan = _plan(m, n, k)
    if plan is None or plan[0] != "seq":
        return None
    return skinny_gemm_pair(x, w1, w2, **plan[1])

# ======================= reordered: same-precision ordered split-K (SGLANG_SKINNY_BF16_GEMM_REORDERED=1) ===========
# Not bit-identical to the current kernels; used only for (N, K, M) rows in REORDERED_TABLE, where it measured faster
# and closer to an fp64 reference than the current kernel (runs/gemm2 in the hc11 climb).
#
# Accumulation: bf16 inputs, fp32 MFMA accumulation. K is cut into KSPLIT equal contiguous parts; each part is one
# fp32 MFMA chain over ascending 32-wide K chunks. The parts' fp32 partials go to a workspace and a second kernel sums
# them in fixed part order 0, 1, ..., KSPLIT-1 in fp32 and rounds once to bf16. No atomics: deterministic run to run.
# The current qkv_a kernel (FlyDSL ks3/ks4/ks6) rounds each partial to bf16 and adds them with bf16 atomics in
# arbitrary order (nondeterministic); the current dense gate_up kernel (FlyDSL kw2 / ks2) rounds two partials to bf16
# and adds them in bf16. Both lose precision this path keeps.
@triton.jit
def _sk32_part_kernel(
    X, W, P, M, N, stride_xm, stride_wn,
    K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, KSPLIT: tl.constexpr,
    WORK_K: tl.constexpr, M_TILES: tl.constexpr, NUM_XCDS: tl.constexpr, REMAP: tl.constexpr,
):
    pid = tl.program_id(0)
    if REMAP:
        # CTAs pid, pid + NUM_XCDS, ... share an XCD: the M tiles of one (N slice, K part) get consecutive slots on it
        # so the weight tile is fetched into that XCD's L2 once.
        xcd = pid % NUM_XCDS
        local = pid // NUM_XCDS
        pid_m = local % M_TILES
        g = (local // M_TILES) * NUM_XCDS + xcd
    else:
        pid_m = pid % M_TILES
        g = pid // M_TILES
    s = g % KSPLIT
    pid_n = g // KSPLIT
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    m_mask = rm[:, None] < M
    rn_safe = tl.where(rn < N, rn, 0)
    k_lo = s * WORK_K
    x_ptrs = X + rm[:, None] * stride_xm + (k_lo + rk)[None, :]
    w_ptrs = W + rn_safe[None, :] * stride_wn + (k_lo + rk)[:, None]  # [BK, BN] view of w[N, K]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for i in range(0, WORK_K // BK):
        a = tl.load(x_ptrs + i * BK, mask=m_mask, other=0.0)
        b = tl.load(w_ptrs + i * BK)
        acc = tl.dot(a, b, acc)
    tl.store(P + s * M * N + rm[:, None] * N + rn[None, :], acc, mask=m_mask & (rn[None, :] < N))


@triton.jit
def _sk32_reduce_kernel(P, Y, MN, N, stride_ym, KSPLIT: tl.constexpr, BLOCK: tl.constexpr, CONTIG: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < MN
    acc = tl.load(P + offs, mask=mask, other=0.0)
    for s in tl.static_range(1, KSPLIT):  # fixed order: part 0, then 1, 2, ... in fp32; one bf16 round
        acc = acc + tl.load(P + s * MN + offs, mask=mask, other=0.0)
    if CONTIG:
        tl.store(Y + offs, acc.to(tl.bfloat16), mask=mask)
    else:
        tl.store(Y + (offs // N) * stride_ym + offs % N, acc.to(tl.bfloat16), mask=mask)


def splitk_fp32_gemm(x, w, out=None, *, bm, bn, bk, ksplit, num_warps, num_stages, waves_per_eu=0, remap=True,
                     num_xcds=8, reduce_block=2048, reduce_warps=4):
    """y = x @ w.T (bf16) by ordered fp32 split-K (see above). CUDA-graph capturable: the workspace is a torch.empty
    in the call (graph pool under capture), launches are plain Triton with no host sync."""
    m, k = x.shape
    n = w.shape[0]
    assert ksplit > 1 and k % ksplit == 0 and (k // ksplit) % bk == 0
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    m_tiles = triton.cdiv(m, bm)
    groups = triton.cdiv(n, bn) * ksplit
    remap = bool(remap and m_tiles > 1)
    if remap:
        groups = triton.cdiv(groups, num_xcds) * num_xcds  # surplus CTAs land beyond N: masked out
    parts = torch.empty((ksplit, m, n), dtype=torch.float32, device=x.device)
    _sk32_part_kernel[(m_tiles * groups,)](
        x, w, parts, m, n, x.stride(0), w.stride(0),
        K=k, BM=bm, BN=bn, BK=bk, KSPLIT=ksplit, WORK_K=k // ksplit, M_TILES=m_tiles, NUM_XCDS=num_xcds,
        REMAP=remap, num_warps=num_warps, num_stages=num_stages, matrix_instr_nonkdim=16, waves_per_eu=waves_per_eu,
    )
    _sk32_reduce_kernel[(triton.cdiv(m * n, reduce_block),)](
        parts, out, m * n, n, out.stride(0), KSPLIT=ksplit, BLOCK=reduce_block, CONTIG=out.stride(0) == n,
        num_warps=reduce_warps)
    return out


# (N, K) -> [(min_m, max_m, config)]. Cold timings (HIP graphs, weights rotated beyond the MALL), MI355X / ROCm 7.2,
# at every verify M = 7 x captured bs; fp64 error over random + real-checkpoint inputs (runs/gemm2/README.md).
_RQ_A = dict(bm=128, bn=64, bk=128, ksplit=6, num_warps=8, num_stages=3, remap=True, waves_per_eu=0)
_RQ_B = dict(bm=128, bn=128, bk=64, ksplit=6, num_warps=8, num_stages=4, remap=True, waves_per_eu=2)
_RQ_C = dict(bm=128, bn=64, bk=128, ksplit=3, num_warps=8, num_stages=3, remap=True, waves_per_eu=0)
REORDERED_TABLE = {
    # qkv_a (fused q_a + kv_a, replicated): current FlyDSL ks3/4/6 12.0-23.7 us -> 11.0-18.9 us at M = 56-224
    (2624, 6144): [(56, 126, _RQ_A), (127, 189, _RQ_B), (190, 224, _RQ_C)],
    # dense-layer (0-2) gate_up per TP4 rank: current FlyDSL kw2 35.8-38.7 us -> 29.3-34.5 us at M = 140-224
    (6144, 6144): [(127, 224, dict(bm=256, bn=128, bk=64, ksplit=4, num_warps=8, num_stages=3, remap=True,
                                   waves_per_eu=2))],
}


def reordered_plan(m, n, k):
    for lo, hi, cfg in REORDERED_TABLE.get((n, k), ()):
        if lo <= m <= hi:
            return cfg
    return None


def maybe_reordered(x, w):
    """x @ w.T with the reordered same-precision split-K, or None (not a REORDERED_TABLE row: use the other paths)."""
    if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16 or x.stride(-1) != 1 or w.stride(-1) != 1:
        return None
    m, k = x.shape
    cfg = reordered_plan(m, w.shape[0], k)
    if cfg is None:
        return None
    return splitk_fp32_gemm(x, w, **cfg)
