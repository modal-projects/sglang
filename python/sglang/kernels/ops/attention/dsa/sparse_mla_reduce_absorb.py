"""Sparse-MLA split-K reduce fused into the MLA v-absorb batched GEMM (gfx950 decode/verify).

Bit-identical to _sparse_mla_reduce_kernel (sglang triton_sparse_mla.py) followed by aiter's
_batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant_kernel: the GEMM body is aiter's,
unchanged, except that each A tile is produced from the split partials instead of loaded. The combine repeats the
reduce kernel's arithmetic in the order its tl.sum trees evaluate (identified bit for bit by mla_reduce_order.py):
  P == 2: s = w0 + w1;                  out = a0*s0 + a1*s1
  P == 4: s = (w0 + w2) + (w1 + w3);    out = (a0*s0 + a2*s2) + (a1*s1 + a3*s3)
with w_i = exp2(l_i - max), s_i = exp2(l_i - max - log2(max(s, 1e-30))), no mul+add contraction; rounded to bf16 as
the reduce stores it. Saves one launch per layer and the bf16 round trip of the reduced attention output.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _opaque(x):
    # Identity the compiler cannot see through, so a product is never contracted into an FMA with the add after it
    # (the reduce kernel rounds every product, then adds).
    return tl.inline_asm_elementwise("v_mov_b32 $0, $1", "=v,v", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _combine_tile(lse_ptr, acc_ptr, rows, d, h, l0, l1, l2, l3, m, lg,
                  KV_SPLITS: tl.constexpr, HP: tl.constexpr, D_V: tl.constexpr, P: tl.constexpr):
    base = rows[:, None] * (KV_SPLITS * HP * D_V) + h * D_V + d[None, :]
    a0 = tl.load(acc_ptr + base).to(tl.float32)
    a1 = tl.load(acc_ptr + base + HP * D_V).to(tl.float32)
    s0 = tl.exp2(l0 - m - lg)[:, None]
    s1 = tl.exp2(l1 - m - lg)[:, None]
    if P == 2:
        o = _opaque(a0 * s0) + _opaque(a1 * s1)
    else:
        a2 = tl.load(acc_ptr + base + 2 * HP * D_V).to(tl.float32)
        a3 = tl.load(acc_ptr + base + 3 * HP * D_V).to(tl.float32)
        s2 = tl.exp2(l2 - m - lg)[:, None]
        s3 = tl.exp2(l3 - m - lg)[:, None]
        o = (_opaque(a0 * s0) + _opaque(a2 * s2)) + (_opaque(a1 * s1) + _opaque(a3 * s3))
    return o.to(tl.bfloat16)


@triton.heuristics(
    {
        "EVEN_K": lambda args: args["K"] % args["BLOCK_SIZE_K"] == 0,
        "EVEN_MN": lambda args: (args["M"] % args["BLOCK_SIZE_M"] == 0)
        and (args["N"] % args["BLOCK_SIZE_N"] == 0),
    }
)
@triton.jit(do_not_specialize=["M", "N"])
def _sparse_mla_reduce_absorb_v_kernel(
    lse_ptr,
    acc_ptr,
    b_ptr,
    c_ptr,
    b_scale_ptr,
    M,
    N,
    K,
    stride_in_bb,
    stride_in_bk,
    stride_in_bn,
    stride_in_cb,
    stride_in_cm,
    stride_in_cn,
    KV_SPLITS: tl.constexpr,
    P: tl.constexpr,
    HP: tl.constexpr,
    D_V: tl.constexpr,
    DTYPE_MAX: tl.constexpr,
    DTYPE_MIN: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_MN: tl.constexpr,
    cache_modifier: tl.constexpr,
):
    tl.static_assert(P == 2 or P == 4, "split counts 2 and 4 only")
    tl.static_assert(EVEN_K, "K (kv_lora_rank) must be a multiple of the quant group")
    stride_bb = tl.cast(stride_in_bb, tl.int64)
    stride_bk = tl.cast(stride_in_bk, tl.int64)
    stride_bn = tl.cast(stride_in_bn, tl.int64)
    stride_cb = tl.cast(stride_in_cb, tl.int64)
    stride_cm = tl.cast(stride_in_cm, tl.int64)
    stride_cn = tl.cast(stride_in_cn, tl.int64)

    tl.assume(stride_bb > 0)
    tl.assume(stride_bk > 0)
    tl.assume(stride_bn > 0)
    tl.assume(stride_cb > 0)
    tl.assume(stride_cm > 0)
    tl.assume(stride_cn > 0)

    batch_id = tl.program_id(axis=0)
    pid = tl.program_id(axis=1)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)

    if GROUP_SIZE_M == 1:
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n
    else:
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + (pid % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

    batch_id = tl.cast(batch_id, tl.int64)
    pid_m = tl.cast(pid_m, tl.int64)
    pid_n = tl.cast(pid_n, tl.int64)

    tl.assume(pid_m >= 0)
    tl.assume(pid_n >= 0)
    tl.assume(batch_id >= 0)

    offs_k = tl.arange(0, BLOCK_SIZE_K)
    if EVEN_MN:
        offs_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    else:
        offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
        offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    b_ptrs = b_ptr + (
        batch_id * stride_bb
        + offs_k[:, None] * stride_bk
        + offs_bn[None, :] * stride_bn
    )
    one_over_DTYPE_MAX = 1.0 / DTYPE_MAX
    b_scale = tl.load(b_scale_ptr)

    # Split-K combine weights per (token, head), as _sparse_mla_reduce_kernel computes them.
    lse_rows = offs_am * (KV_SPLITS * HP) + batch_id
    l0 = tl.load(lse_ptr + lse_rows)
    l1 = tl.load(lse_ptr + lse_rows + HP)
    if P == 2:
        l2 = l0
        l3 = l1
        m = tl.maximum(l0, l1)
        w_sum = tl.exp2(l0 - m) + tl.exp2(l1 - m)
    else:
        l2 = tl.load(lse_ptr + lse_rows + 2 * HP)
        l3 = tl.load(lse_ptr + lse_rows + 3 * HP)
        m = tl.maximum(tl.maximum(l0, l1), tl.maximum(l2, l3))
        w_sum = (tl.exp2(l0 - m) + tl.exp2(l2 - m)) + (tl.exp2(l1 - m) + tl.exp2(l3 - m))
    lg = tl.log2(tl.maximum(w_sum, 1.0e-30))

    acc_dtype = tl.float32 if c_ptr.type.element_ty != tl.int8 else tl.int32
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=acc_dtype)

    for k in range(tl.cdiv(K, BLOCK_SIZE_K)):
        a = _combine_tile(lse_ptr, acc_ptr, offs_am, k * BLOCK_SIZE_K + offs_k, batch_id, l0, l1, l2, l3, m, lg,
                          KV_SPLITS, HP, D_V, P)
        b = tl.load(b_ptrs, cache_modifier=cache_modifier)

        m_a = tl.maximum(tl.max(tl.abs(a), axis=-1), 1e-10)[:, None]
        a_scale = m_a.to(tl.float32) * one_over_DTYPE_MAX
        a_scale_recip = 1.0 / a_scale
        a = tl.clamp(a * a_scale_recip, DTYPE_MIN, DTYPE_MAX).to(b_ptr.dtype.element_ty)

        accumulator += tl.dot(a, b) * a_scale

        b_ptrs += BLOCK_SIZE_K * stride_bk

    accumulator *= b_scale

    c = accumulator.to(c_ptr.type.element_ty)

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = (
        c_ptr
        + stride_cb * batch_id
        + stride_cm * offs_cm[:, None]
        + stride_cn * offs_cn[None, :]
    )
    if EVEN_MN:
        tl.store(c_ptrs, c)
    else:
        c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
        tl.store(c_ptrs, c, mask=c_mask)


def sparse_mla_reduce_absorb_v(lse_partial, acc_partial, active_splits, WQ, w_scale, YQ, config, group_size=128):
    """YQ[t, h, :] = absorb_v(reduce(lse_partial, acc_partial)[t, h, :]) for split partials
    lse_partial [T, KV_SPLITS, HP] fp32 and acc_partial [T, KV_SPLITS, HP, D_V] bf16 (the split-K workspace views),
    WQ [H, N, D_V] fp8 (w_vc.transpose(-1, -2), as batched_gemm_a8w8_a_per_token_group_prequant... takes it),
    YQ [T, H, N] bf16. Same tile config as the unfused absorb GEMM."""
    T, kv_splits, hp = lse_partial.shape
    H, N, K = WQ.shape
    assert active_splits in (2, 4) and kv_splits >= active_splits and lse_partial.is_contiguous()
    assert acc_partial.is_contiguous() and acc_partial.shape[-1] == K and YQ.shape == (T, H, N)
    WQ = WQ.transpose(1, 2)
    cfg = dict(config)
    cfg["BLOCK_SIZE_K"] = group_size
    dtype_max = torch.finfo(WQ.dtype).max
    grid = (H, triton.cdiv(T, cfg["BLOCK_SIZE_M"]) * triton.cdiv(N, cfg["BLOCK_SIZE_N"]))
    _sparse_mla_reduce_absorb_v_kernel[grid](
        lse_partial,
        acc_partial,
        WQ,
        YQ,
        w_scale,
        T,
        N,
        K,
        WQ.stride(0),
        WQ.stride(1),
        WQ.stride(2),
        YQ.stride(1),
        YQ.stride(0),
        YQ.stride(2),
        KV_SPLITS=kv_splits,
        P=active_splits,
        HP=hp,
        D_V=K,
        DTYPE_MAX=dtype_max,
        DTYPE_MIN=-dtype_max,
        **cfg,
    )
    return YQ
