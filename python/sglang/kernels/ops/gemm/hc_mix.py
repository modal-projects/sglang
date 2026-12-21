"""Fused HC low-rank mix for decode-size batches.

One persistent kernel replaces the five-kernel `GatedResidual._mix_compute` chain.
One CTA per SM keeps every CTA resident, so the software grid barrier cannot deadlock;
the last CTA to finish resets the barrier counters,
so a captured CUDA graph replays with them in their initial state.
Row counts beyond ``_FUSED_MIX_MAX_ROWS`` stay on the torch.compile path.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

_FUSED_MIX_MAX_ROWS = 16
_FUSED_MIX_LARGE_MAX_ROWS = 512


@triton.jit
def _grid_barrier(counter_ptr, num_ctas):
    tl.atomic_add(counter_ptr, 1, sem="acq_rel", scope="gpu")
    while tl.atomic_add(counter_ptr, 0, sem="acq_rel", scope="gpu") < num_ctas:
        pass


@triton.jit
def _hc_mix_persistent_kernel(
    x_ptr,
    w_down_ptr,
    w_up_ptr,
    t_raw_ptr,
    out_ptr,
    counters_ptr,
    K,
    LOWRANK,
    HS,
    num_rows,
    num_ctas,
    inv_hc,
    ROWS: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, ROWS)
    mask_m = offs_m < num_rows

    zero_span = ROWS * LOWRANK
    offs_z = tl.arange(0, 256)
    for z0 in range(pid * 256, zero_span, num_ctas * 256):
        idx = z0 + offs_z
        tl.store(t_raw_ptr + idx, 0.0, mask=idx < zero_span)
    _grid_barrier(counters_ptr + 0, num_ctas)

    offs_k = tl.arange(0, BLOCK_K)
    offs_n = tl.arange(0, BLOCK_N)
    n_blocks = tl.cdiv(LOWRANK, BLOCK_N)
    k_chunks = tl.cdiv(K, BLOCK_K)
    for tile in range(pid, n_blocks * k_chunks, num_ctas):
        nb = tile % n_blocks
        kc = tile // n_blocks
        n = nb * BLOCK_N + offs_n
        k = kc * BLOCK_K + offs_k
        mask_n = n < LOWRANK
        xt = tl.load(
            x_ptr + offs_m[:, None] * K + k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        w = tl.load(
            w_down_ptr + n[:, None] * K + k[None, :],
            mask=mask_n[:, None],
            other=0.0,
        )
        acc = tl.dot(xt, tl.trans(w))
        tl.atomic_add(
            t_raw_ptr + offs_m[:, None] * LOWRANK + n[None, :],
            acc,
            mask=mask_n[None, :],
            sem="relaxed",
            scope="gpu",
        )
    _grid_barrier(counters_ptr + 1, num_ctas)

    offs_j = tl.arange(0, BLOCK_J)
    offs_r = tl.arange(0, BLOCK_R)
    offs_g = tl.arange(0, HC)
    j_blocks = tl.cdiv(HS, BLOCK_J)
    for jb in range(pid, j_blocks, num_ctas):
        j = jb * BLOCK_J + offs_j
        mask_j = j < HS
        gj = offs_g[:, None] * HS + j[None, :]
        gj_flat = tl.reshape(gj, (HC * BLOCK_J,))
        mask_gj = tl.reshape(
            tl.broadcast_to(mask_j[None, :], (HC, BLOCK_J)), (HC * BLOCK_J,)
        )
        acc = tl.zeros((ROWS, HC * BLOCK_J), dtype=tl.float32)
        for r0 in range(0, LOWRANK, BLOCK_R):
            r = r0 + offs_r
            mask_r = r < LOWRANK
            a = tl.load(
                t_raw_ptr + offs_m[:, None] * LOWRANK + r[None, :],
                mask=mask_r[None, :],
                other=0.0,
            )
            a = a * inv_hc
            t = (a * tl.sigmoid(a)).to(x_ptr.dtype.element_ty)
            w = tl.load(
                w_up_ptr + gj_flat[:, None] * LOWRANK + r[None, :],
                mask=mask_gj[:, None] & mask_r[None, :],
                other=0.0,
            )
            acc = tl.dot(t, tl.trans(w), acc)
        gate = tl.sigmoid(tl.reshape(acc, (ROWS, HC, BLOCK_J)))
        xg = tl.load(
            x_ptr
            + offs_m[:, None, None] * (HC * HS)
            + offs_g[None, :, None] * HS
            + j[None, None, :],
            mask=mask_m[:, None, None] & mask_j[None, None, :],
            other=0.0,
        ).to(tl.float32)
        out = tl.sum(gate * xg, axis=1) * inv_hc
        tl.store(
            out_ptr + offs_m[:, None] * HS + j[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_j[None, :],
        )

    ticket = tl.atomic_add(counters_ptr + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == num_ctas - 1:
        tl.store(counters_ptr + 0, 0)
        tl.store(counters_ptr + 1, 0)
        tl.store(counters_ptr + 2, 0)


_counters_cache = {}


def _get_counters(device: torch.device) -> torch.Tensor:
    buf = _counters_cache.get(device)
    if buf is None:
        buf = torch.zeros(3, dtype=torch.int32, device=device)
        _counters_cache[device] = buf
    return buf


def _deterministic_inference() -> bool:
    from sglang.srt.runtime_context import get_exec

    try:
        exec_cfg = get_exec()
    except ValueError:
        return False
    return bool(exec_cfg.deterministic.enable_deterministic_inference)


@triton.jit
def _hc_mix_down_splitk_kernel(
    x_ptr,
    w_down_ptr,
    part_ptr,
    num_rows,
    K: tl.constexpr,
    LOWRANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    bm = tl.program_id(0)
    sk = tl.program_id(1)
    offs_m = bm * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < num_rows
    offs_r = tl.arange(0, LOWRANK)
    k_per_split = K // SPLIT_K
    k_start = sk * k_per_split
    acc = tl.zeros((BLOCK_M, LOWRANK), dtype=tl.float32)
    for k0 in range(0, k_per_split, BLOCK_K):
        offs_k = k_start + k0 + tl.arange(0, BLOCK_K)
        xt = tl.load(
            x_ptr + offs_m[:, None].to(tl.int64) * K + offs_k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        wt = tl.load(w_down_ptr + offs_r[:, None].to(tl.int64) * K + offs_k[None, :])
        acc = tl.dot(xt, tl.trans(wt), acc=acc)
    tl.store(
        part_ptr + (sk.to(tl.int64) * num_rows + offs_m[:, None]) * LOWRANK + offs_r[None, :],
        acc,
        mask=mask_m[:, None],
    )


@triton.jit
def _hc_mix_up_apply_kernel(
    x_ptr,
    part_ptr,
    w_up_ptr,
    out_ptr,
    num_rows,
    inv_hc,
    HC: tl.constexpr,
    HS: tl.constexpr,
    LOWRANK: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_J: tl.constexpr,
):
    bm = tl.program_id(0)
    bj = tl.program_id(1)
    offs_m = bm * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < num_rows
    offs_r = tl.arange(0, LOWRANK)
    offs_j = bj * BLOCK_J + tl.arange(0, BLOCK_J)
    mask_j = offs_j < HS

    t_sum = tl.zeros((BLOCK_M, LOWRANK), dtype=tl.float32)
    for sk in tl.static_range(SPLIT_K):
        t_sum += tl.load(
            part_ptr + (sk * num_rows + offs_m[:, None]).to(tl.int64) * LOWRANK + offs_r[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
    ts = t_sum * inv_hc
    t_act = (ts * tl.sigmoid(ts)).to(x_ptr.dtype.element_ty)

    acc = tl.zeros((BLOCK_M, BLOCK_J), dtype=tl.float32)
    K = HC * HS
    for g in tl.static_range(HC):
        j_g = g * HS + offs_j
        wu = tl.load(
            w_up_ptr + j_g[:, None].to(tl.int64) * LOWRANK + offs_r[None, :],
            mask=mask_j[:, None],
            other=0.0,
        )
        logits = tl.dot(t_act, tl.trans(wu))
        gate = tl.sigmoid(logits)
        xg = tl.load(
            x_ptr + offs_m[:, None].to(tl.int64) * K + j_g[None, :],
            mask=mask_m[:, None] & mask_j[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += gate * xg

    tl.store(
        out_ptr + offs_m[:, None].to(tl.int64) * HS + offs_j[None, :],
        (acc * inv_hc).to(out_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_j[None, :],
    )


def fused_hc_mix_supported(
    hyper_input_normed: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor
) -> bool:
    if _deterministic_inference():
        return False
    rows = hyper_input_normed.shape[0]
    if rows <= _FUSED_MIX_MAX_ROWS:
        return (
            hyper_input_normed.is_cuda
            and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
            and w_down.dtype == hyper_input_normed.dtype
            and w_up.dtype == hyper_input_normed.dtype
            and hyper_input_normed.dim() == 2
            and hyper_input_normed.shape[1] % 2048 == 0
            and hyper_input_normed.is_contiguous()
            and w_down.is_contiguous()
            and w_up.is_contiguous()
        )
    if os.environ.get("SGLANG_FUSED_HC_MIX_LARGE", "1") == "0":
        return False
    return (
        hyper_input_normed.is_cuda
        and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
        and w_down.dtype == hyper_input_normed.dtype
        and w_up.dtype == hyper_input_normed.dtype
        and rows <= _FUSED_MIX_LARGE_MAX_ROWS
        and hyper_input_normed.dim() == 2
        and w_down.shape[0] == 16
        and hyper_input_normed.shape[1] % 2048 == 0
        and hyper_input_normed.is_contiguous()
        and w_down.is_contiguous()
        and w_up.is_contiguous()
    )


def fused_hc_mix(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
) -> torch.Tensor:
    rows, k = hyper_input_normed.shape
    lowrank = w_down.shape[0]
    device = hyper_input_normed.device
    out = torch.empty((rows, hs), dtype=hyper_input_normed.dtype, device=device)
    if rows == 0:
        return out
    if rows <= _FUSED_MIX_MAX_ROWS:
        rows_pad = 16
        num_ctas = torch.cuda.get_device_properties(device).multi_processor_count
        t_raw = torch.empty((rows_pad, lowrank), dtype=torch.float32, device=device)
        _hc_mix_persistent_kernel[(num_ctas,)](
            hyper_input_normed,
            w_down,
            w_up,
            t_raw,
            out,
            _get_counters(device),
            k,
            lowrank,
            hs,
            rows,
            num_ctas,
            1.0 / hc,
            ROWS=rows_pad,
            HC=hc,
            BLOCK_N=32,
            BLOCK_K=256,
            BLOCK_J=32,
            BLOCK_R=64,
            num_warps=8,
        )
        return out

    block_m = 32 if rows >= 32 else 16
    split_k = 16 if rows <= 128 else (8 if rows <= 256 else 4)
    part = torch.empty((split_k, rows, lowrank), dtype=torch.float32, device=device)
    _hc_mix_down_splitk_kernel[(triton.cdiv(rows, block_m), split_k)](
        hyper_input_normed,
        w_down,
        part,
        rows,
        K=k,
        LOWRANK=lowrank,
        BLOCK_M=block_m,
        BLOCK_K=128,
        SPLIT_K=split_k,
        num_warps=4,
    )
    block_j = 64
    _hc_mix_up_apply_kernel[(triton.cdiv(rows, block_m), triton.cdiv(hs, block_j))](
        hyper_input_normed,
        part,
        w_up,
        out,
        rows,
        1.0 / hc,
        HC=hc,
        HS=hs,
        LOWRANK=lowrank,
        SPLIT_K=split_k,
        BLOCK_M=block_m,
        BLOCK_J=block_j,
        num_warps=4,
    )
    return out
