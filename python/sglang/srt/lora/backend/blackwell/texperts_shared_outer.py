"""Fused pre-MoE shared-outer A_gu and post-MoE shared-outer B_dn finalize kernels."""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl


@triton.jit
def _shared_a_gu_nosplit_kernel(
    x_ptr,
    a_ptr,
    slots_ptr,
    z_ptr,
    T,
    H: tl.constexpr,
    R2: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Single-kernel inline Tensor-Core shared A_gu (zero side-stream events, zero planes/reduce)."""
    sl = tl.program_id(0)
    bt = tl.program_id(1)
    t_offs = bt * BLOCK_T + tl.arange(0, BLOCK_T)
    t_ok = t_offs < T
    sl_t = tl.load(slots_ptr + t_offs, mask=t_ok, other=-1)
    mt = t_ok & (sl_t == sl)
    if tl.sum(mt.to(tl.int32)) == 0:
        if sl == 0:
            # Zero out base-only (sl < 0) rows once so MegaBlock sees clean zeros.
            mb = t_ok & (sl_t < 0)
            if tl.sum(mb.to(tl.int32)) > 0:
                r_offs = tl.arange(0, R2)
                tl.store(
                    z_ptr + t_offs[:, None].to(tl.int64) * R2 + r_offs[None, :],
                    tl.zeros((BLOCK_T, R2), dtype=tl.float32),
                    mask=mb[:, None],
                )
        return
    r_offs = tl.arange(0, R2)
    a_base = a_ptr + sl.to(tl.int64) * R2 * H
    acc = tl.zeros((BLOCK_T, R2), dtype=tl.float32)
    for k0 in range(0, H, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        x_tile = tl.load(
            x_ptr + t_offs[:, None].to(tl.int64) * H + k_offs[None, :],
            mask=mt[:, None],
            other=0.0,
        )
        a_tile = tl.load(a_base + r_offs[:, None] * H + k_offs[None, :])
        acc = tl.dot(x_tile, tl.trans(a_tile), acc=acc)
    tl.store(
        z_ptr + t_offs[:, None].to(tl.int64) * R2 + r_offs[None, :],
        acc,
        mask=mt[:, None],
    )
    if sl == 0:
        mb = t_ok & (sl_t < 0)
        if tl.sum(mb.to(tl.int32)) > 0:
            tl.store(
                z_ptr + t_offs[:, None].to(tl.int64) * R2 + r_offs[None, :],
                tl.zeros((BLOCK_T, R2), dtype=tl.float32),
                mask=mb[:, None],
            )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _shared_a_gu_planes_kernel(
    x_ptr,
    a_ptr,
    slots_ptr,
    planes_ptr,
    T,
    H: tl.constexpr,
    R2: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    t = tl.program_id(0)
    rb = tl.program_id(1)
    sk = tl.program_id(2)
    sl = tl.load(slots_ptr + t)
    r_offs = rb * BLOCK_R + tl.arange(0, BLOCK_R)
    out_base = planes_ptr + (t.to(tl.int64) * SPLIT_K + sk) * R2 + r_offs
    if sl < 0:
        tl.store(out_base, tl.zeros((BLOCK_R,), dtype=tl.float32))
        return
    k_per_split = tl.cdiv(H, SPLIT_K)
    k_start = sk * k_per_split
    k_end = tl.minimum(k_start + k_per_split, H)
    a_base = a_ptr + sl.to(tl.int64) * R2 * H
    x_base = x_ptr + t.to(tl.int64) * H
    acc = tl.zeros((BLOCK_R,), dtype=tl.float32)
    for k0 in range(0, k_per_split, BLOCK_K):
        k_offs = k_start + k0 + tl.arange(0, BLOCK_K)
        km = k_offs < k_end
        xv = tl.load(x_base + k_offs, mask=km, other=0.0).to(tl.float32)
        av = tl.load(
            a_base + r_offs[:, None] * H + k_offs[None, :],
            mask=km[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(av * xv[None, :], axis=1)
    tl.store(out_base, acc)


@triton.jit
def _shared_a_gu_grouped_kernel(
    x_ptr,
    a_ptr,
    slots_ptr,
    planes_ptr,
    T,
    H: tl.constexpr,
    R2: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """Slot-grouped Tensor-Core A_gu over arbitrary H using power-of-2 BLOCK_K chunks."""
    sl = tl.program_id(0)
    sk = tl.program_id(1)
    r_offs = tl.arange(0, R2)
    k_per_split = tl.cdiv(H, SPLIT_K)
    k_start = sk * k_per_split
    k_end = tl.minimum(k_start + k_per_split, H)
    a_base = a_ptr + sl.to(tl.int64) * R2 * H
    for t0 in range(0, T, BLOCK_T):
        t_offs = t0 + tl.arange(0, BLOCK_T)
        t_ok = t_offs < T
        sl_t = tl.load(slots_ptr + t_offs, mask=t_ok, other=-1)
        mt = t_ok & (sl_t == sl)
        if tl.sum(mt.to(tl.int32)) > 0:
            acc = tl.zeros((BLOCK_T, R2), dtype=tl.float32)
            for k0 in range(0, k_per_split, BLOCK_K):
                k_offs = k_start + k0 + tl.arange(0, BLOCK_K)
                km = k_offs < k_end
                a_tile = tl.load(
                    a_base + r_offs[:, None] * H + k_offs[None, :],
                    mask=km[None, :],
                    other=0.0,
                )
                x_tile = tl.load(
                    x_ptr + t_offs[:, None].to(tl.int64) * H + k_offs[None, :],
                    mask=mt[:, None] & km[None, :],
                    other=0.0,
                )
                acc += tl.dot(x_tile, tl.trans(a_tile), out_dtype=tl.float32)
            tl.store(
                planes_ptr + (t_offs[:, None].to(tl.int64) * SPLIT_K + sk) * R2 + r_offs[None, :],
                acc,
                mask=mt[:, None],
            )


@triton.jit
def _shared_a_gu_reduce_kernel(
    planes_ptr,
    slots_ptr,
    z_ptr,
    T,
    R2: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    t = tl.program_id(0)
    r_offs = tl.arange(0, R2)
    sl = tl.load(slots_ptr + t)
    if sl < 0:
        tl.store(z_ptr + t.to(tl.int64) * R2 + r_offs, tl.zeros((R2,), dtype=tl.float32))
        return
    acc = tl.zeros((R2,), dtype=tl.float32)
    for sk in range(SPLIT_K):
        acc += tl.load(planes_ptr + (t.to(tl.int64) * SPLIT_K + sk) * R2 + r_offs)
    tl.store(z_ptr + t.to(tl.int64) * R2 + r_offs, acc)


@triton.jit
def _apply_shared_bdn_kernel(
    out_ptr,
    z_acc_ptr,
    b_dn_ptr,
    slots_ptr,
    add_ptr,
    rscale,
    H: tl.constexpr,
    R: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_ADD: tl.constexpr,
):
    """Post-TMA-reduce epilogue: out = rscale * (out + B_dn[sl] @ z_acc) + add_buf."""
    t = tl.program_id(0)
    bh = tl.program_id(1)
    h_offs = bh * BLOCK_H + tl.arange(0, BLOCK_H)
    sl = tl.load(slots_ptr + t)
    t64 = t.to(tl.int64)
    acc = tl.load(out_ptr + t64 * H + h_offs).to(tl.float32)
    if sl >= 0:
        r_offs = tl.arange(0, R)
        zv = tl.load(z_acc_ptr + t64 * R + r_offs)
        bv = tl.load(
            b_dn_ptr + sl.to(tl.int64) * H * R + h_offs[:, None] * R + r_offs[None, :]
        ).to(tl.float32)
        acc += tl.sum(bv * zv[None, :], axis=1)
    acc *= rscale
    if HAS_ADD:
        acc += tl.load(add_ptr + t64 * H + h_offs).to(tl.float32)
    tl.store(out_ptr + t64 * H + h_offs, acc.to(tl.bfloat16))


_SO_STATE: dict[int, dict] = {}
# Keep captured CUDA events alive for the lifetime of captured decode/prefill graphs.
_CAPTURED_EVENTS: list[torch.cuda.Event] = []


def _state(device: torch.device, max_tokens: int, r2: int) -> dict:
    idx = device.index or 0
    st = _SO_STATE.get(idx)
    if st is None:
        st = {
            "stream": torch.cuda.Stream(device=device),
            "ev_start": torch.cuda.Event(),
            "ev_done": torch.cuda.Event(),
            "planes": torch.empty(max_tokens, 16, r2, dtype=torch.float32, device=device),
            "z_tok": torch.empty(max_tokens, 1, r2, dtype=torch.float32, device=device),
        }
        _SO_STATE[idx] = st
    elif st["z_tok"].shape[0] < max_tokens or st["z_tok"].shape[2] != r2:
        st["planes"] = torch.empty(max_tokens, 16, r2, dtype=torch.float32, device=device)
        st["z_tok"] = torch.empty(max_tokens, 1, r2, dtype=torch.float32, device=device)
    return st


def launch_shared_a_gu_overlapped(
    x: torch.Tensor,
    a_gu_shared: torch.Tensor,
    slots: torch.Tensor,
    prep_fn,
) -> torch.Tensor:
    """Compute shared-outer A_gu overlapped on a side stream with prep_fn(), or inline when SGLANG_SHARED_AGU_INLINE=1."""
    T, H = x.shape
    SL = a_gu_shared.shape[0]
    R2 = a_gu_shared.shape[-2]
    st = _state(x.device, max(T, 768), R2)
    z_tok = st["z_tok"][:T]

    if os.environ.get("SGLANG_SHARED_AGU_INLINE", "0") == "1":
        if T >= 16 and H % 128 == 0:
            block_t = 32 if T >= 128 else 16
            _shared_a_gu_nosplit_kernel[(SL, triton.cdiv(T, block_t))](
                x,
                a_gu_shared,
                slots,
                z_tok,
                T,
                H=H,
                R2=R2,
                BLOCK_T=block_t,
                BLOCK_K=128,
                USE_PDL=False,
                num_warps=4,
            )
        else:
            sk = 8
            planes = st["planes"][:T, :sk]
            _shared_a_gu_planes_kernel[(T, R2 // 32, sk)](
                x,
                a_gu_shared,
                slots,
                planes,
                T,
                H=H,
                R2=R2,
                BLOCK_R=32,
                BLOCK_K=128,
                SPLIT_K=sk,
                num_warps=4,
            )
            _shared_a_gu_reduce_kernel[(T,)](
                planes,
                slots,
                z_tok,
                T,
                R2=R2,
                SPLIT_K=sk,
                num_warps=2,
            )
        prep_fn()
        return z_tok

    main_s = torch.cuda.current_stream(x.device)
    side_s = st["stream"]
    if torch.cuda.is_current_stream_capturing():
        ev_start = torch.cuda.Event()
        ev_done = torch.cuda.Event()
        _CAPTURED_EVENTS.append(ev_start)
        _CAPTURED_EVENTS.append(ev_done)
    else:
        ev_start = st["ev_start"]
        ev_done = st["ev_done"]

    ev_start.record(main_s)
    with torch.cuda.stream(side_s):
        side_s.wait_event(ev_start)
        if T >= 16 and H % 128 == 0:
            sk = 16 if H >= 2048 else 8
            planes = st["planes"][:T, :sk]
            _shared_a_gu_grouped_kernel[(SL, sk)](
                x,
                a_gu_shared,
                slots,
                planes,
                T,
                H=H,
                R2=R2,
                BLOCK_T=64 if T >= 64 else 16,
                BLOCK_K=128,
                SPLIT_K=sk,
                num_warps=4,
            )
            _shared_a_gu_reduce_kernel[(T,)](
                planes,
                slots,
                z_tok,
                T,
                R2=R2,
                SPLIT_K=sk,
                num_warps=2,
            )
        else:
            sk = 8
            planes = st["planes"][:T, :sk]
            _shared_a_gu_planes_kernel[(T, R2 // 32, sk)](
                x,
                a_gu_shared,
                slots,
                planes,
                T,
                H=H,
                R2=R2,
                BLOCK_R=32,
                BLOCK_K=128,
                SPLIT_K=sk,
                num_warps=4,
            )
            _shared_a_gu_reduce_kernel[(T,)](
                planes,
                slots,
                z_tok,
                T,
                R2=R2,
                SPLIT_K=sk,
                num_warps=2,
            )
        ev_done.record(side_s)
    prep_fn()
    main_s.wait_event(ev_done)
    return z_tok


def apply_shared_bdn(
    out: torch.Tensor,
    z_acc: torch.Tensor,
    b_dn_shared: torch.Tensor,
    slots: torch.Tensor,
    *,
    rscale: float = 1.0,
    add_buf: torch.Tensor | None = None,
) -> None:
    T, H = out.shape
    R = b_dn_shared.shape[-1]
    block_h = 64 if T <= 8 else 256
    warps = 4 if T <= 8 else 8
    _apply_shared_bdn_kernel[(T, H // block_h)](
        out,
        z_acc,
        b_dn_shared,
        slots,
        add_buf if add_buf is not None else out,
        float(rscale),
        H=H,
        R=R,
        BLOCK_H=block_h,
        HAS_ADD=add_buf is not None,
        num_warps=warps,
    )
