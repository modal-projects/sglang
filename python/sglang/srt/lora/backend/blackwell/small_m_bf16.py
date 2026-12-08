"""High-bandwidth Small-M (T <= 16) BF16 multi-LoRA kernels for Blackwell.

For small decode batches (T = 1..16), FlashInfer's DirectDenseGemm / WarpSplitK kernels
saturate all 148 B300 SMs at ~7 TB/s with zero T=1 2-row padding. This module overlaps
a tiny slot-direct LoRA-A shrink on a side stream with the FlashInfer base GEMM, then
runs a single fused LoRA-B expand + add (or expand + SiLU*mul for gate_up) kernel.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _small_m_shrink_kernel(
    x_ptr,
    a_ptr,
    slots_ptr,
    ranks_ptr,
    scales_ptr,
    z_ptr,
    T: tl.constexpr,
    K: tl.constexpr,
    SLICES: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """CTA (t, slice, sk) -> z_ptr[sk, t, slice, 32] FP32 (pre-scaled & rank-masked)."""
    t = tl.program_id(0)
    sl_idx = tl.program_id(1)
    sk = tl.program_id(2)
    slot = tl.load(slots_ptr + t)
    r_off = tl.arange(0, 32)
    z_off = ((sk * T + t) * SLICES + sl_idx) * 32 + r_off
    if slot < 0:
        tl.store(z_ptr + z_off, tl.zeros((32,), dtype=tl.float32))
        return
    rank = tl.load(ranks_ptr + slot)
    if rank <= 0:
        tl.store(z_ptr + z_off, tl.zeros((32,), dtype=tl.float32))
        return
    scale = tl.load(scales_ptr + slot)

    k_per = tl.cdiv(tl.cdiv(K, SPLIT_K), BLOCK_K) * BLOCK_K
    k_start = sk * k_per
    k_end = tl.minimum(k_start + k_per, K)

    a_base = (slot.to(tl.int64) * (SLICES * 32) + sl_idx * rank + r_off) * K
    x_base = t.to(tl.int64) * K
    r_mask = r_off < rank

    acc = tl.zeros((32,), dtype=tl.float32)
    for k0 in range(k_start, k_end, BLOCK_K):
        k_off = k0 + tl.arange(0, BLOCK_K)
        km = k_off < k_end
        xv = tl.load(x_ptr + x_base + k_off, mask=km, other=0.0).to(tl.float32)
        av = tl.load(
            a_ptr + a_base[:, None] + k_off[None, :],
            mask=r_mask[:, None] & km[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(av * xv[None, :], axis=1)

    tl.store(z_ptr + z_off, tl.where(r_mask, acc * scale, 0.0))


@triton.jit
def _small_m_expand_add_kernel(
    y_ptr,
    b_ptr,
    z_ptr,
    slots_ptr,
    out_ptr,
    stride_ym,
    stride_om,
    T: tl.constexpr,
    N: tl.constexpr,
    SLICES: tl.constexpr,
    R0: tl.constexpr,
    R1: tl.constexpr,
    SHRINK_SK: tl.constexpr,
    BM: tl.constexpr,
    IS_SILU_MUL: tl.constexpr,
):
    """CTA (m_block, t): out = silu(y_g + B_g@z_g) * (y_u + B_u@z_u) or y + B@z."""
    pid_m = tl.program_id(0)
    t = tl.program_id(1)
    out_n = N // 2 if IS_SILU_MUL else N
    m_off = pid_m * BM + tl.arange(0, BM)
    m_mask = m_off < out_n
    slot = tl.load(slots_ptr + t)
    r_off = tl.arange(0, 32)
    y_row = t.to(tl.int64) * stride_ym
    o_row = t.to(tl.int64) * stride_om

    if IS_SILU_MUL:
        half_n = N // 2
        yg = tl.load(y_ptr + y_row + m_off, mask=m_mask, other=0.0).to(tl.float32)
        yu = tl.load(y_ptr + y_row + half_n + m_off, mask=m_mask, other=0.0).to(
            tl.float32
        )
        if slot >= 0:
            zg = tl.zeros((32,), dtype=tl.float32)
            zu = tl.zeros((32,), dtype=tl.float32)
            for sk in tl.static_range(0, SHRINK_SK):
                zg += tl.load(z_ptr + ((sk * T + t) * 2 + 0) * 32 + r_off)
                zu += tl.load(z_ptr + ((sk * T + t) * 2 + 1) * 32 + r_off)
            bs = slot.to(tl.int64) * (N * 32)
            bg = tl.load(
                b_ptr + bs + m_off[:, None].to(tl.int64) * 32 + r_off[None, :],
                mask=m_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            bu = tl.load(
                b_ptr
                + bs
                + (m_off[:, None] + half_n).to(tl.int64) * 32
                + r_off[None, :],
                mask=m_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            yg += tl.sum(bg * zg[None, :], axis=1)
            yu += tl.sum(bu * zu[None, :], axis=1)
        res = (yg * tl.sigmoid(yg) * yu).to(tl.bfloat16)
        tl.store(out_ptr + o_row + m_off, res, mask=m_mask)
    else:
        yv = tl.load(y_ptr + y_row + m_off, mask=m_mask, other=0.0).to(tl.float32)
        if slot >= 0:
            bs = slot.to(tl.int64) * (N * 32)
            bv = tl.load(
                b_ptr + bs + m_off[:, None].to(tl.int64) * 32 + r_off[None, :],
                mask=m_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            if SLICES == 1:
                zv = tl.zeros((32,), dtype=tl.float32)
                for sk in tl.static_range(0, SHRINK_SK):
                    zv += tl.load(z_ptr + (sk * T + t) * 32 + r_off)
                yv += tl.sum(bv * zv[None, :], axis=1)
            elif SLICES == 2:
                z0 = tl.zeros((32,), dtype=tl.float32)
                z1 = tl.zeros((32,), dtype=tl.float32)
                for sk in tl.static_range(0, SHRINK_SK):
                    z0 += tl.load(z_ptr + ((sk * T + t) * 2 + 0) * 32 + r_off)
                    z1 += tl.load(z_ptr + ((sk * T + t) * 2 + 1) * 32 + r_off)
                d0 = tl.sum(bv * z0[None, :], axis=1)
                d1 = tl.sum(bv * z1[None, :], axis=1)
                yv += tl.where(m_off < R0, d0, d1)
            else:
                z0 = tl.zeros((32,), dtype=tl.float32)
                z1 = tl.zeros((32,), dtype=tl.float32)
                z2 = tl.zeros((32,), dtype=tl.float32)
                for sk in tl.static_range(0, SHRINK_SK):
                    z0 += tl.load(z_ptr + ((sk * T + t) * 3 + 0) * 32 + r_off)
                    z1 += tl.load(z_ptr + ((sk * T + t) * 3 + 1) * 32 + r_off)
                    z2 += tl.load(z_ptr + ((sk * T + t) * 3 + 2) * 32 + r_off)
                d0 = tl.sum(bv * z0[None, :], axis=1)
                d1 = tl.sum(bv * z1[None, :], axis=1)
                d2 = tl.sum(bv * z2[None, :], axis=1)
                yv += tl.where(m_off < R0, d0, tl.where(m_off < R1, d1, d2))
        tl.store(out_ptr + o_row + m_off, yv.to(tl.bfloat16), mask=m_mask)


class SmallMLoRARunner:
    """Overlapped FlashInfer base GEMM + active-slot small-M BF16 LoRA runner (T <= 16)."""

    def __init__(self, device: torch.device, max_t: int = 16):
        self.device = device
        self.max_t = max_t
        self._stream = torch.cuda.Stream(device=device)
        # 2-slot ping-pong z scratch: [2, max_sk=16, max_t, max_slices=3, 32] FP32 (72 KB).
        self._z_ring = [
            torch.zeros((16 * max_t * 3 * 32,), dtype=torch.float32, device=device)
            for _ in range(2)
        ]
        self._ring_idx = 0

    @staticmethod
    def _shrink_sk(T: int, K: int) -> int:
        if T == 1 and K >= 8192:
            return 16
        if K >= 4096:
            return 8
        if K >= 2048:
            return 4
        return 2

    def forward(
        self,
        x: torch.Tensor,
        base_fn,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        slots: torch.Tensor,
        ranks: torch.Tensor,
        scales: torch.Tensor,
        slice_rows: tuple[int, ...],
        *,
        silu_mul: bool = False,
    ) -> torch.Tensor:
        T, K = x.shape
        slices = len(slice_rows)
        N = slice_rows[-1]
        sk = self._shrink_sk(T, K)
        bk = 256 if K >= 512 else 128
        z_buf = self._z_ring[self._ring_idx]
        self._ring_idx ^= 1

        cur = torch.cuda.current_stream(self.device)
        self._stream.wait_stream(cur)
        with torch.cuda.stream(self._stream):
            _small_m_shrink_kernel[(T, slices, sk)](
                x,
                lora_a,
                slots,
                ranks,
                scales,
                z_buf,
                T=T,
                K=K,
                SLICES=slices,
                SPLIT_K=sk,
                BLOCK_K=bk,
                num_warps=4,
            )

        y_base = base_fn()
        if isinstance(y_base, tuple):
            y_base = y_base[0]
        if y_base.stride(-1) != 1:
            y_base = y_base.contiguous()
        cur.wait_stream(self._stream)

        out_n = N // 2 if silu_mul else N
        bm = 64 if out_n >= 4096 else 32
        out = (
            torch.empty((T, out_n), dtype=y_base.dtype, device=self.device)
            if silu_mul
            else y_base
        )
        r0 = slice_rows[0] if slices >= 2 else N
        r1 = slice_rows[1] if slices >= 3 else N
        _small_m_expand_add_kernel[(triton.cdiv(out_n, bm), T)](
            y_base,
            lora_b,
            z_buf,
            slots,
            out,
            y_base.stride(0),
            out.stride(0),
            T=T,
            N=N,
            SLICES=slices,
            R0=r0,
            R1=r1,
            SHRINK_SK=sk,
            BM=bm,
            IS_SILU_MUL=silu_mul,
            num_warps=4,
        )
        return out


@triton.jit
def _seg_expand_tc_kernel(
    y_ptr,
    z_ptr,
    b_ptr,
    out_ptr,
    seg_indptr,
    weight_indices,
    lora_ranks,
    scalings,
    permutation,
    stride_ym,
    stride_om,
    stride_zp: tl.constexpr,
    stride_zm: tl.constexpr,
    N: tl.constexpr,
    SLICES: tl.constexpr,
    R0: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    IS_SILU_MUL: tl.constexpr,
):
    """Slot-grouped Tensor-Core LoRA-B expand + add (or fused silu_mul).

    CTA (seg, n_blk) loads B[slot, n_blk*BN:+BN, :32] once and reuses it across all
    tokens in the segment (exact 1x active-slot LoRA-B reuse, zero inactive-slot reads).
    """
    pid_s = tl.program_id(0)
    seg_start = tl.load(seg_indptr + pid_s)
    seg_end = tl.load(seg_indptr + pid_s + 1)
    if seg_start >= seg_end:
        return
    slot = tl.load(weight_indices + pid_s)
    rank = tl.load(lora_ranks + slot) if slot >= 0 else 0
    scale = tl.load(scalings + slot) if slot >= 0 else 0.0
    has_lora = (slot >= 0) & (rank > 0)

    pid_n = tl.program_id(1)
    out_n = N // 2 if IS_SILU_MUL else N
    n_off = pid_n * BN + tl.arange(0, BN)
    n_mask = n_off < out_n
    r_off = tl.arange(0, 32)
    r_mask = r_off < rank

    if IS_SILU_MUL:
        half_n = N // 2
        bs = tl.where(has_lora, slot, 0).to(tl.int64) * (N * 32)
        b_mask = has_lora & n_mask[None, :] & r_mask[:, None]
        bg = tl.load(
            b_ptr + bs + n_off[None, :].to(tl.int64) * 32 + r_off[:, None],
            mask=b_mask,
            other=0.0,
        )
        bu = tl.load(
            b_ptr + bs + (n_off[None, :] + half_n).to(tl.int64) * 32 + r_off[:, None],
            mask=b_mask,
            other=0.0,
        )
        for m0 in range(seg_start, seg_end, BM):
            m_off = m0 + tl.arange(0, BM)
            m_mask = m_off < seg_end
            tok = tl.load(permutation + m_off, mask=m_mask, other=0).to(tl.int64)
            yg = tl.load(
                y_ptr + tok[:, None] * stride_ym + n_off[None, :],
                mask=m_mask[:, None] & n_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            yu = tl.load(
                y_ptr + tok[:, None] * stride_ym + (half_n + n_off[None, :]),
                mask=m_mask[:, None] & n_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            if has_lora:
                zg = tl.zeros((BM, 32), dtype=tl.float32)
                zu = tl.zeros((BM, 32), dtype=tl.float32)
                for sk in tl.static_range(0, SPLIT_K):
                    zb = sk * stride_zp + tok[:, None] * stride_zm
                    zg += tl.load(
                        z_ptr + zb + r_off[None, :], mask=m_mask[:, None], other=0.0
                    )
                    zu += tl.load(
                        z_ptr + zb + 32 + r_off[None, :],
                        mask=m_mask[:, None],
                        other=0.0,
                    )
                yg = tl.dot((zg * scale).to(tl.bfloat16), bg, yg, out_dtype=tl.float32)
                yu = tl.dot((zu * scale).to(tl.bfloat16), bu, yu, out_dtype=tl.float32)
            res = (yg * tl.sigmoid(yg) * yu).to(tl.bfloat16)
            tl.store(
                out_ptr + tok[:, None] * stride_om + n_off[None, :],
                res,
                mask=m_mask[:, None] & n_mask[None, :],
            )
    else:
        if not has_lora:
            return
        bs = slot.to(tl.int64) * (N * 32)
        sl_id = 0
        if SLICES == 2:
            sl_id = 0 if (pid_n * BN < R0) else 1
        bv = tl.load(
            b_ptr + bs + n_off[None, :].to(tl.int64) * 32 + r_off[:, None],
            mask=n_mask[None, :] & r_mask[:, None],
            other=0.0,
        )
        for m0 in range(seg_start, seg_end, BM):
            m_off = m0 + tl.arange(0, BM)
            m_mask = m_off < seg_end
            tok = tl.load(permutation + m_off, mask=m_mask, other=0).to(tl.int64)
            yv = tl.load(
                y_ptr + tok[:, None] * stride_ym + n_off[None, :],
                mask=m_mask[:, None] & n_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            zv = tl.zeros((BM, 32), dtype=tl.float32)
            for sk in tl.static_range(0, SPLIT_K):
                zb = sk * stride_zp + tok[:, None] * stride_zm + sl_id * 32
                zv += tl.load(
                    z_ptr + zb + r_off[None, :], mask=m_mask[:, None], other=0.0
                )
            yv = tl.dot((zv * scale).to(tl.bfloat16), bv, yv, out_dtype=tl.float32)
            tl.store(
                out_ptr + tok[:, None] * stride_om + n_off[None, :],
                yv.to(tl.bfloat16),
                mask=m_mask[:, None] & n_mask[None, :],
            )


@triton.jit
def _dense_shrink_bf16_kernel(
    x_ptr,
    a_ptr,
    z_ptr,
    seg_indptr,
    weight_indices,
    lora_ranks,
    permutation,
    stride_zm: tl.constexpr,
    stride_zp: tl.constexpr,
    K: tl.constexpr,
    SLICES: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """CTA (seg, slice, split_k) -> z_ptr[split_k, tok, slice*32 : +32] FP32."""
    pid_s = tl.program_id(0)
    seg_start = tl.load(seg_indptr + pid_s)
    seg_end = tl.load(seg_indptr + pid_s + 1)
    if seg_start >= seg_end:
        return
    slot = tl.load(weight_indices + pid_s)
    if slot < 0:
        return
    rank = tl.load(lora_ranks + slot)
    if rank <= 0:
        return

    pid_sl = tl.program_id(1)
    pid_k = tl.program_id(2)

    n_off = tl.arange(0, 32)
    r_mask = n_off < rank
    a_row_base = (slot.to(tl.int64) * (SLICES * 32) + pid_sl * rank + n_off) * K

    k_per_split = tl.cdiv(K, SPLIT_K)
    k_per_split = tl.cdiv(k_per_split, BLOCK_K) * BLOCK_K
    k_start = pid_k * k_per_split
    k_end = tl.minimum(k_start + k_per_split, K)

    for m0 in range(seg_start, seg_end, BLOCK_M):
        m_off = m0 + tl.arange(0, BLOCK_M)
        m_mask = m_off < seg_end
        tok = tl.load(permutation + m_off, mask=m_mask, other=0).to(tl.int64)

        acc = tl.zeros((BLOCK_M, 32), dtype=tl.float32)
        for k0 in range(k_start, k_end, BLOCK_K):
            k_off = k0 + tl.arange(0, BLOCK_K)
            k_mask = k_off < k_end
            x_tile = tl.load(
                x_ptr + tok[:, None] * K + k_off[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            a_tile = tl.load(
                a_ptr + a_row_base[None, :] + k_off[:, None],
                mask=k_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(x_tile, a_tile, acc, out_dtype=tl.float32)

        z_base = (
            pid_k.to(tl.int64) * stride_zp
            + tok[:, None] * stride_zm
            + pid_sl * 32
            + n_off[None, :]
        )
        tl.store(
            z_ptr + z_base,
            tl.where(r_mask[None, :], acc, 0.0),
            mask=m_mask[:, None],
        )


def _dense_split_k(K: int, T: int) -> int:
    if K <= 1024:
        return 1
    if K <= 2048:
        return 2 if T <= 128 else 1
    if K <= 4096:
        return 4 if T <= 128 else 2
    return 4


class MidHighTCLoRARunner:
    """Overlapped cuBLAS/FlashInfer base GEMM + active-slot TC shrink/expand (T = 64..256).

    For narrow-N / wide-K BF16 layers (K >= 2*N, e.g. 35B shared_expert gate_up, attn o_proj,
    9B mlp down_proj), avoids TLinear's 8x all-slot a_ctas compute and low-SM one-wave cap
    while maintaining exact 1x base, 1x active-slot LoRA-A, and 1x active-slot LoRA-B reuse.
    """

    def __init__(self, device: torch.device, max_t: int = 256):
        self.device = device
        self.max_t = max_t
        self._stream = torch.cuda.Stream(device=device)
        # 2-slot ping-pong z scratch: [2, max_sk=4, max_t, max_slices=2 * 32] FP32 (512 KB).
        self._z_ring = [
            torch.zeros((4, max_t, 64), dtype=torch.float32, device=device)
            for _ in range(2)
        ]
        self._ring_idx = 0

    def forward(
        self,
        x: torch.Tensor,
        base_fn,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        seg_indptr: torch.Tensor,
        weight_indices: torch.Tensor,
        permutation: torch.Tensor,
        ranks: torch.Tensor,
        scales: torch.Tensor,
        n_segs: int,
        slice_rows: tuple[int, ...],
        *,
        silu_mul: bool = False,
    ) -> torch.Tensor:
        T, K = x.shape
        slices = len(slice_rows)
        N = slice_rows[-1]
        sk = _dense_split_k(K, T)
        z_buf = self._z_ring[self._ring_idx]
        self._ring_idx ^= 1

        cur = torch.cuda.current_stream(self.device)
        self._stream.wait_stream(cur)
        block_m = 16 if T <= 64 else 32
        block_k = 128 if K >= 1024 else 64
        with torch.cuda.stream(self._stream):
            _dense_shrink_bf16_kernel[(n_segs, slices, sk)](
                x,
                lora_a,
                z_buf,
                seg_indptr,
                weight_indices,
                ranks,
                permutation,
                stride_zm=z_buf.stride(1),
                stride_zp=z_buf.stride(0),
                K=K,
                SLICES=slices,
                SPLIT_K=sk,
                BLOCK_M=block_m,
                BLOCK_K=block_k,
                num_warps=4,
                num_stages=3,
            )

        y_base = base_fn()
        if isinstance(y_base, tuple):
            y_base = y_base[0]
        if y_base.stride(-1) != 1:
            y_base = y_base.contiguous()
        cur.wait_stream(self._stream)

        out_n = N // 2 if silu_mul else N
        bn = 64 if out_n <= 2048 else 128
        bm = 16 if T <= 128 else 32
        out = (
            torch.empty((T, out_n), dtype=y_base.dtype, device=self.device)
            if silu_mul
            else y_base
        )
        r0 = slice_rows[0] if slices >= 2 else N
        _seg_expand_tc_kernel[(n_segs, triton.cdiv(out_n, bn))](
            y_base,
            z_buf,
            lora_b,
            out,
            seg_indptr,
            weight_indices,
            ranks,
            scales,
            permutation,
            y_base.stride(0),
            out.stride(0),
            stride_zp=z_buf.stride(0),
            stride_zm=z_buf.stride(1),
            N=N,
            SLICES=slices,
            R0=r0,
            SPLIT_K=sk,
            BM=bm,
            BN=bn,
            IS_SILU_MUL=silu_mul,
            num_warps=4,
            num_stages=2,
        )
        return out
