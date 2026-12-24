# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0
"""Tile-parallel decode for GLM LoopLM's cuDNN 1.35.1 sparse attention."""

import torch
import triton
import triton.language as tl


@triton.jit
def _warp_tiled_offset(tokens, features, STRIDE: tl.constexpr):
    WARP_TILE: tl.constexpr = 16
    if STRIDE == WARP_TILE:
        return (
            (features // WARP_TILE) * (64 * WARP_TILE)
            + tokens * WARP_TILE
            + features % WARP_TILE
        )
    return tokens * STRIDE + features


@triton.jit
def _scores(
    Q,
    KV,
    Keys,
    Scores,
    Peaks,
    Packed,
    slots,
    scale,
    TILES: tl.constexpr,
    HEADS: tl.constexpr,
    V_STRIDE: tl.constexpr,
    CHUNK: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tile // TILES
    heads = tl.program_id(1) * HEADS + tl.arange(0, HEADS)
    tokens = tl.arange(0, 64)
    keys = tl.load(Keys + tile * 64 + tokens)
    valid = (keys >= 0) & (keys < slots)
    q = Q + (row * 64 + heads) * 576
    kv = KV + keys.to(tl.int64) * 576

    # cuDNN's two MMA accumulators start with half the rotary tail each,
    # then consume alternating 64-column planes of the latent.
    scores = tl.full((HEADS, 64), 0.0, tl.float32)
    for half in tl.static_range(2):
        tail = 512 + 32 * half + tl.arange(0, 32)
        a = tl.load(q[:, None] + tail[None, :])
        b = tl.load(kv[:, None] + tail[None, :], valid[:, None], 0)
        part = tl.dot(a, tl.trans(b))
        for plane in tl.static_range(256 // CHUNK):
            x = tl.arange(0, CHUNK)
            cols = plane * CHUNK * 2 + half * 64 + x // 64 * 128 + x % 64
            a = tl.load(q[:, None] + cols[None, :])
            b = tl.load(kv[:, None] + cols[None, :], valid[:, None], 0)
            if tl.program_id(1) == 0:
                dst = _warp_tiled_offset(tokens[:, None], cols[None, :], V_STRIDE)
                tl.store(Packed + tile * 32768 + dst, b)
            part = tl.dot(a, tl.trans(b), part)
        scores += part

    scores = tl.where(valid[None, :], scores, -float("inf"))
    tl.store(Scores + tile * 4096 + tokens[None, :] * 64 + heads[:, None], scores)
    peak = tl.max(scores, 1)
    # cuDNN reduces with max.ftz, but keeps the original scores for the FMA.
    peak = tl.where(tl.abs(peak) < 1.1754943508222875e-38, 0.0, peak)
    peak = peak * (scale * 1.4426950408889634)
    tl.store(Peaks + tile * 64 + heads, peak)


@triton.jit
def _vote(shift, peak):
    # cuDNN rescales all 32 heads when any head exceeds its shift by more than 6.
    return tl.inline_asm_elementwise(
        asm="""{
            .reg .f32 d, m;
            .reg .pred p, w;
            sub.f32 d, $2, $1;
            setp.gt.f32 p, d, 6.0;
            vote.sync.any.pred w, p, 0xffffffff;
            max.f32 m, $2, $1;
            selp.f32 $0, m, $1, w;
        }""",
        constraints="=f,f,f",
        dtype=tl.float32,
        is_pure=True,
        pack=1,
        args=[shift, peak],
    )


@triton.jit
def _weights(
    Scores,
    Peaks,
    Factors,
    Weights,
    Sums,
    scale,
    TILES: tl.constexpr,
    P_STRIDE: tl.constexpr,
):
    half_tile = tl.program_id(0)
    tile = half_tile // 2
    row = tile // TILES
    target = tile % TILES
    heads = tl.program_id(1) * 32 + tl.arange(0, 32)
    base = half_tile * 2048 + heads
    scale2 = scale * 1.4426950408889634
    offset = row * TILES * 64 + heads
    earlier_peaks = ()
    for i in tl.static_range(TILES - 1):
        earlier_peaks += (tl.load(Peaks + offset + i * 64, i < target, -float("inf")),)
    current = tl.load(Peaks + tile * 64 + heads)
    scores = ()
    for i in tl.static_range(32):
        scores += (tl.load(Scores + base + i * 64),)
    incoming_shift = tl.full((32,), -1.0e30, tl.float32)
    for i in tl.static_range(TILES - 1):
        incoming_shift = _vote(incoming_shift, earlier_peaks[i])
    shift = _vote(incoming_shift, current)
    if half_tile % 2 == 0:
        tl.store(Factors + tile * 64 + heads, tl.exp2(incoming_shift - shift))
    # Keep the two FP32 sums per half tile in cuDNN's even/odd order.
    even = tl.full((32,), 0.0, tl.float32)
    odd = tl.full((32,), 0.0, tl.float32)
    for i in tl.static_range(0, 32, 2):
        a = scores[i]
        b = scores[i + 1]
        pa = tl.exp2(tl.fma(a, scale2, -shift))
        pb = tl.exp2(tl.fma(b, scale2, -shift))
        even += pa
        odd += pb
        dest = tile * 4096 + _warp_tiled_offset(half_tile % 2 * 32 + i, heads, P_STRIDE)
        tl.store(Weights + dest, pa)
        tl.store(Weights + dest + P_STRIDE, pb)
    tl.store(Sums + half_tile * 64 + heads, even + odd)


@triton.jit
def _values(
    Values,
    Weights,
    Sums,
    Factors,
    Out,
    TILES: tl.constexpr,
    WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    V_STRIDE: tl.constexpr,
    UNROLL: tl.constexpr,
    P_STRIDE: tl.constexpr,
    COLUMNS_FIRST: tl.constexpr,
):
    row = tl.program_id(2 if COLUMNS_FIRST else 0)
    heads = tl.program_id(1) * HEADS + tl.arange(0, HEADS)
    cols = tl.program_id(0 if COLUMNS_FIRST else 2) * WIDTH + tl.arange(0, WIDTH)
    tokens = tl.arange(0, 64)
    left = tl.full((HEADS,), 0.0, tl.float32)
    right = tl.full((HEADS,), 0.0, tl.float32)
    out = tl.full((HEADS, WIDTH), 0.0, tl.float32)
    for i in tl.range(TILES, loop_unroll_factor=UNROLL):
        tile = row * TILES + i
        v = tl.load(
            Values
            + tile * 32768
            + _warp_tiled_offset(tokens[:, None], cols[None, :], V_STRIDE)
        )
        p = tl.load(
            Weights
            + tile * 4096
            + _warp_tiled_offset(tokens[:, None], heads[None, :], P_STRIDE)
        )
        factor = tl.load(Factors + tile * 64 + heads)
        left = tl.fma(left, factor, tl.load(Sums + tile * 128 + heads))
        right = tl.fma(right, factor, tl.load(Sums + tile * 128 + heads + 64))
        out = tl.dot(tl.trans(p), v, out * factor[:, None])

    total = left + right
    inv = tl.where(total > 0, tl.div_rn(1.0, total), 0.0)
    tl.store(
        Out + (row * 64 + heads[:, None]) * 512 + cols[None, :], out * inv[:, None]
    )


def decode_attention(
    query: torch.Tensor, kv: torch.Tensor, keys: torch.Tensor, scale: float
) -> torch.Tensor:
    rows, key_count = keys.shape
    if (
        rows == 0
        or key_count not in (2048, 2176)
        or query.shape != (rows, 64, 576)
        or kv.ndim != 2
        or kv.shape[1] != 576
        or not kv.is_contiguous()
        or kv.dtype != torch.bfloat16
        or query.dtype != torch.bfloat16
        or keys.dtype != torch.int32
        or kv.device != query.device
        or keys.device != query.device
    ):
        raise ValueError(
            "GLM decode requires 64 heads, contiguous BF16 KV rows of width 576 and 2048 or 2176 int32 keys"
        )
    query = query.contiguous()
    keys = keys.contiguous()
    tiles = key_count // 64
    count = rows * tiles
    scores = torch.empty((count, 64, 64), device=query.device, dtype=torch.float32)
    peaks = scores.new_empty((count, 64))
    factors = torch.empty_like(peaks)
    weights = query.new_empty(scores.shape)
    sums = scores.new_empty((count, 2, 64))
    values = query.new_empty((count, 64, 512))
    out = query.new_empty((rows, 64, 512))

    if rows <= 2:
        score_heads, chunk = (16, 256) if rows == 1 else (32, 128)
        value_heads, width = 16, 16
    elif rows <= 4:
        score_heads, chunk = 64, 256
        value_heads, width = 16, 32
    else:
        score_heads, chunk = 64, 128
        value_heads, width = 32, 64
    v_stride = 16 if rows <= 2 else 512
    p_stride = 16 if rows <= 4 else 64

    _scores[(count, 64 // score_heads)](
        query,
        kv,
        keys,
        scores,
        peaks,
        values,
        len(kv),
        scale,
        tiles,
        score_heads,
        v_stride,
        chunk,
        num_warps=4 if rows <= 2 else 8,
    )
    _weights[(count * 2, 2)](
        scores, peaks, factors, weights, sums, scale, tiles, p_stride, num_warps=1
    )
    grid = (rows, 64 // value_heads, 512 // width)
    columns_first = rows == 2
    _values[grid[::-1] if columns_first else grid](
        values,
        weights,
        sums,
        factors,
        out,
        tiles,
        width,
        value_heads,
        v_stride,
        8 if rows <= 4 else 4,
        p_stride,
        columns_first,
        num_warps=width // 16,
        num_stages=2 if rows <= 4 else 4,
    )
    return out
