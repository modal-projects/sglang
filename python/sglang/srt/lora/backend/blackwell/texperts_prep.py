"""Routing, activation quantization and finalize around the fused routed-expert kernels
(texperts; the gate/up LoRA-A shrink runs inside them). All buffers are preallocated: every launch is CUDA-graph safe.

Rows are routed (token, k) pairs owned by this rank, grouped by local expert into 16-row
blocks: expert e's rows start at 16 * (number of blocks of experts < e).
"""

import torch
import triton
import triton.language as tl

NT = tl.constexpr(16)


# BLOCK takes a few fixed sizes (Prep.route_block), and Prep.precompile_route compiles each
# for both divisibility-by-16 classes of the route count that Triton specializes on (the
# alignment hint keeps the route loads vectorized). New variants compiling mid-serve
# stalled every rank for tens of seconds on the first single-request prefill of an unseen
# size. The folded-token count is not specialized on.
@triton.jit(do_not_specialize=["n_tok"])
def _route_kernel(
    topk_ids,
    topk_w,
    slots,
    scratch,
    row_of,
    rtok,
    rslot,
    rw,
    blk_expert,
    blk_mask_gu,
    blk_mask_d,
    nblk,
    z,
    a_blk,
    a_s,
    n_a,
    npairs,
    zcnt,
    n_routes,
    top_k,
    local_off,
    E: tl.constexpr,
    ROWS_MAX: tl.constexpr,
    MB: tl.constexpr,
    BLOCK: tl.constexpr,
    EB: tl.constexpr,
    RB: tl.constexpr,
    MBB: tl.constexpr,
    SPT_D: tl.constexpr,
    ZW: tl.constexpr,
    ZROWS: tl.constexpr,
    SL: tl.constexpr,
    FOLD: tl.constexpr,
    SHARED: tl.constexpr = False,
    n_tok=0,
    E_TOT: tl.constexpr = 0,
    zd=None,
    ZERO_ZD: tl.constexpr = False,
    ZERO_Z: tl.constexpr = True,
):
    """Program 0: rows for the routes this rank owns. A route's rank inside its expert comes
    from an atomic counter, so rows within a block may be ordered differently from run to run;
    nothing downstream depends on that order (each row is computed and finalized on its own,
    block contents and Z sums are order independent). Programs 1..: clear the gate/up Z."""
    pid = tl.program_id(0)
    if pid > 0:
        zr = (pid - 1) * ZROWS + tl.arange(0, ZROWS)
        if ZERO_Z:
            zc = tl.arange(0, ZW)
            tl.store(
                z + zr[:, None] * ZW + zc[None, :],
                tl.zeros((ZROWS, ZW), tl.int64),
                mask=zr[:, None] < ROWS_MAX,
            )
        if ZERO_ZD:  # the down-LoRA Z too (no quant kernel on the row-gather path)
            zc2 = tl.arange(0, ZW // 2)
            tl.store(
                zd + zr[:, None] * (ZW // 2) + zc2[None, :],
                tl.zeros((ZROWS, ZW // 2), tl.int64),
                mask=zr[:, None] < ROWS_MAX,
            )
        return
    r = tl.arange(0, RB)
    tl.store(rtok + r, -1, mask=r < ROWS_MAX)
    tl.store(rslot + r, -1, mask=r < ROWS_MAX)
    tl.store(rw + r, 0.0, mask=r < ROWS_MAX)
    b = tl.arange(0, MBB)
    tl.store(blk_expert + b, -1, mask=b < MB)
    tl.store(blk_mask_gu + b, 0, mask=b < MB)
    tl.store(blk_mask_d + b, 0, mask=b < MB)
    e = tl.arange(0, EB)
    tl.store(scratch + e, 0)
    tl.debug_barrier()
    i = tl.arange(0, BLOCK)
    valid_i = i < n_routes
    ids = tl.load(topk_ids + i, mask=valid_i, other=-1).to(tl.int32)
    loc = ids - local_off
    own = valid_i & (loc >= 0) & (loc < E)
    tok = i // top_k
    if SHARED:  # one extra route per token to the folded shared expert (local index E)
        sh = (i >= n_routes) & (i < n_routes + n_tok)
        loc = tl.where(sh, E, loc)
        own = own | sh
        tok = tl.where(sh, i - n_routes, tok)
        valid_i = valid_i | sh
    rank = tl.atomic_add(scratch + loc, 1, mask=own, sem="relaxed")
    tl.debug_barrier()
    cnt = tl.load(scratch + e, mask=e < E_TOT, other=0, volatile=True)
    nblk_e = (cnt + NT - 1) // NT
    blk_start = tl.cumsum(nblk_e, 0) - nblk_e
    tl.store(nblk, tl.sum(nblk_e, 0))
    if SHARED:  # the shared expert's blocks are the last ones
        tl.store(nblk + 1, tl.sum(tl.where(e == E, nblk_e, 0), 0))
    tl.store(scratch + EB + e, blk_start)
    tl.debug_barrier()
    bs = tl.load(scratch + EB + loc, mask=own, other=0, volatile=True)
    row = tl.where(own, bs * NT + rank, -1)
    tl.store(row_of + i, row, mask=valid_i)
    sl = tl.load(slots + tok, mask=own, other=-1)
    w = tl.load(topk_w + i, mask=own & (i < n_routes), other=0.0)
    tl.store(rtok + row, tok, mask=own)
    tl.store(rslot + row, sl, mask=own)
    tl.store(rw + row, w, mask=own)
    tl.store(blk_expert + row // NT, loc, mask=own)
    has = own & (sl >= 0)
    tl.atomic_or(blk_mask_gu + row // NT, 1 << sl, mask=has, sem="relaxed")
    tl.atomic_or(blk_mask_d + row // NT, 1 << (sl // SPT_D), mask=has, sem="relaxed")
    if FOLD:
        # A-items: per block, its slots in pairs (ascending); a_s = -1 pads an odd count
        tl.store(
            a_s + tl.arange(0, 2 * MBB * 4), -1, mask=tl.arange(0, 2 * MBB * 4) < MB * 8
        )
        tl.debug_barrier()
        bm = tl.load(blk_mask_gu + b, mask=b < MB, other=0, volatile=True)
        sb = tl.arange(0, SL)
        bit = (bm[:, None] >> sb[None, :]) & 1
        rk = tl.cumsum(bit, 1) - bit
        npr = (tl.sum(bit, 1) + 1) // 2
        aoff = tl.cumsum(npr, 0) - npr
        tl.store(npairs + b, npr, mask=b < MB)
        tl.store(zcnt + b, 0, mask=b < MB)
        tl.store(n_a, tl.sum(npr, 0))
        aid = aoff[:, None] + rk // 2
        on = (bit != 0) & (b[:, None] < MB)
        tl.store(a_s + aid * 2 + rk % 2, sb[None, :] + 0 * aid, mask=on)
        tl.store(a_blk + aid, b[:, None] + 0 * aid, mask=on)


@triton.jit
def _prezero_bf16_kernel(
    rtok,
    rslot,
    blk_expert,
    blk_mask_gu,
    a_s,
    ad_s,
    scratch,
    zd,
    gucnt,
    ROWS_MAX: tl.constexpr,
    MB: tl.constexpr,
    AS_N: tl.constexpr,
    SCR_N: tl.constexpr,
    ZD_N: tl.constexpr,
    ZERO_ZD: tl.constexpr = True,
):
    """Parallel pre-zero for BF16 MoE routing tables (+ optional Q32.32 down-LoRA Z)."""
    pid = tl.program_id(0)
    off = pid * 512 + tl.arange(0, 512)
    tl.store(rtok + off, -1, mask=off < ROWS_MAX)
    tl.store(rslot + off, -1, mask=off < ROWS_MAX)
    bm = off < MB
    tl.store(blk_expert + off, -1, mask=bm)
    tl.store(blk_mask_gu + off, 0, mask=bm)
    tl.store(gucnt + off, 0, mask=bm)
    tl.store(a_s + off, -1, mask=off < AS_N)
    tl.store(ad_s + off, -1, mask=off < AS_N)
    tl.store(scratch + off, 0, mask=off < SCR_N)
    if ZERO_ZD:
        for k in tl.static_range(0, 4):
            zo = (pid * 4 + k) * 512 + tl.arange(0, 512)
            tl.store(zd + zo, 0, mask=zo < ZD_N)


@triton.jit(do_not_specialize=["n_routes"])
def _route_bf16_kernel(
    topk_ids,
    slots,
    scratch,
    row_of,
    rtok,
    rslot,
    blk_expert,
    blk_mask_gu,
    nblk,
    a_blk,
    a_s,
    n_a,
    npairs,
    zcnt,
    ad_blk,
    ad_s,
    n_ad,
    nquads,
    zdcnt,
    n_routes,
    top_k,
    local_off,
    E: tl.constexpr,
    MB: tl.constexpr,
    BLOCK: tl.constexpr,
    EB: tl.constexpr,
    MBB: tl.constexpr,
    SL: tl.constexpr,
    SLOT_SORT: tl.constexpr,
    BLK_NT: tl.constexpr = 16,
    BUILD_AD: tl.constexpr = False,
    BUILD_A: tl.constexpr = True,
):
    """Lean 1-CTA BF16 MoE router after _prezero_bf16_kernel (EB=pow2(E), no rw/mask_d).
    With SLOT_SORT=True, rows within each expert are ordered by adapter slot so multi-block
    experts avoid redundant per-slot LoRA-A/B reads across blocks."""
    i = tl.arange(0, BLOCK)
    vi = i < n_routes
    loc = tl.load(topk_ids + i, mask=vi, other=-1).to(tl.int32) - local_off
    own = vi & (loc >= 0) & (loc < E)
    tok = i // top_k
    sl = tl.load(slots + tok, mask=own, other=-1)
    e = tl.arange(0, EB)
    if SLOT_SORT:
        SLB: tl.constexpr = 16
        sb = tl.where((sl >= 0) & (sl < SL), sl, SL)
        rank = tl.atomic_add(scratch + loc * SLB + sb, 1, mask=own, sem="relaxed")
        tl.debug_barrier()
        sc = tl.arange(0, SLB)
        c_es = tl.load(
            scratch + e[:, None] * SLB + sc[None, :],
            mask=(e[:, None] < E) & (sc[None, :] <= SL),
            other=0,
            volatile=True,
        )
        soff = tl.cumsum(c_es, axis=1) - c_es
        cnt = tl.sum(c_es, axis=1)
        nbe = (cnt + BLK_NT - 1) // BLK_NT
        bstart = tl.cumsum(nbe, 0) - nbe
        tl.store(nblk, tl.sum(nbe, 0))
        tl.store(
            scratch + e[:, None] * SLB + sc[None, :],
            bstart[:, None] * BLK_NT + soff,
            mask=(e[:, None] < E) & (sc[None, :] <= SL),
        )
        tl.debug_barrier()
        rb = tl.load(scratch + loc * SLB + sb, mask=own, other=0, volatile=True)
        row = tl.where(own, rb + rank, -1)
    else:
        rank = tl.atomic_add(scratch + loc, 1, mask=own, sem="relaxed")
        tl.debug_barrier()
        cnt = tl.load(scratch + e, mask=e < E, other=0, volatile=True)
        nbe = (cnt + BLK_NT - 1) // BLK_NT
        bstart = tl.cumsum(nbe, 0) - nbe
        tl.store(nblk, tl.sum(nbe, 0))
        tl.store(scratch + EB + e, bstart, mask=e < E)
        tl.debug_barrier()
        bs = tl.load(scratch + EB + loc, mask=own, other=0, volatile=True)
        row = tl.where(own, bs * BLK_NT + rank, -1)
    tl.store(row_of + i, row, mask=vi)
    tl.store(rtok + row, tok, mask=own)
    tl.store(rslot + row, sl, mask=own)
    tl.store(blk_expert + row // BLK_NT, loc, mask=own)
    tl.atomic_or(
        blk_mask_gu + row // BLK_NT, 1 << sl, mask=own & (sl >= 0), sem="relaxed"
    )
    tl.debug_barrier()
    b = tl.arange(0, MBB)
    bm = tl.load(blk_mask_gu + b, mask=b < MB, other=0, volatile=True)
    sr = tl.arange(0, SL)
    bit = (bm[:, None] >> sr[None, :]) & 1
    rk = tl.cumsum(bit, 1) - bit
    scnt = tl.sum(bit, 1)
    on = (bit != 0) & (b[:, None] < MB)
    if BUILD_A:
        npr = (scnt + 1) // 2
        aoff = tl.cumsum(npr, 0) - npr
        tl.store(npairs + b, npr, mask=b < MB)
        tl.store(zcnt + b, 0, mask=b < MB)
        tl.store(n_a, tl.sum(npr, 0))
        aid = aoff[:, None] + rk // 2
        tl.store(a_s + aid * 2 + rk % 2, sr[None, :] + 0 * aid, mask=on)
        tl.store(a_blk + aid, b[:, None] + 0 * aid, mask=on)
    if BUILD_AD:
        nq = (scnt + 3) // 4
        adoff = tl.cumsum(nq, 0) - nq
        tl.store(nquads + b, nq, mask=b < MB)
        tl.store(zdcnt + b, 0, mask=b < MB)
        tl.store(n_ad, tl.sum(nq, 0))
        adid = adoff[:, None] + rk // 4
        tl.store(ad_s + adid * 4 + rk % 4, sr[None, :] + 0 * adid, mask=on)
        tl.store(ad_blk + adid, b[:, None] + 0 * adid, mask=on)


@triton.jit
def _route_t1_kernel(
    topk_ids,
    slots,
    row_of,
    rtok,
    rslot,
    blk_expert,
    blk_mask_gu,
    nblk,
    gucnt,
    ad_blk,
    ad_s,
    n_ad,
    local_off,
    K: tl.constexpr,
    NT: tl.constexpr,
):
    """Zero-prezero 1-warp router for T=1 (K distinct routed experts, 1 row per block)."""
    k = tl.arange(0, K)
    loc = tl.load(topk_ids + k).to(tl.int32) - local_off
    sl = tl.load(slots).to(tl.int32)
    mask_val = tl.where(sl >= 0, 1 << sl, 0)
    tl.store(blk_expert + k, loc)
    tl.store(blk_mask_gu + k, mask_val)
    tl.store(gucnt + k, 0)
    tl.store(row_of + k, k * NT)
    tl.store(ad_blk + k, k)
    r = tl.arange(0, K * NT)
    tl.store(rtok + r, tl.where((r % NT) == 0, 0, -1))
    tl.store(rslot + r, tl.where((r % NT) == 0, sl, -1))
    j = tl.arange(0, K * 4)
    tl.store(ad_s + j, tl.where((j % 4) == 0, sl, -1))
    tl.store(nblk, K)
    tl.store(n_ad, tl.where(sl >= 0, K, 0))


@triton.jit(do_not_specialize=["n_routes", "T"])
def _route_megablock_kernel(
    topk_ids,
    slots,
    scratch,
    row_of,
    rtok,
    rslot,
    blk_expert,
    blk_mask_gu,
    nblk,
    gucnt,
    topk_w_ptr,
    rw_ptr,
    z_acc,
    n_routes,
    T,
    top_k,
    local_off,
    E: tl.constexpr,
    MB: tl.constexpr,
    BLOCK: tl.constexpr,
    EB: tl.constexpr,
    MBB: tl.constexpr,
    BLK_NT: tl.constexpr = 8,
    STORE_RW: tl.constexpr = False,
    ZERO_ZACC: tl.constexpr = False,
):
    """Single-kernel router for MegaBlockExperts: replaces _prezero + _route (zero dead buffers)."""
    e = tl.arange(0, EB)
    b = tl.arange(0, MBB)
    tl.store(scratch + e, 0, mask=e < E)
    tl.store(blk_mask_gu + b, 0, mask=b < MB)
    tl.store(gucnt, 0)
    if ZERO_ZACC:
        za_n = T * 32
        for z0 in range(0, za_n, 1024):
            zo = z0 + tl.arange(0, 1024)
            tl.store(z_acc + zo, 0.0, mask=zo < za_n)
    tl.debug_barrier()

    i = tl.arange(0, BLOCK)
    vi = i < n_routes
    loc = tl.load(topk_ids + i, mask=vi, other=-1).to(tl.int32) - local_off
    own = vi & (loc >= 0) & (loc < E)
    tok = i // top_k
    sl = tl.load(slots + tok, mask=own, other=-1)

    rank = tl.atomic_add(scratch + loc, 1, mask=own, sem="relaxed")
    tl.debug_barrier()
    cnt = tl.load(scratch + e, mask=e < E, other=0, volatile=True)
    nbe = (cnt + BLK_NT - 1) // BLK_NT
    bstart = tl.cumsum(nbe, 0) - nbe
    nb = tl.sum(nbe, 0)
    tl.store(nblk, nb)
    tl.store(scratch + EB + e, bstart, mask=e < E)
    # Initialize only active rows [0, nb * BLK_NT) to -1 (no separate _prezero launch!)
    act_rows = nb * BLK_NT
    for r0 in range(0, act_rows, 1024):
        ro = r0 + tl.arange(0, 1024)
        rm = ro < act_rows
        tl.store(rtok + ro, -1, mask=rm)
        tl.store(rslot + ro, -1, mask=rm)
    tl.debug_barrier()

    bs = tl.load(scratch + EB + loc, mask=own, other=0, volatile=True)
    row = tl.where(own, bs * BLK_NT + rank, -1)
    tl.store(row_of + i, row, mask=vi)
    tl.store(rtok + row, tok, mask=own)
    tl.store(rslot + row, sl, mask=own)
    if STORE_RW:
        w = tl.load(topk_w_ptr + i, mask=own, other=0.0).to(tl.float32)
        tl.store(rw_ptr + row, w, mask=own)
    tl.store(blk_expert + row // BLK_NT, loc, mask=own)
    tl.atomic_or(
        blk_mask_gu + row // BLK_NT, 1 << sl, mask=own & (sl >= 0), sem="relaxed"
    )


@triton.jit
def _quant_kernel(
    x,
    rtok,
    nblk,
    xq,
    x_sf,
    zd,
    x_bf,
    H: tl.constexpr,
    PART: tl.constexpr,
    N_SF_KT: tl.constexpr,
    R: tl.constexpr,
    BF: tl.constexpr,
):
    """Block b (16 rows), K-part p: MXFP8 of the rows' x[:, p*PART : +PART] into xq / x_sf
    (128x4 swizzle, one 128-row group per block); part 0 also clears the rows' down-LoRA Z.
    Padding rows (no token) are not written: they only feed MMA columns and LoRA rows that are
    never stored, so their stale (finite) contents are harmless, and most of a decode block's
    16 rows are padding."""
    blk = tl.program_id(0)
    p = tl.program_id(1)
    if blk >= tl.load(nblk):
        return
    n = tl.arange(0, 16)
    rows = blk * 16 + n
    tok = tl.load(rtok + rows)
    cols = p * PART + tl.arange(0, PART)
    xv = tl.load(
        x + tok.to(tl.int64)[:, None] * H + cols[None, :],
        mask=(tok >= 0)[:, None],
        other=0.0,
    )
    live = (tok >= 0)[:, None]
    if BF:  # the permuted BF16 rows (folded LoRA-A shrink; the BF16-base GEMM input)
        tl.store(x_bf + rows.to(tl.int64)[:, None] * H + cols[None, :], xv, mask=live)
    if p == 0:
        jd = tl.arange(0, R)
        tl.store(zd + rows[:, None] * R + jd[None, :], tl.zeros((16, R), tl.int64))
    g = tl.reshape(xv.to(tl.float32), (16, PART // 32, 32))
    amax = tl.max(tl.abs(g), axis=2)
    sfv = amax * (1.0 / 448.0)
    bits = sfv.to(tl.int32, bitcast=True)
    ex = (bits >> 23) & 255
    mant = bits & 0x7FFFFF
    e8 = tl.where((mant != 0) & (ex < 254), ex + 1, ex)
    inv = tl.where(e8 != 0, ((254 - e8) << 23).to(tl.float32, bitcast=True), 0.0)
    q = (g * inv[:, :, None]).to(tl.float8e4nv)
    q = tl.reshape(q, (16, PART))
    tl.store(
        xq + rows.to(tl.int64)[:, None] * H + cols[None, :],
        q.to(tl.uint8, bitcast=True),
        mask=live,
    )
    rr = blk * 128 + n
    c = p * (PART // 32) + tl.arange(0, PART // 32)
    off = (
        (rr[:, None] // 128) * (N_SF_KT * 512)
        + (c[None, :] // 4) * 512
        + (rr[:, None] % 32) * 16
        + ((rr[:, None] % 128) // 32) * 4
        + c[None, :] % 4
    )
    tl.store(x_sf + off, e8.to(tl.uint8), mask=live)


@triton.jit(do_not_specialize=["n_routes", "rscale"])
def _finalize_kernel(
    y,
    row_of,
    topk_w,
    out,
    add_buf,
    TOPK: tl.constexpr,
    KP: tl.constexpr,
    H: tl.constexpr,
    BH: tl.constexpr,
    SHARED: tl.constexpr = False,
    ADD_BUF: tl.constexpr = False,
    n_routes=0,
    rscale=1.0,
):
    """out[t] = sum_k w_tk y[row(t, k)] (+ folded shared row / + external add_buf[t]): every
    route row of the token in one [KP, BH] gather."""
    t = tl.program_id(0)
    hb = tl.program_id(1)
    cols = hb * BH + tl.arange(0, BH)
    cm = cols < H
    kk = tl.arange(0, KP)
    km = kk < TOPK
    rows = tl.load(row_of + t * TOPK + kk, mask=km, other=-1)
    ws = tl.load(topk_w + t * TOPK + kk, mask=km, other=0.0)
    ok = rows >= 0
    v = tl.load(
        y + rows.to(tl.int64)[:, None] * H + cols[None, :],
        mask=ok[:, None] & cm[None, :],
        other=0.0,
    )
    acc = tl.sum(ws[:, None] * v.to(tl.float32), 0) * rscale  # routed scaling factor
    if SHARED:  # folded shared expert: its row
        r = tl.load(row_of + n_routes + t)
        acc += tl.load(y + r.to(tl.int64) * H + cols, mask=cm, other=0.0).to(tl.float32)
    if (
        ADD_BUF
    ):  # pre-gated external shared expert output (eliminates separate add kernel)
        acc += tl.load(add_buf + t.to(tl.int64) * H + cols, mask=cm, other=0.0).to(
            tl.float32
        )
    tl.store(out + t.to(tl.int64) * H + cols, acc.to(out.dtype.element_ty), mask=cm)


def max_blocks(tokens, top_k, n_local, shared=False, nt=16):
    routes = tokens * top_k
    return min(routes, n_local) + routes // nt + (-(-tokens // nt) if shared else 0)


class Prep:
    """Buffers and launches for one (max tokens, top_k, local experts, H, I) configuration."""

    def __init__(
        self,
        tokens,
        top_k,
        n_local,
        local_off,
        H,
        I,
        n_slots,
        rank,
        device,
        part=512,
        mx=True,
        shared=False,
        nt=16,
    ):
        self.T, self.K, self.E, self.off = tokens, top_k, n_local, local_off
        self.H, self.I, self.R, self.n_slots = H, I, rank, n_slots
        self.shared = shared
        self.NT = int(nt)
        self.route_warps = 8
        # route BLOCK sizes: decode-sized (<= 42 tokens at top-6), larger decode / small
        # prefill, and the whole capacity; each compiled once (precompile_route)
        top = max(
            16, triton.next_power_of_2(tokens * top_k + (tokens if shared else 0))
        )
        self.route_blocks = tuple(sorted({min(256, top), min(1024, top), top}))
        self._route_compiled = set()
        self.MB = max_blocks(tokens, top_k, n_local, shared, nt=self.NT)
        self.rows = self.MB * self.NT
        self.part = min(part, H)
        self.mx = mx
        self.n_parts = H // self.part
        dev = device
        i32 = dict(dtype=torch.int32, device=dev)
        self.scratch = torch.zeros(2 * triton.next_power_of_2(n_local + 2), **i32)
        self.row_of = torch.zeros(tokens * top_k + (tokens if shared else 0), **i32)
        self.rtok = torch.zeros(self.rows, **i32)
        self.rslot = torch.zeros(self.rows, **i32)
        self.rw = torch.zeros(self.rows, dtype=torch.float32, device=dev)
        self.blk_expert = torch.zeros(self.MB, **i32)
        self.nblk = torch.zeros(2, **i32)  # blocks, of which the shared expert's (last)
        self.mask_gu = torch.zeros(self.MB, **i32)
        self.mask_d = torch.zeros(self.MB, **i32)
        self.xq = torch.zeros(self.rows, H, dtype=torch.uint8, device=dev)
        self.x_sf = torch.full(
            (self.MB * 128 * (H // 32),), 127, dtype=torch.uint8, device=dev
        )
        self.z = torch.zeros(
            self.rows, 2 * rank, dtype=torch.int64, device=dev
        )  # Q32.32
        self.z_f32 = torch.zeros(
            self.rows, 1, 2 * rank, dtype=torch.float32, device=dev
        )
        self.aq = torch.zeros(
            self.rows, I, dtype=torch.uint8 if mx else torch.bfloat16, device=dev
        )
        self.a_sf = torch.full(
            (self.MB * 128 * (I // 32),), 127, dtype=torch.uint8, device=dev
        )
        self.zd = torch.zeros(self.rows, rank, dtype=torch.int64, device=dev)  # Q32.32
        self.zd_f32 = torch.zeros(self.rows, 1, rank, dtype=torch.float32, device=dev)
        self.y = torch.zeros(self.rows, H, dtype=torch.bfloat16, device=dev)
        # folded gate/up shrink (texperts fold_a): BF16 rows, FP32 Z, A-item tables
        self.x_bf = torch.zeros(self.rows, H, dtype=torch.bfloat16, device=dev)
        self.a_blk = torch.zeros(self.MB * 4, **i32)
        self.a_s = torch.zeros(self.MB * 8, **i32)
        self.n_a = torch.zeros(1, **i32)
        self.npairs = torch.zeros(self.MB, **i32)
        self.zcnt = torch.zeros(self.MB, **i32)
        self.gucnt = torch.zeros(self.MB, **i32)
        self.ad_blk = torch.zeros(self.MB * 2, **i32)
        self.ad_s = torch.zeros(self.MB * 8, **i32)
        self.n_ad = torch.zeros(1, **i32)
        self.nquads = torch.zeros(self.MB, **i32)
        self.zdcnt = torch.zeros(self.MB, **i32)
        self.skcnt = torch.zeros(self.MB * max(1, I // 128), **i32)
        ks_alloc = 4 if (not mx and tokens <= 16) else 1
        self.gu_part = torch.empty(
            (self.MB * max(1, I // 128) * ks_alloc, 2, self.NT, 128) if ks_alloc > 1 else (1, 2, self.NT, 128),
            dtype=torch.float32,
            device=dev,
        )
        if not mx and tokens <= 128:
            self.y2 = torch.empty(2 * self.rows, H, dtype=torch.bfloat16, device=dev)
            self.zd2 = torch.empty(2 * self.rows, 1, rank, dtype=torch.float32, device=dev)
        else:
            self.y2 = self.y
            self.zd2 = self.zd_f32
        self.z_acc = torch.zeros(tokens, 1, rank, dtype=torch.float32, device=dev)
        self.scratch_bf = torch.zeros(triton.next_power_of_2(n_local) * 16, **i32)
        self._route_bf16_compiled = set()
        self._fin_compiled = False

    def route_block(self, routes):
        return next(b for b in self.route_blocks if b >= routes)

    def route(self, topk_ids, topk_w, slots, fold=False, zero_zd=False, zero_z=True):
        n = topk_ids.numel()
        assert n <= self.T * self.K
        n_tok = topk_ids.shape[0] if self.shared else 0
        if (fold, zero_zd, zero_z) not in self._route_compiled:
            self.precompile_route(topk_ids, topk_w, slots, fold, zero_zd, zero_z)
        self._launch_route(
            topk_ids,
            topk_w,
            slots,
            fold,
            zero_zd,
            zero_z,
            n,
            n_tok,
            self.route_block(n + n_tok),
        )

    def precompile_route(self, topk_ids, topk_w, slots, fold, zero_zd, zero_z=True):
        """Compile every BLOCK size of this (fold, zero_zd, zero_z) variant now, for a route count
        divisible by 16 (0) and one that is not (3, at most the routes of any call), by
        launching each on those first routes: the real launch that follows rewrites every
        table they touch. Skipped under graph capture, where the launches would be recorded."""
        if torch.cuda.is_current_stream_capturing():
            return
        for block in self.route_blocks:
            for n in (0, min(3, topk_ids.numel())):
                self._launch_route(
                    topk_ids, topk_w, slots, fold, zero_zd, zero_z, n, 0, block
                )
        self._route_compiled.add((fold, zero_zd, zero_z))

    def _launch_route(
        self, topk_ids, topk_w, slots, fold, zero_zd, zero_z, n, n_tok, BLOCK
    ):
        zrows = 64
        grid = (
            (1,)
            if (not zero_z and not zero_zd)
            else (1 + triton.cdiv(self.rows, zrows),)
        )
        _route_kernel[grid](
            topk_ids.reshape(-1),
            topk_w.reshape(-1).float(),
            slots,
            self.scratch,
            self.row_of,
            self.rtok,
            self.rslot,
            self.rw,
            self.blk_expert,
            self.mask_gu,
            self.mask_d,
            self.nblk,
            self.z,
            self.a_blk,
            self.a_s,
            self.n_a,
            self.npairs,
            self.zcnt,
            n,
            self.K,
            self.off,
            E=self.E,
            ROWS_MAX=self.rows,
            MB=self.MB,
            BLOCK=BLOCK,
            EB=triton.next_power_of_2(self.E + 2),
            RB=triton.next_power_of_2(self.rows),
            MBB=triton.next_power_of_2(self.MB),
            SPT_D=2,
            ZW=2 * self.R,
            ZROWS=zrows,
            SL=self.n_slots,
            FOLD=fold,
            SHARED=self.shared,
            n_tok=n_tok,
            E_TOT=self.E + (1 if self.shared else 0),
            zd=self.zd,
            ZERO_ZD=zero_zd,
            ZERO_Z=zero_z,
            num_warps=self.route_warps,
        )

    def route_t1_bf16(self, topk_ids, slots):
        """Zero-prezero 1-warp router for T=1 (Mega2p KS=4)."""
        assert topk_ids.shape[0] == 1 and self.K == 8 and self.NT == 8
        _route_t1_kernel[(1,)](
            topk_ids.reshape(-1),
            slots,
            self.row_of,
            self.rtok,
            self.rslot,
            self.blk_expert,
            self.mask_gu,
            self.nblk,
            self.gucnt,
            self.ad_blk,
            self.ad_s,
            self.n_ad,
            self.off,
            K=self.K,
            NT=self.NT,
            num_warps=2,
        )

    def route_megablock_bf16(
        self,
        topk_ids,
        slots,
        *,
        topk_w=None,
        z_acc=None,
    ):
        """Single-kernel router for MegaBlockExperts (replaces _prezero + _route)."""
        T = topk_ids.shape[0]
        n = topk_ids.numel()
        eb = triton.next_power_of_2(self.E)
        mbb = triton.next_power_of_2(self.MB)
        block = self.route_block(n)
        _route_megablock_kernel[(1,)](
            topk_ids.reshape(-1),
            slots,
            self.scratch_bf,
            self.row_of,
            self.rtok,
            self.rslot,
            self.blk_expert,
            self.mask_gu,
            self.nblk,
            self.gucnt,
            topk_w.reshape(-1) if topk_w is not None else self.rw,
            self.rw,
            z_acc if z_acc is not None else self.zd_f32,
            n,
            T,
            self.K,
            self.off,
            E=self.E,
            MB=self.MB,
            BLOCK=block,
            EB=eb,
            MBB=mbb,
            BLK_NT=self.NT,
            STORE_RW=topk_w is not None,
            ZERO_ZACC=z_acc is not None,
            num_warps=8,
        )

    def route_bf16(
        self,
        topk_ids,
        slots,
        slot_sort=False,
        build_ad=False,
        zero_zd=True,
        build_a=True,
    ):
        """Parallel-prezero lean BF16 routing + fold_a pairs (+ optional 4-slot A_dn quads)."""
        n = topk_ids.numel()
        assert n <= self.T * self.K and not self.shared
        ckey = (bool(slot_sort), bool(build_ad), bool(zero_zd), bool(build_a))
        if (
            ckey not in self._route_bf16_compiled
            and not torch.cuda.is_current_stream_capturing()
        ):
            for block in self.route_blocks:
                for nn in (0, min(3, n)):
                    self._launch_route_bf16(topk_ids, slots, nn, block, *ckey)
            self._route_bf16_compiled.add(ckey)
        if not self._fin_compiled and not torch.cuda.is_current_stream_capturing():
            # Precompile finalize with both ADD_BUF=False/True so graph capture never compiles.
            w_dummy = torch.zeros(
                (1, self.K), dtype=torch.float32, device=self.y.device
            )
            o_dummy = torch.empty((1, self.H), dtype=self.y.dtype, device=self.y.device)
            self.finalize(1, w_dummy, o_dummy, add_buf=None)
            self.finalize(1, w_dummy, o_dummy, add_buf=o_dummy)
            self._fin_compiled = True
        self._launch_route_bf16(topk_ids, slots, n, self.route_block(n), *ckey)

    def _launch_route_bf16(
        self,
        topk_ids,
        slots,
        n,
        BLOCK,
        slot_sort,
        build_ad=False,
        zero_zd=True,
        build_a=True,
    ):
        eb = triton.next_power_of_2(self.E)
        scr_n = eb * (16 if slot_sort else 2)
        as_n = self.MB * 8
        zd_n = self.rows * self.R
        pz_grid = (
            max(
                triton.cdiv(max(self.rows, as_n, scr_n), 512),
                triton.cdiv(zd_n, 2048) if zero_zd else 1,
            ),
        )
        _prezero_bf16_kernel[pz_grid](
            self.rtok,
            self.rslot,
            self.blk_expert,
            self.mask_gu,
            self.a_s,
            self.ad_s,
            self.scratch_bf,
            self.zd.reshape(-1),
            self.gucnt,
            ROWS_MAX=self.rows,
            MB=self.MB,
            AS_N=as_n,
            SCR_N=scr_n,
            ZD_N=zd_n,
            ZERO_ZD=zero_zd,
            num_warps=4,
        )
        _route_bf16_kernel[(1,)](
            topk_ids.reshape(-1),
            slots,
            self.scratch_bf,
            self.row_of,
            self.rtok,
            self.rslot,
            self.blk_expert,
            self.mask_gu,
            self.nblk,
            self.a_blk,
            self.a_s,
            self.n_a,
            self.npairs,
            self.zcnt,
            self.ad_blk,
            self.ad_s,
            self.n_ad,
            self.nquads,
            self.zdcnt,
            n,
            self.K,
            self.off,
            E=self.E,
            MB=self.MB,
            BLOCK=BLOCK,
            EB=eb,
            MBB=triton.next_power_of_2(self.MB),
            SL=self.n_slots,
            SLOT_SORT=slot_sort,
            BLK_NT=self.NT,
            BUILD_AD=build_ad,
            BUILD_A=build_a,
            num_warps=self.route_warps,
        )

    def quant(self, x):
        """x [T, H] BF16 -> the routed rows' MXFP8 (xq, x_sf) and BF16 copies (x_bf, the
        in-kernel gate/up LoRA-A shrink's input); clears the rows' down-LoRA Z."""
        assert self.mx
        _quant_kernel[(self.MB, self.n_parts)](
            x,
            self.rtok,
            self.nblk,
            self.xq,
            self.x_sf,
            self.zd,
            self.x_bf,
            H=self.H,
            PART=self.part,
            N_SF_KT=(self.H // 32 + 3) // 4,
            R=self.R,
            BF=True,
        )

    def finalize(self, n_tokens, topk_w, out, shared=False, rscale=1.0, add_buf=None):
        """out[t] = sum_k w_tk y[row(t, k)] (+ folded shared row / + add_buf[t])."""
        BH = 1024
        _finalize_kernel[(n_tokens, triton.cdiv(self.H, BH))](
            self.y,
            self.row_of,
            topk_w.reshape(-1),
            out,
            add_buf if add_buf is not None else out,
            TOPK=self.K,
            KP=max(2, triton.next_power_of_2(self.K)),
            H=self.H,
            BH=BH,
            SHARED=shared,
            ADD_BUF=(add_buf is not None),
            n_routes=n_tokens * self.K,
            rscale=float(rscale),
        )
