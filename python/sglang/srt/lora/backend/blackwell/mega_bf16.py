"""Single-kernel four-phase persistent BF16 routed-expert multi-LoRA decode runner.

Plugs into ``MoeLoraRunner`` (``srt/lora/moe/runner.py``) for SM100/SM103 BF16
decode batches (1 <= T <= 256, rank 32, <= 8 adapter slots, H % 256 == 0, I % 128 == 0).
Prefill and out-of-contract shapes fall straight through to ``lora_cutedsl``.
"""

from __future__ import annotations

import logging
import math
import os
import time
import weakref

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
import triton
import triton.language as tl
from cutlass._mlir import ir
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import from_dlpack

from . import plans
from .dense_decode import SHARED_EXPERT_RESERVED_SMS
from .ptx import _asm, atomic_add_acq_rel, atomic_add_relaxed, wait_count
from .tlinear import (
    fence_proxy_async,
    ld_shared_v4,
    load_cg4,
    named_barrier,
    pack_bf16x2,
    st_global_v4,
    st_shared_v4,
)
from sglang.srt.runtime_context import get_exec, get_lora

logger = logging.getLogger(__name__)

SMEM_LIMIT = 232448
QD = 8
MAX_TOKENS = min(
    512, int(os.environ.get("SGLANG_BLACKWELL_MOE_LORA_MAX_TOKENS", "512"))
)
MEGA_BLOCK_MIN_T = int(os.environ.get("SGLANG_MEGA_BLOCK_MIN_T", "3"))
BF16_GRID = int(os.environ.get("SGLANG_BLACKWELL_BF16_MOE_GRID", "148"))
_HAS_TRITON_PDL = hasattr(getattr(tl, "extra", None), "cuda") and hasattr(
    tl.extra.cuda, "gdc_wait"
)

# Optional (shared_output, event) handed by Qwen2MoeSparseMoeBlock to fuse
# routed + gated shared expert into _finalize_kernel on decode.
PENDING_SHARED_ADD = [None]

_PREPS = {}
_KERNELS = {}
_MIRRORED: weakref.WeakSet = weakref.WeakSet()


def _deterministic_or_rl_active() -> bool:
    try:
        det = get_exec().deterministic
        return bool(
            det.enable_deterministic_inference or det.rl_on_policy_target is not None
        )
    except (ValueError, RuntimeError):
        return False


def enabled() -> bool:
    if os.environ.get("SGLANG_BLACKWELL_BF16_LORA", "1") == "0":
        return False
    if os.environ.get("SGLANG_BLACKWELL_MOE_LORA", "1") == "0":
        return False
    try:
        if get_lora().enable_lora_overlap_loading:
            return False
    except (ValueError, RuntimeError):
        pass
    try:
        exec_ctx = get_exec()
        if exec_ctx.overlap.enable_two_batch_overlap:
            return False
        det = exec_ctx.deterministic
        if det.enable_deterministic_inference or det.rl_on_policy_target is not None:
            return False
    except (ValueError, RuntimeError):
        pass
    return True


def refresh_mirrors(version) -> None:
    """Refresh every MegaBf16DecodeRunner LoRA-B mirror after a pool weight update."""
    for st in list(_MIRRORED):
        if st._version != version:
            st.refresh()
            st._version = version


def cp_async16(dst, src, nbytes):
    """16-byte cp.async (L2 only) global -> shared; nbytes = 0 zero-fills."""
    _asm(
        None,
        [dst.ir_value(), src.ir_value(), nbytes.ir_value()],
        "cp.async.cg.shared.global [$0], [$1], 16, $2;",
        "r,l,r,~{memory}",
    )


def cp_async_arrive_noinc(mbar):
    """One arrival on mbar once this thread's earlier cp.async copies have landed."""
    _asm(
        None,
        [mbar.ir_value()],
        "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [$0];",
        "r,~{memory}",
    )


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
    gucnt,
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
    E: tl.constexpr,
    MB: tl.constexpr,
    ROWS_MAX: tl.constexpr,
    AS_N: tl.constexpr,
    BLOCK: tl.constexpr,
    EB: tl.constexpr,
    MBB: tl.constexpr,
    SL: tl.constexpr,
    SL_PAD: tl.constexpr,
    BLK_NT: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Single-CTA router: resets tables, packs (token, k) routes into BLK_NT-row
    expert blocks, builds 2-slot A_gu pairs and 4-slot A_dn quads, and triggers PDL."""
    e = tl.arange(0, EB)
    tl.store(scratch + e, 0, mask=e < E)
    b = tl.arange(0, MBB)
    bm_v = b < MB
    tl.store(blk_expert + b, -1, mask=bm_v)
    tl.store(blk_mask_gu + b, 0, mask=bm_v)
    tl.store(gucnt + b, 0, mask=bm_v)
    for base in tl.static_range(0, ROWS_MAX, 512):
        off = base + tl.arange(0, 512)
        m = off < ROWS_MAX
        tl.store(rtok + off, -1, mask=m)
        tl.store(rslot + off, -1, mask=m)
    for base in tl.static_range(0, AS_N, 512):
        off = base + tl.arange(0, 512)
        m = off < AS_N
        tl.store(a_s + off, -1, mask=m)
        tl.store(ad_s + off, -1, mask=m)
    tl.debug_barrier()

    # moe_fused_gate launches its dependents before it stores topk_ids.
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    i = tl.arange(0, BLOCK)
    vi = i < n_routes
    loc = tl.load(topk_ids + i, mask=vi, other=-1).to(tl.int32)
    own = vi & (loc >= 0) & (loc < E)
    tok = i // top_k
    sl = tl.load(slots + tok, mask=own, other=-1)
    rank = tl.atomic_add(scratch + loc, 1, mask=own, sem="relaxed")
    tl.debug_barrier()
    cnt = tl.load(scratch + e, mask=e < E, other=0, volatile=True)
    nbe = (cnt + BLK_NT - 1) // BLK_NT
    bstart = tl.cumsum(nbe, 0) - nbe
    tl.store(nblk, tl.sum(nbe, 0))
    tl.store(nblk + 1, 0)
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
    bm = tl.load(blk_mask_gu + b, mask=bm_v, other=0, volatile=True)
    sr = tl.arange(0, SL_PAD)
    bit = ((bm[:, None] >> sr[None, :]) & 1) * (sr[None, :] < SL)
    rk = tl.cumsum(bit, 1) - bit
    scnt = tl.sum(bit, 1)
    npr = (scnt + 1) // 2
    aoff = tl.cumsum(npr, 0) - npr
    tl.store(npairs + b, npr, mask=bm_v)
    tl.store(zcnt + b, 0, mask=bm_v)
    tl.store(n_a, tl.sum(npr, 0))
    aid = aoff[:, None] + rk // 2
    on = (bit != 0) & (b[:, None] < MB)
    tl.store(a_s + aid * 2 + rk % 2, sr[None, :] + 0 * aid, mask=on)
    tl.store(a_blk + aid, b[:, None] + 0 * aid, mask=on)
    nq = (scnt + 3) // 4
    adoff = tl.cumsum(nq, 0) - nq
    tl.store(nquads + b, nq, mask=bm_v)
    tl.store(zdcnt + b, 0, mask=bm_v)
    tl.store(n_ad, tl.sum(nq, 0))
    adid = adoff[:, None] + rk // 4
    tl.store(ad_s + adid * 4 + rk % 4, sr[None, :] + 0 * adid, mask=on)
    tl.store(ad_blk + adid, b[:, None] + 0 * adid, mask=on)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["rscale"])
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
    ADD_BUF: tl.constexpr,
    USE_PDL: tl.constexpr,
    rscale=1.0,
):
    """out[t] = sum_k w_tk * y[row(t, k)] * rscale (+ add_buf[t])."""
    t = tl.program_id(0)
    hb = tl.program_id(1)
    cols = hb * BH + tl.arange(0, BH)
    cm = cols < H
    kk = tl.arange(0, KP)
    km = kk < TOPK
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    rows = tl.load(row_of + t * TOPK + kk, mask=km, other=-1)
    ws = tl.load(topk_w + t * TOPK + kk, mask=km, other=0.0)
    ok = rows >= 0
    v = tl.load(
        y + rows.to(tl.int64)[:, None] * H + cols[None, :],
        mask=ok[:, None] & cm[None, :],
        other=0.0,
    )
    acc = tl.sum(ws[:, None] * v.to(tl.float32), 0) * rscale
    if ADD_BUF:
        acc += tl.load(add_buf + t.to(tl.int64) * H + cols, mask=cm, other=0.0).to(
            tl.float32
        )
    tl.store(out + t.to(tl.int64) * H + cols, acc.to(out.dtype.element_ty), mask=cm)


@triton.jit
def _zero_megablock_scratch_kernel(
    out_ptr,
    z_acc_ptr,
    rtok_ptr,
    rslot_ptr,
    scratch_ptr,
    blk_mask_ptr,
    gucnt_ptr,
    out_n,
    z_n,
    rows_n,
    E: tl.constexpr,
    MB: tl.constexpr,
    BLOCK: tl.constexpr,
    N_CTAS: tl.constexpr,
):
    """Multi-CTA parallel zero/init of all MegaBlock scratch buffers in one ~1.3us launch."""
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    # Zero out[T*H] (bf16 -> zero as 0.0)
    for base in range(pid * BLOCK, out_n, N_CTAS * BLOCK):
        idx = base + offs
        tl.store(out_ptr + idx, 0.0, mask=idx < out_n)
    # Zero z_acc[T*32] (fp32)
    for base in range(pid * BLOCK, z_n, N_CTAS * BLOCK):
        idx = base + offs
        tl.store(z_acc_ptr + idx, 0.0, mask=idx < z_n)
    # Fill rtok[rows] and rslot[rows] with -1
    for base in range(pid * BLOCK, rows_n, N_CTAS * BLOCK):
        idx = base + offs
        m = idx < rows_n
        tl.store(rtok_ptr + idx, -1, mask=m)
        tl.store(rslot_ptr + idx, -1, mask=m)
    if pid == 0:
        for base in range(0, E, BLOCK):
            idx = base + offs
            tl.store(scratch_ptr + idx, 0, mask=idx < E)
        for base in range(0, MB, BLOCK):
            idx = base + offs
            tl.store(blk_mask_ptr + idx, 0, mask=idx < MB)
        tl.store(gucnt_ptr, 0)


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
    E: tl.constexpr,
    MB: tl.constexpr,
    BLOCK: tl.constexpr,
    EB: tl.constexpr,
    MBB: tl.constexpr,
    BLK_NT: tl.constexpr = 8,
    USE_PDL: tl.constexpr = False,
    PREZEROED: tl.constexpr = False,
):
    """Single-CTA PDL router for MegaBlockExperts (zero dead buffers; skips zero loops when PREZEROED)."""
    e = tl.arange(0, EB)
    if not PREZEROED:
        b = tl.arange(0, MBB)
        tl.store(scratch + e, 0, mask=e < E)
        tl.store(blk_mask_gu + b, 0, mask=b < MB)
        tl.store(gucnt, 0)
        za_n = T * 32
        for z0 in range(0, za_n, 1024):
            zo = z0 + tl.arange(0, 1024)
            tl.store(z_acc + zo, 0.0, mask=zo < za_n)
        tl.debug_barrier()

    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    i = tl.arange(0, BLOCK)
    vi = i < n_routes
    loc = tl.load(topk_ids + i, mask=vi, other=-1).to(tl.int32)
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
    tl.store(nblk + 1, 0)
    tl.store(scratch + EB + e, bstart, mask=e < E)
    if not PREZEROED:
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
    w = tl.load(topk_w_ptr + i, mask=own, other=0.0).to(tl.float32)
    tl.store(rw_ptr + row, w, mask=own)
    tl.store(blk_expert + row // BLK_NT, loc, mask=own)
    tl.atomic_or(
        blk_mask_gu + row // BLK_NT, 1 << sl, mask=own & (sl >= 0), sem="relaxed"
    )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


class PrepBF16:
    """Routing and scratch buffers for one (T_max, top_k, E, H, I, nt) BF16 MegaTExperts bucket."""

    def __init__(self, tokens, top_k, n_local, H, I, n_slots, rank, device, nt=16):
        self.T, self.K, self.E = tokens, top_k, n_local
        self.H, self.n_slots = H, n_slots
        self.NT = int(nt)
        top = max(16, triton.next_power_of_2(tokens * top_k))
        self.route_blocks = tuple(sorted({min(256, top), min(1024, top), top}))
        routes = tokens * top_k
        self.MB = min(routes, n_local) + routes // self.NT
        self.rows = self.MB * self.NT
        i32 = dict(dtype=torch.int32, device=device)
        self.scratch = torch.zeros(triton.next_power_of_2(n_local) * 2, **i32)
        self.row_of = torch.zeros(routes, **i32)
        self.rtok = torch.zeros(self.rows, **i32)
        self.rslot = torch.zeros(self.rows, **i32)
        self.blk_expert = torch.zeros(self.MB, **i32)
        self.nblk = torch.zeros(2, **i32)
        self.mask_gu = torch.zeros(self.MB, **i32)
        self.z_f32 = torch.zeros(
            self.rows, 1, 2 * rank, dtype=torch.float32, device=device
        )
        self.aq = torch.zeros(self.rows, I, dtype=torch.bfloat16, device=device)
        self.zd_f32 = torch.zeros(
            self.rows, 1, rank, dtype=torch.float32, device=device
        )
        self.y = torch.zeros(self.rows, H, dtype=torch.bfloat16, device=device)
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
        self.rw = torch.zeros(self.rows, dtype=torch.float32, device=device)
        self.z_acc = torch.zeros(tokens, 1, rank, dtype=torch.float32, device=device)
        self._compiled = False
        self._mb_compiled = False

    def route_block(self, routes):
        return next(b for b in self.route_blocks if b >= routes)

    def route(self, topk_ids, slots):
        n = topk_ids.numel()
        assert n <= self.T * self.K
        if not self._compiled and not torch.cuda.is_current_stream_capturing():
            for block in self.route_blocks:
                for nn in (0, min(3, n)):
                    self._launch_route(topk_ids, slots, nn, block)
            w_dummy = torch.zeros(
                (1, self.K), dtype=torch.float32, device=self.y.device
            )
            o_dummy = torch.empty((1, self.H), dtype=self.y.dtype, device=self.y.device)
            self.finalize(1, w_dummy, o_dummy, add_buf=None)
            self.finalize(1, w_dummy, o_dummy, add_buf=o_dummy)
            self._compiled = True
        self._launch_route(topk_ids, slots, n, self.route_block(n))

    def _launch_route(self, topk_ids, slots, n, BLOCK):
        eb = triton.next_power_of_2(self.E)
        pdl = _HAS_TRITON_PDL
        kwargs = {"launch_pdl": True} if pdl else {}
        _route_bf16_kernel[(1,)](
            topk_ids.reshape(-1),
            slots,
            self.scratch,
            self.row_of,
            self.rtok,
            self.rslot,
            self.blk_expert,
            self.mask_gu,
            self.gucnt,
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
            E=self.E,
            MB=self.MB,
            ROWS_MAX=self.rows,
            AS_N=self.MB * 8,
            BLOCK=BLOCK,
            EB=eb,
            MBB=triton.next_power_of_2(self.MB),
            SL=self.n_slots,
            SL_PAD=max(2, triton.next_power_of_2(self.n_slots)),
            BLK_NT=self.NT,
            USE_PDL=pdl,
            num_warps=8,
            **kwargs,
        )

    def route_megablock(self, topk_ids, slots, topk_w, z_acc, out=None):
        T = topk_ids.shape[0]
        n = topk_ids.numel()
        eb = triton.next_power_of_2(self.E)
        mbb = triton.next_power_of_2(self.MB)
        pdl = _HAS_TRITON_PDL
        kwargs = {"launch_pdl": True} if pdl else {}
        prezero = out is not None and T >= 32
        if not self._mb_compiled and not torch.cuda.is_current_stream_capturing():
            for block in self.route_blocks:
                for pz in (False, True) if out is not None else (False,):
                    if pz:
                        _zero_megablock_scratch_kernel[(148,)](
                            out,
                            z_acc,
                            self.rtok,
                            self.rslot,
                            self.scratch,
                            self.mask_gu,
                            self.gucnt,
                            out.numel(),
                            T * 32,
                            self.rows,
                            E=self.E,
                            MB=self.MB,
                            BLOCK=1024,
                            N_CTAS=148,
                            num_warps=8,
                        )
                    _route_megablock_kernel[(1,)](
                        topk_ids.reshape(-1),
                        slots,
                        self.scratch,
                        self.row_of,
                        self.rtok,
                        self.rslot,
                        self.blk_expert,
                        self.mask_gu,
                        self.nblk,
                        self.gucnt,
                        topk_w.reshape(-1),
                        self.rw,
                        z_acc,
                        min(3, n),
                        T,
                        self.K,
                        E=self.E,
                        MB=self.MB,
                        BLOCK=block,
                        EB=eb,
                        MBB=mbb,
                        BLK_NT=self.NT,
                        USE_PDL=pdl,
                        PREZEROED=pz,
                        num_warps=8,
                        **kwargs,
                    )
            self._mb_compiled = True
        if prezero:
            _zero_megablock_scratch_kernel[(148,)](
                out,
                z_acc,
                self.rtok,
                self.rslot,
                self.scratch,
                self.mask_gu,
                self.gucnt,
                out.numel(),
                T * 32,
                self.rows,
                E=self.E,
                MB=self.MB,
                BLOCK=1024,
                N_CTAS=148,
                num_warps=8,
            )
        elif out is not None:
            out.zero_()
        _route_megablock_kernel[(1,)](
            topk_ids.reshape(-1),
            slots,
            self.scratch,
            self.row_of,
            self.rtok,
            self.rslot,
            self.blk_expert,
            self.mask_gu,
            self.nblk,
            self.gucnt,
            topk_w.reshape(-1),
            self.rw,
            z_acc,
            n,
            T,
            self.K,
            E=self.E,
            MB=self.MB,
            BLOCK=self.route_block(n),
            EB=eb,
            MBB=mbb,
            BLK_NT=self.NT,
            USE_PDL=pdl,
            PREZEROED=prezero,
            num_warps=8,
            **kwargs,
        )

    def finalize(self, n_tokens, topk_w, out, rscale=1.0, add_buf=None):
        BH = 1024
        if topk_w.dtype != torch.float32:
            topk_w = topk_w.float()
        pdl = _HAS_TRITON_PDL
        kwargs = {"launch_pdl": True} if pdl else {}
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
            ADD_BUF=(add_buf is not None),
            USE_PDL=pdl,
            rscale=float(rscale),
            **kwargs,
        )


class MegaTExperts:
    """Single-kernel 4-phase persistent BF16 MoE (A_gu -> GU -> A_dn -> DN)."""

    def __init__(
        self,
        n_experts,
        inter,
        hidden,
        max_blocks,
        *,
        n_slots=8,
        sms=148,
        a_experts=0,
        grid_cap=116,
        nt=16,
        clamp=0.0,
    ):
        assert inter % 128 == 0 and hidden % 256 == 0
        assert nt in (8, 16, 32)
        self.E = n_experts
        self.I = inter
        self.H = hidden
        self.NT = int(nt)
        self.clamp = float(clamp)
        self.NA = 2
        self.m_gu = inter // 128
        self.m_dn = hidden // 256
        self.k_gu = hidden // 64
        self.k_dn = inter // 64
        self.max_blocks = max_blocks
        self.rows_max = max_blocks * self.NT
        self.n_slots = n_slots
        self.kl = 32
        self.a_experts = a_experts or n_experts
        self.kb = 64
        self.AP = 2 if self.NT <= 16 else 1
        assert self.k_gu % self.AP == 0 and self.k_dn % self.AP == 0
        self.a_ktiles = self.k_gu // self.AP
        self.ad_ktiles = self.k_dn // self.AP

        # Shared SMEM geometry across all four phases.
        self.w_tile = self.NA * 128 * self.kb * 2  # 32,768 B
        self.x_tile = self.NT * self.kb * 2 * self.AP  # 2 KB (NT=8), 4 KB (NT=16/32)
        self.ztile = self.NT * self.kl * 2  # [NT, 32] BF16 (SW64)
        self.zbytes_gu = 2 * n_slots * self.ztile
        self.zbytes_dn = n_slots * self.ztile
        self.zbuf = self.zbytes_gu
        self.epi_bytes = self.NT * 136 * 2
        self.stage_bytes = self.w_tile + self.x_tile
        fixed = 2 * self.zbuf + self.epi_bytes + 2048
        fit = (SMEM_LIMIT - fixed) // self.stage_bytes
        self.stages = min(12, fit)
        assert self.stages >= 2, (
            f"SMEM overflow: fixed={fixed} stage={self.stage_bytes}"
        )

        self.tmem_cols = 128 if (2 * self.NA * self.NT > 64) else 64
        self.tiler16 = (128, self.NT, self.kb)
        self.tilerL = (128, self.NT, self.kl)
        # Leave SHARED_EXPERT_RESERVED_SMS SMs free so C=1 dual-stream shared_expert TLinear fits in one wave.
        max_sm = max(1, sms - SHARED_EXPERT_RESERVED_SMS)
        cap = min(grid_cap, max_sm) if grid_cap else max_sm
        self.grid = min(cap, max_blocks * (self.m_gu + self.m_dn))
        plans.check_one_wave(
            "blackwell MoE LoRA",
            self.grid,
            self.stages * self.stage_bytes + fixed,
            sms,
            tmem_cols=self.tmem_cols,
            threads=256,
            cluster=1,
        )
        self.ah_bytes = 64 * 64 * 2  # 8,192 B (A_gu half: 1 slot = 64 rows)
        self.aq_bytes = 32 * 64 * 2  # 4,096 B (A_dn quarter: 1 slot = 32 rows)

    def __repr__(self):
        return (
            f"MegaTExperts_E{self.E}_I{self.I}_H{self.H}_B{self.max_blocks}"
            f"_NT{self.NT}_st{self.stages}_tm{self.tmem_cols}_g{self.grid}"
        )

    @cute.jit
    def __call__(
        self,
        w13: cute.Tensor,  # [E*2*I, H, 1] BF16
        w2: cute.Tensor,  # [E*H, I, 1] BF16
        bm_gu: cute.Tensor,  # [2*E*I, SL*32, 1] BF16
        bm_dn: cute.Tensor,  # [E*H, SL*32, 1] BF16
        x_src: cute.Tensor,  # [T, H] BF16
        a_gu: cute.Tensor,  # [SL*EA*64, H] BF16
        a_dn: cute.Tensor,  # [SL*E*32, I] BF16
        z_gu: cute.Tensor,  # [rows_max, 1, 64] FP32
        aq: cute.Tensor,  # [rows_max, I] BF16
        zd_f32: cute.Tensor,  # [rows_max, 1, 32] FP32
        out: cute.Tensor,  # [rows_max, H] BF16
        rslot: cute.Tensor,  # [rows_max] int32
        rtok: cute.Tensor,  # [rows_max] int32
        blk_expert: cute.Tensor,  # [MB] int32
        blk_mask: cute.Tensor,  # [MB] int32
        nblk: cute.Tensor,  # [2] int32
        a_blk: cute.Tensor,  # [MB*4] int32
        a_s: cute.Tensor,  # [MB*8] int32
        n_a: cute.Tensor,  # [1] int32
        npairs: cute.Tensor,  # [MB] int32
        zcnt: cute.Tensor,  # [MB] int32
        gucnt: cute.Tensor,  # [MB] int32
        ad_blk: cute.Tensor,  # [MB*2] int32
        ad_s: cute.Tensor,  # [MB*8] int32
        n_ad: cute.Tensor,  # [1] int32
        nquads: cute.Tensor,  # [MB] int32
        zdcnt: cute.Tensor,  # [MB] int32
        stream,
    ):
        bf = cutlass.BFloat16
        S = self.stages
        major = tcgen05.OperandMajorMode.K
        one4 = (1, 1, 1, 1)
        sl = lambda l: cute.slice_(l, (None, None, None, 0))

        mma16 = sm100_utils.make_trivial_tiled_mma(
            bf,
            bf,
            major,
            major,
            cutlass.Float32,
            tcgen05.CtaGroup.ONE,
            self.tiler16[:2],
        )
        sA16_l = sm100_utils.make_smem_layout_a(mma16, self.tiler16, bf, S * self.NA)
        sB16_l = sm100_utils.make_smem_layout_b(mma16, self.tiler16, bf, S * self.AP)
        LI = self.w_tile // (128 * self.kl * 2)  # 4 LoRA-B tiles per stage
        sAL_l = sm100_utils.make_smem_layout_a(mma16, self.tilerL, bf, S * LI)
        sZL_l = sm100_utils.make_smem_layout_b(
            mma16,
            self.tilerL,
            bf,
            2 * (self.zbuf // self.ztile),
        )
        op_a = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), mma16.thr_id)
        op_b = sm100_utils.cluster_shape_to_tma_atom_B((1, 1), mma16.thr_id)

        tma_a_gu, ta_gu = cute.nvgpu.make_tiled_tma_atom_A(
            op_a,
            w13,
            sl(sA16_l),
            self.tiler16,
            mma16,
            one4,
        )
        tma_a_dn, ta_dn = cute.nvgpu.make_tiled_tma_atom_A(
            op_a,
            w2,
            sl(sA16_l),
            self.tiler16,
            mma16,
            one4,
        )
        aq_t = cute.make_tensor(
            aq.iterator,
            cute.make_layout(
                (self.rows_max, self.I, 1), stride=(self.I, 1, self.rows_max * self.I)
            ),
        )
        tma_b_dn, tb_dn = cute.nvgpu.make_tiled_tma_atom_B(
            op_b,
            aq_t,
            sl(sB16_l),
            self.tiler16,
            mma16,
            one4,
        )
        tma_bm_gu, tbm_gu = cute.nvgpu.make_tiled_tma_atom_A(
            op_a,
            bm_gu,
            sl(sAL_l),
            self.tilerL,
            mma16,
            one4,
        )
        tma_bm_dn, tbm_dn = cute.nvgpu.make_tiled_tma_atom_A(
            op_a,
            bm_dn,
            sl(sAL_l),
            self.tilerL,
            mma16,
            one4,
        )
        sw128 = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, bf)
        half_l = cute.tile_to_shape(sw128, (64, 64), (0, 1))
        quarter_l = cute.tile_to_shape(sw128, (32, 64), (0, 1))
        a2d = cute.make_tensor(
            a_gu.iterator,
            cute.make_layout((a_gu.shape[0], self.H), stride=(self.H, 1)),
        )
        tma_ah, tah = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            a2d,
            half_l,
            (64, 64),
        )
        ad2d = cute.make_tensor(
            a_dn.iterator,
            cute.make_layout((a_dn.shape[0], self.I), stride=(self.I, 1)),
        )
        tma_ad, tad = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            ad2d,
            quarter_l,
            (32, 64),
        )

        self.w_bytes = cute.size_in_bytes(bf, sl(sA16_l))
        self.x_dn_bytes = cute.size_in_bytes(bf, sl(sB16_l))
        self.bm_bytes = cute.size_in_bytes(bf, sl(sAL_l))
        self.LI = LI

        @cute.struct
        class Storage:
            full: cute.struct.MemRange[cutlass.Int64, S]
            empty: cute.struct.MemRange[cutlass.Int64, S]
            zready: cute.struct.MemRange[cutlass.Int64, 2]
            zfree: cute.struct.MemRange[cutlass.Int64, 2]
            acc_full: cute.struct.MemRange[cutlass.Int64, 2]
            acc_empty: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_holder: cutlass.Int32
            sA: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int8, S * self.w_tile], 1024
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int8, S * self.x_tile], 1024
            ]
            sZd: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int8, 2 * self.zbuf], 1024
            ]
            sEpi: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int8, self.epi_bytes], 128
            ]
            tslot: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, self.NT], 16]
            uq: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, QD], 16]
            uq_full: cute.struct.MemRange[cutlass.Int64, QD]
            uq_empty: cute.struct.MemRange[cutlass.Int64, QD]

        self.storage = Storage
        self.kernel(
            mma16,
            tma_a_gu,
            ta_gu,
            tma_a_dn,
            ta_dn,
            tma_b_dn,
            tb_dn,
            tma_bm_gu,
            tbm_gu,
            tma_bm_dn,
            tbm_dn,
            tma_ah,
            tah,
            half_l,
            tma_ad,
            tad,
            quarter_l,
            x_src,
            z_gu,
            aq,
            zd_f32,
            out,
            rslot,
            rtok,
            blk_expert,
            blk_mask,
            nblk,
            a_blk,
            a_s,
            n_a,
            npairs,
            zcnt,
            gucnt,
            ad_blk,
            ad_s,
            n_ad,
            nquads,
            zdcnt,
            sA16_l,
            sB16_l,
            sAL_l,
            sZL_l,
        ).launch(
            grid=(self.grid, 1, 1),
            block=(256, 1, 1),
            cluster=(1, 1, 1),
            smem=Storage.size_in_bytes(),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        mma16: cute.TiledMma,
        tma_a_gu: cute.CopyAtom,
        ta_gu: cute.Tensor,
        tma_a_dn: cute.CopyAtom,
        ta_dn: cute.Tensor,
        tma_b_dn: cute.CopyAtom,
        tb_dn: cute.Tensor,
        tma_bm_gu: cute.CopyAtom,
        tbm_gu: cute.Tensor,
        tma_bm_dn: cute.CopyAtom,
        tbm_dn: cute.Tensor,
        tma_ah: cute.CopyAtom,
        tah: cute.Tensor,
        half_l: cute.ComposedLayout,
        tma_ad: cute.CopyAtom,
        tad: cute.Tensor,
        quarter_l: cute.ComposedLayout,
        x_src: cute.Tensor,
        z_gu: cute.Tensor,
        aq: cute.Tensor,
        zd_f32: cute.Tensor,
        out: cute.Tensor,
        rslot: cute.Tensor,
        rtok: cute.Tensor,
        blk_expert: cute.Tensor,
        blk_mask: cute.Tensor,
        nblk: cute.Tensor,
        a_blk: cute.Tensor,
        a_s: cute.Tensor,
        n_a: cute.Tensor,
        npairs: cute.Tensor,
        zcnt: cute.Tensor,
        gucnt: cute.Tensor,
        ad_blk: cute.Tensor,
        ad_s: cute.Tensor,
        n_ad: cute.Tensor,
        nquads: cute.Tensor,
        zdcnt: cute.Tensor,
        sA16_l: cute.ComposedLayout,
        sB16_l: cute.ComposedLayout,
        sAL_l: cute.ComposedLayout,
        sZL_l: cute.ComposedLayout,
    ):
        bf = cutlass.BFloat16
        S = self.stages
        LI = self.LI
        G = self.grid
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = tidx % 32
        et = tidx % 128

        st = utils.SmemAllocator().allocate(self.storage)
        sA16 = cute.make_tensor(
            cute.recast_ptr(st.sA.data_ptr(), swizzle_=sA16_l.inner, dtype=bf),
            sA16_l.outer,
        )
        sB16 = cute.make_tensor(
            cute.recast_ptr(st.sB.data_ptr(), swizzle_=sB16_l.inner, dtype=bf),
            sB16_l.outer,
        )
        sAL = cute.make_tensor(
            cute.recast_ptr(st.sA.data_ptr(), swizzle_=sAL_l.inner, dtype=bf),
            sAL_l.outer,
        )
        sZd = cute.make_tensor(
            cute.recast_ptr(st.sZd.data_ptr(), swizzle_=sZL_l.inner, dtype=bf),
            sZL_l.outer,
        )
        tslot = st.tslot.get_tensor(cute.make_layout(self.NT))
        full = st.full.data_ptr()
        empty = st.empty.data_ptr()
        zready = st.zready.data_ptr()
        zfree = st.zfree.data_ptr()
        acc_full = st.acc_full.data_ptr()
        acc_empty = st.acc_empty.data_ptr()
        uq = st.uq.get_tensor(cute.make_layout(QD))
        uq_full = st.uq_full.data_ptr()
        uq_empty = st.uq_empty.data_ptr()

        if warp == 0:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(QD):
                    cute.arch.mbarrier_init(uq_full + i, 1)
                    cute.arch.mbarrier_init(uq_empty + i, 2)
                for i in cutlass.range_constexpr(S):
                    cute.arch.mbarrier_init(full + i, 1 + 32)
                    cute.arch.mbarrier_init(empty + i, 1)
                for i in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(zready + i, 1)
                    cute.arch.mbarrier_init(zfree + i, 1)
                    cute.arch.mbarrier_init(acc_full + i, 1)
                    cute.arch.mbarrier_init(acc_empty + i, 1)
        cute.arch.mbarrier_init_fence()
        if warp == 1:
            cute.arch.alloc_tmem(self.tmem_cols, st.tmem_holder)
        cute.arch.barrier()

        acc_ptr = cute.arch.retrieve_tmem_ptr(cutlass.Float32, 16, st.tmem_holder)
        acc16_fake = mma16.make_fragment_C(mma16.partition_shape_C(self.tiler16[:2]))
        cute.arch.griddepcontrol_wait()

        nb = nblk[0]
        na = n_a[0]
        nad = n_ad[0]
        u_ad0 = na + nb * self.m_gu
        u_dn0 = u_ad0 + nad
        n_units = u_dn0 + nb * self.m_dn

        if warp == 0:
            one = cute.make_layout(1)
            thr = mma16.get_slice(0)
            sb_u32 = cutlass.Int32(st.sB.data_ptr().toint())
            c = cutlass.Int32(0)
            qk = cutlass.Int32(0)
            cur = cutlass.Int32(n_units)
            if bid < n_units:
                cur = bid
            if lane == 0:
                uq[0] = cur
                cute.arch.mbarrier_arrive(uq_full)
            qk = qk + 1
            while cur < n_units:
                slot = qk % QD
                if qk >= QD:
                    cute.arch.mbarrier_wait(uq_empty + slot, (qk // QD - 1) % 2)
                if lane == 0:
                    nv = G + atomic_add_relaxed(
                        nblk.iterator + cutlass.Int32(1), cutlass.Int32(1)
                    )
                    nv = cutlass.min(nv, n_units)
                    uq[slot] = nv
                    cute.arch.mbarrier_arrive(uq_full + slot)
                cute.arch.sync_warp()
                nxt = uq[slot]
                qk = qk + 1
                uu = cur
                if uu < na:
                    self.produce_a(
                        uu,
                        a_blk,
                        a_s,
                        blk_expert,
                        tma_ah,
                        tah,
                        half_l,
                        st,
                        full,
                        empty,
                        c,
                        x_src,
                        rtok,
                        lane,
                        sb_u32,
                    )
                    c = c + self.a_ktiles
                elif uu < u_ad0:
                    gi = uu - na
                    blk = gi // self.m_gu
                    m_tile = gi - blk * self.m_gu
                    expert = blk_expert[blk]
                    mask = blk_mask[blk]
                    tokl = rtok[blk * self.NT + lane // (32 // self.NT)]
                    row_tile = expert * self.m_gu * 2 + m_tile
                    row_tile1 = row_tile + self.m_gu
                    nlt = 2 * self.popc(mask)
                    total = self.k_gu + (nlt + LI - 1) // LI
                    gA = cute.local_tile(
                        ta_gu,
                        cute.slice_(self.tiler16, (None, 0, None)),
                        (row_tile, None, 0),
                    )
                    gA1 = cute.local_tile(
                        ta_gu,
                        cute.slice_(self.tiler16, (None, 0, None)),
                        (row_tile1, None, 0),
                    )
                    tAsA, tAgA = cpasync.tma_partition(
                        tma_a_gu,
                        0,
                        one,
                        cute.group_modes(sA16, 0, 3),
                        cute.group_modes(thr.partition_A(gA), 0, 3),
                    )
                    _, tAgA1 = cpasync.tma_partition(
                        tma_a_gu,
                        0,
                        one,
                        cute.group_modes(sA16, 0, 3),
                        cute.group_modes(thr.partition_A(gA1), 0, 3),
                    )
                    bm_tile = expert * self.m_gu + m_tile
                    bm_tile1 = bm_tile + self.E * self.m_gu
                    gBM = cute.local_tile(
                        tbm_gu,
                        cute.slice_(self.tilerL, (None, 0, None)),
                        (bm_tile, None, 0),
                    )
                    gBM1 = cute.local_tile(
                        tbm_gu,
                        cute.slice_(self.tilerL, (None, 0, None)),
                        (bm_tile1, None, 0),
                    )
                    tAsBM, tAgBM = cpasync.tma_partition(
                        tma_bm_gu,
                        0,
                        one,
                        cute.group_modes(sAL, 0, 3),
                        cute.group_modes(thr.partition_A(gBM), 0, 3),
                    )
                    _, tAgBM1 = cpasync.tma_partition(
                        tma_bm_gu,
                        0,
                        one,
                        cute.group_modes(sAL, 0, 3),
                        cute.group_modes(thr.partition_A(gBM1), 0, 3),
                    )
                    j = cutlass.Int32(0)
                    for i in cutlass.range(total, unroll=1):
                        s = c % S
                        if c >= S:
                            cute.arch.mbarrier_wait(empty + s, (c // S - 1) % 2)
                        if i < self.k_gu:
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(
                                    full + s, 2 * self.w_bytes
                                )
                            cute.copy(
                                tma_a_gu,
                                tAgA[(None, i)],
                                tAsA[(None, s * 2)],
                                tma_bar_ptr=full + s,
                            )
                            cute.copy(
                                tma_a_gu,
                                tAgA1[(None, i)],
                                tAsA[(None, s * 2 + 1)],
                                tma_bar_ptr=full + s,
                            )
                            self.gather_x(x_src, tokl, lane, sb_u32, s * self.AP, i)
                            cp_async_arrive_noinc(cutlass.Int32((full + s).toint()))
                        else:
                            t0 = (i - self.k_gu) * LI
                            nin = cutlass.min(nlt - t0, LI)
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(
                                    full + s, nin * self.bm_bytes
                                )
                            cute.arch.mbarrier_arrive(full + s)
                            for pp in cutlass.range_constexpr(LI):
                                if pp < nin:
                                    if cutlass.const_expr(pp % 2 == 0):
                                        while ((mask >> j) & 1) == 0:
                                            j = j + 1
                                        cute.copy(
                                            tma_bm_gu,
                                            tAgBM[(None, j)],
                                            tAsBM[(None, s * LI + pp)],
                                            tma_bar_ptr=full + s,
                                        )
                                    else:
                                        cute.copy(
                                            tma_bm_gu,
                                            tAgBM1[(None, j)],
                                            tAsBM[(None, s * LI + pp)],
                                            tma_bar_ptr=full + s,
                                        )
                                        j = j + 1
                        c = c + 1
                elif uu < u_dn0:
                    self.produce_ad(
                        uu - u_ad0,
                        ad_blk,
                        ad_s,
                        blk_expert,
                        tma_ad,
                        tad,
                        quarter_l,
                        tma_b_dn,
                        tb_dn,
                        thr,
                        sB16,
                        st,
                        full,
                        empty,
                        c,
                        gucnt,
                        lane,
                    )
                    c = c + self.ad_ktiles
                else:
                    di = uu - u_dn0
                    blk = di // self.m_dn
                    m_tile = di - blk * self.m_dn
                    expert = blk_expert[blk]
                    mask = blk_mask[blk]
                    row_tile = expert * self.m_dn * 2 + 2 * m_tile
                    row_tile1 = row_tile + 1
                    nlt = 2 * self.popc(mask)
                    total = self.k_dn + (nlt + LI - 1) // LI
                    gA = cute.local_tile(
                        ta_dn,
                        cute.slice_(self.tiler16, (None, 0, None)),
                        (row_tile, None, 0),
                    )
                    gA1 = cute.local_tile(
                        ta_dn,
                        cute.slice_(self.tiler16, (None, 0, None)),
                        (row_tile1, None, 0),
                    )
                    tAsA, tAgA = cpasync.tma_partition(
                        tma_a_dn,
                        0,
                        one,
                        cute.group_modes(sA16, 0, 3),
                        cute.group_modes(thr.partition_A(gA), 0, 3),
                    )
                    _, tAgA1 = cpasync.tma_partition(
                        tma_a_dn,
                        0,
                        one,
                        cute.group_modes(sA16, 0, 3),
                        cute.group_modes(thr.partition_A(gA1), 0, 3),
                    )
                    gB = cute.local_tile(
                        tb_dn,
                        cute.slice_(self.tiler16, (0, None, None)),
                        (blk, None, 0),
                    )
                    tBsB, tBgB = cpasync.tma_partition(
                        tma_b_dn,
                        0,
                        one,
                        cute.group_modes(sB16, 0, 3),
                        cute.group_modes(thr.partition_B(gB), 0, 3),
                    )
                    gBM = cute.local_tile(
                        tbm_dn,
                        cute.slice_(self.tilerL, (None, 0, None)),
                        (row_tile, None, 0),
                    )
                    gBM1 = cute.local_tile(
                        tbm_dn,
                        cute.slice_(self.tilerL, (None, 0, None)),
                        (row_tile1, None, 0),
                    )
                    tAsBM, tAgBM = cpasync.tma_partition(
                        tma_bm_dn,
                        0,
                        one,
                        cute.group_modes(sAL, 0, 3),
                        cute.group_modes(thr.partition_A(gBM), 0, 3),
                    )
                    _, tAgBM1 = cpasync.tma_partition(
                        tma_bm_dn,
                        0,
                        one,
                        cute.group_modes(sAL, 0, 3),
                        cute.group_modes(thr.partition_A(gBM1), 0, 3),
                    )
                    if lane == 0:
                        wait_count(gucnt.iterator + blk, cutlass.Int32(self.m_gu))
                    cute.arch.sync_warp()
                    j = cutlass.Int32(0)
                    for i in cutlass.range(total, unroll=1):
                        s = c % S
                        if c >= S:
                            cute.arch.mbarrier_wait(empty + s, (c // S - 1) % 2)
                        if i < self.k_dn:
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(
                                    full + s,
                                    2 * self.w_bytes + self.x_dn_bytes,
                                )
                            cute.arch.mbarrier_arrive(full + s)
                            cute.copy(
                                tma_a_dn,
                                tAgA[(None, i)],
                                tAsA[(None, s * 2)],
                                tma_bar_ptr=full + s,
                            )
                            cute.copy(
                                tma_a_dn,
                                tAgA1[(None, i)],
                                tAsA[(None, s * 2 + 1)],
                                tma_bar_ptr=full + s,
                            )
                            cute.copy(
                                tma_b_dn,
                                tBgB[(None, i)],
                                tBsB[(None, s * self.AP)],
                                tma_bar_ptr=full + s,
                            )
                        else:
                            t0 = (i - self.k_dn) * LI
                            nin = cutlass.min(nlt - t0, LI)
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(
                                    full + s, nin * self.bm_bytes
                                )
                            cute.arch.mbarrier_arrive(full + s)
                            for pp in cutlass.range_constexpr(LI):
                                if pp < nin:
                                    if cutlass.const_expr(pp % 2 == 0):
                                        while ((mask >> j) & 1) == 0:
                                            j = j + 1
                                        cute.copy(
                                            tma_bm_dn,
                                            tAgBM[(None, j)],
                                            tAsBM[(None, s * LI + pp)],
                                            tma_bar_ptr=full + s,
                                        )
                                    else:
                                        cute.copy(
                                            tma_bm_dn,
                                            tAgBM1[(None, j)],
                                            tAsBM[(None, s * LI + pp)],
                                            tma_bar_ptr=full + s,
                                        )
                                        j = j + 1
                        c = c + 1
                cur = nxt
        elif warp == 1:
            self.mma_warp(
                mma16,
                sA16,
                sB16,
                sAL,
                sZd,
                acc_ptr,
                acc16_fake,
                full,
                empty,
                zready,
                zfree,
                acc_full,
                acc_empty,
                blk_mask,
                n_units,
                na,
                u_ad0,
                u_dn0,
                uq,
                uq_full,
                uq_empty,
            )
        elif warp >= 4:
            cblk0 = cutlass.Int32(-1)
            cblk1 = cutlass.Int32(-1)
            cute.arch.mbarrier_wait(uq_full, 0)
            uu = uq[0]
            if uu < n_units:
                cblk0, cblk1 = self.stage_z(
                    st,
                    z_gu,
                    zd_f32,
                    rslot,
                    tslot,
                    uu,
                    zfree,
                    zready,
                    cutlass.Int32(0),
                    et,
                    na,
                    u_ad0,
                    u_dn0,
                    npairs,
                    zcnt,
                    nquads,
                    zdcnt,
                    cblk0,
                    cblk1,
                )
            it = cutlass.Int32(0)
            while uu < n_units:
                zb = it % 2
                q1 = (it + 1) % QD
                cute.arch.mbarrier_wait(uq_full + q1, ((it + 1) // QD) % 2)
                un = uq[q1]
                if uu < na:
                    cute.arch.mbarrier_wait(acc_full + zb, (it // 2) % 2)
                    tAcc = cute.make_tensor(
                        acc_ptr + zb * 2 * self.NT, acc16_fake.layout
                    )
                    self.epilogue_a(
                        tAcc, z_gu, rslot, a_blk, a_s, zcnt, uu, et, acc_empty + zb
                    )
                    if un < n_units:
                        cblk0, cblk1 = self.stage_z(
                            st,
                            z_gu,
                            zd_f32,
                            rslot,
                            tslot,
                            un,
                            zfree,
                            zready,
                            it + 1,
                            et,
                            na,
                            u_ad0,
                            u_dn0,
                            npairs,
                            zcnt,
                            nquads,
                            zdcnt,
                            cblk0,
                            cblk1,
                        )
                elif uu < u_ad0:
                    gi = uu - na
                    blk = gi // self.m_gu
                    m_tile = gi - blk * self.m_gu
                    if un < u_ad0:
                        cblk0, cblk1 = self.stage_z(
                            st,
                            z_gu,
                            zd_f32,
                            rslot,
                            tslot,
                            un,
                            zfree,
                            zready,
                            it + 1,
                            et,
                            na,
                            u_ad0,
                            u_dn0,
                            npairs,
                            zcnt,
                            nquads,
                            zdcnt,
                            cblk0,
                            cblk1,
                        )
                    cute.arch.mbarrier_wait(acc_full + zb, (it // 2) % 2)
                    tAcc0 = cute.make_tensor(
                        acc_ptr + zb * 2 * self.NT, acc16_fake.layout
                    )
                    self.epilogue_gu(
                        st,
                        tAcc0,
                        aq,
                        rtok,
                        blk,
                        m_tile,
                        et,
                        acc_empty + zb,
                        gucnt,
                    )
                    if (un >= u_ad0) & (un < n_units):
                        cblk0, cblk1 = self.stage_z(
                            st,
                            z_gu,
                            zd_f32,
                            rslot,
                            tslot,
                            un,
                            zfree,
                            zready,
                            it + 1,
                            et,
                            na,
                            u_ad0,
                            u_dn0,
                            npairs,
                            zcnt,
                            nquads,
                            zdcnt,
                            cblk0,
                            cblk1,
                        )
                elif uu < u_dn0:
                    cute.arch.mbarrier_wait(acc_full + zb, (it // 2) % 2)
                    tAcc = cute.make_tensor(
                        acc_ptr + zb * 2 * self.NT, acc16_fake.layout
                    )
                    self.epilogue_ad(
                        tAcc,
                        zd_f32,
                        rslot,
                        ad_blk,
                        ad_s,
                        zdcnt,
                        uu - u_ad0,
                        et,
                        acc_empty + zb,
                    )
                    if un < n_units:
                        cblk0, cblk1 = self.stage_z(
                            st,
                            z_gu,
                            zd_f32,
                            rslot,
                            tslot,
                            un,
                            zfree,
                            zready,
                            it + 1,
                            et,
                            na,
                            u_ad0,
                            u_dn0,
                            npairs,
                            zcnt,
                            nquads,
                            zdcnt,
                            cblk0,
                            cblk1,
                        )
                else:
                    di = uu - u_dn0
                    blk = di // self.m_dn
                    m_tile = di - blk * self.m_dn
                    if un < n_units:
                        cblk0, cblk1 = self.stage_z(
                            st,
                            z_gu,
                            zd_f32,
                            rslot,
                            tslot,
                            un,
                            zfree,
                            zready,
                            it + 1,
                            et,
                            na,
                            u_ad0,
                            u_dn0,
                            npairs,
                            zcnt,
                            nquads,
                            zdcnt,
                            cblk0,
                            cblk1,
                        )
                    cute.arch.mbarrier_wait(acc_full + zb, (it // 2) % 2)
                    tAcc0 = cute.make_tensor(
                        acc_ptr + zb * 2 * self.NT, acc16_fake.layout
                    )
                    self.epilogue_dn(
                        st, tAcc0, out, rtok, blk, m_tile, et, acc_empty + zb
                    )
                if et == 0:
                    cute.arch.mbarrier_arrive(uq_empty + it % QD)
                it = it + 1
                uu = un
        cute.arch.barrier()
        if warp == 1:
            cute.arch.relinquish_tmem_alloc_permit()
            cute.arch.dealloc_tmem(acc_ptr, self.tmem_cols)
        if tidx == 0:
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def popc(self, x):
        return cutlass.Int32(
            _asm(
                ir.IntegerType.get_signless(32),
                [x.ir_value()],
                "popc.b32 $0,$1;",
                "=r,r",
            )
        )

    @cute.jit
    def gather_x(self, xsrc, tokl, lane, sb_u32, tile, kstep):
        lpr = 32 // self.NT
        cpl = 8 // lpr
        n = lane // lpr
        ok = tokl >= 0
        row = cutlass.max(tokl, 0)
        src0 = xsrc.iterator.toint() + (cutlass.Int64(row) * self.H + kstep * 64) * 2
        dst0 = sb_u32 + tile * (self.NT * 128) + n * 128
        nbytes = cutlass.Int32(16)
        if not ok:
            nbytes = cutlass.Int32(0)
        for q in cutlass.range_constexpr(cpl):
            cc = (lane % lpr) * cpl + q
            cp_async16(dst0 + ((cc ^ (n % 8)) << 4), src0 + cc * 16, nbytes)

    @cute.jit
    def produce_a(
        self,
        aid,
        a_blk,
        a_s,
        blk_expert,
        tma_ah,
        tah,
        half_l,
        st,
        full,
        empty,
        c0,
        x_src,
        rtok,
        lane,
        sb_u32,
    ):
        S = self.stages
        bf = cutlass.BFloat16
        blk = a_blk[aid]
        s0 = a_s[2 * aid]
        s1 = a_s[2 * aid + 1]
        ea = (
            blk_expert[blk]
            if cutlass.const_expr(self.a_experts > 1)
            else cutlass.Int32(0)
        )
        r0 = s0 * self.a_experts + ea
        r1 = cutlass.max(s1, 0) * self.a_experts + ea
        one = cute.make_layout(1)
        g0 = cute.local_tile(tah, (64, 64), (r0, None))
        g1 = cute.local_tile(tah, (64, 64), (r1, None))
        nbytes = cutlass.Int32(self.ah_bytes)
        if s1 >= 0:
            nbytes = nbytes + self.ah_bytes
        tokl = rtok[blk * self.NT + lane // (32 // self.NT)]
        for kt in cutlass.range(self.a_ktiles, unroll=1):
            c = c0 + kt
            s = c % S
            if c >= S:
                cute.arch.mbarrier_wait(empty + s, (c // S - 1) % 2)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(full + s, nbytes * self.AP)
            for q in cutlass.range_constexpr(self.AP):
                ks_ = kt * self.AP + q
                base_q = st.sA.data_ptr() + s * self.w_tile + q * 2 * self.ah_bytes
                sA0 = cute.make_tensor(
                    cute.recast_ptr(base_q, swizzle_=half_l.inner, dtype=bf),
                    half_l.outer,
                )
                tAs0, tAg0 = cpasync.tma_partition(
                    tma_ah,
                    0,
                    one,
                    cute.group_modes(sA0, 0, 2),
                    cute.group_modes(g0, 0, 2),
                )
                cute.copy(tma_ah, tAg0[(None, ks_)], tAs0, tma_bar_ptr=full + s)
                if s1 >= 0:
                    sA1 = cute.make_tensor(
                        cute.recast_ptr(
                            base_q + self.ah_bytes, swizzle_=half_l.inner, dtype=bf
                        ),
                        half_l.outer,
                    )
                    tAs1, tAg1 = cpasync.tma_partition(
                        tma_ah,
                        0,
                        one,
                        cute.group_modes(sA1, 0, 2),
                        cute.group_modes(g1, 0, 2),
                    )
                    cute.copy(tma_ah, tAg1[(None, ks_)], tAs1, tma_bar_ptr=full + s)
                self.gather_x(x_src, tokl, lane, sb_u32, s * self.AP + q, ks_)
            cp_async_arrive_noinc(cutlass.Int32((full + s).toint()))

    @cute.jit
    def produce_ad(
        self,
        adid,
        ad_blk,
        ad_s,
        blk_expert,
        tma_ad,
        tad,
        quarter_l,
        tma_b_dn,
        tb_dn,
        thr,
        sB16,
        st,
        full,
        empty,
        c0,
        gucnt,
        lane,
    ):
        """4-slot packed Tensor-Core down-LoRA A shrink producer (100% TMA on a_dn & aq)."""
        S = self.stages
        bf = cutlass.BFloat16
        blk = ad_blk[adid]
        ea = blk_expert[blk]
        s0 = ad_s[4 * adid]
        s1 = ad_s[4 * adid + 1]
        s2 = ad_s[4 * adid + 2]
        s3 = ad_s[4 * adid + 3]
        r0 = s0 * self.E + ea
        r1 = cutlass.max(s1, 0) * self.E + ea
        r2 = cutlass.max(s2, 0) * self.E + ea
        r3 = cutlass.max(s3, 0) * self.E + ea
        one = cute.make_layout(1)
        g0 = cute.local_tile(tad, (32, 64), (r0, None))
        g1 = cute.local_tile(tad, (32, 64), (r1, None))
        g2 = cute.local_tile(tad, (32, 64), (r2, None))
        g3 = cute.local_tile(tad, (32, 64), (r3, None))
        gB = cute.local_tile(
            tb_dn, cute.slice_(self.tiler16, (0, None, None)), (blk, None, 0)
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_b_dn,
            0,
            one,
            cute.group_modes(sB16, 0, 3),
            cute.group_modes(thr.partition_B(gB), 0, 3),
        )
        nbytes = cutlass.Int32(self.aq_bytes + self.x_dn_bytes)
        if s1 >= 0:
            nbytes = nbytes + self.aq_bytes
        if s2 >= 0:
            nbytes = nbytes + self.aq_bytes
        if s3 >= 0:
            nbytes = nbytes + self.aq_bytes
        if lane == 0:
            wait_count(gucnt.iterator + blk, cutlass.Int32(self.m_gu))
        cute.arch.sync_warp()
        for kt in cutlass.range(self.ad_ktiles, unroll=1):
            c = c0 + kt
            s = c % S
            if c >= S:
                cute.arch.mbarrier_wait(empty + s, (c // S - 1) % 2)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(full + s, nbytes * self.AP)
            cute.arch.mbarrier_arrive(full + s)
            for q in cutlass.range_constexpr(self.AP):
                ks_ = kt * self.AP + q
                base_q = st.sA.data_ptr() + s * self.w_tile + q * 4 * self.aq_bytes
                sA0 = cute.make_tensor(
                    cute.recast_ptr(base_q, swizzle_=quarter_l.inner, dtype=bf),
                    quarter_l.outer,
                )
                tAs0, tAg0 = cpasync.tma_partition(
                    tma_ad,
                    0,
                    one,
                    cute.group_modes(sA0, 0, 2),
                    cute.group_modes(g0, 0, 2),
                )
                cute.copy(tma_ad, tAg0[(None, ks_)], tAs0, tma_bar_ptr=full + s)
                if s1 >= 0:
                    sA1 = cute.make_tensor(
                        cute.recast_ptr(
                            base_q + self.aq_bytes, swizzle_=quarter_l.inner, dtype=bf
                        ),
                        quarter_l.outer,
                    )
                    tAs1, tAg1 = cpasync.tma_partition(
                        tma_ad,
                        0,
                        one,
                        cute.group_modes(sA1, 0, 2),
                        cute.group_modes(g1, 0, 2),
                    )
                    cute.copy(tma_ad, tAg1[(None, ks_)], tAs1, tma_bar_ptr=full + s)
                if s2 >= 0:
                    sA2 = cute.make_tensor(
                        cute.recast_ptr(
                            base_q + 2 * self.aq_bytes,
                            swizzle_=quarter_l.inner,
                            dtype=bf,
                        ),
                        quarter_l.outer,
                    )
                    tAs2, tAg2 = cpasync.tma_partition(
                        tma_ad,
                        0,
                        one,
                        cute.group_modes(sA2, 0, 2),
                        cute.group_modes(g2, 0, 2),
                    )
                    cute.copy(tma_ad, tAg2[(None, ks_)], tAs2, tma_bar_ptr=full + s)
                if s3 >= 0:
                    sA3 = cute.make_tensor(
                        cute.recast_ptr(
                            base_q + 3 * self.aq_bytes,
                            swizzle_=quarter_l.inner,
                            dtype=bf,
                        ),
                        quarter_l.outer,
                    )
                    tAs3, tAg3 = cpasync.tma_partition(
                        tma_ad,
                        0,
                        one,
                        cute.group_modes(sA3, 0, 2),
                        cute.group_modes(g3, 0, 2),
                    )
                    cute.copy(tma_ad, tAg3[(None, ks_)], tAs3, tma_bar_ptr=full + s)
                cute.copy(
                    tma_b_dn,
                    tBgB[(None, ks_)],
                    tBsB[(None, s * self.AP + q)],
                    tma_bar_ptr=full + s,
                )

    @cute.jit
    def mma_warp(
        self,
        mma16,
        sA16,
        sB16,
        sAL,
        sZd,
        acc_ptr,
        acc16_fake,
        full,
        empty,
        zready,
        zfree,
        acc_full,
        acc_empty,
        blk_mask,
        n_units,
        na,
        u_ad0,
        u_dn0,
        uq,
        uq_full,
        uq_empty,
    ):
        S = self.stages
        LI = self.LI
        thr = mma16.get_slice(0)
        tCrA = thr.make_fragment_A(sA16)
        tCrB = thr.make_fragment_B(sB16)
        tCrBL = thr.make_fragment_A(sAL)
        tCrZd = thr.make_fragment_B(sZd)
        nkb = cute.size(tCrA, mode=[2])
        nkbL = cute.size(tCrBL, mode=[2])
        c = cutlass.Int32(0)
        it = cutlass.Int32(0)
        cute.arch.mbarrier_wait(uq_full, 0)
        uu = uq[0]
        while uu < n_units:
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(uq_empty + it % QD)
            ab = it % 2
            if it >= 2:
                cute.arch.mbarrier_wait(acc_empty + ab, (it // 2 - 1) % 2)
            tAcc0 = cute.make_tensor(acc_ptr + ab * 2 * self.NT, acc16_fake.layout)
            tAcc1 = cute.make_tensor(
                acc_ptr + ab * 2 * self.NT + self.NT, acc16_fake.layout
            )
            mask = cutlass.Int32(0)
            nbase = cutlass.Int32(self.a_ktiles)
            is_a = cutlass.Int32(1)
            is_gu = cutlass.Int32(0)
            if uu >= na:
                if uu < u_ad0:
                    blk = (uu - na) // self.m_gu
                    mask = blk_mask[blk]
                    nbase = cutlass.Int32(self.k_gu)
                    is_a = cutlass.Int32(0)
                    is_gu = cutlass.Int32(1)
                elif uu < u_dn0:
                    nbase = cutlass.Int32(self.ad_ktiles)
                else:
                    blk = (uu - u_dn0) // self.m_dn
                    mask = blk_mask[blk]
                    nbase = cutlass.Int32(self.k_dn)
                    is_a = cutlass.Int32(0)
            nlt = 2 * self.popc(mask)
            total = nbase + (nlt + LI - 1) // LI
            j = cutlass.Int32(0)
            z_bank = ab * (self.zbuf // self.ztile)
            for kt in cutlass.range(total, unroll=1):
                s = c % S
                cute.arch.mbarrier_wait(full + s, (c // S) % 2)
                if (uu < u_ad0) & (kt < nbase):
                    fence_proxy_async()
                if is_a != 0:
                    for q in cutlass.range_constexpr(self.AP):
                        for kb_i in cutlass.range_constexpr(nkb):
                            mma16.set(
                                tcgen05.Field.ACCUMULATE,
                                (kt != 0) | (q != 0) | (kb_i != 0),
                            )
                            cute.gemm(
                                mma16,
                                tAcc0,
                                tCrA[(None, None, kb_i, s * 2 + q)],
                                tCrB[(None, None, kb_i, s * self.AP + q)],
                                tAcc0,
                            )
                elif kt < nbase:
                    for kb_i in cutlass.range_constexpr(nkb):
                        mma16.set(tcgen05.Field.ACCUMULATE, (kt != 0) | (kb_i != 0))
                        cute.gemm(
                            mma16,
                            tAcc0,
                            tCrA[(None, None, kb_i, s * 2)],
                            tCrB[(None, None, kb_i, s * self.AP)],
                            tAcc0,
                        )
                    for kb_i in cutlass.range_constexpr(nkb):
                        mma16.set(tcgen05.Field.ACCUMULATE, (kt != 0) | (kb_i != 0))
                        cute.gemm(
                            mma16,
                            tAcc1,
                            tCrA[(None, None, kb_i, s * 2 + 1)],
                            tCrB[(None, None, kb_i, s * self.AP)],
                            tAcc1,
                        )
                else:
                    if kt == nbase:
                        cute.arch.mbarrier_wait(zready + ab, (it // 2) % 2)
                    mma16.set(tcgen05.Field.ACCUMULATE, True)
                    t0 = (kt - nbase) * LI
                    nin = cutlass.min(nlt - t0, LI)
                    for pp in cutlass.range_constexpr(LI):
                        if pp < nin:
                            if cutlass.const_expr(pp % 2 == 0):
                                while ((mask >> j) & 1) == 0:
                                    j = j + 1
                                zi = z_bank + j
                                for kb_i in cutlass.range_constexpr(nkbL):
                                    cute.gemm(
                                        mma16,
                                        tAcc0,
                                        tCrBL[(None, None, kb_i, s * LI + pp)],
                                        tCrZd[(None, None, kb_i, zi)],
                                        tAcc0,
                                    )
                            else:
                                zi1 = z_bank + is_gu * self.n_slots + j
                                for kb_i in cutlass.range_constexpr(nkbL):
                                    cute.gemm(
                                        mma16,
                                        tAcc1,
                                        tCrBL[(None, None, kb_i, s * LI + pp)],
                                        tCrZd[(None, None, kb_i, zi1)],
                                        tAcc1,
                                    )
                                j = j + 1
                with cute.arch.elect_one():
                    tcgen05.commit(empty + s)
                c = c + 1
            if total == nbase:
                cute.arch.mbarrier_wait(zready + ab, (it // 2) % 2)
            with cute.arch.elect_one():
                tcgen05.commit(acc_full + ab)
                tcgen05.commit(zfree + ab)
            it = it + 1
            cute.arch.mbarrier_wait(uq_full + it % QD, (it // QD) % 2)
            uu = uq[it % QD]

    @cute.jit
    def stage_z(
        self,
        st,
        z_gu,
        zd_f32,
        rslot,
        tslot,
        uu,
        zfree,
        zready,
        it,
        et,
        na,
        u_ad0,
        u_dn0,
        npairs,
        zcnt,
        nquads,
        zdcnt,
        cblk0,
        cblk1,
    ):
        zb = it % 2
        if it >= 2:
            cute.arch.mbarrier_wait(zfree + zb, (it // 2 - 1) % 2)
        if (uu >= na) & (uu < u_ad0):
            blk = (uu - na) // self.m_gu
            if et == 0:
                wait_count(zcnt.iterator + blk, npairs[blk])
            named_barrier(2, 128)
            self.build_zblk_gu(st, z_gu, rslot, tslot, blk, zb, et)
            if zb == 0:
                cblk0 = cutlass.Int32(-1)
            else:
                cblk1 = cutlass.Int32(-1)
        elif uu >= u_dn0:
            blk = (uu - u_dn0) // self.m_dn
            cur_c = cblk0 if zb == 0 else cblk1
            if cur_c != blk:
                if et == 0:
                    wait_count(zdcnt.iterator + blk, nquads[blk])
                named_barrier(2, 128)
                self.build_zblk_dn(st, zd_f32, rslot, tslot, blk, zb, et)
                if zb == 0:
                    cblk0 = blk
                else:
                    cblk1 = blk
            else:
                named_barrier(2, 128)
        if et == 0:
            cute.arch.mbarrier_arrive(zready + zb)
        return cblk0, cblk1

    @cute.jit
    def build_zblk_gu(self, st, z_gu, rslot, tslot, blk, zb, et):
        base = cutlass.Int32(st.sZd.data_ptr().toint()) + zb * self.zbuf
        zero = cutlass.Int32(0)
        words16 = self.zbytes_gu // 16
        for i in cutlass.range_constexpr((words16 + 127) // 128):
            wd = et + i * 128
            if wd < words16:
                st_shared_v4(base + wd * 16, [zero, zero, zero, zero])
        if et < self.NT:
            v = rslot[blk * self.NT + et]
            if (v < 0) | (v >= self.n_slots):
                v = cutlass.Int32(-1)
            tslot[et] = v
        named_barrier(2, 128)
        G = 4
        tile = self.ztile
        rowb = 64
        for hz in cutlass.range_constexpr(2):
            if et < self.NT * G:
                n = et // G
                g = et % G
                sl = tslot[n]
                if sl >= 0:
                    row = blk * self.NT + n
                    ptr = z_gu.iterator + cute.crd2idx(
                        (row, 0, hz * 32 + g * 8), z_gu.layout
                    )
                    lo = load_cg4(ptr)
                    hi = load_cg4(ptr + 4)
                    words = [
                        pack_bf16x2(lo[0], lo[1]),
                        pack_bf16x2(lo[2], lo[3]),
                        pack_bf16x2(hi[0], hi[1]),
                        pack_bf16x2(hi[2], hi[3]),
                    ]
                    st_shared_v4(
                        base
                        + (hz * self.n_slots + sl) * tile
                        + n * rowb
                        + ((g ^ ((n >> 1) & 3)) << 4),
                        words,
                    )
        fence_proxy_async()
        named_barrier(2, 128)

    @cute.jit
    def build_zblk_dn(self, st, zd_f32, rslot, tslot, blk, zb, et):
        """FP32 vectorized load_cg4 Zblk builder for down-LoRA."""
        base = cutlass.Int32(st.sZd.data_ptr().toint()) + zb * self.zbuf
        zero = cutlass.Int32(0)
        words16 = self.zbytes_dn // 16
        for i in cutlass.range_constexpr((words16 + 127) // 128):
            wd = et + i * 128
            if wd < words16:
                st_shared_v4(base + wd * 16, [zero, zero, zero, zero])
        if et < self.NT:
            v = rslot[blk * self.NT + et]
            if (v < 0) | (v >= self.n_slots):
                v = cutlass.Int32(-1)
            tslot[et] = v
        named_barrier(2, 128)
        G = 4
        tile = self.ztile
        rowb = 64
        if et < self.NT * G:
            n = et // G
            g = et % G
            sl = tslot[n]
            if sl >= 0:
                row = blk * self.NT + n
                ptr = zd_f32.iterator + cute.crd2idx((row, 0, g * 8), zd_f32.layout)
                lo = load_cg4(ptr)
                hi = load_cg4(ptr + 4)
                words = [
                    pack_bf16x2(lo[0], lo[1]),
                    pack_bf16x2(lo[2], lo[3]),
                    pack_bf16x2(hi[0], hi[1]),
                    pack_bf16x2(hi[2], hi[3]),
                ]
                st_shared_v4(
                    base + sl * tile + n * rowb + ((g ^ ((n >> 1) & 3)) << 4),
                    words,
                )
        fence_proxy_async()
        named_barrier(2, 128)

    @cute.jit
    def epilogue_a(self, tAcc, z_gu, rslot, a_blk, a_s, zcnt, aid, et, acc_empty):
        epi = (128, self.NT)
        t2r_atom = sm100_utils.get_tmem_load_op(
            (128, self.NT, 64),
            utils.LayoutEnum.ROW_MAJOR,
            cutlass.Float32,
            cutlass.Float32,
            epi,
            False,
        )
        t2r = tcgen05.make_tmem_copy(
            t2r_atom,
            cute.flat_divide(tAcc[((None, None), 0, 0)], epi)[(None, None, 0, 0)],
        )
        thr_t2r = t2r.get_slice(et)
        src = thr_t2r.partition_S(cute.flat_divide(tAcc[((None, None), 0, 0)], epi))
        coords = thr_t2r.partition_D(
            cute.flat_divide(cute.make_identity_tensor((128, self.NT)), epi)
        )
        cd = coords[(None, None, None, 0, 0)]
        r = cute.make_rmem_tensor(cd.shape, cutlass.Float32)
        cute.copy(t2r, src[(None, None, None, 0, 0)], r)
        cute.arch.fence_view_async_tmem_load()
        named_barrier(4, 128)
        if et == 0:
            cute.arch.mbarrier_arrive(acc_empty)
        blk = a_blk[aid]
        for i in cutlass.range_constexpr(cute.size(r)):
            mm, t = cd[i]
            slot = a_s[2 * aid + mm // 64]
            row = blk * self.NT + t
            if (slot >= 0) & (rslot[row] == slot):
                z_gu[row, 0, mm % 64] = r[i]
        named_barrier(4, 128)
        if et == 0:
            _asm(None, [], "fence.acq_rel.gpu;", "~{memory}")
            atomic_add_acq_rel(zcnt.iterator + blk, cutlass.Int32(1))

    @cute.jit
    def epilogue_ad(
        self, tAcc, zd_f32, rslot, ad_blk, ad_s, zdcnt, adid, et, acc_empty
    ):
        epi = (128, self.NT)
        t2r_atom = sm100_utils.get_tmem_load_op(
            (128, self.NT, 64),
            utils.LayoutEnum.ROW_MAJOR,
            cutlass.Float32,
            cutlass.Float32,
            epi,
            False,
        )
        t2r = tcgen05.make_tmem_copy(
            t2r_atom,
            cute.flat_divide(tAcc[((None, None), 0, 0)], epi)[(None, None, 0, 0)],
        )
        thr_t2r = t2r.get_slice(et)
        src = thr_t2r.partition_S(cute.flat_divide(tAcc[((None, None), 0, 0)], epi))
        coords = thr_t2r.partition_D(
            cute.flat_divide(cute.make_identity_tensor((128, self.NT)), epi)
        )
        cd = coords[(None, None, None, 0, 0)]
        r = cute.make_rmem_tensor(cd.shape, cutlass.Float32)
        cute.copy(t2r, src[(None, None, None, 0, 0)], r)
        cute.arch.fence_view_async_tmem_load()
        named_barrier(4, 128)
        if et == 0:
            cute.arch.mbarrier_arrive(acc_empty)
        blk = ad_blk[adid]
        for i in cutlass.range_constexpr(cute.size(r)):
            mm, t = cd[i]
            slot = ad_s[4 * adid + mm // 32]
            row = blk * self.NT + t
            if (slot >= 0) & (rslot[row] == slot):
                zd_f32[row, 0, mm % 32] = r[i]
        named_barrier(4, 128)
        if et == 0:
            _asm(None, [], "fence.acq_rel.gpu;", "~{memory}")
            atomic_add_acq_rel(zdcnt.iterator + blk, cutlass.Int32(1))

    @cute.jit
    def epilogue_gu(self, st, tAcc0, aq, rtok, blk, m_tile, et, acc_empty, gucnt):
        """Vectorized SwiGLU -> BF16 aq."""
        f32 = cutlass.Float32
        bf = cutlass.BFloat16
        epi = (128, self.NT)
        t2r_atom = sm100_utils.get_tmem_load_op(
            (128, self.NT, 64),
            utils.LayoutEnum.ROW_MAJOR,
            f32,
            f32,
            epi,
            False,
        )
        t2r = tcgen05.make_tmem_copy(
            t2r_atom,
            cute.flat_divide(tAcc0[((None, None), 0, 0)], epi)[(None, None, 0, 0)],
        )
        thr_t2r = t2r.get_slice(et)
        src0 = thr_t2r.partition_S(cute.flat_divide(tAcc0[((None, None), 0, 0)], epi))
        tAcc1 = cute.make_tensor(tAcc0.iterator + self.NT, tAcc0.layout)
        src1 = thr_t2r.partition_S(cute.flat_divide(tAcc1[((None, None), 0, 0)], epi))
        coords = thr_t2r.partition_D(
            cute.flat_divide(cute.make_identity_tensor((128, self.NT)), epi)
        )
        cd = coords[(None, None, None, 0, 0)]
        r0 = cute.make_rmem_tensor(cd.shape, f32)
        r1 = cute.make_rmem_tensor(cd.shape, f32)
        cute.copy(t2r, src0[(None, None, None, 0, 0)], r0)
        cute.copy(t2r, src1[(None, None, None, 0, 0)], r1)
        cute.arch.fence_view_async_tmem_load()
        named_barrier(4, 128)
        if et == 0:
            cute.arch.mbarrier_arrive(acc_empty)

        sbase_u32 = cutlass.Int32(st.sEpi.data_ptr().toint())
        sout = cute.make_tensor(
            cute.recast_ptr(st.sEpi.data_ptr(), dtype=bf),
            cute.make_layout((self.NT, 128), stride=(136, 1)),
        )
        for i in cutlass.range_constexpr(cute.size(r0)):
            mm, t = cd[i]
            gv = r0[i]
            uv = r1[i]
            if cutlass.const_expr(self.clamp > 0.0):
                gv = cute.arch.fmin(gv, f32(self.clamp))
                uv = cute.arch.fmax(
                    cute.arch.fmin(uv, f32(self.clamp)), -f32(self.clamp)
                )
            sout[t, mm] = (
                gv
                * cute.arch.rcp_approx(f32(1.0) + cute.math.exp(-gv, fastmath=True))
                * uv
            ).to(bf)
        named_barrier(3, 128)
        tpr = 128 // self.NT
        t = et // tpr
        row = blk * self.NT + t
        if rtok[row] >= 0:
            cols_per_thr = 128 // tpr
            cg = (et % tpr) * cols_per_thr
            row_s = sbase_u32 + t * (136 * 2)
            dst_base = aq.iterator + cute.crd2idx((row, m_tile * 128 + cg), aq.layout)
            for v in cutlass.range_constexpr(cols_per_thr // 8):
                words = ld_shared_v4(row_s + (cg + v * 8) * 2)
                st_global_v4(dst_base + v * 8, words)
        named_barrier(3, 128)
        if et == 0:
            _asm(None, [], "fence.acq_rel.gpu;", "~{memory}")
            atomic_add_acq_rel(gucnt.iterator + blk, cutlass.Int32(1))

    @cute.jit
    def epilogue_dn(self, st, tAcc0, out, rtok, blk, m_tile, et, acc_empty):
        f32 = cutlass.Float32
        bf = cutlass.BFloat16
        epi = (128, self.NT)
        t2r_atom = sm100_utils.get_tmem_load_op(
            (128, self.NT, 64),
            utils.LayoutEnum.ROW_MAJOR,
            f32,
            f32,
            epi,
            False,
        )
        t2r = tcgen05.make_tmem_copy(
            t2r_atom,
            cute.flat_divide(tAcc0[((None, None), 0, 0)], epi)[(None, None, 0, 0)],
        )
        thr_t2r = t2r.get_slice(et)
        src0 = thr_t2r.partition_S(cute.flat_divide(tAcc0[((None, None), 0, 0)], epi))
        tAcc1 = cute.make_tensor(tAcc0.iterator + self.NT, tAcc0.layout)
        src1 = thr_t2r.partition_S(cute.flat_divide(tAcc1[((None, None), 0, 0)], epi))
        coords = thr_t2r.partition_D(
            cute.flat_divide(cute.make_identity_tensor((128, self.NT)), epi)
        )
        cd = coords[(None, None, None, 0, 0)]
        r0 = cute.make_rmem_tensor(cd.shape, f32)
        r1 = cute.make_rmem_tensor(cd.shape, f32)
        cute.copy(t2r, src0[(None, None, None, 0, 0)], r0)
        cute.copy(t2r, src1[(None, None, None, 0, 0)], r1)
        cute.arch.fence_view_async_tmem_load()
        named_barrier(4, 128)
        if et == 0:
            cute.arch.mbarrier_arrive(acc_empty)

        sbase_u32 = cutlass.Int32(st.sEpi.data_ptr().toint())
        sout = cute.make_tensor(
            cute.recast_ptr(st.sEpi.data_ptr(), dtype=bf),
            cute.make_layout((self.NT, 128), stride=(136, 1)),
        )
        tpr = 128 // self.NT
        t = et // tpr
        row = blk * self.NT + t
        cols_per_thr = 128 // tpr
        cg = (et % tpr) * cols_per_thr
        row_s = sbase_u32 + t * (136 * 2)
        for h in cutlass.range_constexpr(2):
            for i in cutlass.range_constexpr(cute.size(r0)):
                mm, tt = cd[i]
                sout[tt, mm] = (r0[i] if h == 0 else r1[i]).to(bf)
            named_barrier(3, 128)
            if rtok[row] >= 0:
                dst_base = out.iterator + cute.crd2idx(
                    (row, (2 * m_tile + h) * 128 + cg), out.layout
                )
                for v in cutlass.range_constexpr(cols_per_thr // 8):
                    words = ld_shared_v4(row_s + (cg + v * 8) * 2)
                    st_global_v4(dst_base + v * 8, words)
            named_barrier(3, 128)


def _t_max(T: int) -> int:
    for cap in (2, 16, 64, 128, 256, 512, 768):
        if T <= cap:
            return min(cap, MAX_TOKENS)
    return MAX_TOKENS


def _get_prep(T_max, K, E, H, I, SL, R, device, nt):
    key = (T_max, K, E, H, I, SL, R, nt, device)
    if key not in _PREPS:
        _PREPS[key] = PrepBF16(T_max, K, E, H, I, SL, R, device, nt=nt)
    return _PREPS[key]


def _get_kernel(E, I, H, MB, SL, EA, device, nt, clamp=0.0):
    key = (E, I, H, MB, SL, EA, BF16_GRID, nt, float(clamp), device)
    if key not in _KERNELS:
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        try:
            mg = MegaTExperts(
                E,
                I,
                H,
                MB,
                n_slots=SL,
                sms=sms,
                a_experts=EA,
                grid_cap=BF16_GRID,
                nt=nt,
                clamp=clamp,
            )
            _KERNELS[key] = dict(mega=mg, fn=None)
        except (ValueError, AssertionError):
            _KERNELS[key] = None
    return _KERNELS[key]


def _get_block_kernel(E, I, H, MB, SL, device, nt, split_i, dynamic, clamp=0.0):
    key = ("block", E, I, H, MB, SL, BF16_GRID, nt, split_i, dynamic, float(clamp), device)
    if key not in _KERNELS:
        from .texperts_block import MegaBlockExperts

        sms = torch.cuda.get_device_properties(device).multi_processor_count
        try:
            mg = MegaBlockExperts(
                E,
                I,
                H,
                MB,
                n_slots=SL,
                clamp=clamp,
                sms=sms,
                grid_cap=BF16_GRID,
                nt=nt,
                split_i=split_i,
                dynamic=dynamic,
                tma_reduce=True,
            )
            _KERNELS[key] = dict(mega=mg, fn=None)
        except (ValueError, AssertionError):
            _KERNELS[key] = None
    return _KERNELS[key]


class _MegaLayerState:
    """LoRA-B mirrors for one BF16 MoE layer (refreshed via sync_lora_weights)."""

    def __init__(self, E: int, I: int, H: int, b_gu: torch.Tensor, b_d: torch.Tensor):
        self.E, self.I, self.H = E, I, H
        self.b_gu = b_gu
        self.b_d = b_d
        self.SL = b_gu.shape[0]
        self._version = None
        dev = b_gu.device
        self.bm_pair = torch.zeros(
            2 * E * I, self.SL * 32, dtype=torch.bfloat16, device=dev
        )
        self.bm_d = torch.zeros(E * H, self.SL * 32, dtype=torch.bfloat16, device=dev)
        self.refresh()

    def _experts(self, t: torch.Tensor) -> torch.Tensor:
        return t.expand(t.shape[0], self.E, *t.shape[2:]) if t.shape[1] == 1 else t

    def refresh(self) -> None:
        E, I, SL = self.E, self.I, self.SL
        b_gu = self._experts(self.b_gu)
        b_d = self._experts(self.b_d)
        pair = self.bm_pair.view(2, E, I, SL, 32)
        dmir = self.bm_d.view(E, self.H, SL, 32)
        for e0 in range(0, E, 32):
            e1 = min(E, e0 + 32)
            src = b_gu[:, e0:e1].reshape(SL, e1 - e0, 2, I, 32).permute(2, 1, 3, 0, 4)
            pair[:, e0:e1] = src.reshape(2, e1 - e0, I, SL, 32)
            dmir[e0:e1] = b_d[:, e0:e1].permute(1, 2, 0, 3)


class MegaBf16DecodeRunner:
    """Blackwell BF16 decode accelerator attached to MoeLoraRunner (prefill uses lora_cutedsl)."""

    def __init__(
        self,
        base_layer,
        *,
        top_k: int,
        routed_scaling_factor: float,
        swiglu_limit: float | None = None,
    ):
        self.base_layer = base_layer
        w13 = base_layer.w13_weight
        self.E, i2, self.H = w13.shape
        self.I = i2 // 2
        self.K = int(top_k)
        self.rscale = float(routed_scaling_factor)
        self.clamp = 0.0 if swiglu_limit is None else float(swiglu_limit)
        self._state: _MegaLayerState | None = None

    @classmethod
    def maybe_build(
        cls,
        base_layer,
        *,
        family: str,
        physical_rank: int | None,
        top_k: int,
        routed_scaling_factor: float,
        is_gated: bool,
        activation_name: str,
        swiglu_limit: float | None = None,
    ):
        if not enabled() or family != "bf16" or physical_rank != 32:
            return None
        if not is_gated or activation_name != "silu":
            return None
        if swiglu_limit is not None and not (
            math.isfinite(float(swiglu_limit)) and float(swiglu_limit) > 0.0
        ):
            return None
        w13 = getattr(base_layer, "w13_weight", None)
        w2 = getattr(base_layer, "w2_weight", None)
        if (
            w13 is None
            or w2 is None
            or w13.dtype != torch.bfloat16
            or w2.dtype != torch.bfloat16
            or w13.dim() != 3
            or w2.dim() != 3
        ):
            return None
        major, _ = torch.cuda.get_device_capability(w13.device)
        if major != 10:
            return None
        E, i2, H = w13.shape
        I = i2 // 2
        if (
            H % 256 != 0
            or I % 128 != 0
            or E != getattr(base_layer, "num_local_experts", E)
        ):
            return None
        return cls(
            base_layer,
            top_k=top_k,
            routed_scaling_factor=routed_scaling_factor,
            swiglu_limit=swiglu_limit,
        )

    def run(self, dispatch_output, batch, alloc_out=None):
        """Return routed [T, H] BF16 output, or None to fall through to lora_cutedsl."""
        if batch.is_prefill or _deterministic_or_rl_active():
            return None
        x = dispatch_output.hidden_states
        T, H = x.shape
        if T == 0 or T > MAX_TOKENS or H != self.H or x.dtype != torch.bfloat16:
            return None
        w13a, w2a = self.base_layer.w13_weight, self.base_layer.w2_weight
        a_gu, b_gu = batch.gate_up_lora_a, batch.gate_up_lora_b
        a_dn, b_dn = batch.down_lora_a, batch.down_lora_b
        SL = a_gu.shape[0]
        if (
            SL > 8
            or a_gu.shape[2] != 64
            or a_dn.shape[1] != self.E
            or a_dn.shape[2] != 32
            or a_gu.dtype != torch.bfloat16
            or b_gu.dtype != torch.bfloat16
            or a_dn.dtype != torch.bfloat16
            or b_dn.dtype != torch.bfloat16
            or not (
                w13a.is_contiguous()
                and w2a.is_contiguous()
                and a_gu.is_contiguous()
                and a_dn.is_contiguous()
                and b_dn.is_contiguous()
            )
        ):
            return None

        dev = x.device
        st = self._state
        if st is None or st.b_gu is not b_gu or st.b_d is not b_dn:
            if torch.cuda.is_current_stream_capturing():
                return None
            st = _MegaLayerState(self.E, self.I, self.H, b_gu, b_dn)
            self._state = st
            _MIRRORED.add(st)

        EA = a_gu.shape[1]
        ED = b_dn.shape[1]
        use_block = (EA == 1) and (ED == 1) and (T >= MEGA_BLOCK_MIN_T) and (self.I <= 512)
        if use_block:
            nt = 8 if T <= 128 else (16 if T <= 256 else 32)
            split_i = 2 if (T <= 96 and self.I >= 256) else 1
            dynamic = True
            prep = _get_prep(_t_max(T), self.K, self.E, self.H, self.I, SL, 32, dev, nt)
            k = _get_block_kernel(
                self.E, self.I, self.H, prep.MB, SL, dev, nt, split_i, dynamic, self.clamp
            )
            if k is None or (k["fn"] is None and torch.cuda.is_current_stream_capturing()):
                return None
            slots = batch.token_lora_mapping[:T]
            if slots.dtype != torch.int32:
                slots = slots.to(torch.int32)
            if not x.is_contiguous():
                x = x.contiguous()
            topk = dispatch_output.topk_output
            out = alloc_out() if alloc_out is not None else torch.empty_like(x)
            z_acc_t = prep.z_acc[:T]
            from . import texperts_shared_outer as tso

            def _prep_block():
                prep.route_megablock(
                    topk.topk_ids, slots, topk.topk_weights, z_acc_t, out=out
                )

            z_gu_in = tso.launch_shared_a_gu_overlapped(
                x, a_gu.squeeze(1), slots, _prep_block
            )
            a_d = a_dn.reshape(SL * self.E * 32, self.I)
            refs = [
                w13a.reshape(-1, self.H).unsqueeze(-1),
                w2a.reshape(-1, self.I).unsqueeze(-1),
                st.bm_pair.unsqueeze(-1),
                x,
                a_d,
                z_gu_in,
                z_acc_t,
                out,
                prep.rslot,
                prep.rtok,
                prep.blk_expert,
                prep.mask_gu,
                prep.nblk,
                prep.gucnt,
                prep.rw,
            ]
            args = [from_dlpack(t, assumed_align=16) for t in refs]
            stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
            if k["fn"] is None:
                t0 = time.perf_counter()
                k["fn"] = cute.compile(k["mega"], *args, stream)
                logger.info(
                    "blackwell MoE LoRA: compiled %r in %.1fs",
                    k["mega"],
                    time.perf_counter() - t0,
                )
            k["fn"](*args, stream)
            add_buf = None
            pending = PENDING_SHARED_ADD[0]
            if pending is not None:
                s_buf, s_ev = pending
                if s_buf.shape == out.shape and s_buf.dtype == out.dtype:
                    if s_ev is not None:
                        torch.cuda.current_stream().wait_event(s_ev)
                    add_buf = s_buf
                    PENDING_SHARED_ADD[0] = None
            tso.apply_shared_bdn(
                out,
                z_acc_t.squeeze(1),
                b_dn.squeeze(1),
                slots,
                rscale=self.rscale,
                add_buf=add_buf,
            )
            return out

        nt = 8 if T <= 64 else 16
        prep = _get_prep(_t_max(T), self.K, self.E, self.H, self.I, SL, 32, dev, nt)
        k = _get_kernel(self.E, self.I, self.H, prep.MB, SL, EA, dev, nt, self.clamp)
        if k is None or (k["fn"] is None and torch.cuda.is_current_stream_capturing()):
            return None

        slots = batch.token_lora_mapping[:T]
        if slots.dtype != torch.int32:
            slots = slots.to(torch.int32)
        if not x.is_contiguous():
            x = x.contiguous()

        topk = dispatch_output.topk_output
        prep.route(topk.topk_ids, slots)

        a_d = a_dn.reshape(SL * self.E * 32, self.I)
        refs = [
            w13a.reshape(-1, self.H).unsqueeze(-1),
            w2a.reshape(-1, self.I).unsqueeze(-1),
            st.bm_pair.unsqueeze(-1),
            st.bm_d.unsqueeze(-1),
            x,
            a_gu.reshape(-1, self.H),
            a_d,
            prep.z_f32,
            prep.aq,
            prep.zd_f32,
            prep.y,
            prep.rslot,
            prep.rtok,
            prep.blk_expert,
            prep.mask_gu,
            prep.nblk,
            prep.a_blk,
            prep.a_s,
            prep.n_a,
            prep.npairs,
            prep.zcnt,
            prep.gucnt,
            prep.ad_blk,
            prep.ad_s,
            prep.n_ad,
            prep.nquads,
            prep.zdcnt,
        ]
        args = [from_dlpack(t, assumed_align=16) for t in refs]
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        if k["fn"] is None:
            t0 = time.perf_counter()
            k["fn"] = cute.compile(k["mega"], *args, stream)
            logger.info(
                "blackwell MoE LoRA: compiled %r in %.1fs",
                k["mega"],
                time.perf_counter() - t0,
            )
        k["fn"](*args, stream)

        out = alloc_out() if alloc_out is not None else torch.empty_like(x)
        add_buf = None
        pending = PENDING_SHARED_ADD[0]
        if pending is not None:
            s_buf, s_ev = pending
            if s_buf.shape == out.shape and s_buf.dtype == out.dtype:
                if s_ev is not None:
                    torch.cuda.current_stream().wait_event(s_ev)
                add_buf = s_buf
                PENDING_SHARED_ADD[0] = None
        prep.finalize(T, topk.topk_weights, out, rscale=self.rscale, add_buf=add_buf)
        return out
