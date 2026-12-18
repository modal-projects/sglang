"""Block-persistent SMEM-resident BF16 MoE + shared-outer multi-LoRA megakernel (MegaBlockExperts).

Supports split_i=1 (1 CTA per expert block) and split_i=2 (2 CTAs per expert block,
splitting I=256 into two independent I_half=128 halves for 2x wave granularity and
zero wave-quantization stalls at T=64..128):
  1. GU (m_gu tile(s)): w13 @ x + B_gu @ z_tok -> SwiGLU -> SMEM sAq[NT, I_local] (SW128)
     - sZgu built ONCE per CTA in SMEM
     - For split_i=1 & NT=8, sX[NT, H] stays resident in SMEM (m_gu=1 does zero x HBM gathers)
  2. DN (m_dn=0..H//256-1): w2 @ sAq (directly from SMEM, zero aq HBM traffic!) -> y
     - Warp 0 prefetches w2 via TMA overlapped with GU SwiGLU
  3. A_dn (active slot quads): a_d @ sAq (directly from SMEM!) -> zd_f32

Zero global inter-phase barriers (no zcnt, gucnt, zdcnt, or fence.acq_rel.gpu).
"""

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass._mlir import ir
from cutlass.cute.nvgpu import cpasync, tcgen05

from .ptx import (
    _asm,
    atomic_add_acq_rel,
    cp_async_bulk_commit_group,
    cp_async_bulk_wait_group_read_0,
    cp_reduce_async_bulk_bf16,
    red_add_f32,
)
from .texperts import (
    SMEM_LIMIT,
    cp_async16,
    cp_async_arrive_noinc,
    ld_shared_v4_i32,
    st_global_v4,
)
from .tlinear import (
    fence_proxy_async,
    load_cg4,
    named_barrier,
    pack_bf16x2,
    st_shared_v4,
)


class MegaBlockExperts:
    """SMEM-resident BF16 MoE (GU -> sAq(SMEM) -> DN + A_dn), split_i in {1, 2}."""

    def __init__(
        self,
        n_experts: int,
        inter: int,
        hidden: int,
        max_blocks: int,
        *,
        n_slots: int = 8,
        clamp: float = 0.0,
        sms: int = 148,
        grid_cap: int = 148,
        nt: int = 8,
        split_i: int = 1,
        dynamic: bool = False,
        tma_reduce: bool = False,
        stages: int | None = None,
    ):
        assert inter % 128 == 0 and hidden % 256 == 0
        assert nt in (8, 16, 32)
        assert split_i in (1, 2)
        assert (inter // 128) % split_i == 0
        self.E = n_experts
        self.I = inter
        self.H = hidden
        self.NT = int(nt)
        self.NA = 2
        self.split_i = int(split_i)
        self.dynamic = bool(dynamic)
        self.tma_reduce = bool(tma_reduce)
        self.m_gu = inter // 128
        self.m_gu_local = self.m_gu // self.split_i
        self.m_dn = hidden // 256
        self.k_gu = hidden // 64
        self.k_dn = inter // 64
        self.k_dn_local = self.k_dn // self.split_i
        self.max_blocks = max_blocks
        self.rows_max = max_blocks * self.NT
        self.n_slots = n_slots
        self.W = 32
        self.kl = 32
        self.clamp = float(clamp)
        self.kb = 64
        # Keep full sX[NT, H] in SMEM when it fits alongside >= 4 weight stages.
        self.w_tile = self.NA * 128 * self.kb * 2  # 32,768 B
        self.x_tile = self.NT * self.kb * 2  # 1 KB / 2 KB / 4 KB
        self.aq_bytes = self.k_dn_local * self.NT * self.kb * 2
        self.ztile = self.NT * self.kl * 2
        self.zbytes_gu = 2 * n_slots * self.ztile
        self.epi_bytes = self.NT * 136 * 2
        sx_cand = self.k_gu * self.x_tile
        self.cache_x_smem = (
            self.split_i == 1
            and self.NT in (8, 16)
            and (self.aq_bytes + sx_cand + self.zbytes_gu + self.epi_bytes + 2048 + 4 * self.w_tile)
            <= SMEM_LIMIT
        )
        self.sx_bytes = sx_cand if self.cache_x_smem else 0
        self.stage_bytes = self.w_tile + (0 if self.cache_x_smem else self.x_tile)

        fixed = self.aq_bytes + self.sx_bytes + self.zbytes_gu + self.epi_bytes + 2048
        fit = (SMEM_LIMIT - fixed) // self.stage_bytes
        self.stages = min(6, fit) if stages is None else int(stages)
        assert self.stages >= 2, (
            f"SMEM overflow: fixed={fixed}, stage={self.stage_bytes}, fit={fit}"
        )

        self.tmem_cols = 128 if (2 * self.NA * self.NT > 64) else 64
        self.tiler16 = (128, self.NT, self.kb)
        self.tilerL = (128, self.NT, self.kl)
        self.grid = min(grid_cap or sms, max_blocks * self.split_i)
        self.w_bytes = 128 * self.kb * 2  # 16,384 B
        self.bm_bytes = 128 * self.kl * 2  # 8,192 B
        self.ad_slot_bytes = 32 * self.kb * 2  # 4,096 B
        self.LI = 4

    def __repr__(self) -> str:
        return (
            f"MegaBlockExperts_E{self.E}_I{self.I}_H{self.H}_B{self.max_blocks}"
            f"_NT{self.NT}_si{self.split_i}_st{self.stages}_cx{int(self.cache_x_smem)}"
            f"_dyn{int(self.dynamic)}_tr{int(self.tma_reduce)}_g{self.grid}"
        )

    @cute.jit
    def __call__(
        self,
        w_gu: cute.Tensor,  # [2*E*I, H, 1] BF16
        w_dn: cute.Tensor,  # [E*H, I, 1] BF16
        bm_gu: cute.Tensor,  # [2*E*I, SL*32, 1] BF16
        x_src: cute.Tensor,  # [T, H] BF16
        a_dn: cute.Tensor,  # [SL*E*32, I] BF16
        z_tok: cute.Tensor,  # [T, 1, 64] FP32
        zd_f32: cute.Tensor,  # [split_i * rows_max, 1, 32] FP32 (or [T, 32] z_acc when tma_reduce=True)
        out: cute.Tensor,  # [split_i * rows_max, H] BF16 (or [T, H] final out when tma_reduce=True)
        rslot: cute.Tensor,  # [rows_max] int32
        rtok: cute.Tensor,  # [rows_max] int32
        blk_expert: cute.Tensor,  # [MB] int32
        blk_mask: cute.Tensor,  # [MB] int32
        nblk: cute.Tensor,  # [2] int32
        work_ctr: cute.Tensor,  # [1] int32 (zeroed before launch when dynamic=True)
        rw: cute.Tensor,  # [rows_max] fp32 (topk_w per packed row when tma_reduce=True)
        stream,
    ):
        bf = cutlass.BFloat16
        S = self.stages
        major = tcgen05.OperandMajorMode.K
        one4 = (1, 1, 1, 1)
        sl = lambda l: cute.slice_(l, (None, None, None, 0))

        mma16 = sm100_utils.make_trivial_tiled_mma(
            bf, major, major, cutlass.Float32, tcgen05.CtaGroup.ONE, self.tiler16[:2]
        )
        sA16_l = sm100_utils.make_smem_layout_a(mma16, self.tiler16, bf, S * self.NA)
        sB16_l = sm100_utils.make_smem_layout_b(
            mma16, self.tiler16, bf, self.k_gu if self.cache_x_smem else S
        )
        sAq_l = sm100_utils.make_smem_layout_b(mma16, self.tiler16, bf, self.k_dn_local)
        sAL_l = sm100_utils.make_smem_layout_a(mma16, self.tilerL, bf, S * self.LI)
        sZL_l = sm100_utils.make_smem_layout_b(
            mma16, self.tilerL, bf, 2 * self.n_slots
        )
        op_a = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), mma16.thr_id)
        tma_a_gu, ta_gu = cute.nvgpu.make_tiled_tma_atom_A(
            op_a, w_gu, sl(sA16_l), self.tiler16, mma16, cute.make_layout(one4)
        )
        tma_a_dn, ta_dn = cute.nvgpu.make_tiled_tma_atom_A(
            op_a, w_dn, sl(sA16_l), self.tiler16, mma16, cute.make_layout(one4)
        )
        tma_bm_gu, tbm_gu = cute.nvgpu.make_tiled_tma_atom_A(
            op_a, bm_gu, sl(sAL_l), self.tilerL, mma16, cute.make_layout(one4)
        )
        sw128 = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, bf)
        quarter_l = cute.tile_to_shape(sw128, (32, self.kb), (0, 1))
        ad2d = cute.make_tensor(
            a_dn.iterator,
            cute.make_layout((a_dn.shape[0], self.I), stride=(self.I, 1)),
        )
        tma_ad, tad = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), ad2d, quarter_l, (32, self.kb)
        )

        Storage = self._storage_type(S)

        self.kernel(
            mma16,
            tma_a_gu,
            ta_gu,
            tma_a_dn,
            ta_dn,
            tma_bm_gu,
            tbm_gu,
            tma_ad,
            tad,
            quarter_l,
            x_src,
            z_tok,
            zd_f32,
            out,
            rslot,
            rtok,
            blk_expert,
            blk_mask,
            nblk,
            work_ctr,
            rw,
            sA16_l,
            sB16_l,
            sAq_l,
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
        tma_bm_gu: cute.CopyAtom,
        tbm_gu: cute.Tensor,
        tma_ad: cute.CopyAtom,
        tad: cute.Tensor,
        quarter_l: cute.ComposedLayout,
        x_src: cute.Tensor,
        z_tok: cute.Tensor,
        zd_f32: cute.Tensor,
        out: cute.Tensor,
        rslot: cute.Tensor,
        rtok: cute.Tensor,
        blk_expert: cute.Tensor,
        blk_mask: cute.Tensor,
        nblk: cute.Tensor,
        work_ctr: cute.Tensor,
        rw: cute.Tensor,
        sA16_l: cute.ComposedLayout,
        sB16_l: cute.ComposedLayout,
        sAq_l: cute.ComposedLayout,
        sAL_l: cute.ComposedLayout,
        sZL_l: cute.ComposedLayout,
    ):
        bf = cutlass.BFloat16
        S = self.stages
        LI = self.LI
        G = self.grid
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx % 32

        smem = utils.SmemAllocator()
        st = smem.allocate(self._storage_type(S))
        full = st.full.data_ptr()
        empty = st.empty.data_ptr()
        z_ready = st.z_ready.data_ptr()
        z_free = st.z_free.data_ptr()
        aq_ready = st.aq_ready.data_ptr()
        aq_free = st.aq_free.data_ptr()
        acc_full = st.acc_full.data_ptr()
        acc_empty = st.acc_empty.data_ptr()
        uq_full = st.uq_full.data_ptr()
        uq_empty = st.uq_empty.data_ptr()
        uq = st.uq.get_tensor(cute.make_layout(4))
        tslot = st.tslot.get_tensor(cute.make_layout(self.NT))
        ttok = st.ttok.get_tensor(cute.make_layout(self.NT))
        trw = st.trw.get_tensor(cute.make_layout(self.NT))

        sA16 = cute.make_tensor(
            cute.recast_ptr(st.sA.data_ptr(), swizzle_=sA16_l.inner, dtype=bf),
            sA16_l.outer,
        )
        sB16 = cute.make_tensor(
            cute.recast_ptr(st.sB.data_ptr(), swizzle_=sB16_l.inner, dtype=bf),
            sB16_l.outer,
        )
        sAq = cute.make_tensor(
            cute.recast_ptr(st.sAq.data_ptr(), swizzle_=sAq_l.inner, dtype=bf),
            sAq_l.outer,
        )
        sAL = cute.make_tensor(
            cute.recast_ptr(st.sA.data_ptr(), swizzle_=sAL_l.inner, dtype=bf),
            sAL_l.outer,
        )
        sZgu = cute.make_tensor(
            cute.recast_ptr(st.sZgu.data_ptr(), swizzle_=sZL_l.inner, dtype=bf),
            sZL_l.outer,
        )

        if warp == 0:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(S):
                    cute.arch.mbarrier_init(full + i, 1 + 32)
                    cute.arch.mbarrier_init(empty + i, 1)
                cute.arch.mbarrier_init(z_ready, 1)
                cute.arch.mbarrier_init(z_free, 1)
                cute.arch.mbarrier_init(aq_ready, 1)
                cute.arch.mbarrier_init(aq_free, 1)
                for i in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(acc_full + i, 1)
                    cute.arch.mbarrier_init(acc_empty + i, 1)
                for i in cutlass.range_constexpr(4):
                    cute.arch.mbarrier_init(uq_full + i, 1)
                    cute.arch.mbarrier_init(uq_empty + i, 2)
        cute.arch.mbarrier_init_fence()
        if warp == 1:
            cute.arch.alloc_tmem(self.tmem_cols, st.tmem_holder)
        cute.arch.barrier()

        acc_ptr = cute.arch.retrieve_tmem_ptr(cutlass.Float32, 16, st.tmem_holder)
        acc16_fake = mma16.make_fragment_C(mma16.partition_shape_C(self.tiler16[:2]))
        cute.arch.griddepcontrol_wait()

        nb = nblk[0]
        n_units = nb * self.split_i

        if warp == 0:
            one = cute.make_layout(1)
            thr = mma16.get_slice(0)
            sb_u32 = cutlass.Int32(st.sB.data_ptr().toint())
            c = cutlass.Int32(0)
            qk = cutlass.Int32(0)
            uid = cutlass.Int32(bid)
            if cutlass.const_expr(self.dynamic):
                if lane == 0:
                    uq[0] = atomic_add_acq_rel(work_ctr.iterator, cutlass.Int32(1))
                    cute.arch.mbarrier_arrive(uq_full)
                cute.arch.sync_warp()
                uid = uq[0]
                qk = cutlass.Int32(1)
            while uid < n_units:
                blk = uid // self.split_i if cutlass.const_expr(self.split_i > 1) else uid
                ih = uid % self.split_i if cutlass.const_expr(self.split_i > 1) else cutlass.Int32(0)
                k_dn_off = ih * self.k_dn_local
                expert = blk_expert[blk]
                mask = blk_mask[blk]
                nlt = 2 * self.popc(mask)
                n_lora_stages = (nlt + LI - 1) // LI
                lpr = 32 // self.NT
                tokl = rtok[blk * self.NT + lane // lpr]

                # ---- Phase 1: GU ----
                for ml in cutlass.range_constexpr(self.m_gu_local):
                    m_tile = ih * self.m_gu_local + ml
                    row_tile = expert * self.m_gu * 2 + m_tile
                    row_tile1 = row_tile + self.m_gu
                    gA = cute.local_tile(
                        ta_gu, cute.slice_(self.tiler16, (None, 0, None)), (row_tile, None, 0)
                    )
                    gA1 = cute.local_tile(
                        ta_gu, cute.slice_(self.tiler16, (None, 0, None)), (row_tile1, None, 0)
                    )
                    tAsA, tAgA = cpasync.tma_partition(
                        tma_a_gu, 0, one,
                        cute.group_modes(sA16, 0, 3),
                        cute.group_modes(thr.partition_A(gA), 0, 3),
                    )
                    _, tAgA1 = cpasync.tma_partition(
                        tma_a_gu, 0, one,
                        cute.group_modes(sA16, 0, 3),
                        cute.group_modes(thr.partition_A(gA1), 0, 3),
                    )
                    for i in cutlass.range(self.k_gu, unroll=1):
                        s = c % S
                        if c >= S:
                            cute.arch.mbarrier_wait(empty + s, (c // S - 1) % 2)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                full + s, 2 * self.w_bytes
                            )
                        cute.copy(tma_a_gu, tAgA[(None, i)], tAsA[(None, s * 2)], tma_bar_ptr=full + s)
                        cute.copy(tma_a_gu, tAgA1[(None, i)], tAsA[(None, s * 2 + 1)], tma_bar_ptr=full + s)
                        if cutlass.const_expr(self.cache_x_smem):
                            if cutlass.const_expr(ml == 0):
                                self.gather_x(x_src, tokl, lane, sb_u32, i, i)
                                cp_async_arrive_noinc(cutlass.Int32((full + s).toint()))
                            else:
                                cute.arch.mbarrier_arrive(full + s)
                        else:
                            self.gather_x(x_src, tokl, lane, sb_u32, s, i)
                            cp_async_arrive_noinc(cutlass.Int32((full + s).toint()))
                        c = c + 1

                    # B_gu LoRA stages
                    if n_lora_stages > 0:
                        bm_tile = expert * self.m_gu + m_tile
                        bm_tile1 = bm_tile + self.E * self.m_gu
                        gBM = cute.local_tile(
                            tbm_gu, cute.slice_(self.tilerL, (None, 0, None)), (bm_tile, None, 0)
                        )
                        gBM1 = cute.local_tile(
                            tbm_gu, cute.slice_(self.tilerL, (None, 0, None)), (bm_tile1, None, 0)
                        )
                        tAsBM, tAgBM = cpasync.tma_partition(
                            tma_bm_gu, 0, one,
                            cute.group_modes(sAL, 0, 3),
                            cute.group_modes(thr.partition_A(gBM), 0, 3),
                        )
                        _, tAgBM1 = cpasync.tma_partition(
                            tma_bm_gu, 0, one,
                            cute.group_modes(sAL, 0, 3),
                            cute.group_modes(thr.partition_A(gBM1), 0, 3),
                        )
                        j = cutlass.Int32(0)
                        for li in cutlass.range(n_lora_stages, unroll=1):
                            s = c % S
                            if c >= S:
                                cute.arch.mbarrier_wait(empty + s, (c // S - 1) % 2)
                            t0 = li * LI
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
                                            tma_bm_gu, tAgBM[(None, j)], tAsBM[(None, s * LI + pp)],
                                            tma_bar_ptr=full + s,
                                        )
                                    else:
                                        cute.copy(
                                            tma_bm_gu, tAgBM1[(None, j)], tAsBM[(None, s * LI + pp)],
                                            tma_bar_ptr=full + s,
                                        )
                                        j = j + 1
                            c = c + 1

                # ---- Phase 2: DN (m_dn = 0..7) — ZERO aq TMA loads! ----
                for m_tile in cutlass.range_constexpr(self.m_dn):
                    row_tile = expert * self.m_dn * 2 + 2 * m_tile
                    row_tile1 = row_tile + 1
                    gA = cute.local_tile(
                        ta_dn, cute.slice_(self.tiler16, (None, 0, None)), (row_tile, None, 0)
                    )
                    gA1 = cute.local_tile(
                        ta_dn, cute.slice_(self.tiler16, (None, 0, None)), (row_tile1, None, 0)
                    )
                    tAsA, tAgA = cpasync.tma_partition(
                        tma_a_dn, 0, one,
                        cute.group_modes(sA16, 0, 3),
                        cute.group_modes(thr.partition_A(gA), 0, 3),
                    )
                    _, tAgA1 = cpasync.tma_partition(
                        tma_a_dn, 0, one,
                        cute.group_modes(sA16, 0, 3),
                        cute.group_modes(thr.partition_A(gA1), 0, 3),
                    )
                    for i in cutlass.range(self.k_dn_local, unroll=1):
                        s = c % S
                        if c >= S:
                            cute.arch.mbarrier_wait(empty + s, (c // S - 1) % 2)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                full + s, 2 * self.w_bytes
                            )
                        cute.arch.mbarrier_arrive(full + s)
                        ki = k_dn_off + i
                        cute.copy(tma_a_dn, tAgA[(None, ki)], tAsA[(None, s * 2)], tma_bar_ptr=full + s)
                        cute.copy(tma_a_dn, tAgA1[(None, ki)], tAsA[(None, s * 2 + 1)], tma_bar_ptr=full + s)
                        c = c + 1

                # ---- Phase 3: A_dn (active slot quads) — ZERO aq TMA loads! ----
                n_act = self.popc(mask)
                n_quads = (n_act + 3) // 4
                j = cutlass.Int32(0)
                for q in cutlass.range(n_quads, unroll=1):
                    s0 = cutlass.Int32(-1)
                    s1 = cutlass.Int32(-1)
                    s2 = cutlass.Int32(-1)
                    s3 = cutlass.Int32(-1)
                    for qi in cutlass.range_constexpr(4):
                        if q * 4 + qi < n_act:
                            while ((mask >> j) & 1) == 0:
                                j = j + 1
                            if cutlass.const_expr(qi == 0):
                                s0 = j
                            elif cutlass.const_expr(qi == 1):
                                s1 = j
                            elif cutlass.const_expr(qi == 2):
                                s2 = j
                            else:
                                s3 = j
                            j = j + 1
                    g0 = cute.local_tile(tad, (32, self.kb), (s0 * self.E + expert, None))
                    g1 = cute.local_tile(tad, (32, self.kb), (cutlass.max(s1, 0) * self.E + expert, None))
                    g2 = cute.local_tile(tad, (32, self.kb), (cutlass.max(s2, 0) * self.E + expert, None))
                    g3 = cute.local_tile(tad, (32, self.kb), (cutlass.max(s3, 0) * self.E + expert, None))
                    nbytes = cutlass.Int32(self.ad_slot_bytes)
                    if s1 >= 0:
                        nbytes = nbytes + self.ad_slot_bytes
                    if s2 >= 0:
                        nbytes = nbytes + self.ad_slot_bytes
                    if s3 >= 0:
                        nbytes = nbytes + self.ad_slot_bytes
                    for i in cutlass.range(self.k_dn_local, unroll=1):
                        s = c % S
                        if c >= S:
                            cute.arch.mbarrier_wait(empty + s, (c // S - 1) % 2)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(full + s, nbytes)
                        cute.arch.mbarrier_arrive(full + s)
                        ki = k_dn_off + i
                        base_q = st.sA.data_ptr() + s * self.w_tile
                        sA0 = cute.make_tensor(
                            cute.recast_ptr(base_q, swizzle_=quarter_l.inner, dtype=bf), quarter_l.outer
                        )
                        tAs0, tAg0 = cpasync.tma_partition(
                            tma_ad, 0, one, cute.group_modes(sA0, 0, 2), cute.group_modes(g0, 0, 2)
                        )
                        cute.copy(tma_ad, tAg0[(None, ki)], tAs0, tma_bar_ptr=full + s)
                        if s1 >= 0:
                            sA1 = cute.make_tensor(
                                cute.recast_ptr(base_q + self.ad_slot_bytes, swizzle_=quarter_l.inner, dtype=bf),
                                quarter_l.outer,
                            )
                            tAs1, tAg1 = cpasync.tma_partition(
                                tma_ad, 0, one, cute.group_modes(sA1, 0, 2), cute.group_modes(g1, 0, 2)
                            )
                            cute.copy(tma_ad, tAg1[(None, ki)], tAs1, tma_bar_ptr=full + s)
                        if s2 >= 0:
                            sA2 = cute.make_tensor(
                                cute.recast_ptr(base_q + 2 * self.ad_slot_bytes, swizzle_=quarter_l.inner, dtype=bf),
                                quarter_l.outer,
                            )
                            tAs2, tAg2 = cpasync.tma_partition(
                                tma_ad, 0, one, cute.group_modes(sA2, 0, 2), cute.group_modes(g2, 0, 2)
                            )
                            cute.copy(tma_ad, tAg2[(None, ki)], tAs2, tma_bar_ptr=full + s)
                        if s3 >= 0:
                            sA3 = cute.make_tensor(
                                cute.recast_ptr(base_q + 3 * self.ad_slot_bytes, swizzle_=quarter_l.inner, dtype=bf),
                                quarter_l.outer,
                            )
                            tAs3, tAg3 = cpasync.tma_partition(
                                tma_ad, 0, one, cute.group_modes(sA3, 0, 2), cute.group_modes(g3, 0, 2)
                            )
                            cute.copy(tma_ad, tAg3[(None, ki)], tAs3, tma_bar_ptr=full + s)
                        c = c + 1

                if cutlass.const_expr(self.dynamic):
                    slot = qk % 4
                    if qk >= 4:
                        cute.arch.mbarrier_wait(uq_empty + slot, (qk // 4 - 1) % 2)
                    if lane == 0:
                        uq[slot] = atomic_add_acq_rel(work_ctr.iterator, cutlass.Int32(1))
                        cute.arch.mbarrier_arrive(uq_full + slot)
                    cute.arch.sync_warp()
                    uid = uq[slot]
                    qk = qk + 1
                else:
                    uid = uid + G

        elif warp == 1:
            thr = mma16.get_slice(0)
            tCrA = thr.make_fragment_A(sA16)
            tCrB = thr.make_fragment_B(sB16)
            tCrAq = thr.make_fragment_B(sAq)
            tCrBL = thr.make_fragment_A(sAL)
            tCrZ = thr.make_fragment_B(sZgu)
            nkb = cute.size(tCrA, mode=[2])
            nkbL = cute.size(tCrBL, mode=[2])

            c = cutlass.Int32(0)
            it = cutlass.Int32(0)
            blk_iter = cutlass.Int32(0)
            uid = cutlass.Int32(bid)
            if cutlass.const_expr(self.dynamic):
                cute.arch.mbarrier_wait(uq_full, 0)
                uid = uq[0]
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(uq_empty)
            while uid < n_units:
                blk = uid // self.split_i if cutlass.const_expr(self.split_i > 1) else uid
                mask = blk_mask[blk]
                nlt = 2 * self.popc(mask)
                n_lora_stages = (nlt + LI - 1) // LI

                # Wait for sZgu built ONCE for this CTA work unit
                cute.arch.mbarrier_wait(z_ready, blk_iter % 2)
                fence_proxy_async()

                # ---- Phase 1: GU ----
                for ml in cutlass.range_constexpr(self.m_gu_local):
                    ab = it % 2
                    if it >= 2:
                        cute.arch.mbarrier_wait(acc_empty + ab, (it // 2 - 1) % 2)
                    tAcc0 = cute.make_tensor(acc_ptr + ab * 2 * self.NT, acc16_fake.layout)
                    tAcc1 = cute.make_tensor(acc_ptr + ab * 2 * self.NT + self.NT, acc16_fake.layout)
                    for i in cutlass.range(self.k_gu, unroll=1):
                        s = c % S
                        cute.arch.mbarrier_wait(full + s, (c // S) % 2)
                        if cutlass.const_expr((not self.cache_x_smem) or (ml == 0)):
                            fence_proxy_async()
                        b_idx = i if cutlass.const_expr(self.cache_x_smem) else s
                        for kb_i in cutlass.range_constexpr(nkb):
                            mma16.set(tcgen05.Field.ACCUMULATE, (i != 0) | (kb_i != 0))
                            cute.gemm(mma16, tAcc0, tCrA[(None, None, kb_i, s * 2)], tCrB[(None, None, kb_i, b_idx)], tAcc0)
                        for kb_i in cutlass.range_constexpr(nkb):
                            mma16.set(tcgen05.Field.ACCUMULATE, (i != 0) | (kb_i != 0))
                            cute.gemm(mma16, tAcc1, tCrA[(None, None, kb_i, s * 2 + 1)], tCrB[(None, None, kb_i, b_idx)], tAcc1)
                        with cute.arch.elect_one():
                            tcgen05.commit(empty + s)
                        c = c + 1

                    # B_gu LoRA MMA
                    if n_lora_stages > 0:
                        mma16.set(tcgen05.Field.ACCUMULATE, True)
                        j = cutlass.Int32(0)
                        for li in cutlass.range(n_lora_stages, unroll=1):
                            s = c % S
                            cute.arch.mbarrier_wait(full + s, (c // S) % 2)
                            t0 = li * LI
                            nin = cutlass.min(nlt - t0, LI)
                            for pp in cutlass.range_constexpr(LI):
                                if pp < nin:
                                    if cutlass.const_expr(pp % 2 == 0):
                                        while ((mask >> j) & 1) == 0:
                                            j = j + 1
                                        for kb_i in cutlass.range_constexpr(nkbL):
                                            cute.gemm(mma16, tAcc0, tCrBL[(None, None, kb_i, s * LI + pp)], tCrZ[(None, None, kb_i, j)], tAcc0)
                                    else:
                                        for kb_i in cutlass.range_constexpr(nkbL):
                                            cute.gemm(mma16, tAcc1, tCrBL[(None, None, kb_i, s * LI + pp)], tCrZ[(None, None, kb_i, self.n_slots + j)], tAcc1)
                                        j = j + 1
                            with cute.arch.elect_one():
                                tcgen05.commit(empty + s)
                            c = c + 1

                    with cute.arch.elect_one():
                        tcgen05.commit(acc_full + ab)
                    it = it + 1

                # Done with sZgu
                with cute.arch.elect_one():
                    tcgen05.commit(z_free)

                # Wait for epilogue warps to finish writing sAq in SMEM!
                cute.arch.mbarrier_wait(aq_ready, blk_iter % 2)
                fence_proxy_async()

                # ---- Phase 2: DN (m_dn = 0..7) against SMEM sAq! ----
                for m_tile in cutlass.range_constexpr(self.m_dn):
                    ab = it % 2
                    if it >= 2:
                        cute.arch.mbarrier_wait(acc_empty + ab, (it // 2 - 1) % 2)
                    tAcc0 = cute.make_tensor(acc_ptr + ab * 2 * self.NT, acc16_fake.layout)
                    tAcc1 = cute.make_tensor(acc_ptr + ab * 2 * self.NT + self.NT, acc16_fake.layout)
                    for i in cutlass.range(self.k_dn_local, unroll=1):
                        s = c % S
                        cute.arch.mbarrier_wait(full + s, (c // S) % 2)
                        for kb_i in cutlass.range_constexpr(nkb):
                            mma16.set(tcgen05.Field.ACCUMULATE, (i != 0) | (kb_i != 0))
                            cute.gemm(mma16, tAcc0, tCrA[(None, None, kb_i, s * 2)], tCrAq[(None, None, kb_i, i)], tAcc0)
                        for kb_i in cutlass.range_constexpr(nkb):
                            mma16.set(tcgen05.Field.ACCUMULATE, (i != 0) | (kb_i != 0))
                            cute.gemm(mma16, tAcc1, tCrA[(None, None, kb_i, s * 2 + 1)], tCrAq[(None, None, kb_i, i)], tAcc1)
                        with cute.arch.elect_one():
                            tcgen05.commit(empty + s)
                        c = c + 1
                    with cute.arch.elect_one():
                        tcgen05.commit(acc_full + ab)
                    it = it + 1

                # ---- Phase 3: A_dn (active quads) against SMEM sAq! ----
                n_act = self.popc(mask)
                n_quads = (n_act + 3) // 4
                for q in cutlass.range(n_quads, unroll=1):
                    ab = it % 2
                    if it >= 2:
                        cute.arch.mbarrier_wait(acc_empty + ab, (it // 2 - 1) % 2)
                    tAcc0 = cute.make_tensor(acc_ptr + ab * 2 * self.NT, acc16_fake.layout)
                    for i in cutlass.range(self.k_dn_local, unroll=1):
                        s = c % S
                        cute.arch.mbarrier_wait(full + s, (c // S) % 2)
                        for kb_i in cutlass.range_constexpr(nkb):
                            mma16.set(tcgen05.Field.ACCUMULATE, (i != 0) | (kb_i != 0))
                            cute.gemm(mma16, tAcc0, tCrA[(None, None, kb_i, s * 2)], tCrAq[(None, None, kb_i, i)], tAcc0)
                        with cute.arch.elect_one():
                            tcgen05.commit(empty + s)
                        c = c + 1
                    with cute.arch.elect_one():
                        tcgen05.commit(acc_full + ab)
                    it = it + 1

                # Done with sAq
                with cute.arch.elect_one():
                    tcgen05.commit(aq_free)

                blk_iter = blk_iter + 1
                if cutlass.const_expr(self.dynamic):
                    slot = blk_iter % 4
                    cute.arch.mbarrier_wait(uq_full + slot, (blk_iter // 4) % 2)
                    uid = uq[slot]
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(uq_empty + slot)
                else:
                    uid = uid + G

        elif warp >= 4:
            et = tidx - 128
            it = cutlass.Int32(0)
            blk_iter = cutlass.Int32(0)
            uid = cutlass.Int32(bid)
            if cutlass.const_expr(self.dynamic):
                cute.arch.mbarrier_wait(uq_full, 0)
                uid = uq[0]
                named_barrier(2, 128)
                if et == 0:
                    cute.arch.mbarrier_arrive(uq_empty)
            while uid < n_units:
                blk = uid // self.split_i if cutlass.const_expr(self.split_i > 1) else uid
                ih = uid % self.split_i if cutlass.const_expr(self.split_i > 1) else cutlass.Int32(0)
                row_off = ih * self.rows_max

                if blk_iter >= 1:
                    cute.arch.mbarrier_wait(z_free, (blk_iter - 1) % 2)
                self.build_zgu(st, z_tok, rslot, rtok, rw, tslot, ttok, trw, blk, et)
                if et == 0:
                    cute.arch.mbarrier_arrive(z_ready)

                if blk_iter >= 1:
                    cute.arch.mbarrier_wait(aq_free, (blk_iter - 1) % 2)

                # ---- Phase 1: epilogue_gu -> SMEM sAq (SW128) ----
                for ml in cutlass.range_constexpr(self.m_gu_local):
                    ab = it % 2
                    cute.arch.mbarrier_wait(acc_full + ab, (it // 2) % 2)
                    tAcc0 = cute.make_tensor(acc_ptr + ab * 2 * self.NT, acc16_fake.layout)
                    self.epilogue_gu_to_smem(st, tAcc0, ml, et, acc_empty + ab)
                    it = it + 1

                fence_proxy_async()
                named_barrier(3, 128)
                if et == 0:
                    cute.arch.mbarrier_arrive(aq_ready)

                # ---- Phase 2: epilogue_dn -> out (TMA bulk reduce-add or st_global_v4) ----
                for m_tile in cutlass.range_constexpr(self.m_dn):
                    ab = it % 2
                    cute.arch.mbarrier_wait(acc_full + ab, (it // 2) % 2)
                    tAcc0 = cute.make_tensor(acc_ptr + ab * 2 * self.NT, acc16_fake.layout)
                    self.epilogue_dn(st, tAcc0, out, ttok, trw, blk, row_off, m_tile, et, acc_empty + ab)
                    it = it + 1

                # ---- Phase 3: epilogue_ad -> zd_f32 (or red_add_f32 into z_acc) ----
                mask = blk_mask[blk]
                n_act = self.popc(mask)
                n_quads = (n_act + 3) // 4
                j = cutlass.Int32(0)
                for q in cutlass.range(n_quads, unroll=1):
                    s0 = cutlass.Int32(-1)
                    s1 = cutlass.Int32(-1)
                    s2 = cutlass.Int32(-1)
                    s3 = cutlass.Int32(-1)
                    for qi in cutlass.range_constexpr(4):
                        if q * 4 + qi < n_act:
                            while ((mask >> j) & 1) == 0:
                                j = j + 1
                            if cutlass.const_expr(qi == 0):
                                s0 = j
                            elif cutlass.const_expr(qi == 1):
                                s1 = j
                            elif cutlass.const_expr(qi == 2):
                                s2 = j
                            else:
                                s3 = j
                            j = j + 1
                    ab = it % 2
                    cute.arch.mbarrier_wait(acc_full + ab, (it // 2) % 2)
                    tAcc0 = cute.make_tensor(acc_ptr + ab * 2 * self.NT, acc16_fake.layout)
                    self.epilogue_ad(tAcc0, zd_f32, tslot, ttok, trw, blk, row_off, s0, s1, s2, s3, et, acc_empty + ab)
                    it = it + 1

                blk_iter = blk_iter + 1
                if cutlass.const_expr(self.dynamic):
                    slot = blk_iter % 4
                    cute.arch.mbarrier_wait(uq_full + slot, (blk_iter // 4) % 2)
                    uid = uq[slot]
                    named_barrier(2, 128)
                    if et == 0:
                        cute.arch.mbarrier_arrive(uq_empty + slot)
                else:
                    uid = uid + G
            if et == 0:
                cute.arch.griddepcontrol_launch_dependents()

        cute.arch.barrier()
        if warp == 1:
            cute.arch.relinquish_tmem_alloc_permit()
            cute.arch.dealloc_tmem(acc_ptr, self.tmem_cols)

    def _storage_type(self, S: int):
        w_bytes_all = S * self.w_tile
        b_bytes_all = self.sx_bytes if self.cache_x_smem else S * self.x_tile
        aq_bytes_all = self.aq_bytes
        z_bytes_all = self.zbytes_gu
        epi_bytes_all = self.epi_bytes

        @cute.struct
        class Storage:
            full: cute.struct.MemRange[cutlass.Int64, S]
            empty: cute.struct.MemRange[cutlass.Int64, S]
            z_ready: cute.struct.MemRange[cutlass.Int64, 1]
            z_free: cute.struct.MemRange[cutlass.Int64, 1]
            aq_ready: cute.struct.MemRange[cutlass.Int64, 1]
            aq_free: cute.struct.MemRange[cutlass.Int64, 1]
            acc_full: cute.struct.MemRange[cutlass.Int64, 2]
            acc_empty: cute.struct.MemRange[cutlass.Int64, 2]
            uq_full: cute.struct.MemRange[cutlass.Int64, 4]
            uq_empty: cute.struct.MemRange[cutlass.Int64, 4]
            tmem_holder: cutlass.Int32
            uq: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]
            tslot: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, self.NT], 16]
            ttok: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, self.NT], 16]
            trw: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, self.NT], 16]
            sA: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, w_bytes_all], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, b_bytes_all], 1024]
            sAq: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, aq_bytes_all], 1024]
            sZgu: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, z_bytes_all], 1024]
            sEpi: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, epi_bytes_all], 128]

        return Storage

    @staticmethod
    @cute.jit
    def popc(x):
        return cutlass.Int32(
            _asm(ir.IntegerType.get_signless(32), [x.ir_value()], "popc.b32 $0,$1;", "=r,r")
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
    def build_zgu(self, st, z_tok, rslot, rtok, rw, tslot, ttok, trw, blk, et):
        base = cutlass.Int32(st.sZgu.data_ptr().toint())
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
            ttok[et] = rtok[blk * self.NT + et]
            if cutlass.const_expr(self.tma_reduce):
                trw[et] = rw[blk * self.NT + et]
        named_barrier(2, 128)
        G = 4
        tile = self.ztile
        rowb = 64
        for hz in cutlass.range_constexpr(2):
            if et < self.NT * G:
                n = et // G
                g = et % G
                sl = tslot[n]
                tok = ttok[n]
                if (sl >= 0) & (tok >= 0):
                    ptr = z_tok.iterator + cute.crd2idx((tok, 0, hz * 32 + g * 8), z_tok.layout)
                    lo = load_cg4(ptr)
                    hi = load_cg4(ptr + 4)
                    words = [
                        pack_bf16x2(lo[0], lo[1]),
                        pack_bf16x2(lo[2], lo[3]),
                        pack_bf16x2(hi[0], hi[1]),
                        pack_bf16x2(hi[2], hi[3]),
                    ]
                    st_shared_v4(
                        base + (hz * self.n_slots + sl) * tile + n * rowb + ((g ^ ((n >> 1) & 3)) << 4),
                        words,
                    )
        fence_proxy_async()
        named_barrier(2, 128)

    @cute.jit
    def epilogue_gu_to_smem(self, st, tAcc0, ml, et, acc_empty):
        f32 = cutlass.Float32
        bf = cutlass.BFloat16
        epi = (128, self.NT)
        t2r_atom = sm100_utils.get_tmem_load_op(
            (128, self.NT, 64), utils.LayoutEnum.ROW_MAJOR, f32, f32, epi, False
        )
        t2r = tcgen05.make_tmem_copy(
            t2r_atom, cute.flat_divide(tAcc0[((None, None), 0, 0)], epi)[(None, None, 0, 0)]
        )
        thr_t2r = t2r.get_slice(et)
        src0 = thr_t2r.partition_S(cute.flat_divide(tAcc0[((None, None), 0, 0)], epi))
        tAcc1 = cute.make_tensor(tAcc0.iterator + self.NT, tAcc0.layout)
        src1 = thr_t2r.partition_S(cute.flat_divide(tAcc1[((None, None), 0, 0)], epi))
        coords = thr_t2r.partition_D(
            cute.flat_divide(cute.make_identity_tensor((128, self.NT)), epi)
        )
        cd = coords[(None, None, None, 0, 0)]
        rg = cute.make_rmem_tensor(cd.shape, f32)
        ru = cute.make_rmem_tensor(cd.shape, f32)
        cute.copy(t2r, src0[(None, None, None, 0, 0)], rg)
        cute.copy(t2r, src1[(None, None, None, 0, 0)], ru)
        cute.arch.fence_view_async_tmem_load()
        named_barrier(4, 128)
        if et == 0:
            cute.arch.mbarrier_arrive(acc_empty)

        sbase_u32 = cutlass.Int32(st.sEpi.data_ptr().toint())
        sout = cute.make_tensor(
            cute.recast_ptr(st.sEpi.data_ptr(), dtype=bf),
            cute.make_layout((self.NT, 128), stride=(136, 1)),
        )
        for i in cutlass.range_constexpr(cute.size(rg)):
            mm, tt = cd[i]
            gv = rg[i]
            uv = ru[i]
            if cutlass.const_expr(self.clamp > 0.0):
                gv = cute.arch.fmin(gv, f32(self.clamp))
                uv = cute.arch.fmax(cute.arch.fmin(uv, f32(self.clamp)), -f32(self.clamp))
            sout[tt, mm] = (
                gv
                * cute.arch.rcp_approx(f32(1.0) + cute.math.exp(-gv, fastmath=True))
                * uv
            ).to(bf)
        named_barrier(3, 128)

        # Copy sEpi[NT, 128] -> sAq[k_tile = 2*ml .. 2*ml+1, NT, 64] in SW128 layout
        saq_u32 = cutlass.Int32(st.sAq.data_ptr().toint())
        tpr = 128 // self.NT
        t = et // tpr
        cols_per_thr = 128 // tpr
        cg = (et % tpr) * cols_per_thr
        row_s = sbase_u32 + t * (136 * 2)
        for v in cutlass.range_constexpr(cols_per_thr // 8):
            col = cg + v * 8
            words = ld_shared_v4_i32(row_s + col * 2)
            kt = ml * 2 + (col // 64)
            cc = (col % 64) // 8
            dst = saq_u32 + kt * (self.NT * 128) + t * 128 + ((cc ^ (t % 8)) << 4)
            st_shared_v4(dst, words)
        named_barrier(3, 128)

    @cute.jit
    def epilogue_dn(self, st, tAcc0, out, ttok, trw, blk, row_off, m_tile, et, acc_empty):
        f32 = cutlass.Float32
        bf = cutlass.BFloat16
        epi = (128, self.NT)
        t2r_atom = sm100_utils.get_tmem_load_op(
            (128, self.NT, 64), utils.LayoutEnum.ROW_MAJOR, f32, f32, epi, False
        )
        t2r = tcgen05.make_tmem_copy(
            t2r_atom, cute.flat_divide(tAcc0[((None, None), 0, 0)], epi)[(None, None, 0, 0)]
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
        if cutlass.const_expr(self.tma_reduce):
            for h in cutlass.range_constexpr(2):
                for i in cutlass.range_constexpr(cute.size(r0)):
                    mm, tt = cd[i]
                    sout[tt, mm] = ((r0[i] if h == 0 else r1[i]) * trw[tt]).to(bf)
                fence_proxy_async()
                named_barrier(3, 128)
                if et < self.NT:
                    tok = ttok[et]
                    if tok >= 0:
                        dst_ptr = out.iterator + cute.crd2idx((tok, (2 * m_tile + h) * 128), out.layout)
                        cp_reduce_async_bulk_bf16(
                            dst_ptr, sbase_u32 + et * (136 * 2), cutlass.Int32(256)
                        )
                    cp_async_bulk_commit_group()
                    cp_async_bulk_wait_group_read_0()
                named_barrier(3, 128)
        else:
            tpr = 128 // self.NT
            t = et // tpr
            row = row_off + blk * self.NT + t
            cols_per_thr = 128 // tpr
            cg = (et % tpr) * cols_per_thr
            row_s = sbase_u32 + t * (136 * 2)
            tok = ttok[t]
            for h in cutlass.range_constexpr(2):
                for i in cutlass.range_constexpr(cute.size(r0)):
                    mm, tt = cd[i]
                    sout[tt, mm] = (r0[i] if h == 0 else r1[i]).to(bf)
                named_barrier(3, 128)
                if tok >= 0:
                    dst_base = out.iterator + cute.crd2idx((row, (2 * m_tile + h) * 128 + cg), out.layout)
                    for v in cutlass.range_constexpr(cols_per_thr // 8):
                        words = ld_shared_v4_i32(row_s + (cg + v * 8) * 2)
                        st_global_v4(dst_base + v * 8, words)
                named_barrier(3, 128)

    @cute.jit
    def epilogue_ad(self, tAcc, zd_f32, tslot, ttok, trw, blk, row_off, s0, s1, s2, s3, et, acc_empty):
        epi = (128, self.NT)
        t2r_atom = sm100_utils.get_tmem_load_op(
            (128, self.NT, 64), utils.LayoutEnum.ROW_MAJOR, cutlass.Float32, cutlass.Float32, epi, False
        )
        t2r = tcgen05.make_tmem_copy(
            t2r_atom, cute.flat_divide(tAcc[((None, None), 0, 0)], epi)[(None, None, 0, 0)]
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
        for i in cutlass.range_constexpr(cute.size(r)):
            mm, t = cd[i]
            qi = mm // 32
            slot = s0
            if qi == 1:
                slot = s1
            elif qi == 2:
                slot = s2
            elif qi == 3:
                slot = s3
            if cutlass.const_expr(self.tma_reduce):
                tok = ttok[t]
                if (slot >= 0) & (tslot[t] == slot) & (tok >= 0):
                    red_add_f32(
                        zd_f32.iterator + cute.crd2idx((tok, 0, mm % 32), zd_f32.layout),
                        trw[t] * r[i],
                    )
            else:
                row = row_off + blk * self.NT + t
                if (slot >= 0) & (tslot[t] == slot):
                    zd_f32[row, 0, mm % 32] = r[i]
