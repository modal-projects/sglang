"""Single-kernel four-phase persistent BF16 routed-expert multi-LoRA kernel.

Fuses all four phases of a BF16 routed MoE + multi-LoRA layer into one persistent
Blackwell tcgen05/TMA kernel sharing a single 32 KB/stage SMEM and MMA pipeline:
  1. A_gu: 2-slot packed LoRA-A gate/up shrink -> FP32 z_gu
  2. GU  : gate/up base GEMM + LoRA-B + vectorized SwiGLU -> BF16 aq
  3. A_dn: 4-slot packed [32, 64] TMA LoRA-A down shrink -> FP32 zd_f32
  4. DN  : pair_m down base GEMM + FP32 LoRA-B + vectorized store -> out

Lock-free acquire/release counters (zcnt -> gucnt -> zdcnt) enforce the
A_gu -> GU -> A_dn -> DN DAG without inter-kernel drains or zd pre-zeroing.
"""

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass._mlir import ir
from cutlass.cute.nvgpu import cpasync, tcgen05

from .ptx import _asm, atomic_add_acq_rel, wait_count
from .texperts import (
    QD,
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
        clamp=0.0,
        sms=148,
        a_experts=0,
        grid_cap=116,
        nt=16,
        stages=None,
        shared_outer=False,
        split_k_gu=1,
    ):
        assert inter % 128 == 0 and hidden % 256 == 0
        assert nt in (8, 16, 32)
        self.shared_outer = bool(shared_outer)
        self.KS = int(split_k_gu)
        assert self.KS >= 1 and (hidden // 64) % self.KS == 0
        self.E = n_experts
        self.I = inter
        self.H = hidden
        self.NT = int(nt)
        self.NA = 2
        self.m_gu = inter // 128
        self.m_dn = hidden // 256
        self.k_gu = hidden // 64
        self.k_gu_chunk = self.k_gu // self.KS
        self.k_dn = inter // 64
        self.max_blocks = max_blocks
        self.rows_max = max_blocks * self.NT
        self.n_slots = n_slots
        self.W = 32
        self.kl = 32
        self.clamp = float(clamp)
        self.a_experts = a_experts or n_experts
        self.a2_experts = n_experts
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
        self.stages = min(12, fit) if stages is None else int(stages)
        assert self.stages >= 2, (
            f"SMEM overflow: fixed={fixed} stage={self.stage_bytes}"
        )

        self.tmem_cols = 128 if (2 * self.NA * self.NT > 64) else 64
        self.tiler16 = (128, self.NT, self.kb)
        self.tilerL = (128, self.NT, self.kl)
        self.grid = min(grid_cap or sms, max_blocks * (self.m_gu * self.KS + self.m_dn))
        self.ah_bytes = 64 * 64 * 2  # 8,192 B (A_gu half: 1 slot = 64 rows)
        self.aq_bytes = 32 * 64 * 2  # 4,096 B (A_dn quarter: 1 slot = 32 rows)

    def __repr__(self):
        return (
            f"MegaTExperts_v2_E{self.E}_I{self.I}_H{self.H}_B{self.max_blocks}"
            f"_NT{self.NT}_st{self.stages}_tm{self.tmem_cols}_g{self.grid}"
            + ("_so" if self.shared_outer else "")
            + (f"_ks{self.KS}" if self.KS > 1 else "")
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
        gu_part: cute.Tensor,  # [MB*m_gu*KS, 2, NT, 128] fp32 (used when KS>1)
        skcnt: cute.Tensor,  # [MB*m_gu] int32 (self-zeroing, used when KS>1)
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
            sk_last: cute.struct.MemRange[cutlass.Int32, 1]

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
            gu_part,
            skcnt,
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
        gu_part: cute.Tensor,
        skcnt: cute.Tensor,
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
        na = cutlass.Int32(0) if cutlass.const_expr(self.shared_outer) else n_a[0]
        nad = n_ad[0]
        u_ad0 = na + nb * self.m_gu * self.KS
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
            pend = cutlass.Int32(n_units)
            if lane == 0:
                uq[0] = cur
                cute.arch.mbarrier_arrive(uq_full)
                pend = cur + G
            qk = qk + 1
            while cur < n_units:
                slot = qk % QD
                if qk >= QD:
                    cute.arch.mbarrier_wait(uq_empty + slot, (qk // QD - 1) % 2)
                if lane == 0:
                    nv = cutlass.min(pend, n_units)
                    if nv < n_units:
                        pend = nv + G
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
                    gm = gi // self.KS if cutlass.const_expr(self.KS > 1) else gi
                    ks = gi - gm * self.KS if cutlass.const_expr(self.KS > 1) else cutlass.Int32(0)
                    blk = gm // self.m_gu
                    m_tile = gm - blk * self.m_gu
                    k0 = ks * self.k_gu_chunk
                    expert = blk_expert[blk]
                    mask = blk_mask[blk] if ks == 0 else cutlass.Int32(0)
                    tokl = rtok[blk * self.NT + lane // (32 // self.NT)]
                    row_tile = expert * self.m_gu * 2 + m_tile
                    row_tile1 = row_tile + self.m_gu
                    nlt = 2 * self.popc(mask)
                    total = self.k_gu_chunk + (nlt + LI - 1) // LI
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
                        if i < self.k_gu_chunk:
                            ki = k0 + i
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(
                                    full + s, 2 * self.w_bytes
                                )
                            cute.copy(
                                tma_a_gu,
                                tAgA[(None, ki)],
                                tAsA[(None, s * 2)],
                                tma_bar_ptr=full + s,
                            )
                            cute.copy(
                                tma_a_gu,
                                tAgA1[(None, ki)],
                                tAsA[(None, s * 2 + 1)],
                                tma_bar_ptr=full + s,
                            )
                            self.gather_x(x_src, tokl, lane, sb_u32, s * self.AP, ki)
                            cp_async_arrive_noinc(cutlass.Int32((full + s).toint()))
                        else:
                            t0 = (i - self.k_gu_chunk) * LI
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
                    mask = cutlass.Int32(0) if cutlass.const_expr(self.shared_outer) else blk_mask[blk]
                    row_tile = expert * self.m_dn * 2 + 2 * m_tile
                    row_tile1 = row_tile + 1
                    nlt = cutlass.Int32(0) if cutlass.const_expr(self.shared_outer) else 2 * self.popc(mask)
                    total = cutlass.Int32(self.k_dn) if cutlass.const_expr(self.shared_outer) else self.k_dn + (nlt + LI - 1) // LI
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
                    rtok,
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
                            rtok,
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
                    gm = gi // self.KS if cutlass.const_expr(self.KS > 1) else gi
                    ks = gi - gm * self.KS if cutlass.const_expr(self.KS > 1) else cutlass.Int32(0)
                    blk = gm // self.m_gu
                    m_tile = gm - blk * self.m_gu
                    if un < u_ad0:
                        cblk0, cblk1 = self.stage_z(
                            st,
                            z_gu,
                            zd_f32,
                            rslot,
                            rtok,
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
                        gm,
                        ks,
                        gu_part,
                        skcnt,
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
                            rtok,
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
                            rtok,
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
                            rtok,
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
        r0 = s0 * self.a2_experts + ea
        r1 = cutlass.max(s1, 0) * self.a2_experts + ea
        r2 = cutlass.max(s2, 0) * self.a2_experts + ea
        r3 = cutlass.max(s3, 0) * self.a2_experts + ea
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
                    gi = uu - na
                    gm = gi // self.KS if cutlass.const_expr(self.KS > 1) else gi
                    ks = gi - gm * self.KS if cutlass.const_expr(self.KS > 1) else cutlass.Int32(0)
                    blk = gm // self.m_gu
                    mask = blk_mask[blk] if ks == 0 else cutlass.Int32(0)
                    nbase = cutlass.Int32(self.k_gu_chunk)
                    is_a = cutlass.Int32(0)
                    is_gu = cutlass.Int32(1)
                elif uu < u_dn0:
                    nbase = cutlass.Int32(self.ad_ktiles)
                else:
                    blk = (uu - u_dn0) // self.m_dn
                    mask = cutlass.Int32(0) if cutlass.const_expr(self.shared_outer) else blk_mask[blk]
                    nbase = cutlass.Int32(self.k_dn)
                    is_a = cutlass.Int32(0)
            nlt = 2 * self.popc(mask)
            total = nbase + (nlt + LI - 1) // LI
            j = cutlass.Int32(0)
            z_bank = ab * (self.zbuf // self.ztile)
            for kt in cutlass.range(total, unroll=1):
                s = c % S
                cute.arch.mbarrier_wait(full + s, (c // S) % 2)
                if uu < u_ad0:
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
        rtok,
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
            gi = uu - na
            gm = gi // self.KS if cutlass.const_expr(self.KS > 1) else gi
            ks = gi - gm * self.KS if cutlass.const_expr(self.KS > 1) else cutlass.Int32(0)
            if ks == 0:
                blk = gm // self.m_gu
                if cutlass.const_expr(not self.shared_outer):
                    if et == 0:
                        wait_count(zcnt.iterator + blk, npairs[blk])
                named_barrier(2, 128)
                self.build_zblk_gu(st, z_gu, rslot, rtok, tslot, blk, zb, et)
                if zb == 0:
                    cblk0 = cutlass.Int32(-1)
                else:
                    cblk1 = cutlass.Int32(-1)
        elif uu >= u_dn0:
            if cutlass.const_expr(not self.shared_outer):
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
    def build_zblk_gu(self, st, z_gu, rslot, rtok, tslot, blk, zb, et):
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
                    row = rtok[blk * self.NT + n] if cutlass.const_expr(self.shared_outer) else blk * self.NT + n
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
    def epilogue_gu(
        self, st, tAcc0, aq, rtok, blk, m_tile, gm, ks, gu_part, skcnt, et, acc_empty, gucnt
    ):
        """Vectorized SwiGLU -> BF16 aq (with optional Split-K reduction when KS > 1)."""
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

        do_swiglu = cutlass.Int32(1)
        if cutlass.const_expr(self.KS > 1):
            p_idx = gm * self.KS + ks
            for i in cutlass.range_constexpr(cute.size(r0)):
                mm, t = cd[i]
                if rtok[blk * self.NT + t] >= 0:
                    gu_part[p_idx, 0, t, mm] = r0[i]
                    gu_part[p_idx, 1, t, mm] = r1[i]
            named_barrier(3, 128)
            _asm(None, [], "fence.acq_rel.gpu;", "~{memory}")
            sk_last = st.sk_last.get_tensor(cute.make_layout(1))
            if et == 0:
                old = atomic_add_acq_rel(skcnt.iterator + gm, cutlass.Int32(1))
                if old == self.KS - 1:
                    skcnt[gm] = cutlass.Int32(0)
                    sk_last[0] = cutlass.Int32(1)
                else:
                    sk_last[0] = cutlass.Int32(0)
            named_barrier(3, 128)
            do_swiglu = sk_last[0]
            if do_swiglu != 0:
                _asm(None, [], "fence.acq_rel.gpu;", "~{memory}")
                for i in cutlass.range_constexpr(cute.size(r0)):
                    mm, t = cd[i]
                    if rtok[blk * self.NT + t] >= 0:
                        gv = f32(0.0)
                        uv = f32(0.0)
                        for k_s in cutlass.range_constexpr(self.KS):
                            gv = gv + gu_part[gm * self.KS + k_s, 0, t, mm]
                            uv = uv + gu_part[gm * self.KS + k_s, 1, t, mm]
                        r0[i] = gv
                        r1[i] = uv

        if do_swiglu != 0:
            self._swiglu_write_aq(st, r0, r1, cd, aq, rtok, blk, m_tile, et, gucnt)

    @cute.jit
    def _swiglu_write_aq(self, st, r0, r1, cd, aq, rtok, blk, m_tile, et, gucnt):
        f32 = cutlass.Float32
        bf = cutlass.BFloat16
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
                words = ld_shared_v4_i32(row_s + (cg + v * 8) * 2)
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
                    words = ld_shared_v4_i32(row_s + (cg + v * 8) * 2)
                    st_global_v4(dst_base + v * 8, words)
            named_barrier(3, 128)
