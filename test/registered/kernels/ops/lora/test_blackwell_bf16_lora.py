"""Blackwell BF16 multi-LoRA decode kernels built on TritonV2LoRABackend and MoeLoraRunner."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=300, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="the blackwell LoRA backend needs an SM100/SM103 GPU",
)

DEVICE = torch.device("cuda")
SLOTS = 8
RANK = 32
MIXED_RANKS = [32, 16, 0, 8, 32, 32, 24, 32]
FULL_RANKS = [32, 32, 0, 32, 32, 32, 32, 32]
SCALINGS = [1.5, 0.5, 1.0, 2.0, 1.0, 0.75, 1.25, 1.0]


def _make_backend(T, slots, *, ranks_list=MIXED_RANKS, prefill=False):
    from sglang.srt.lora.backend.triton_v2_backend import TritonV2LoRABackend
    from sglang.srt.lora.utils import Phase

    be = TritonV2LoRABackend(SLOTS, DEVICE)
    assert be.sm100_enabled
    ranks = torch.tensor(ranks_list, device=DEVICE, dtype=torch.int32)
    scales = torch.tensor(SCALINGS, device=DEVICE, dtype=torch.float32)
    tok_slots = torch.tensor(
        [(-1 if (s < 0 or ranks_list[s] == 0) else s) for s in slots.tolist()],
        device=DEVICE,
        dtype=torch.int32,
    )
    be.batch_info = SimpleNamespace(
        num_tokens=T,
        use_cuda_graph=False,
        is_prefill=prefill,
        token_slots=tok_slots,
        lora_ranks=ranks,
        scalings=scales,
    )
    be._sm100._all_dense_ranks_32 = all(r in (0, RANK) for r in ranks_list)
    be.runner.begin_batch(
        token_slots=tok_slots,
        lora_ranks=ranks,
        scalings=scales,
        num_tokens=T,
        phase=Phase.PREFILL if prefill else Phase.DECODE,
        graph_mode=False,
    )
    if not prefill:
        be._sm100._prepare_tc_segments(slots.tolist(), T, ranks_list)
    return be


def test_sm100_plan_activation_guards(monkeypatch):
    from sglang.srt.lora.backend.triton_v2_backend import TritonV2LoRABackend

    assert TritonV2LoRABackend(8, DEVICE).sm100_enabled is True
    assert TritonV2LoRABackend(16, DEVICE).sm100_enabled is False
    monkeypatch.setenv("SGLANG_BLACKWELL_BF16_LORA", "0")
    assert TritonV2LoRABackend(8, DEVICE).sm100_enabled is False


def _pool(slices, K, N, seed, *, ranks_list=MIXED_RANKS):
    """Mirror LoRAMemoryPool packed dense layout: stacked A packs [i*rk:(i+1)*rk]."""
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    a = torch.randn(SLOTS, slices * RANK, K, generator=g, device=DEVICE) * 100
    b = torch.randn(SLOTS, N, RANK, generator=g, device=DEVICE) * 100
    for s, rk in enumerate(ranks_list):
        for i in range(slices):
            a[s, i * rk : (i + 1) * rk] = (
                torch.randn(rk, K, generator=g, device=DEVICE) * K**-0.5
            )
        b[s, :, :rk] = torch.randn(N, rk, generator=g, device=DEVICE) * 0.05
    return a.bfloat16().contiguous(), b.bfloat16().contiguous()


def _reference(x, w_f32, a, b, slots, offsets, *, ranks_list=MIXED_RANKS):
    y = x.float() @ w_f32.T
    starts, ends = offsets[:-1], offsets[1:]
    for t in range(x.shape[0]):
        s = int(slots[t])
        if s < 0:
            continue
        rk = ranks_list[s]
        if rk == 0:
            continue
        for i, (lo, hi) in enumerate(zip(starts, ends)):
            z = a[s, i * rk : (i + 1) * rk].float() @ x[t].float()
            y[t, lo:hi] += SCALINGS[s] * (b[s, lo:hi, :rk].float() @ z)
    return y


@pytest.mark.parametrize("ranks_list", [MIXED_RANKS, FULL_RANKS])
@pytest.mark.parametrize(
    ("N", "K", "offsets", "T"),
    [
        (2560, 4096, (0, 2560), 1),
        (2560, 4096, (0, 2560), 8),
        (2560, 4096, (0, 2560), 64),
        (2560, 4096, (0, 2560), 256),
        (2048, 256, (0, 2048), 32),
        (4608, 2048, (0, 4096, 4352, 4608), 8),
        (4608, 2048, (0, 4096, 4352, 4608), 64),
        (2048, 2048, (0, 1024, 2048), 128),
    ],
)
def test_bf16_dense_linear(N, K, offsets, T, ranks_list):
    from sglang.srt.lora.dense.plan import DenseLoraKind

    g = torch.Generator(device=DEVICE).manual_seed(100 + N + K + T)
    x = torch.randn(T, K, generator=g, device=DEVICE, dtype=torch.bfloat16)
    w = (
        (torch.randn(N, K, generator=g, device=DEVICE) * K**-0.5)
        .bfloat16()
        .contiguous()
    )
    a, b = _pool(len(offsets) - 1, K, N, 200 + N + T, ranks_list=ranks_list)
    slots = torch.tensor(
        [(-1 if i % 7 == 0 else i % SLOTS) for i in range(T)],
        device=DEVICE,
        dtype=torch.int32,
    )
    be = _make_backend(T, slots, ranks_list=ranks_list)
    layer = SimpleNamespace(
        base_layer=SimpleNamespace(weight=w, bias=None), lora_a=a, lora_b=b
    )
    y = be.forward_with_base(
        layer,
        x,
        lambda: torch.nn.functional.linear(x, w),
        a,
        b,
        None,
        offsets,
        kind=DenseLoraKind.LINEAR,
    )
    ref = _reference(x, w.float(), a, b, slots, offsets, ranks_list=ranks_list)
    assert ((y.float() - ref).norm() / ref.norm()).item() < 5e-3


@pytest.mark.parametrize("pad_cols", [0, 32])
@pytest.mark.parametrize("T", [1, 8, 32, 64])
def test_bf16_lm_head(T, pad_cols):
    from sglang.srt.lora.dense.plan import DenseLoraKind

    N, K = 4096, 2048
    g = torch.Generator(device=DEVICE).manual_seed(300 + T + pad_cols)
    x = torch.randn(T, K, generator=g, device=DEVICE, dtype=torch.bfloat16)
    w = (
        (torch.randn(N + pad_cols, K, generator=g, device=DEVICE) * K**-0.5)
        .bfloat16()
        .contiguous()
    )
    a, b = _pool(1, K, N, 350 + T)
    slots = torch.tensor(
        [(-1 if i % 5 == 0 else i % SLOTS) for i in range(T)],
        device=DEVICE,
        dtype=torch.int32,
    )
    be = _make_backend(T, slots)
    layer = SimpleNamespace(base_layer=SimpleNamespace(weight=w, bias=None))
    offsets = (0, N)
    base_fn = lambda: torch.nn.functional.linear(x, w)
    y = be.forward_with_base(
        layer, x, base_fn, a, b, None, offsets, kind=DenseLoraKind.LM_HEAD
    )
    ref = _reference(x, w[:N].float(), a, b, slots, offsets)
    assert ((y[:, :N].float() - ref).norm() / ref.norm()).item() < 5e-3
    if pad_cols:
        pad_ref = x.float() @ w[N:].float().T
        assert ((y[:, N:].float() - pad_ref).norm() / pad_ref.norm()).item() < 5e-3
    # Pool buffers are read in place without mirrors: mutating slot 0 updates output.
    b[0].mul_(2)
    y2 = be.forward_with_base(
        layer, x, base_fn, a, b, None, offsets, kind=DenseLoraKind.LM_HEAD
    )
    ref2 = _reference(x, w[:N].float(), a, b, slots, offsets)
    assert ((y2[:, :N].float() - ref2).norm() / ref2.norm()).item() < 5e-3


@pytest.mark.parametrize("ranks_list", [MIXED_RANKS, FULL_RANKS])
@pytest.mark.parametrize("N", [512, 2048])
@pytest.mark.parametrize("T", [1, 8, 32, 64, 128])
def test_bf16_gate_up_swiglu(N, T, ranks_list):
    K = 2048
    g = torch.Generator(device=DEVICE).manual_seed(400 + N + T)
    x = torch.randn(T, K, generator=g, device=DEVICE, dtype=torch.bfloat16)
    w = (
        (torch.randn(N, K, generator=g, device=DEVICE) * K**-0.5)
        .bfloat16()
        .contiguous()
    )
    a, b = _pool(2, K, N, 450 + N + T, ranks_list=ranks_list)
    slots = torch.tensor(
        [(-1 if i % 7 == 0 else i % SLOTS) for i in range(T)],
        device=DEVICE,
        dtype=torch.int32,
    )
    be = _make_backend(T, slots, ranks_list=ranks_list)
    base = SimpleNamespace(
        weight=w,
        bias=None,
        quant_method=SimpleNamespace(
            apply=lambda bl, inp, bias=None: torch.nn.functional.linear(
                inp, bl.weight, bias
            )
        ),
    )
    layer = SimpleNamespace(
        base_layer=base, lora_a=a, lora_b=b, lora_offsets=(0, N // 2, N)
    )
    y = be.forward_gate_up_swiglu(layer, x)
    if ranks_list is MIXED_RANKS and y is None:
        # Multi-slice TLinear intentionally defers mixed r < 32 ranks to TritonV2.
        return
    assert y is not None
    gu = _reference(x, w.float(), a, b, slots, (0, N // 2, N), ranks_list=ranks_list)
    ref = torch.nn.functional.silu(gu[:, : N // 2]) * gu[:, N // 2 :]
    assert ((y.float() - ref).norm() / ref.norm()).item() < 5e-3


def test_prefill_runs_triton_v2_end_to_end():
    from sglang.srt.lora.dense.plan import DenseLoraKind

    T, N, K = 32, 2048, 2048
    g = torch.Generator(device=DEVICE).manual_seed(501)
    x = torch.randn(T, K, generator=g, device=DEVICE, dtype=torch.bfloat16)
    w = (
        (torch.randn(N, K, generator=g, device=DEVICE) * K**-0.5)
        .bfloat16()
        .contiguous()
    )
    a, b = _pool(1, K, N, 502)
    slots = torch.tensor(
        [(-1 if i % 6 == 0 else i % SLOTS) for i in range(T)],
        device=DEVICE,
        dtype=torch.int32,
    )
    be = _make_backend(T, slots, prefill=True)
    layer = SimpleNamespace(base_layer=SimpleNamespace(weight=w, bias=None))
    y = be.forward_with_base(
        layer,
        x,
        lambda: torch.nn.functional.linear(x, w),
        a,
        b,
        None,
        (0, N),
        kind=DenseLoraKind.LINEAR,
    )
    ref = _reference(x, w.float(), a, b, slots, (0, N))
    assert ((y.float() - ref).norm() / ref.norm()).item() < 5e-3


@pytest.mark.parametrize(
    ("qh", "kvh", "hd", "rot", "gated", "mrope", "T"),
    [
        (8, 2, 128, 128, False, False, 16),
        (8, 1, 256, 64, True, True, 1),
        (8, 1, 256, 64, True, True, 32),
    ],
)
def test_bf16_qkv_attention_inputs(qh, kvh, hd, rot, gated, mrope, T):
    from sglang.srt.lora.utils import AttentionInputSpec

    class MHATokenToKVPool:
        def __init__(self, k, v):
            self._kv = (k, v)

        def get_kv_buffer(self, _lid):
            return self._kv

    class RotaryEmbedding:
        def __init__(self, rotary_dim, cos_sin_cache):
            self.rotary_dim = rotary_dim
            self.is_neox_style = True
            self.cos_sin_cache = cos_sin_cache
            self.axis_map = None

    class MRotaryEmbedding(RotaryEmbedding):
        def __init__(self, rotary_dim, cos_sin_cache, axis_map):
            super().__init__(rotary_dim, cos_sin_cache)
            self.axis_map = axis_map

    K = 2048
    qw = qh * hd * (2 if gated else 1)
    kv = kvh * hd
    N = qw + 2 * kv
    offsets = (0, qw, qw + kv, N)
    g = torch.Generator(device=DEVICE).manual_seed(550 + hd + T)
    x = torch.randn(T, K, generator=g, device=DEVICE, dtype=torch.bfloat16)
    w = (
        (torch.randn(N, K, generator=g, device=DEVICE) * K**-0.5)
        .bfloat16()
        .contiguous()
    )
    a, b = _pool(3, K, N, 560 + hd + T, ranks_list=FULL_RANKS)
    slots = torch.tensor(
        [(-1 if i % 5 == 0 else i % SLOTS) for i in range(T)],
        device=DEVICE,
        dtype=torch.int32,
    )
    be = _make_backend(T, slots, ranks_list=FULL_RANKS)
    qn_w = torch.randn(hd, generator=g, device=DEVICE, dtype=torch.bfloat16)
    kn_w = torch.randn(hd, generator=g, device=DEVICE, dtype=torch.bfloat16)
    max_pos = 128
    ang = torch.randn(max_pos, rot // 2, generator=g, device=DEVICE)
    cs = torch.cat([ang.cos(), ang.sin()], dim=-1).contiguous()
    axis = [0] * (rot // 4) + [1] * (rot // 8) + [2] * (rot // 2 - 3 * (rot // 8))
    pos = (
        torch.randint(0, max_pos, (3, T), generator=g, device=DEVICE)
        if mrope
        else torch.randint(0, max_pos, (T,), generator=g, device=DEVICE)
    )
    loc = torch.randperm(64, generator=g, device=DEVICE)[:T]
    kc = torch.zeros(64, kvh, hd, device=DEVICE, dtype=torch.bfloat16)
    vc = torch.zeros(64, kvh, hd, device=DEVICE, dtype=torch.bfloat16)
    rope = MRotaryEmbedding(rot, cs, axis) if mrope else RotaryEmbedding(rot, cs)
    spec = AttentionInputSpec(
        positions=pos,
        forward_batch=SimpleNamespace(
            out_cache_loc=loc,
            token_to_kv_pool=MHATokenToKVPool(kc, vc),
        ),
        layer_id=0,
        num_heads=qh,
        num_kv_heads=kvh,
        head_dim=hd,
        q_norm=SimpleNamespace(weight=qn_w, variance_epsilon=1e-6),
        k_norm=SimpleNamespace(weight=kn_w, variance_epsilon=1e-6),
        rotary_emb=rope,
        gated=gated,
    )
    layer = SimpleNamespace(
        base_layer=SimpleNamespace(weight=w, bias=None),
        lora_a=a,
        lora_b=b,
        lora_offsets=offsets,
    )
    got = be.forward_attention_inputs(layer, x, spec)
    assert got is not None
    q_out, gate_out = got

    def _norm(t, gamma):
        return t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma.float()

    def _rope(t):
        out = t.clone()
        half = rot // 2
        if mrope:
            c = torch.stack(
                [cs[pos[ax], j] for j, ax in enumerate(axis)], dim=-1
            ).unsqueeze(1)
            s = torch.stack(
                [cs[pos[ax], half + j] for j, ax in enumerate(axis)], dim=-1
            ).unsqueeze(1)
        else:
            c = cs[pos, :half].unsqueeze(1)
            s = cs[pos, half:].unsqueeze(1)
        x1, x2 = out[..., :half].clone(), out[..., half:rot].clone()
        out[..., :half] = x1 * c - x2 * s
        out[..., half:rot] = x2 * c + x1 * s
        return out

    qkv = _reference(x, w.float(), a, b, slots, offsets, ranks_list=FULL_RANKS)
    if gated:
        qg = qkv[:, :qw].view(T, qh, 2, hd)
        q_ref = _rope(_norm(qg[:, :, 0], qn_w)).reshape(T, qh * hd)
        gate_ref = qg[:, :, 1].reshape(T, qh * hd)
        assert ((gate_out.float() - gate_ref).norm() / gate_ref.norm()).item() < 5e-3
    else:
        q_ref = _rope(_norm(qkv[:, :qw].view(T, qh, hd), qn_w)).reshape(T, qh * hd)
        assert gate_out is None
    k_ref = _rope(_norm(qkv[:, qw : qw + kv].view(T, kvh, hd), kn_w))
    v_ref = qkv[:, qw + kv :].view(T, kvh, hd)
    assert ((q_out.float() - q_ref).norm() / q_ref.norm()).item() < 5e-3
    assert ((kc[loc].float() - k_ref).norm() / k_ref.norm()).item() < 5e-3
    assert ((vc[loc].float() - v_ref).norm() / v_ref.norm()).item() < 5e-3


@pytest.mark.parametrize(
    ("E", "I", "H", "K", "S"), [(16, 256, 2048, 2, 3), (32, 512, 2048, 4, 8)]
)
@pytest.mark.parametrize(("T", "all_base"), [(1, True), (64, False), (96, False)])
def test_mega_bf16_moe_decode_and_refresh(E, I, H, K, S, T, all_base):
    from sglang.srt.lora.backend.blackwell import mega_bf16
    from sglang.srt.lora.moe.runner import MoeLoraBatch

    R = 32
    g = torch.Generator(device="cuda").manual_seed(600 + E + I + T + S + int(all_base))
    rand = lambda *shape: (
        torch.randn(*shape, device="cuda", generator=g) * 0.05
    ).bfloat16()
    x = rand(T, H)
    base = SimpleNamespace(
        w13_weight=rand(E, 2 * I, H),
        w2_weight=rand(E, H, I),
        num_local_experts=E,
    )
    runner = mega_bf16.MegaBf16DecodeRunner(base, top_k=K, routed_scaling_factor=1.0)
    a_gu = rand(S, E, 2 * R, H)
    b_gu = rand(S, E, 2 * I, R)
    a_d = rand(S, E, R, I)
    b_d = rand(S, E, H, R)
    ids = (
        torch.rand(T, E, device="cuda", generator=g)
        .argsort(-1)[:, :K]
        .contiguous()
        .int()
    )
    weights = torch.softmax(torch.randn(T, K, device="cuda", generator=g), -1)
    slots = (
        torch.full((T,), -1, device="cuda", dtype=torch.int32)
        if all_base
        else torch.tensor(
            [(-1 if i % 4 == 0 else i % S) for i in range(T)],
            device="cuda",
            dtype=torch.int32,
        )
    )
    dispatch = SimpleNamespace(
        hidden_states=x, topk_output=SimpleNamespace(topk_ids=ids, topk_weights=weights)
    )
    batch = MoeLoraBatch(
        gate_up_lora_a=a_gu,
        gate_up_lora_b=b_gu,
        down_lora_a=a_d,
        down_lora_b=b_d,
        token_lora_mapping=slots,
        use_cuda_graph=False,
        is_prefill=False,
    )

    # Prefill must return None so MoeLoraRunner falls through to lora_cutedsl.
    prefill_batch = MoeLoraBatch(
        gate_up_lora_a=a_gu,
        gate_up_lora_b=b_gu,
        down_lora_a=a_d,
        down_lora_b=b_d,
        token_lora_mapping=slots,
        use_cuda_graph=False,
        is_prefill=True,
    )
    assert runner.run(dispatch, prefill_batch) is None

    def ref_fn():
        out = torch.zeros(T, H, device="cuda")
        for t in range(T):
            s = int(slots[t])
            xx = x[t].float()
            for j in range(K):
                e = int(ids[t, j])
                gu = base.w13_weight[e].float() @ xx
                if s >= 0:
                    gu[:I] += b_gu[s, e, :I].float() @ (a_gu[s, e, :R].float() @ xx)
                    gu[I:] += b_gu[s, e, I:].float() @ (a_gu[s, e, R:].float() @ xx)
                act = (torch.nn.functional.silu(gu[:I]) * gu[I:]).bfloat16().float()
                out_e = base.w2_weight[e].float() @ act
                if s >= 0:
                    out_e = out_e + b_d[s, e].float() @ (a_d[s, e].float() @ act)
                out[t] += weights[t, j] * out_e
        return out

    y = runner.run(dispatch, batch)
    assert y is not None
    torch.testing.assert_close(y.float(), ref_fn(), atol=0.005, rtol=0.03)

    if not all_base and T == 64:
        for _ in range(2):
            runner.run(dispatch, batch)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_out = runner.run(dispatch, batch)
        graph.replay()
        torch.cuda.synchronize()
        before = g_out.clone()
        b_gu[2].mul_(2)
        b_d[2].mul_(2)
        mega_bf16.refresh_mirrors(f"refresh-{E}-{I}-{T}-{S}")
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(g_out.float(), ref_fn(), atol=0.005, rtol=0.03)
        assert torch.equal(before[slots != 2], g_out[slots != 2])
        assert not torch.equal(before[slots == 2], g_out[slots == 2])


@pytest.mark.parametrize(
    "N,K,T,rows,pairing,epi,force_ks2",
    [
        (2048, 256, 32, (2048,), "none", "linear", False),
        (2048, 256, 32, (2048,), "none", "linear", True),
        (4096, 4096, 64, (4096,), "none", "linear", False),
        (4096, 2048, 64, (2048, 4096), "halves", "silu_mul", False),
        (4096, 2048, 256, (2048, 4096), "halves", "silu_mul", False),
        (4608, 2048, 64, (4096, 4352, 4608), "none", "linear", False),
        (2048, 2048, 64, (2048,), "adjacent", "linear", False),
    ],
)
def test_tlinear_dynamic_active_slot_mask_cuda_graph(
    N, K, T, rows, pairing, epi, force_ks2
):
    from sglang.srt.lora.backend.blackwell import tlinear
    from sglang.srt.lora.backend.blackwell.runner import FusedProjection

    dev = torch.device("cuda")
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    g = torch.Generator(device=dev).manual_seed(77)
    SL = 8
    slices = len(rows)
    w = (torch.randn(N, K, device=dev, generator=g) * 0.03).bfloat16().contiguous()
    x = (torch.randn(T, K, device=dev, generator=g) * 0.5).bfloat16().contiguous()
    a = (
        (torch.randn(SL, slices * 32, K, device=dev, generator=g) * 0.03)
        .bfloat16()
        .contiguous()
    )
    b = (torch.randn(SL, N, 32, device=dev, generator=g) * 0.03).bfloat16().contiguous()
    bm = b.permute(1, 0, 2).reshape(N, SL * 32).contiguous()
    ranks = (
        torch.full((SL,), 32, dtype=torch.int32, device=dev)
        if slices > 1
        else torch.tensor([32, 16, 32, 0, 32, 8, 32, 32], dtype=torch.int32, device=dev)
    )
    scales = torch.linspace(0.5, 1.5, SL, dtype=torch.float32, device=dev)

    if force_ks2:
        op = tlinear.TLinear(
            N, K, T, rows, 2, 2, None, SL, pairing=pairing, cluster=2, epi=epi, tile_t=T
        )
    else:
        ks, a_sp, C, tt = tlinear.plan_bf16_v1(N, K, rows, SL, sms, T, pairing, epi)
        op = tlinear.TLinear(
            N,
            K,
            T,
            rows,
            ks,
            a_sp,
            None,
            SL,
            pairing=pairing,
            cluster=C,
            epi=epi,
            tile_t=tt,
        )
    fn = FusedProjection(op, dev)
    y = torch.empty(
        T, N // 2 if epi == "silu_mul" else N, device=dev, dtype=torch.bfloat16
    )
    slots_buf = torch.zeros(T, dtype=torch.int32, device=dev)
    mask_buf = torch.full((1,), 0xFF, dtype=torch.int32, device=dev)

    fn(w, x, a, bm, slots_buf, ranks, scales, y, active_mask=mask_buf)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn(w, x, a, bm, slots_buf, ranks, scales, y, active_mask=mask_buf)

    patterns = [
        torch.full((T,), -1, dtype=torch.int32, device=dev),
        torch.zeros((T,), dtype=torch.int32, device=dev),
        torch.full((T,), 7, dtype=torch.int32, device=dev),
        torch.where(torch.arange(T, device=dev) % 2 == 0, 0, 5).int(),
        torch.full((T,), 3, dtype=torch.int32, device=dev),
        torch.arange(T, device=dev, dtype=torch.int32) % SL,
        torch.full((T,), -1, dtype=torch.int32, device=dev),
    ]
    all_ones = torch.full((1,), 0xFF, dtype=torch.int32, device=dev)
    for sl_t in patterns:
        slots_buf.copy_(sl_t)
        m = 0
        for s_i in range(SL):
            if int((sl_t == s_i).any().item()) and int(ranks[s_i].item()) > 0:
                m |= 1 << s_i
        mask_buf.fill_(m)
        graph.replay()
        y_all = torch.empty_like(y)
        fn(w, x, a, bm, sl_t, ranks, scales, y_all, active_mask=all_ones)
        torch.cuda.synchronize()
        assert torch.equal(y, y_all)


@pytest.mark.parametrize("T,silu_mul", [(128, False), (256, False), (256, True)])
def test_midhigh_tc_single_adapter_m_tiling(T, silu_mul):
    from sglang.srt.lora.backend.blackwell.small_m_bf16 import MidHighTCLoRARunner

    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(91)
    SL, N, K = 8, 2048, 4096
    rows = (N // 2, N) if silu_mul else (N,)
    slices = len(rows)
    w = (torch.randn(N, K, device=dev, generator=g) * 0.03).bfloat16().contiguous()
    x = (torch.randn(T, K, device=dev, generator=g) * 0.5).bfloat16().contiguous()
    a = (
        (torch.randn(SL, slices * 32, K, device=dev, generator=g) * 0.03)
        .bfloat16()
        .contiguous()
    )
    b = (torch.randn(SL, N, 32, device=dev, generator=g) * 0.03).bfloat16().contiguous()
    ranks = torch.full((SL,), 32, dtype=torch.int32, device=dev)
    scales = torch.full((SL,), 0.75, dtype=torch.float32, device=dev)

    # All T tokens assigned to single adapter slot 2 (exercises M-tile parallelism).
    seg_indptr = torch.zeros(SL + 2, dtype=torch.int32, device=dev)
    seg_indptr[3:] = T
    seg_wi = torch.tensor(list(range(SL)) + [-1], dtype=torch.int32, device=dev)
    perm = torch.arange(T, dtype=torch.int32, device=dev)

    runner = MidHighTCLoRARunner(dev, max_t=256)
    out = runner.forward(
        x,
        lambda: torch.nn.functional.linear(x, w),
        a,
        b,
        seg_indptr,
        seg_wi,
        perm,
        ranks,
        scales,
        SL + 1,
        rows,
        silu_mul=silu_mul,
    )
    ref = torch.nn.functional.linear(x.float(), w.float())
    if silu_mul:
        half = N // 2
        g_ref = ref[:, :half] + 0.75 * (
            (x.float() @ a[2, :32].float().T) @ b[2, :half].float().T
        )
        u_ref = ref[:, half:] + 0.75 * (
            (x.float() @ a[2, 32:].float().T) @ b[2, half:].float().T
        )
        ref = torch.nn.functional.silu(g_ref) * u_ref
    else:
        ref = ref + 0.75 * ((x.float() @ a[2].float().T) @ b[2].float().T)
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)


def test_dual_stream_shared_expert_sm_split_and_midhigh_fallback():
    from sglang.srt.lora.backend.blackwell import mega_bf16, tlinear
    from sglang.srt.lora.backend.blackwell.dense_decode import BlackwellBf16DenseDecode
    from sglang.srt.lora.dense.plan import DenseLoraKind
    from sglang.srt.lora.utils import Phase

    dev = torch.device("cuda")
    cap = mega_bf16.SHARED_EXPERT_RESERVED_SMS

    # Shared expert gate_up (I=256, 512) and down (I=256, 512) must fit in C=1 <= reserved SMs.
    for N, K, rows, pair, epi in [
        (512, 2048, (256, 512), "halves", "silu_mul"),
        (1024, 2048, (512, 1024), "halves", "silu_mul"),
        (2048, 256, (2048,), "none", "linear"),
        (2048, 512, (2048,), "none", "linear"),
    ]:
        ks, a_sp, C, tt = tlinear.plan_bf16_v1(
            N, K, rows, 8, cap, 64, pair, epi, max_cluster=1
        )
        op = tlinear.TLinear(
            N,
            K,
            64,
            rows,
            ks,
            a_sp,
            None,
            8,
            pairing=pair,
            cluster=C,
            epi=epi,
            tile_t=tt,
        )
        assert op.C == 1 and op.grid <= cap

    # Larger shared_expert (N=4096) exceeds 20 SMs -> must fall back to MidHighTC, not None!
    T, N, K, SL = 64, 4096, 512, 8
    slots = torch.arange(T, dtype=torch.int32, device=dev) % SL
    ranks = torch.full((SL,), 32, dtype=torch.int32, device=dev)
    scales = torch.ones((SL,), dtype=torch.float32, device=dev)
    batch = SimpleNamespace(
        num_tokens=T,
        token_slots=slots,
        lora_ranks=ranks,
        scalings=scales,
        use_cuda_graph=False,
    )
    backend = SimpleNamespace(
        device=dev,
        max_loras_per_batch=SL,
        batch_info=batch,
        runner=SimpleNamespace(phase=Phase.DECODE),
    )
    sm100 = BlackwellBf16DenseDecode(backend)
    sm100.on_prepare_batch(
        [i % SL for i in range(T)], [32] * SL, use_prefill_cuda_graph=False
    )
    w = (torch.randn(N, K, device=dev) * 0.02).bfloat16().contiguous()
    x = torch.randn(T, K, device=dev, dtype=torch.bfloat16)
    a = (torch.randn(SL, 32, K, device=dev) * 0.02).bfloat16().contiguous()
    b = (torch.randn(SL, N, 32, device=dev) * 0.02).bfloat16().contiguous()
    layer = SimpleNamespace(base_layer=SimpleNamespace(weight=w, bias=None))
    sm100._tlinear_max_grid = cap
    try:
        out = sm100.forward_with_base(
            layer,
            x,
            lambda: torch.nn.functional.linear(x, w),
            a,
            b,
            [0, N],
            kind=DenseLoraKind.LINEAR,
        )
    finally:
        sm100._tlinear_max_grid = None
    assert out is not None and out.shape == (T, N)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
