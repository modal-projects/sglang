"""Blackwell BF16 multi-LoRA decode kernels built on TritonV2LoRABackend and MoeLoraRunner."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch
import triton
import triton.language as tl

from sglang.kernels.ops.lora.common.routing import build_route
from sglang.kernels.ops.lora.moe.activation_delta import act_delta
from sglang.kernels.ops.lora.moe.fused_act import fused_b_act
from sglang.srt.lora.backend.blackwell import mega_bf16, tlinear
from sglang.srt.lora.backend.blackwell.dense_decode import SHARED_EXPERT_RESERVED_SMS
from sglang.srt.lora.backend.blackwell.runner import FusedProjection
from sglang.srt.lora.backend.blackwell.small_m_bf16 import MidHighTCLoRARunner
from sglang.srt.lora.backend.triton_v2_backend import TritonV2LoRABackend
from sglang.srt.lora.dense.plan import DenseLoraKind
from sglang.srt.lora.moe.runner import MoeLoraBatch
from sglang.srt.lora.utils import AttentionInputSpec, Phase
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=300, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="the blackwell LoRA backend needs an SM100/SM103 GPU",
)

DEVICE = torch.device("cuda")
SLOTS = 8
RANK = 32
MIXED_RANKS = [32, 16, 0, 7, 32, 8, 24, 32]
FULL_RANKS = [32, 32, 0, 32, 32, 32, 32, 32]
SCALINGS = [1.5, 0.5, 1.0, 2.0, 1.0, 0.75, 1.25, 1.0]


def _make_backend(T, slots, *, ranks_list=MIXED_RANKS, prefill=False, n_slots=SLOTS):
    be = TritonV2LoRABackend(n_slots, DEVICE)
    assert be.sm100_enabled
    ranks = torch.tensor(ranks_list[:n_slots], device=DEVICE, dtype=torch.int32)
    scales = torch.tensor(SCALINGS[:n_slots], device=DEVICE, dtype=torch.float32)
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
    be.runner.begin_batch(
        token_slots=tok_slots,
        lora_ranks=ranks,
        scalings=scales,
        num_tokens=T,
        phase=Phase.PREFILL if prefill else Phase.DECODE,
        graph_mode=False,
    )
    if not prefill:
        be._sm100._prepare_tc_segments(slots.tolist(), T, ranks_list[:n_slots])
    return be


def _pool(slices, K, N, seed, *, ranks_list=MIXED_RANKS, n_slots=SLOTS):
    """Mirror LoRAMemoryPool packed dense layout: stacked A packs [i*rk:(i+1)*rk]."""
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    a = torch.randn(n_slots, slices * RANK, K, generator=g, device=DEVICE) * 100
    b = torch.randn(n_slots, N, RANK, generator=g, device=DEVICE) * 100
    for s, rk in enumerate(ranks_list[:n_slots]):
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


def test_sm100_plan_activation_guards(monkeypatch):
    assert TritonV2LoRABackend(8, DEVICE).sm100_enabled is True
    assert TritonV2LoRABackend(16, DEVICE).sm100_enabled is False
    monkeypatch.setenv("SGLANG_BLACKWELL_BF16_LORA", "0")
    assert TritonV2LoRABackend(8, DEVICE).sm100_enabled is False


@pytest.mark.parametrize(
    ("N", "K", "offsets", "T", "ranks_list"),
    [
        (2560, 4096, (0, 2560), 1, MIXED_RANKS),
        (2560, 4096, (0, 2560), 8, MIXED_RANKS),
        (2560, 4096, (0, 2560), 64, MIXED_RANKS),
        (2560, 4096, (0, 2560), 256, MIXED_RANKS),
        (2048, 256, (0, 2048), 32, MIXED_RANKS),
        (4608, 2048, (0, 4096, 4352, 4608), 8, MIXED_RANKS),
        (4608, 2048, (0, 4096, 4352, 4608), 64, MIXED_RANKS),
        (4608, 2048, (0, 4096, 4352, 4608), 64, FULL_RANKS),
        (2048, 2048, (0, 1024, 2048), 128, MIXED_RANKS),
        (2048, 2048, (0, 1024, 2048), 128, FULL_RANKS),
    ],
)
def test_bf16_dense_linear(N, K, offsets, T, ranks_list):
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


@pytest.mark.parametrize(("T", "pad_cols"), [(1, 0), (8, 32), (64, 0), (64, 32)])
def test_bf16_lm_head(T, pad_cols):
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

    def base_fn():
        return torch.nn.functional.linear(x, w)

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


@pytest.mark.parametrize(
    ("N", "T", "ranks_list"),
    [
        (512, 1, MIXED_RANKS),
        (2048, 8, MIXED_RANKS),
        (512, 32, MIXED_RANKS),
        (2048, 32, MIXED_RANKS),
        (2048, 64, FULL_RANKS),
        (512, 128, FULL_RANKS),
        (2048, 128, MIXED_RANKS),
    ],
)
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
    assert y is not None
    gu = _reference(x, w.float(), a, b, slots, (0, N // 2, N), ranks_list=ranks_list)
    ref = torch.nn.functional.silu(gu[:, : N // 2]) * gu[:, N // 2 :]
    assert ((y.float() - ref).norm() / ref.norm()).item() < 5e-3


def test_prefill_runs_triton_v2_end_to_end():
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
    ("qh", "kvh", "hd", "rot", "gated", "mrope", "T", "ranks_list"),
    [
        (8, 2, 128, 128, False, False, 16, MIXED_RANKS),
        (8, 1, 256, 64, True, True, 1, FULL_RANKS),
        (8, 1, 256, 64, True, True, 32, MIXED_RANKS),
    ],
)
def test_bf16_qkv_attention_inputs(qh, kvh, hd, rot, gated, mrope, T, ranks_list):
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
    a, b = _pool(3, K, N, 560 + hd + T, ranks_list=ranks_list)
    slots = torch.tensor(
        [(-1 if i % 5 == 0 else i % SLOTS) for i in range(T)],
        device=DEVICE,
        dtype=torch.int32,
    )
    be = _make_backend(T, slots, ranks_list=ranks_list)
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

    qkv = _reference(x, w.float(), a, b, slots, offsets, ranks_list=ranks_list)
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
    R = 32
    g = torch.Generator(device=DEVICE).manual_seed(600 + E + I + T + S + int(all_base))

    def rand(*shape):
        return (torch.randn(*shape, device=DEVICE, generator=g) * 0.05).bfloat16()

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
        torch.rand(T, E, device=DEVICE, generator=g)
        .argsort(-1)[:, :K]
        .contiguous()
        .int()
    )
    weights = torch.softmax(torch.randn(T, K, device=DEVICE, generator=g), -1)
    slots = (
        torch.full((T,), -1, device=DEVICE, dtype=torch.int32)
        if all_base
        else torch.tensor(
            [(-1 if i % 4 == 0 else i % S) for i in range(T)],
            device=DEVICE,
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
        out = torch.zeros(T, H, device=DEVICE)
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


@triton.jit
def _store_ids_after_launching_dependents(src, dst, spins, K: tl.constexpr):
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    k = tl.arange(0, K)
    ids = tl.load(src + k)
    for _ in range(spins):
        ids = tl.maximum(ids, tl.load(src + k, volatile=True))
    tl.store(dst + k, ids)


def test_mega_route_waits_for_ids_stored_after_the_router_launches_dependents():
    E, K = 512, 8
    prep = mega_bf16.PrepBF16(2, K, E, 2048, 512, 1, 32, DEVICE, nt=8)
    src = torch.zeros(K, device=DEVICE, dtype=torch.int32)
    ids = torch.zeros(1, K, device=DEVICE, dtype=torch.int32)
    slots = torch.full((1,), -1, device=DEVICE, dtype=torch.int32)

    def route():
        _store_ids_after_launching_dependents[(1,)](
            src, ids, 100_000, K=K, num_warps=1, launch_pdl=True
        )
        prep.route(ids, slots)

    route()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        route()
    for first in (3, 200, 40):
        src.copy_(torch.arange(first, first + K, device=DEVICE, dtype=torch.int32))
        graph.replay()
        torch.cuda.synchronize()
        assert prep.blk_expert[:K].tolist() == src.tolist()


@pytest.mark.parametrize(
    "N,K,T,rows,pairing,epi,force_ks2",
    [
        (2048, 256, 32, (2048,), "none", "linear", False),
        (2048, 256, 32, (2048,), "none", "linear", True),
        (4096, 2048, 64, (2048, 4096), "halves", "silu_mul", False),
        (4096, 2048, 256, (2048, 4096), "halves", "silu_mul", False),
        (4608, 2048, 64, (4096, 4352, 4608), "none", "linear", False),
        (2048, 2048, 64, (2048,), "adjacent", "linear", False),
    ],
)
def test_tlinear_dynamic_active_slot_mask_and_packed_ranks_cuda_graph(
    N, K, T, rows, pairing, epi, force_ks2
):
    sms = torch.cuda.get_device_properties(DEVICE).multi_processor_count
    g = torch.Generator(device=DEVICE).manual_seed(77 + N + T)
    slices = len(rows)
    offsets = (0, *rows)
    w = (torch.randn(N, K, device=DEVICE, generator=g) * 0.03).bfloat16().contiguous()
    x = (torch.randn(T, K, device=DEVICE, generator=g) * 0.5).bfloat16().contiguous()
    a, b = _pool(slices, K, N, 900 + N + T, ranks_list=MIXED_RANKS)
    bm = b.permute(1, 0, 2).reshape(N, SLOTS * RANK).contiguous()
    # Capture with ranks=0 (matching decode CUDA graph capture), then replay MIXED_RANKS.
    ranks_buf = torch.zeros(SLOTS, dtype=torch.int32, device=DEVICE)
    scales = torch.tensor(SCALINGS, dtype=torch.float32, device=DEVICE)

    if force_ks2:
        op = tlinear.TLinear(
            N,
            K,
            T,
            rows,
            2,
            2,
            None,
            SLOTS,
            pairing=pairing,
            cluster=2,
            epi=epi,
            tile_t=T,
        )
    else:
        ks, a_sp, C, tt = tlinear.plan_bf16_v1(N, K, rows, SLOTS, sms, T, pairing, epi)
        op = tlinear.TLinear(
            N,
            K,
            T,
            rows,
            ks,
            a_sp,
            None,
            SLOTS,
            pairing=pairing,
            cluster=C,
            epi=epi,
            tile_t=tt,
        )
    fn = FusedProjection(op, DEVICE)
    y = torch.empty(
        T, N // 2 if epi == "silu_mul" else N, device=DEVICE, dtype=torch.bfloat16
    )
    y2 = torch.empty_like(y)
    slots_buf = torch.zeros(T, dtype=torch.int32, device=DEVICE)
    mask_buf = torch.zeros(1, dtype=torch.int32, device=DEVICE)

    fn(w, x, a, bm, slots_buf, ranks_buf, scales, y, active_mask=mask_buf)
    torch.cuda.synchronize()
    # Back-to-back calls sharing one FusedProjection stress PDL `ready` ordering.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn(w, x, a, bm, slots_buf, ranks_buf, scales, y, active_mask=mask_buf)
        fn(w, x, a, bm, slots_buf, ranks_buf, scales, y2, active_mask=mask_buf)

    ranks_buf.copy_(torch.tensor(MIXED_RANKS, dtype=torch.int32, device=DEVICE))
    patterns = [
        torch.full((T,), -1, dtype=torch.int32, device=DEVICE),
        torch.zeros((T,), dtype=torch.int32, device=DEVICE),
        torch.full((T,), 3, dtype=torch.int32, device=DEVICE),  # odd rank r=7
        torch.where(torch.arange(T, device=DEVICE) % 2 == 0, 1, 6).int(),
        torch.full((T,), 2, dtype=torch.int32, device=DEVICE),  # rank 0
        torch.arange(T, device=DEVICE, dtype=torch.int32) % SLOTS,
        torch.full((T,), -1, dtype=torch.int32, device=DEVICE),
    ]
    all_ones = torch.full((1,), 0xFF, dtype=torch.int32, device=DEVICE)
    for sl_t in patterns:
        slots_buf.copy_(sl_t)
        m = 0
        for s_i in range(SLOTS):
            if int((sl_t == s_i).any().item()) and MIXED_RANKS[s_i] > 0:
                m |= 1 << s_i
        mask_buf.fill_(m)
        graph.replay()
        y_all = torch.empty_like(y)
        fn(w, x, a, bm, sl_t, ranks_buf, scales, y_all, active_mask=all_ones)
        torch.cuda.synchronize()
        assert torch.equal(y, y_all)
        assert torch.equal(y2, y_all)
        ref = _reference(x, w.float(), a, b, sl_t, offsets, ranks_list=MIXED_RANKS)
        if epi == "silu_mul":
            ref = torch.nn.functional.silu(ref[:, : N // 2]) * ref[:, N // 2 :]
        assert ((y.float() - ref).norm() / ref.norm()).item() < 5e-3


@pytest.mark.parametrize("silu_mul", [False, True])
def test_midhigh_tc_single_adapter_and_padded_graph_tail(silu_mul):
    T, raw_bs, N, K = 256, 193, 2048, 4096
    g = torch.Generator(device=DEVICE).manual_seed(91 + int(silu_mul))
    rows = (N // 2, N) if silu_mul else (N,)
    slices = len(rows)
    w = (torch.randn(N, K, device=DEVICE, generator=g) * 0.03).bfloat16().contiguous()
    x = (torch.randn(T, K, device=DEVICE, generator=g) * 0.5).bfloat16().contiguous()
    a, b = _pool(slices, K, N, 950 + int(silu_mul), ranks_list=FULL_RANKS)
    ranks = torch.tensor(FULL_RANKS, dtype=torch.int32, device=DEVICE)
    scales = torch.tensor(SCALINGS, dtype=torch.float32, device=DEVICE)

    # All raw_bs tokens on single slot 4 (M-tile parallelism); [raw_bs:T] padded tail.
    seg_indptr = torch.zeros(SLOTS + 2, dtype=torch.int32, device=DEVICE)
    seg_indptr[5:] = raw_bs
    seg_wi = torch.tensor(list(range(SLOTS)) + [-1], dtype=torch.int32, device=DEVICE)
    perm = torch.arange(T, dtype=torch.int32, device=DEVICE)

    runner = MidHighTCLoRARunner(DEVICE, max_t=T)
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
        SLOTS + 1,
        rows,
        silu_mul=silu_mul,
    )
    assert torch.isfinite(out).all()
    slots = torch.full((raw_bs,), 4, dtype=torch.int32, device=DEVICE)
    ref = _reference(
        x[:raw_bs], w.float(), a, b, slots, (0, *rows), ranks_list=FULL_RANKS
    )
    if silu_mul:
        ref = torch.nn.functional.silu(ref[:, : N // 2]) * ref[:, N // 2 :]
        assert torch.all(out[raw_bs:] == 0)
    assert ((out[:raw_bs].float() - ref).norm() / ref.norm()).item() < 5e-3


def test_dual_stream_sm_split_unaligned_slots_and_fallback_guards():
    cap = SHARED_EXPERT_RESERVED_SMS
    for N, K, rows, pair, epi in [
        (512, 2048, (256, 512), "halves", "silu_mul"),
        (1024, 2048, (512, 1024), "halves", "silu_mul"),
        (2048, 256, (2048,), "none", "linear"),
        (2048, 512, (2048,), "none", "linear"),
    ]:
        ks, a_sp, C, tt = tlinear.plan_bf16_v1(
            N, K, rows, SLOTS, cap, 64, pair, epi, max_cluster=1
        )
        op = tlinear.TLinear(
            N,
            K,
            64,
            rows,
            ks,
            a_sp,
            None,
            SLOTS,
            pairing=pair,
            cluster=C,
            epi=epi,
            tile_t=tt,
        )
        assert op.C == 1 and op.grid <= cap

    # Larger shared_expert (N=4096) exceeds reserved SMs -> MidHighTC fallback with parity.
    T, N, K = 64, 4096, 512
    g = torch.Generator(device=DEVICE).manual_seed(980)
    x = torch.randn(T, K, generator=g, device=DEVICE, dtype=torch.bfloat16)
    w = (
        (torch.randn(N, K, generator=g, device=DEVICE) * K**-0.5)
        .bfloat16()
        .contiguous()
    )
    a, b = _pool(1, K, N, 981)
    slots = torch.arange(T, dtype=torch.int32, device=DEVICE) % SLOTS
    be = _make_backend(T, slots)
    layer = SimpleNamespace(base_layer=SimpleNamespace(weight=w, bias=None))
    be._sm100._tlinear_max_grid = cap
    try:
        out = be._sm100.forward_with_base(
            layer,
            x,
            lambda: torch.nn.functional.linear(x, w),
            a,
            b,
            (0, N),
            kind=DenseLoraKind.LINEAR,
        )
    finally:
        be._sm100._tlinear_max_grid = None
    assert out is not None
    ref = _reference(x, w.float(), a, b, slots, (0, N))
    assert ((out.float() - ref).norm() / ref.norm()).item() < 5e-3

    # Non-multiple-of-4 max_loras_per_batch (=3) produces 4-byte-aligned batch.scalings.
    be3 = TritonV2LoRABackend(3, DEVICE)
    assert be3.sm100_enabled
    be3.init_decode_cuda_graph_batch_info(32, 1)
    T3, N3, K3 = 32, 2048, 256
    x3 = torch.randn(T3, K3, generator=g, device=DEVICE, dtype=torch.bfloat16)
    w3 = (
        (torch.randn(N3, K3, generator=g, device=DEVICE) * K3**-0.5)
        .bfloat16()
        .contiguous()
    )
    a3, b3 = _pool(1, K3, N3, 982, n_slots=3)
    wi3 = [i % 3 for i in range(T3)]
    be3.prepare_lora_batch(
        SimpleNamespace(
            batch_size=T3,
            input_ids=torch.empty(T3, dtype=torch.int64, device=DEVICE),
            forward_mode=ForwardMode.DECODE,
            extend_seq_lens_cpu=None,
            spec_info=None,
        ),
        weight_indices=wi3,
        lora_ranks=MIXED_RANKS[:3],
        scalings=SCALINGS[:3],
        use_decode_cuda_graph=True,
    )
    assert be3.batch_info.scalings.data_ptr() % 16 != 0
    y3 = be3.forward_with_base(
        SimpleNamespace(base_layer=SimpleNamespace(weight=w3, bias=None)),
        x3,
        lambda: torch.nn.functional.linear(x3, w3),
        a3,
        b3,
        None,
        (0, N3),
        kind=DenseLoraKind.LINEAR,
    )
    ref3 = _reference(
        x3,
        w3.float(),
        a3,
        b3,
        torch.tensor(wi3, dtype=torch.int32, device=DEVICE),
        (0, N3),
        ranks_list=MIXED_RANKS[:3],
    )
    assert ((y3.float() - ref3).norm() / ref3.norm()).item() < 5e-3

    # Quantized base layers without `.weight` and FP16 LoRAs must fall back cleanly (None).
    q_layer = SimpleNamespace(base_layer=SimpleNamespace(qweight=w, bias=None))
    assert (
        be._sm100.forward_with_base(
            q_layer, x, None, a, b, (0, N), kind=DenseLoraKind.LINEAR
        )
        is None
    )
    assert (
        be._sm100.forward_with_base(
            layer, x, None, a.half(), b.half(), (0, N), kind=DenseLoraKind.LINEAR
        )
        is None
    )


def test_swiglu_limit_mega_and_act_delta():
    """Verify swiglu_limit=10.0 clamping in MegaTExperts, act_delta, and fused_b_act."""
    E, I, H, K, S, T, R = 16, 256, 2048, 4, 4, 32, 32
    limit = 10.0
    g = torch.Generator(device=DEVICE).manual_seed(1028)

    # Non-finite or non-positive swiglu_limit must be rejected at admission.
    dummy = SimpleNamespace(
        w13_weight=torch.empty(E, 2 * I, H, dtype=torch.bfloat16, device=DEVICE),
        w2_weight=torch.empty(E, H, I, dtype=torch.bfloat16, device=DEVICE),
        num_local_experts=E,
    )
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        assert (
            mega_bf16.MegaBf16DecodeRunner.maybe_build(
                dummy,
                family="bf16",
                physical_rank=R,
                top_k=K,
                routed_scaling_factor=1.0,
                is_gated=True,
                activation_name="silu",
                swiglu_limit=bad,
            )
            is None
        )

    # Scale inputs so gate and up routinely exceed +-10.0 and clamping is exercised.
    x = (torch.randn(T, H, device=DEVICE, generator=g) * 0.4).bfloat16()
    w13 = (torch.randn(E, 2 * I, H, device=DEVICE, generator=g) * 0.35).bfloat16()
    w2 = (torch.randn(E, H, I, device=DEVICE, generator=g) * 0.05).bfloat16()
    a_gu = (torch.randn(S, E, 2 * R, H, device=DEVICE, generator=g) * 0.1).bfloat16()
    b_gu = (torch.randn(S, E, 2 * I, R, device=DEVICE, generator=g) * 0.1).bfloat16()
    a_d = (torch.randn(S, E, R, I, device=DEVICE, generator=g) * 0.05).bfloat16()
    b_d = (torch.randn(S, E, H, R, device=DEVICE, generator=g) * 0.05).bfloat16()
    ids = (
        torch.rand(T, E, device=DEVICE, generator=g)
        .argsort(-1)[:, :K]
        .contiguous()
        .int()
    )
    weights = torch.softmax(torch.randn(T, K, device=DEVICE, generator=g), -1)
    slots = torch.tensor(
        [(-1 if i % 4 == 0 else i % S) for i in range(T)],
        device=DEVICE,
        dtype=torch.int32,
    )

    base = SimpleNamespace(w13_weight=w13, w2_weight=w2, num_local_experts=E)
    runner = mega_bf16.MegaBf16DecodeRunner(
        base, top_k=K, routed_scaling_factor=1.0, swiglu_limit=limit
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
    y = runner.run(dispatch, batch)
    assert y is not None

    ref = torch.zeros(T, H, device=DEVICE)
    clamped_count = 0
    for t in range(T):
        s = int(slots[t])
        xx = x[t].float()
        for j in range(K):
            e = int(ids[t, j])
            gu = w13[e].float() @ xx
            if s >= 0:
                gu[:I] += b_gu[s, e, :I].float() @ (a_gu[s, e, :R].float() @ xx)
                gu[I:] += b_gu[s, e, I:].float() @ (a_gu[s, e, R:].float() @ xx)
            clamped_count += int(
                (gu[:I] > limit).sum().item() + (gu[I:].abs() > limit).sum().item()
            )
            gate = torch.clamp(gu[:I], max=limit)
            up = torch.clamp(gu[I:], min=-limit, max=limit)
            act = (torch.nn.functional.silu(gate) * up).bfloat16().float()
            out_e = w2[e].float() @ act
            if s >= 0:
                out_e = out_e + b_d[s, e].float() @ (a_d[s, e].float() @ act)
            ref[t] += weights[t, j] * out_e
    assert clamped_count > 0
    rel_err = ((y.float() - ref).norm() / ref.norm()).item()
    assert rel_err < 5e-3, f"clamped MegaTExperts rel_err={rel_err:.6f}"
    # Verify clamping actually changed the output (unclamped runner must differ strongly).
    unclamped = mega_bf16.MegaBf16DecodeRunner(
        base, top_k=K, routed_scaling_factor=1.0, swiglu_limit=None
    ).run(dispatch, batch)
    assert ((unclamped.float() - ref).norm() / ref.norm()).item() > 0.1

    # Also verify Triton act_delta with swiglu_limit=10.0 on [-25, +25] values.
    gateup_rows = (
        torch.randn(T * K, 2 * I, device=DEVICE, generator=g) * 15.0
    ).bfloat16()
    delta = (torch.randn(T, K, 2 * I, device=DEVICE, generator=g) * 5.0).bfloat16()
    act_out = torch.empty(T * K, I, device=DEVICE, dtype=torch.bfloat16)
    act_pairs = torch.empty(T, K, I, device=DEVICE, dtype=torch.bfloat16)
    pair_to_row = torch.arange(T * K, device=DEVICE, dtype=torch.int32)
    act_delta(
        gateup_rows,
        delta,
        act_out,
        act_pairs,
        pair_to_row,
        ids,
        num_local_experts=E,
        activation="silu",
        swiglu_limit=limit,
    )
    gu_ref = gateup_rows.float() + delta.view(T * K, 2 * I).float()
    expected = (
        torch.nn.functional.silu(torch.clamp(gu_ref[:, :I], max=limit))
        * torch.clamp(gu_ref[:, I:], min=-limit, max=limit)
    ).bfloat16()
    torch.testing.assert_close(act_out, expected, atol=0.05, rtol=0.02)
    torch.testing.assert_close(act_pairs.view(T * K, I), expected, atol=0.05, rtol=0.02)

    # Verify fused_b_act (ActFamily.B_ACTIVATION) applies the same swiglu_limit clamp.
    bridge = (torch.randn(T * K, 2 * R, device=DEVICE, generator=g) * 0.8).bfloat16()
    b_gu_big = (
        torch.randn(S, E, 2 * I, R, device=DEVICE, generator=g) * 0.8
    ).bfloat16()
    route = build_route(
        slots, group_ids=ids, groups_per_slot=E, max_loras=S, block_size=16
    )
    fused_rows = torch.empty(T * K, I, device=DEVICE, dtype=torch.bfloat16)
    fused_pairs = torch.empty(T, K, I, device=DEVICE, dtype=torch.bfloat16)
    fused_b_act(
        activation="silu",
        base_gateup=gateup_rows,
        act_rows=fused_rows,
        act_pairs=fused_pairs,
        pair_to_row=pair_to_row,
        routing=route,
        num_local_experts=E,
        gate_first=True,
        interleaved=False,
        config={
            "BLOCK_SIZE_W": 64,
            "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 4,
            "num_warps": 4,
            "num_stages": 2,
        },
        bridge_gateup=bridge,
        b_gate_up=b_gu_big.flatten(0, 1),
        bridge_top_k=1,
        swiglu_limit=limit,
    )
    fused_ref = torch.empty(T * K, I, device=DEVICE, dtype=torch.float32)
    for t in range(T):
        s = int(slots[t])
        for j in range(K):
            p = t * K + j
            e = int(ids[t, j])
            gv = gateup_rows[p, :I].float()
            uv = gateup_rows[p, I:].float()
            if s >= 0:
                gv = gv + b_gu_big[s, e, :I].float() @ bridge[p, :R].float()
                uv = uv + b_gu_big[s, e, I:].float() @ bridge[p, R:].float()
            fused_ref[p] = torch.nn.functional.silu(
                torch.clamp(gv, max=limit)
            ) * torch.clamp(uv, min=-limit, max=limit)
    torch.testing.assert_close(fused_rows.float(), fused_ref, atol=0.1, rtol=0.03)
    torch.testing.assert_close(
        fused_pairs.view(T * K, I).float(), fused_ref, atol=0.1, rtol=0.03
    )


@pytest.mark.parametrize("T", [4, 64])
@pytest.mark.parametrize(
    ("N", "K", "rows"),
    [
        (1792, 5120, (1280, 1792)),  # DeepSeek-V4 wqkv_a
        (4096, 1280, (4096,)),  # DeepSeek-V4 wq_b (TP=8)
        (576, 5120, (288, 576)),  # DeepSeek-V4 shared_experts.gate_up_proj (TP=8)
    ],
)
def test_quantized_base_small_m_and_midhigh_tc_parity(T, N, K, rows):
    """FP8/quantized dense layers run SmallM (T<=8) and MidHighTC (T>8) via base_fn."""
    g = torch.Generator(device=DEVICE).manual_seed(1100 + T + N)
    x = (torch.randn(T, K, device=DEVICE, generator=g) * 0.5).bfloat16().contiguous()
    w_bf16 = (
        (torch.randn(N, K, device=DEVICE, generator=g) * K**-0.5)
        .bfloat16()
        .contiguous()
    )
    w_fp8 = w_bf16.to(torch.float8_e4m3fn)
    a, b = _pool(len(rows), K, N, 1200 + T + N, ranks_list=MIXED_RANKS)
    slots = torch.tensor(
        [(-1 if i % 5 == 0 else i % SLOTS) for i in range(T)],
        device=DEVICE,
        dtype=torch.int32,
    )
    be = _make_backend(T, slots, ranks_list=MIXED_RANKS)
    # Simulate an FP8 quantized base linear whose base_fn computes the FP8 GEMM.
    layer = SimpleNamespace(base_layer=SimpleNamespace(weight=w_fp8, bias=None))
    y = be._sm100.forward_with_base(
        layer,
        x,
        lambda: torch.nn.functional.linear(x, w_fp8.to(torch.bfloat16)),
        a,
        b,
        (0, *rows),
        kind=DenseLoraKind.LINEAR,
    )
    assert y is not None
    ref = _reference(
        x,
        w_fp8.to(torch.bfloat16).float(),
        a,
        b,
        slots,
        (0, *rows),
        ranks_list=MIXED_RANKS,
    )
    assert ((y.float() - ref).norm() / ref.norm()).item() < 5e-3


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
