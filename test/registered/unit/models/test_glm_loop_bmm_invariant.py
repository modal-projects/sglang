from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils.capture_mode import model_capture_mode
from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mla
from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla import (
    DeepseekMLAForwardMixin,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import published_topology

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROWS, HEADS, NOPE_DIM, ROPE_DIM, KV_RANK, V_DIM = 4, 8, 16, 8, 16, 16


class _StubMLA(DeepseekMLAForwardMixin):
    def __init__(self, *, padded_query: torch.Tensor | None = None) -> None:
        self.q_lora_rank = None
        self.use_dsa = False
        self.alt_stream = None
        self.dcp_size = 1
        self.num_local_heads = HEADS
        self.qk_nope_head_dim = NOPE_DIM
        self.qk_rope_head_dim = ROPE_DIM
        self.qk_head_dim = NOPE_DIM + ROPE_DIM
        self.kv_lora_rank = KV_RANK
        self.v_head_dim = V_DIM
        self.use_deep_gemm_bmm = False
        self.current_attention_backend = "dsa"
        self.rotary_emb = None
        self.loop_query_buffer = None
        self.loop_return_topk = False
        self.next_skip_topk = None
        self.w_kc = torch.randn(HEADS, NOPE_DIM, KV_RANK, dtype=torch.bfloat16)
        self.w_vc = torch.randn(HEADS, KV_RANK, V_DIM, dtype=torch.bfloat16)
        self.q_proj = lambda x: (
            x[:, : HEADS * self.qk_head_dim].contiguous(),
            None,
        )
        self.kv_a_proj_with_mqa = lambda x: (
            x[:, : KV_RANK + ROPE_DIM].contiguous(),
            None,
        )
        self.kv_a_layernorm = lambda k: k
        self._padded_query = padded_query
        self.attn_mqa = lambda q_nope_out, k_nope, _v, _fb, **kw: q_nope_out
        self.o_proj_inputs: list[object] = []
        self.o_proj = self._record_o_proj

    def _record_o_proj(self, x: object) -> tuple[object, None]:
        self.o_proj_inputs.append(x)
        return x, None

    def _loop_padded_query(self, *_args, **_kwargs) -> torch.Tensor | None:
        return self._padded_query


def _shifted_bmm(
    x: torch.Tensor, w: torch.Tensor, *, out: torch.Tensor | None = None
) -> torch.Tensor:
    res = torch.bmm(x.transpose(0, 1), w).transpose(0, 1) + 1.0
    if out is not None:
        out.copy_(res)
        return out
    return res


def _mxfp8_bmm(x: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = _shifted_bmm(x, w).flatten(1, 2).to(torch.float8_e4m3fn)
    return out, torch.ones(128, dtype=torch.uint8)


def _decode_batch() -> SimpleNamespace:
    return SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        attn_cp_metadata=None,
        attn_dcp_metadata=None,
    )


@pytest.mark.parametrize("invariant", [False, True])
@pytest.mark.parametrize("use_padded_query", [False, True])
def test_w_uk_capture_respects_glm_loop_batch_invariant(
    monkeypatch: pytest.MonkeyPatch,
    invariant: bool,
    use_padded_query: bool,
) -> None:
    torch.manual_seed(0)
    padded = (
        torch.zeros((ROWS, HEADS, KV_RANK + ROPE_DIM), dtype=torch.bfloat16)
        if use_padded_query
        else None
    )
    mla = _StubMLA(padded_query=padded)
    hidden = torch.randn(ROWS, HEADS * mla.qk_head_dim, dtype=torch.bfloat16)
    positions = torch.arange(ROWS, dtype=torch.int64)
    batch = _decode_batch()
    q_nope = hidden[:, : HEADS * mla.qk_head_dim].view(ROWS, HEADS, mla.qk_head_dim)[
        ..., :NOPE_DIM
    ]
    expected_bmm = torch.bmm(q_nope.transpose(0, 1), mla.w_kc).transpose(0, 1)

    monkeypatch.setattr(forward_mla, "can_use_bf16_bmm_small_m", lambda _x, _w: True)
    monkeypatch.setattr(forward_mla, "bf16_bmm_small_m", _shifted_bmm)
    monkeypatch.setattr(
        forward_mla,
        "prepare_kv_for_attention",
        lambda _self, _fb, k, k_pe, **_kw: (k, k_pe),
    )
    monkeypatch.setattr(forward_mla, "is_batch_invariant_mode_enabled", lambda: False)
    monkeypatch.setattr(
        forward_mla,
        "get_attn_backend",
        lambda: SimpleNamespace(loop_padded_query_is_split=lambda _fb: True),
    )
    if use_padded_query:
        mla.rotary_emb = SimpleNamespace(
            forward_into=lambda _pos, _q_pe, k_pe, **_kw: k_pe
        )

    with (
        published_topology(),
        model_capture_mode(),
        envs.SGLANG_OPT_GLM_LOOP_BATCH_INVARIANT.override(invariant),
    ):
        prepared = mla.forward_absorb_prepare(positions, hidden, batch, None)
    q_nope_out = prepared[2]
    if invariant:
        assert torch.equal(q_nope_out, expected_bmm)
    else:
        assert torch.equal(q_nope_out, expected_bmm + 1.0)


@pytest.mark.parametrize("invariant", [False, True])
@pytest.mark.parametrize("o_proj_takes_mxfp8", [False, True])
def test_w_uv_capture_respects_glm_loop_batch_invariant(
    monkeypatch: pytest.MonkeyPatch,
    invariant: bool,
    o_proj_takes_mxfp8: bool,
) -> None:
    torch.manual_seed(1)
    mla = _StubMLA()
    attn_out = torch.randn(ROWS, HEADS, KV_RANK, dtype=torch.bfloat16)
    k_nope = torch.zeros(ROWS, 1, KV_RANK, dtype=torch.bfloat16)
    q_pe = torch.zeros(ROWS, HEADS, ROPE_DIM, dtype=torch.bfloat16)
    k_pe = torch.zeros(ROWS, 1, ROPE_DIM, dtype=torch.bfloat16)
    positions = torch.arange(ROWS, dtype=torch.int64)
    batch = _decode_batch()
    expected_bmm = (
        torch.bmm(attn_out.transpose(0, 1), mla.w_vc).transpose(0, 1).flatten(1, 2)
    )

    monkeypatch.setattr(forward_mla, "can_use_bf16_bmm_small_m", lambda _x, _w: True)
    monkeypatch.setattr(
        forward_mla, "can_use_bf16_bmm_small_m_mxfp8", lambda _x, _w: True
    )
    monkeypatch.setattr(forward_mla, "bf16_bmm_small_m", _shifted_bmm)
    monkeypatch.setattr(forward_mla, "bf16_bmm_small_m_mxfp8", _mxfp8_bmm)
    monkeypatch.setattr(
        "sglang.srt.layers.quantization.mxfp8_input.accepts_mxfp8_swizzled_input",
        lambda _layer: o_proj_takes_mxfp8,
    )
    monkeypatch.setattr(forward_mla, "is_batch_invariant_mode_enabled", lambda: False)

    with (
        published_topology(),
        model_capture_mode(),
        envs.SGLANG_OPT_GLM_LOOP_BATCH_INVARIANT.override(invariant),
    ):
        out = mla.forward_absorb_core(
            q_pe, k_pe, attn_out, k_nope, batch, None, positions, None, None
        )

    assert len(mla.o_proj_inputs) == 1
    if invariant:
        assert isinstance(out, torch.Tensor)
        assert torch.equal(out, expected_bmm)
    elif o_proj_takes_mxfp8:
        assert isinstance(out, Mxfp8SwizzledInput)
    else:
        assert isinstance(out, torch.Tensor)
        assert torch.equal(out, expected_bmm + 1.0)
