"""Batch-invariant dense and MoE LoRA plan resolution for GLM LoopLM."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.lora.moe.activation import ActivationFn
from sglang.srt.configs.glm5_next import Glm5NextTextConfig
from sglang.srt.configs.glm_loop import GlmLoopConfig, GlmLoopTextConfig
from sglang.srt.environ import envs
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.lora.dense import plan as dense_plan
from sglang.srt.lora.dense.plan import (
    AFamily,
    BFamily,
    DenseLoraKind,
    DensePlan,
    DensePlanTable,
    Overlap,
)
from sglang.srt.lora.layers import FusedMoEWithLoRA
from sglang.srt.lora.lora_manager import LoRAManager
from sglang.srt.lora.moe import plan as moe_plan
from sglang.srt.lora.moe.base_gemm_provider.cutedsl_blockscaled import (
    CuteDslMxfp8MaskedProvider,
)
from sglang.srt.lora.moe.runner import MoeLoraRunner
from sglang.srt.lora.utils import Phase
from sglang.srt.lora.workspace import MoeStageGroup
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_GLM54_DENSE_SHAPES = (
    (6144, 2624),
    (2048, 2048),
    (2048, 6144),
    (6144, 3072),
    (1536, 6144),
    (6144, 512),
    (256, 6144),
)
_DECODE_TOKENS = (1, 4, 8, 16, 17, 32, 33, 64, 96, 123, 128, 129)
_PREFILL_TOKENS = (1, 16, 17, 128, 512, 2048, 4096, 8192)
_EXPECTED_DENSE_LINEAR = DensePlan(
    a_family=AFamily.GROUPED,
    b_family=BFamily.GROUPED,
    overlap=Overlap.A,
    block_size=64,
)

_EXPECTED_SMALL_DECODE = DensePlan(
    overlap=Overlap.A,
    block_size=16,
    b_tiles={**_EXPECTED_DENSE_LINEAR.b_tiles, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32},
    a_tiles={
        **_EXPECTED_DENSE_LINEAR.a_tiles,
        "BLOCK_SIZE_N": 16,
        "BLOCK_SIZE_K": 512,
        "num_warps": 2,
        "num_stages": 4,
    },
)
_EXPECTED_SHORT_K_DECODE = DensePlan(
    overlap=Overlap.A,
    block_size=16,
    b_tiles={**_EXPECTED_DENSE_LINEAR.b_tiles, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32},
    a_tiles={**_EXPECTED_DENSE_LINEAR.a_tiles, "BLOCK_SIZE_N": 16, "num_stages": 4},
)


@pytest.fixture(autouse=True)
def _clean_plan_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SGLANG_LORA_DENSE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("SGLANG_LORA_MOE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("SGLANG_OPT_GLM_LOOP_BATCH_INVARIANT", raising=False)
    dense_plan.load_plans.cache_clear()
    moe_plan._load_plans.cache_clear()
    try:
        yield
    finally:
        dense_plan.load_plans.cache_clear()
        moe_plan._load_plans.cache_clear()


@pytest.mark.parametrize("max_rank", (16, 32))
def test_dense_batch_invariant_linear_plans(max_rank: int) -> None:
    stock = DensePlanTable("sm100", max_rank)
    invariant = DensePlanTable("sm100", max_rank, batch_invariant=True)

    for k, n in _GLM54_DENSE_SHAPES:
        for phase, token_counts in (
            (Phase.DECODE, _DECODE_TOKENS),
            (Phase.PREFILL, _PREFILL_TOKENS),
        ):
            for num_tokens in token_counts:
                expected = _EXPECTED_DENSE_LINEAR
                if phase is Phase.DECODE and num_tokens <= 128:
                    expected = (
                        _EXPECTED_SMALL_DECODE
                        if k >= 1024
                        else _EXPECTED_SHORT_K_DECODE
                    )
                assert (
                    invariant.plan_for(DenseLoraKind.LINEAR, phase, num_tokens, k, n)
                    == expected
                )
        # Stock decode stays on its tuned split-K / all-slots path when opt-in is off.
        assert (
            stock.plan_for(DenseLoraKind.LINEAR, Phase.DECODE, 1, k, n)
            != _EXPECTED_DENSE_LINEAR
        )

    for kind in (DenseLoraKind.EMBEDDING, DenseLoraKind.LM_HEAD):
        for phase in Phase:
            assert invariant.plan_for(kind, phase, 16, 6144, 154880) == stock.plan_for(
                kind, phase, 16, 6144, 154880
            )


@pytest.mark.parametrize("architecture,rank", [("sm90", 32), ("sm100", 64)])
def test_dense_other_targets_keep_prefill_tiles(architecture: str, rank: int) -> None:
    table = DensePlanTable(architecture, rank, batch_invariant=True)
    assert (
        table.plan_for(DenseLoraKind.LINEAR, Phase.DECODE, 16, 6144, 2624)
        == _EXPECTED_DENSE_LINEAR
    )


def test_dense_override_dir_takes_precedence_over_batch_invariant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An override dir without sm100.plans.json falls back to invariant plans.
    monkeypatch.setenv("SGLANG_LORA_DENSE_CONFIG_DIR", str(tmp_path))
    dense_plan.load_plans.cache_clear()
    fallback = DensePlanTable("sm100", 32, batch_invariant=True)
    assert (
        fallback.plan_for(DenseLoraKind.LINEAR, Phase.DECODE, 1, 6144, 2624)
        == _EXPECTED_SMALL_DECODE
    )

    custom_row = {
        "rows": [
            {
                "name": "custom.linear",
                "kinds": ["linear"],
                "spec": {
                    "a_family": "grouped",
                    "b_family": "grouped",
                    "block_size": 32,
                    "overlap": "none",
                },
            }
        ]
    }
    (tmp_path / "sm100.plans.json").write_text(json.dumps(custom_row))
    dense_plan.load_plans.cache_clear()
    overridden = DensePlanTable("sm100", 32, batch_invariant=True)
    plan = overridden.plan_for(DenseLoraKind.LINEAR, Phase.DECODE, 1, 6144, 2624)
    assert plan.block_size == 32 and plan.overlap is Overlap.NONE


def _resolve_glm_moe(
    rank: int,
    *,
    shared: bool = True,
    batch_invariant: bool = False,
    quant_family: str = "mxfp8",
    num_local_experts: int = 32,
) -> dict[Phase, moe_plan.SelectedPlan]:
    return moe_plan.resolve_plans(
        architecture="sm100",
        is_shared_outer=shared,
        physical_rank=rank,
        activation=ActivationFn.SILU,
        hidden_size=6144,
        num_local_experts=num_local_experts,
        quant_family=quant_family,
        vendor="cutedsl",
        batch_invariant=batch_invariant,
    )


@pytest.mark.parametrize("rank", (16, 17, 32))
def test_moe_batch_invariant_shared_outer_keeps_prefill_math(rank: int) -> None:
    stock = _resolve_glm_moe(rank, shared=True, batch_invariant=False)
    invariant = _resolve_glm_moe(rank, shared=True, batch_invariant=True)

    assert stock[Phase.DECODE].base_gemm_rows == "expert_major"
    assert stock[Phase.PREFILL].base_gemm_rows == "route_major"
    assert stock[Phase.DECODE].plan != stock[Phase.PREFILL].plan

    prefill = stock[Phase.PREFILL].plan
    decode = replace(
        prefill,
        gate_up_overlap=moe_plan.GateUpOverlap.GATE_UP_A,
        down_overlap=moe_plan.DownOverlap.DOWN_A_B,
        route_builder=moe_plan.RouteBuilderFamily.BESIDE_BASE,
        force_beside_base=True,
    )
    assert prefill.gate_up_overlap is moe_plan.GateUpOverlap.NONE
    assert prefill.down_overlap is moe_plan.DownOverlap.NONE
    assert invariant[Phase.DECODE].plan == decode
    assert invariant[Phase.PREFILL].plan == prefill
    assert not CuteDslMxfp8MaskedProvider.routes_beside_base
    assert not stock[Phase.DECODE].plan.force_beside_base
    for phase in Phase:
        assert invariant[phase].base_gemm_rows == stock[phase].base_gemm_rows
    assert invariant[Phase.PREFILL].tiles.bounds == stock[Phase.PREFILL].tiles.bounds
    for num_tokens in (*_DECODE_TOKENS, *_PREFILL_TOKENS):
        assert invariant[Phase.PREFILL].tiles.config_for(num_tokens) == stock[
            Phase.PREFILL
        ].tiles.config_for(num_tokens)

    assert invariant[Phase.DECODE].tiles.bounds == (4, 16, 32, 128, 1 << 30)
    expected_act_k = 16 if rank <= 16 else 32
    for num_tokens, act_w, down_b_n, tail_h in (
        (1, 32, 64, 128),
        (4, 32, 64, 128),
        (16, 64, 128, 256),
        (17, 64, 128, 256),
        (32, 64, 128, 256),
        (64, 128, 128, 512),
        (96, 128, 128, 512),
        (128, 128, 128, 512),
    ):
        cfg = invariant[Phase.DECODE].tiles.config_for(num_tokens)
        assert cfg.routing_block_size == 16
        assert cfg.gate_up_a.get("SPLIT_K", 1) == 1
        assert cfg.down_a.get("SPLIT_K", 1) == 1
        assert cfg.down_gemm_first == (num_tokens > 16)
        assert cfg.b_activation["BLOCK_SIZE_K"] == expected_act_k
        assert cfg.b_activation["BLOCK_SIZE_W"] == act_w
        assert cfg.b_activation["BLOCK_SIZE_W"] % 32 == 0
        assert cfg.down_b["BLOCK_SIZE_N"] == down_b_n
        assert cfg.shared_token_delta["reduce"]["BLOCK_SIZE_T"] == 1
        assert cfg.shared_token_delta["tail"]["BLOCK_SIZE_H"] == tail_h
    for num_tokens in (129, 512, 4096):
        assert invariant[Phase.DECODE].tiles.config_for(num_tokens) == stock[
            Phase.PREFILL
        ].tiles.config_for(num_tokens)

    # Per-expert layouts stay on their stock plans even when batch_invariant=True.
    stock_pe = _resolve_glm_moe(rank, shared=False, batch_invariant=False)
    inv_pe = _resolve_glm_moe(rank, shared=False, batch_invariant=True)
    for phase in Phase:
        assert inv_pe[phase].name == stock_pe[phase].name
        assert inv_pe[phase].plan == stock_pe[phase].plan


@pytest.mark.parametrize(
    "rank,quant,experts", [(33, "mxfp8", 32), (32, "mxfp4", 32), (32, "mxfp8", 513)]
)
def test_moe_other_targets_keep_prefill_schedule(
    rank: int, quant: str, experts: int
) -> None:
    invariant = _resolve_glm_moe(
        rank, batch_invariant=True, quant_family=quant, num_local_experts=experts
    )
    assert (
        invariant[Phase.DECODE].base_gemm_rows
        == invariant[Phase.PREFILL].base_gemm_rows
    )
    assert invariant[Phase.DECODE].plan == invariant[Phase.PREFILL].plan
    assert invariant[Phase.DECODE].tiles.bounds == invariant[Phase.PREFILL].tiles.bounds


def test_shared_token_delta_lifetime_tracks_down_overlap() -> None:
    stock = _resolve_glm_moe(32, shared=True, batch_invariant=False)
    with pytest.raises(ValueError, match="down_a_b overlap requires"):
        replace(stock[Phase.DECODE].plan, down_overlap=moe_plan.DownOverlap.DOWN_A_B)

    invariant = _resolve_glm_moe(32, shared=True, batch_invariant=True)
    provider = _StubProvider(_StubQuantInfo())
    runner = MoeLoraRunner(
        providers={"route_major": provider, "expert_major": provider},
        top_k=8,
        routed_scaling_factor=2.5,
        activation=ActivationFn.SILU,
    )
    for phase, group in (
        (Phase.DECODE, MoeStageGroup.DOWN),
        (Phase.PREFILL, MoeStageGroup.TAIL),
    ):
        specs = runner._stage_specs(
            provider,
            invariant[phase],
            16,
            max_loras=6,
            gate_up_bridge=64,
            down_bridge=32,
        )
        groups = {spec.name: spec.group for spec in specs}
        assert groups["finalize:shared_token_rank"] is group
        assert groups["finalize:shared_token_delta"] is group


def test_moe_override_dir_takes_precedence_over_batch_invariant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A dir with only base_gemm configs (no sm100.plans.json) keeps invariant mode.
    (tmp_path / "base_gemm").mkdir()
    monkeypatch.setenv("SGLANG_LORA_MOE_CONFIG_DIR", str(tmp_path))
    moe_plan._load_plans.cache_clear()
    fallback = _resolve_glm_moe(32, shared=True, batch_invariant=True)
    assert fallback[Phase.DECODE].name == "prefill.shared"
    assert fallback[Phase.DECODE].base_gemm_rows == "expert_major"

    # An explicit sm100.plans.json in SGLANG_LORA_MOE_CONFIG_DIR beats invariant mode.
    packaged = (Path(moe_plan._CONFIG_DIR) / "sm100.plans.json").read_text()
    (tmp_path / "sm100.plans.json").write_text(packaged)
    moe_plan._load_plans.cache_clear()
    overridden = _resolve_glm_moe(32, shared=True, batch_invariant=True)
    assert not overridden[Phase.DECODE].plan.force_beside_base
    assert overridden[Phase.DECODE].name == "decode.shared"
    assert overridden[Phase.DECODE].base_gemm_rows == "expert_major"


class _StubQuantInfo:
    recipe = None

    @staticmethod
    def from_layer(_layer: object) -> _StubQuantInfo:
        return _StubQuantInfo()


class _StubProvider:
    derived_base_weights = None
    supports_epilogue_down_lora = False

    class contract:
        quant_info_cls = _StubQuantInfo

    def __init__(self, quant_info: _StubQuantInfo) -> None:
        self.quant_info = quant_info
        self.hidden_size = 6144
        self.intermediate_size = 2048
        self.num_local_experts = 32
        self.gate_up_slices = 2

    def stage_rows(self, tokens, top_k):
        return (tokens * top_k,)

    def stage_specs(self, lead, *, fused_act):
        return ()

    def prepare(self, hidden, ids, top_k, workspace):
        return hidden

    def gateup_out_shape(self, hidden):
        return (hidden.shape[0] * 8, 4096)

    def act_out_shape(self, hidden):
        return (hidden.shape[0] * 8, 2048)

    def gateup(self, hidden, output):
        pass

    def act_with_delta(self, *args, **kwargs):
        pass

    def down_output(self, hidden, workspace):
        return hidden.clone()

    def down(self, *args):
        pass

    def finalize(self, hidden, down_out, ids, weights, scale, output):
        output.copy_(down_out)


@pytest.mark.parametrize(
    "config_factory,flag,expected",
    [
        (GlmLoopConfig, True, True),
        (GlmLoopTextConfig, True, True),
        (GlmLoopConfig, False, False),
        (Glm5NextTextConfig, True, False),
    ],
)
def test_lora_manager_scopes_batch_invariant_plans_to_glm_loop(
    config_factory: type, flag: bool, expected: bool
) -> None:
    cfg = config_factory()
    base_layer = SimpleNamespace(
        quant_method=SimpleNamespace(runner=None),
        moe_runner_config=MoeRunnerConfig(
            num_experts=256,
            num_local_experts=32,
            hidden_size=6144,
            intermediate_size_per_partition=2048,
            layer_id=3,
            top_k=8,
            num_fused_shared_experts=0,
            params_dtype=torch.bfloat16,
            activation="silu",
            routed_scaling_factor=2.5,
            is_gated=True,
        ),
        dispatcher=None,
        hidden_size=6144,
        num_local_experts=32,
        should_fuse_routed_scaling_factor_in_topk=False,
        moe_tp_size=1,
        moe_tp_rank=0,
        moe_ep_size=8,
        moe_ep_rank=0,
        intermediate_size_per_partition=2048,
        runner=None,
        runner_backend=None,
        w2_weight=SimpleNamespace(device=SimpleNamespace(type="cuda")),
        run_moe_core=lambda **_: None,
        named_parameters=lambda recurse=True: iter(()),
    )

    with (
        envs.SGLANG_OPT_GLM_LOOP_BATCH_INVARIANT.override(flag),
        get_context().override_server_args(
            lora_backend="triton_v2",
            enable_lora_overlap_loading=False,
        ) as args,
        get_parallel().override(
            tp_size=8,
            attn_dp_size=1,
            attn_tp_size=8,
            attn_cp_size=1,
            moe_tp_size=1,
            moe_ep_size=8,
        ),
        patch.object(LoRAManager, "init_state", lambda *_, **__: None),
    ):
        manager = LoRAManager(
            base_model=torch.nn.Linear(2, 2),
            base_hf_config=cfg,
            max_device_loras=6,
            load_config=None,
            dtype=torch.bfloat16,
            server_args=args,
            lora_backend="triton_v2",
        )
        backend = manager.lora_backend
        backend.runner.architecture = "sm100"
        backend.runner.bind_token_slots(torch.zeros(4, dtype=torch.int32), 4)
        backend.runner.phase = Phase.DECODE
        dense_decode = backend.runner.plan_for(
            DenseLoraKind.LINEAR, 32, 6144, 2624, num_tokens=4
        )
        backend.validate_lora_targets(manager.base_model, {"lm_head"})
        assert backend.batch_invariant_plans is expected
        assert backend.lm_head_runner.batch_invariant is expected
        assert (dense_decode == _EXPECTED_SMALL_DECODE) is expected

        with (
            patch(
                "sglang.srt.layers.moe.utils.get_moe_runner_backend",
                return_value=MoeRunnerBackend.LORA_CUTEDSL,
            ),
            patch.object(MoeLoraRunner, "_admit", return_value="mxfp8"),
            patch(
                "sglang.srt.lora.moe.runner.torch.cuda.get_device_capability",
                return_value=(10, 3),
            ),
            patch(
                "sglang.srt.lora.moe.runner.select_provider_cls",
                return_value=_StubProvider,
            ),
        ):
            attention_only = FusedMoEWithLoRA(
                base_layer, backend, experts_shared_outer_loras=True, max_lora_rank=None
            )
            moe_layer = FusedMoEWithLoRA(
                base_layer,
                backend,
                experts_shared_outer_loras=True,
                max_lora_rank=32,
            )

    request = SimpleNamespace(
        hidden_states=torch.randn(4, 6144, dtype=torch.bfloat16),
        topk_output=StandardTopKOutput(
            topk_ids=torch.zeros((4, 8), dtype=torch.int32),
            topk_weights=torch.ones((4, 8)),
            router_logits=None,
        ),
    )
    with (
        get_parallel().override(tp_group=SimpleNamespace()),
        patch(
            "sglang.srt.layers.dp_attention.is_allocation_symmetric", return_value=False
        ),
    ):
        for layer in attention_only, moe_layer:
            runner = layer._moe_lora_runner
            assert set(runner.providers) == (
                {"route_major"}
                if expected and layer is attention_only
                else {"route_major", "expert_major"}
            )
            for prefill in (True, False):
                assert (
                    runner.required_slab_bytes(4, is_prefill=prefill, max_loras=4) > 0
                )
                output = runner.run_base_only(
                    request, is_prefill=prefill, use_cuda_graph=False
                )
                assert torch.equal(output.hidden_states, request.hidden_states)

    moe_plans = moe_layer._moe_lora_runner.plans
    assert moe_plans[Phase.DECODE].base_gemm_rows == "expert_major"
    resolved = _resolve_glm_moe(32, batch_invariant=expected)
    for phase in Phase:
        assert moe_plans[phase].plan == resolved[phase].plan


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
