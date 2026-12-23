from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.layers.quantization import fp8
from sglang.srt.lora.moe.base_gemm_provider import select_provider_cls
from sglang.srt.lora.moe.quant_info import MoeLoraMxFp4QuantInfo
from sglang.srt.lora.moe.runner import MoeLoraRunner
from sglang.srt.runtime_context import get_flags
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _layer() -> SimpleNamespace:
    method = object.__new__(fp8.Fp8MoEMethod)
    method.is_fp4_expert = True
    method.dequant_fp4_to_fp8 = False
    layer = SimpleNamespace(
        params_dtype=torch.bfloat16,
        quant_method=method,
        num_local_experts=2,
        w13_weight=torch.empty(2, 512, 256, dtype=torch.int8),
        w2_weight=torch.empty(2, 512, 128, dtype=torch.int8),
    )
    for name in ("w13", "w2"):
        experts, rows, packed = getattr(layer, f"{name}_weight").shape
        scale = torch.empty(experts, packed // 64, rows, dtype=torch.int32).transpose(
            1, 2
        )
        scale.format_ue8m0 = True
        setattr(layer, f"{name}_weight_scale_inv", scale)
    return layer


@pytest.mark.parametrize("layout", ["expert_major", "route_major"])
def test_mxfp4_provider_uses_logical_widths(layout: str) -> None:
    layer = _layer()
    family = MoeLoraRunner._weight_family(layer)
    provider_cls = select_provider_cls(layout, family, "cutedsl")
    provider = provider_cls(provider_cls.contract.quant_info_cls.from_layer(layer))
    assert provider.hidden_size == 512
    assert provider.intermediate_size == 256
    assert provider.gate_up_slices == 2


@pytest.mark.parametrize("name", ["w13", "w2"])
def test_reject_unprepared_mxfp4_weights(name: str) -> None:
    layer = _layer()
    getattr(layer, f"{name}_weight_scale_inv").format_ue8m0 = False
    with pytest.raises(ValueError, match="UE8M0"):
        MoeLoraMxFp4QuantInfo.from_layer(layer)
    setattr(layer, f"{name}_weight", torch.empty(2, 512, 128))
    with pytest.raises(ValueError, match="packed int8"):
        MoeLoraMxFp4QuantInfo.from_layer(layer)


@pytest.mark.parametrize(
    "backend", [MoeRunnerBackend.LORA_TRITON, MoeRunnerBackend.LORA_CUTEDSL]
)
def test_unwrapped_mxfp4_uses_deep_gemm_on_blackwell(
    monkeypatch: pytest.MonkeyPatch, backend: MoeRunnerBackend
) -> None:
    method = _layer().quant_method
    monkeypatch.setattr(fp8, "DEEPGEMM_BLACKWELL", False)
    assert not method._use_mxfp4_deep_gemm(backend)
    monkeypatch.setattr(fp8, "DEEPGEMM_BLACKWELL", True)
    method.dequant_fp4_to_fp8 = True
    assert not method._use_mxfp4_deep_gemm(backend)
    method.dequant_fp4_to_fp8 = False
    assert method._use_mxfp4_deep_gemm(backend)
    assert not method._use_mxfp4_deep_gemm(MoeRunnerBackend.AUTO)
    assert not method._use_mxfp4_deep_gemm(MoeRunnerBackend.MARLIN)
    method.is_fp4_expert = False
    assert not method._use_mxfp4_deep_gemm(backend)


@pytest.mark.parametrize("name", ["w13", "w2"])
def test_reload_rejects_packed_lora_scales(name: str) -> None:
    layer = _layer()
    with get_flags().moe.override(runner_backend=MoeRunnerBackend.LORA_CUTEDSL):
        layer.w13_weight_scale_inv.format_ue8m0 = False
        layer.w2_weight_scale_inv.format_ue8m0 = False
        layer.quant_method.restore_weights_before_loading(layer)
        getattr(layer, f"{name}_weight_scale_inv").format_ue8m0 = True
        with pytest.raises(RuntimeError, match="Restart with the new checkpoint"):
            layer.quant_method.restore_weights_before_loading(layer)
    with get_flags().moe.override(runner_backend=MoeRunnerBackend.AUTO):
        layer.quant_method.restore_weights_before_loading(layer)
