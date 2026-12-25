from pathlib import Path

import pytest

from sglang.kernels.ops.lora.moe.activation import ActivationFn
from sglang.srt.lora.dense import plan as dense
from sglang.srt.lora.moe import plan as moe
from sglang.srt.lora.utils import Phase
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def clean_tables(monkeypatch):
    for name in ("DENSE", "MOE"):
        monkeypatch.delenv(f"SGLANG_LORA_{name}_CONFIG_DIR", raising=False)
    dense.load_plans.cache_clear()
    moe._load_plans.cache_clear()
    yield
    dense.load_plans.cache_clear()
    moe._load_plans.cache_clear()


def plans(rank, deterministic):
    with get_context().override_server_args(
        enable_deterministic_inference=deterministic
    ):
        linear = dense.DensePlanTable("sm100", rank)
        experts = moe.resolve_plans(
            architecture="sm100",
            is_shared_outer=True,
            physical_rank=rank,
            activation=ActivationFn.SILU,
            hidden_size=6144,
            num_local_experts=32,
            quant_family="mxfp8",
            vendor="cutedsl",
        )
    return [
        (
            linear.plan_for(dense.DenseLoraKind.LINEAR, phase, rows, 6144, 2624),
            experts[phase].plan,
            experts[phase].tiles.config_for(rows),
        )
        for phase, rows in (
            (Phase.DECODE, 1),
            (Phase.PREFILL, 18),
            (Phase.PREFILL, 634),
        )
    ]


@pytest.mark.parametrize("rank", [16, 64, 128])
def test_prefill_and_decode_use_one_reduction_order(rank):
    decode, small, packed = plans(rank, True)
    assert decode == small == packed
    assert decode[0].a_tiles.get("SPLIT_K", 1) == 1


def test_explicit_tables_take_precedence(tmp_path, monkeypatch):
    for name, module in (("DENSE", dense), ("MOE", moe)):
        folder = tmp_path / name
        folder.mkdir()
        filename = "sm100.plans.json"
        (folder / filename).write_bytes(
            (Path(module._CONFIG_DIR) / filename).read_bytes()
        )
        monkeypatch.setenv(f"SGLANG_LORA_{name}_CONFIG_DIR", str(folder))
    expected = plans(64, False)
    assert expected[0] != expected[-1]
    assert plans(64, True) == expected
