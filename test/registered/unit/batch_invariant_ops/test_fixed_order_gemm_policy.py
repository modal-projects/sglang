import pytest
import torch

from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk_epilogue import (
    default_tactic,
    validate_tactic,
)
from sglang.kernels.ops.gemm.fixed_order_gemm import (
    _cluster_tactic,
    fixed_order_gemm,
    supports_fixed_order_gemm,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.mark.parametrize(("k", "split"), [(1536, 1), (4096, 4), (7168, 4)])
def test_fixed_split_across_cluster_tiles(k: int, split: int) -> None:
    for rows in (1, 33, 129):
        tactic = _cluster_tactic(rows, 1024, k, 148)
        assert tactic is not None
        assert tactic.split_k == split
        validate_tactic(tactic, rows, 1024, k)
    assert _cluster_tactic(8192, 4096, k, 148) is None
    with pytest.raises(ValueError, match="low-M"):
        default_tactic(33, 1024, k)


def test_cpu_rejected_before_launch() -> None:
    x = torch.empty((4, 128), dtype=torch.bfloat16)
    weight = torch.empty((64, 128), dtype=torch.bfloat16)
    assert not supports_fixed_order_gemm(x, weight)
    with pytest.raises(ValueError, match="device"):
        fixed_order_gemm(x, weight)
