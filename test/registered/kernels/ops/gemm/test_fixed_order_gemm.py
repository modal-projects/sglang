"""A row of ``fixed_order_gemm`` keeps its bits at every row count, eager or captured."""

from __future__ import annotations

import pytest
import torch

from sglang.kernels.ops.gemm.fixed_order_gemm import (
    fixed_order_gemm,
    supports_fixed_order_gemm,
)
from sglang.srt.batch_invariant_ops import batch_invariant_ops
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=90, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
    pytest.skip("The cluster GEMM needs SM100 or SM103", allow_module_level=True)

_ROWS = 1171


def _random(*shape: int, seed: int) -> torch.Tensor:
    generator = torch.Generator("cuda").manual_seed(seed)
    return torch.randn(shape, device="cuda", generator=generator).bfloat16()


def test_batch_invariant_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(batch_invariant_ops, "_ENABLE_FIXED_ORDER_GEMM", True)
    x = _random(2, 33, 4096, seed=0)
    weight = _random(2, 128, 4096, seed=1)
    expected = fixed_order_gemm(x, weight, out_dtype=torch.float32)
    actual = batch_invariant_ops._mm_dtype_compat(x[0], weight[0].T, torch.float32)
    assert actual.dtype == torch.float32
    assert torch.equal(actual, expected[0])
    batched = batch_invariant_ops.bmm_batch_invariant(x, weight.mT)
    assert torch.equal(batched, expected.bfloat16())


def test_fixed_order_gemm_consumes_dynamic_weight() -> None:
    x = _random(8, 512, seed=0)
    a = _random(64, 4096, seed=1)
    b = _random(512, 4096, seed=2)
    weight = fixed_order_gemm(a, b)
    torch.cuda.synchronize()
    expected = fixed_order_gemm(x, weight)
    for _ in range(16):
        weight.zero_()
        fixed_order_gemm(a, b, out=weight)
        actual = fixed_order_gemm(x, weight)
        assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    ("groups", "n", "k", "out_dtype"),
    [
        (2, 1024, 4096, torch.bfloat16),
        (1, 96, 7168, torch.bfloat16),
        (1, 576, 7168, torch.float32),
        (1, 4096, 1536, torch.float32),
    ],
)
def test_rows_do_not_depend_on_the_batch(
    groups: int, n: int, k: int, out_dtype: torch.dtype
) -> None:
    x = _random(groups, _ROWS, k, seed=0)
    weight = _random(groups, n, k, seed=1) * k**-0.5
    assert supports_fixed_order_gemm(x, weight)
    full = fixed_order_gemm(x, weight, out_dtype=out_dtype)
    reference = x[:, :8].double() @ weight.mT.double()
    torch.testing.assert_close(
        full[:, :8].double(),
        reference,
        rtol=0.005 if out_dtype == torch.bfloat16 else 1e-4,
        atol=1e-5,
    )
    for rows in (1, 8, 33, 129):
        part = x[:, -rows:]
        eager = fixed_order_gemm(part, weight, out_dtype=out_dtype)
        assert torch.equal(eager, full[:, -rows:]), rows

        captured = torch.empty_like(eager)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fixed_order_gemm(part, weight, out=captured, out_dtype=out_dtype)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured, eager), rows


def test_fixed_order_rejects_incompatible_layouts() -> None:
    x = _random(4, 128, seed=0)
    weight = _random(64, 128, seed=1)
    out = _random(4, 64, seed=2)
    assert supports_fixed_order_gemm(x, weight, out)
    assert not supports_fixed_order_gemm(x[None], weight)
    assert not supports_fixed_order_gemm(x, weight[None])
    assert not supports_fixed_order_gemm(_random(128, 4, seed=3).T, weight)
    unaligned = _random(64 * 128 + 1, seed=4)[1:]
    assert not supports_fixed_order_gemm(unaligned[: x.numel()].view_as(x), weight)
    assert not supports_fixed_order_gemm(x, unaligned.view_as(weight))
    assert not supports_fixed_order_gemm(
        x, weight, unaligned[: out.numel()].view_as(out)
    )
