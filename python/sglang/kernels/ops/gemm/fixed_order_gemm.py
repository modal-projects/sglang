"""BF16 GEMMs whose rows keep the same bytes at every row count, eager or captured.

K is cut into fixed equal pieces, four from K = 4096 and one below. Each piece is one
serial chain of tensor-core products from zero, and the FP32 piece sums are added in
ascending order, so tile sizes and launch paths cannot change a row.
"""

from __future__ import annotations

import dataclasses
from functools import cache
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk_epilogue import (
        SplitKTactic,
    )

_SPLIT_MIN_K = 4096
_CTA_K = 128
_N_TILE = 64
_M_TILES = (8, 16, 32, 64)
# Past this many blocks per SM, QuACK's large tiles are faster than cluster tiles.
_MAX_BLOCKS_PER_SM = 3


def fixed_split_k(k: int) -> int:
    return 4 if k >= _SPLIT_MIN_K else 1


@cache
def _cluster_tactic(m: int, n: int, k: int, num_sm: int) -> SplitKTactic | None:
    """The smallest row tile that fits one wave; None when QuACK should run instead."""
    # CuTeDSL is unavailable on CPU hosts.
    from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk_epilogue import (
        _SMEM_CAPACITY_BYTES,
        SplitKTactic,
        _max_ab_stages_for,
    )

    split_k = fixed_split_k(k)

    def blocks(m_tile: int) -> int:
        return -(-n // _N_TILE) * -(-m // m_tile) * split_k

    m_tile = next((t for t in _M_TILES if blocks(t) <= num_sm), _M_TILES[-1])
    if blocks(m_tile) > _MAX_BLOCKS_PER_SM * num_sm:
        return None
    tactic = SplitKTactic(_N_TILE, m_tile, split_k, 2)
    return dataclasses.replace(
        tactic, ab_stages=_max_ab_stages_for(tactic, _SMEM_CAPACITY_BYTES)
    )


def supports_fixed_order_gemm(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor | None = None
) -> bool:
    if x.ndim != weight.ndim or x.ndim not in (2, 3):
        return False
    n, k = weight.shape[-2:]
    return (
        x.is_cuda
        and x.device == weight.device
        and torch.cuda.get_device_capability(x.device)[0] == 10
        and k > 0
        and n % 16 == 0
        and x.shape[:-2] == weight.shape[:-2]
        and x.shape[-1] == k
        and x.stride(-1) == 1
        and x.stride(-2) >= k
        and x.stride(-2) % 8 == 0
        and (x.ndim == 2 or x.stride(0) % 16 == 0)
        and x.data_ptr() % 32 == weight.data_ptr() % 32 == 0
        and (
            out is None
            or (
                out.device == x.device
                and out.shape == (*x.shape[:-1], n)
                and out.dtype in (torch.bfloat16, torch.float32)
                and out.is_contiguous()
                and out.data_ptr() % 32 == 0
            )
        )
        and x.dtype == weight.dtype == torch.bfloat16
        and k % (_CTA_K * fixed_split_k(k)) == 0
        and weight.is_contiguous()
    )


def fixed_order_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """``x[M, K] @ weight[N, K]^T``, or one such product per leading group."""
    if not supports_fixed_order_gemm(x, weight, out) or (
        out is None and out_dtype not in (torch.bfloat16, torch.float32)
    ):
        raise ValueError("Unsupported fixed-order BF16 GEMM layout, dtype, or device")
    weight = weight.detach()
    m, (n, k) = x.shape[-2], weight.shape[-2:]
    if out is None:
        out = torch.empty((*x.shape[:-1], n), dtype=out_dtype, device=x.device)
    if out.numel() == 0:
        return out
    num_sm = torch.cuda.get_device_properties(x.device).multi_processor_count
    tactic = _cluster_tactic(m, n, k, num_sm)
    if tactic is None:
        # QuACK is unavailable on CPU hosts.
        from quack.gemm_interface import gemm

        return gemm(
            x.contiguous(),
            weight.mT,
            out=out,
            split_k=fixed_split_k(k),
            tuned=False,
        )

    # CuTeDSL is unavailable on CPU hosts.
    from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk_epilogue import (
        run_splitk_dense,
    )

    groups = zip(x, weight, out, strict=True) if x.ndim == 3 else ((x, weight, out),)
    for x_2d, weight_2d, out_2d in groups:
        run_splitk_dense(x_2d, weight_2d.T, None, out_2d, True, tactic)
    return out
