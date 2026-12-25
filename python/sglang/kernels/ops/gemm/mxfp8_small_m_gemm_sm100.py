from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# SM103a (tok, stages, split_k) tuned on HBM-cold PDL chains; gated to K=6144.
_SM100_SMALL_M_CONFIGS_LE8: dict[tuple[int, int], tuple[int, int, int]] = {
    (2624, 6144): (8, 8, 4),
    (3072, 6144): (8, 8, 4),
    (4096, 6144): (8, 6, 4),
}

_SM100_SMALL_M_CONFIGS_LE16: dict[tuple[int, int], tuple[int, int, int]] = {
    (2624, 6144): (16, 8, 4),
    (3072, 6144): (16, 7, 4),
    (4096, 6144): (16, 6, 4),
}


def is_supported_arch() -> bool:
    arch = current_arch()
    return arch.is_sm(10, 0) or arch.is_sm(10, 3)


def select_mxfp8_small_m_config(
    m: int, n: int, k: int, *, batch_invariant: bool = False
) -> Optional[Tuple[int, int, int]]:
    if k <= 0 or k % 128 != 0 or m <= 0:
        return None
    if batch_invariant:
        if m > 64 or n < 4096:
            return None
        tok = max(8, 1 << (m - 1).bit_length())
        stages = 2 if k <= 256 else (6 if tok == 64 else 8)
        return tok, stages, 1
    if m <= 8:
        return _SM100_SMALL_M_CONFIGS_LE8.get((n, k))
    if m <= 16:
        return _SM100_SMALL_M_CONFIGS_LE16.get((n, k))
    return None


def can_use_mxfp8_small_m_gemm_sm100(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
) -> Optional[Tuple[int, int, int]]:
    if not supports_mxfp8_gemm_sm100(x, x_scale, w, w_scale):
        return None
    return select_mxfp8_small_m_config(x.shape[0], w.shape[0], x.shape[1])


def supports_mxfp8_gemm_sm100(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
) -> bool:
    if not (
        x.is_cuda
        and w.is_cuda
        and x_scale.is_cuda
        and w_scale.is_cuda
        and x.device == w.device == x_scale.device == w_scale.device
        and is_supported_arch()
        and x.dtype == torch.float8_e4m3fn
        and w.dtype == torch.float8_e4m3fn
        and x_scale.dtype in (torch.uint8, torch.float8_e8m0fnu)
        and w_scale.dtype in (torch.uint8, torch.float8_e8m0fnu)
        and x.ndim == 2
        and w.ndim == 2
        and x.is_contiguous()
        and w.is_contiguous()
        and x_scale.is_contiguous()
        and w_scale.is_contiguous()
        and x.data_ptr() % 16 == 0
        and w.data_ptr() % 16 == 0
        and x_scale.data_ptr() % 16 == 0
        and w_scale.data_ptr() % 16 == 0
    ):
        return False
    m, k = x.shape
    n, k_w = w.shape
    scale_tile = ((k + 127) // 128) * 512
    return (
        m > 0
        and n > 0
        and n % 8 == 0
        and k == k_w
        and k > 0
        and k % 32 == 0
        and x_scale.numel() >= ((m + 127) // 128) * scale_tile
        and w_scale.numel() >= ((n + 127) // 128) * scale_tile
    )


@cache_once
def _jit_module(tok: int, stages: int, split_k: int) -> Module:
    if not is_supported_arch():
        raise RuntimeError("mxfp8_small_m_gemm_sm100 requires SM100 or SM103")
    args = make_cpp_args(tok, stages, split_k, is_arch_support_pdl())
    return load_jit(
        "mxfp8_small_m_gemm_sm100",
        *args,
        cuda_files=["gemm/mxfp8_small_m_gemm_sm100.cuh"],
        cuda_wrappers=[("run", f"mxfp8_small_m_gemm<{args}>")],
    )


def mxfp8_small_m_gemm_sm100(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    tok: int = 8,
    stages: int = 6,
    split_k: int = 6,
) -> torch.Tensor:
    m = x.shape[0]
    n = w.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _jit_module(tok, stages, split_k).run(
        out,
        x,
        x_scale.view(torch.uint8).reshape(-1),
        w,
        w_scale.view(torch.uint8).reshape(-1),
    )
    return out
