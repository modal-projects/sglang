from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    from tvm_ffi import Module

    from sglang.kernels.ops.communication.all_reduce import Communicator


@cache_once
def get_all_to_all_push_module(world_size: int) -> Module:
    args = make_cpp_args(world_size, is_arch_support_pdl())
    return load_jit(
        "all_to_all_push",
        *args,
        cuda_files=["distributed/all_to_all_push.cuh"],
        cuda_wrappers=[("run", f"AllToAllPushKernel<{args}>::run")],
    )


@debug_kernel_api
def all_to_all_push(
    comm: Communicator,
    x: torch.Tensor,
    shape: tuple[int, ...],
    *,
    rows: int,
    source: tuple[int, int],
    target: tuple[int, int],
) -> torch.Tensor:
    """Send each peer ``rows`` rows of ``x`` and return theirs as ``shape``.

    ``source`` and ``target`` are ``(peer, row)`` strides, in rows: row ``i`` for
    peer ``p`` is row ``p * source[0] + i * source[1]`` of ``x``, and the one from
    peer ``p`` lands at ``p * target[0] + i * target[1]``. Use ``(rows, 1)`` or
    ``(1, world_size)`` for the target. ``source[0] == 0`` sends every peer the same
    rows, an all-gather. Bits survive, except that a 4-byte word holding two
    0x7F81 NaNs arrives as two quiet NaNs.
    """
    out = torch.empty(shape, dtype=x.dtype, device=x.device)
    get_all_to_all_push_module(comm.world_size).run(
        comm, x, out, rows, *source, *target
    )
    return out
