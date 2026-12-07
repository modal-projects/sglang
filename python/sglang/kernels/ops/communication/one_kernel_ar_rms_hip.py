"""TP4 all-reduce + residual add + RMSNorm in one kernel over the JIT custom all-reduce v2 storage (ROCm).

Bit-identical to AITER's ``CustomAllreduce.custom_fused_ar_rms(..., use_1stage=False)`` for bf16 rows of hidden
size 6144 (see one_kernel_ar_rms_hip.cuh). ``moe_combine_ar_rms`` also runs the GLM MXFP4 Gluon MoE's routed
combine inside the kernel. The caller owns the ``Communicator`` (a pull-plane workspace of at least
``REGION_BYTES`` per rank, zero-filled) and the ``epoch`` tensor (``MAX_ROWS`` int32, zero before the first call).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.communication.aiter_hip_flags import AITER_HIP_FLAGS

if TYPE_CHECKING:
    from sglang.kernels.ops.communication.all_reduce import Communicator

HIDDEN = 6144
MAX_ROWS = 256
WORLD_SIZE = 4
# kRegionBytes in one_kernel_ar_rms_hip.cuh: flags, slices, then [MAX_ROWS][HIDDEN] bf16 staging rows at 1 MiB.
REGION_BYTES = (1 << 20) + MAX_ROWS * HIDDEN * 2



def aiter_include_paths():
    from aiter.jit.core import AITER_CSRC_DIR, CK_DIR, CK_HELPER_DIR

    return [
        f"{AITER_CSRC_DIR}/include",
        f"{CK_DIR}/include",
        f"{CK_DIR}/library/include",
        CK_HELPER_DIR,
    ]


@cache_once
def _module():
    return load_jit(
        "one_kernel_ar_rms_carv2_hip",
        cuda_files=["distributed/one_kernel_ar_rms_hip.cuh"],
        cuda_wrappers=[
            ("run", "one_kernel_ar_rms_hip::OneKernelArRms::run"),
            ("run_moe", "one_kernel_ar_rms_hip::OneKernelArRms::run_moe"),
            ("region_bytes", "one_kernel_ar_rms_hip::OneKernelArRms::region_bytes"),
        ],
        extra_include_paths=aiter_include_paths(),
        extra_cuda_cflags=AITER_HIP_FLAGS,
    )


def shapes_supported(input: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        input.dim() == 2
        and 1 <= input.shape[0] <= MAX_ROWS
        and input.shape[1] == HIDDEN
        and input.dtype == torch.bfloat16
        and input.is_contiguous()
        and residual.shape == input.shape
        and residual.dtype == torch.bfloat16
        and residual.is_contiguous()
        and weight.numel() == HIDDEN
        and weight.dtype == torch.bfloat16
        and weight.is_contiguous()
    )


def fused_ar_rms(
    comm: Communicator,
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    epoch: torch.Tensor,
    peer_inputs: Optional[torch.Tensor] = None,
    relaxed: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """(output, residual_out) of RMSNorm(all_reduce(input) + residual) over the TP4 group of ``comm``.

    ``peer_inputs``: under graph capture, the [4] uint64 row of every rank's pointer to its own ``input``
    (CustomAllReduceV2.graph_input_peers); None stages ``input`` through the workspace first. ``relaxed`` picks
    the v2 slice barrier over the release / acquire one.
    """
    output = torch.empty_like(input)
    residual_out = torch.empty_like(input)
    _module().run(
        comm, input, residual, weight.view(-1), output, residual_out, float(eps), epoch, peer_inputs, relaxed
    )
    return output, residual_out


def moe_combine_ar_rms(
    comm: Communicator,
    shared: torch.Tensor,
    parts: torch.Tensor,
    records: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    epoch: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """(output, residual_out) of RMSNorm(all_reduce(combine(parts, records) + shared) + residual).

    ``shared``, ``parts`` and ``records`` come from the Gluon MoE's ``fused_moe(..., defer_combine=True)``; the
    result is what ``combine_parts`` followed by ``fused_ar_rms(relaxed=True)`` gives, bit for bit.
    """
    output = torch.empty_like(shared)
    residual_out = torch.empty_like(shared)
    _module().run_moe(
        comm, parts, records, shared, residual, weight.view(-1), output, residual_out, float(eps), epoch
    )
    return output, residual_out
