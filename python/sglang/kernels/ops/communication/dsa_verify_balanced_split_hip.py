"""Context-balanced target-verify indexer split on AITER's custom all-reduce (ROCm TP4).

``balanced_split_prep`` assigns the verify requests to the attention-TP ranks (count-capped LPT on each request's
context length; identical on every rank) and builds this rank's inputs; ``allgather_rows`` gathers every rank's top-k
rows and writes each one to its request's row of the output.
"""

import logging
from typing import NamedTuple

import torch
from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce
from aiter.jit.core import AITER_CSRC_DIR, CK_DIR, CK_HELPER_DIR

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.communication.aiter_hip_flags import AITER_HIP_FLAGS

logger = logging.getLogger(__name__)

MAX_REQS = 256


@cache_once
def _module():
    return load_jit(
        "dsa_verify_balanced_split_hip",
        cuda_files=["distributed/dsa_verify_balanced_split_hip.cuh"],
        cuda_wrappers=[
            ("prep", "DsaVerifyBalancedSplit::prep"),
            ("allgather_rows", "DsaVerifyBalancedSplit::allgather_rows"),
        ],
        extra_include_paths=[
            f"{AITER_CSRC_DIR}/include",
            f"{CK_DIR}/include",
            f"{CK_DIR}/library/include",
            CK_HELPER_DIR,
        ],
        extra_cuda_cflags=AITER_HIP_FLAGS,
    )


class BalancedSplit(NamedTuple):
    req_ids: torch.Tensor  # [cap] int32, request of each local slot (-1 unused)
    ctx_local: torch.Tensor  # [cap] int32, the request's last verify-row length (0 unused)
    seqlens_local: torch.Tensor  # [cap * next_n] int32 (0 unused)
    pt_req_local: torch.Tensor  # [cap, nblk] int32
    pt_rows_local: torch.Tensor  # [cap * next_n, nblk] int32
    dst_rows: torch.Tensor  # [world * cap * next_n] int32, gathered row -> output row (unused -> trash row)


def balanced_split_prep(
    seqlens_rows: torch.Tensor, block_tables: torch.Tensor, next_n: int, world: int, rank: int, cap: int
) -> BalancedSplit:
    dev = seqlens_rows.device
    nblk = block_tables.shape[1]
    i32 = dict(device=dev, dtype=torch.int32)
    out = BalancedSplit(
        torch.empty(cap, **i32),
        torch.empty(cap, **i32),
        torch.empty(cap * next_n, **i32),
        torch.empty((cap, nblk), **i32),
        torch.empty((cap * next_n, nblk), **i32),
        torch.empty(world * cap * next_n, **i32),
    )
    _module().prep(seqlens_rows, block_tables, next_n, world, rank, cap, *out)
    return out


def allgather_rows_supported(communicator, local: torch.Tensor) -> bool:
    if not isinstance(communicator, CustomAllreduce) or communicator.disabled:
        return False
    if communicator._is_gfx1250 or communicator._use_vmm or communicator.world_size != 4:
        return False
    return (
        local.dim() == 2
        and local.is_contiguous()
        and (local.shape[1] * local.element_size()) % 16 == 0
        and communicator.should_custom_ag(local)
    )


def allgather_rows(
    communicator: CustomAllreduce, local: torch.Tensor, dst_rows: torch.Tensor, out_rows: int, staged: bool
) -> torch.Tensor:
    """[out_rows, width]: gathered row g (rank-major) lands in row dst_rows[g]. staged: copy the input into the
    registered pool first (outside graph capture, as AITER's unregistered all-gather does)."""
    # one trash row past the result takes the ranks' unused slots
    output = torch.empty((out_rows + 1, local.shape[1]), device=local.device, dtype=local.dtype)
    pool = communicator._pool["input"]
    _module().allgather_rows(
        communicator._ptr,
        local,
        output,
        dst_rows,
        pool.data_ptr if staged else 0,
        pool.max_size if staged else 0,
    )
    return output[:out_rows]
