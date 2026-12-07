"""The one-kernel TP4 fused all-reduce + residual + RMSNorm on ROCm, on a JIT custom all-reduce v2 (carv2).

The TP group keeps AITER's custom all-reduce as its ``ca_comm``: it still serves every other collective, the
one-stage fused AR + RMSNorm below 128 KB, and the reference path of the check modes. ``OneKernelArRms`` owns a
separate carv2 instance next to it, used only by this kernel: its pull-plane workspace (symmetric, uncached) holds
the kernel's flags, reduced slices and staging rows, and its graph-input registration hands a captured kernel the
peers' pointers to their own inputs.

Check modes (first N eager calls, totals logged): SGLANG_ROCM_ONE_KERNEL_AR_RMS_CHECK (v1 sync) and
SGLANG_ROCM_ONE_KERNEL_AR_RMS_V2_CHECK (v2 sync) count the bytes that differ from AITER's two-kernel
``custom_fused_ar_rms(..., use_1stage=False)`` on the same inputs.
"""

from __future__ import annotations

import logging
from typing import Tuple

import torch
from torch.distributed import ProcessGroup

from sglang.kernels.ops.communication import one_kernel_ar_rms_hip as ops
from sglang.srt.distributed.comm_cleanup import register_comm_cleanup
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


class _CheckTotals:
    """Differing bytes against AITER's two-kernel path, accumulated on device and logged periodically."""

    def __init__(self, label: str, limit: int, rank: int):
        self.label = label
        self.limit = limit
        self.rank = rank
        self.calls = 0
        self.rows = 0
        self.diff = None  # [output, residual_out] differing bytes

    def active(self) -> bool:
        return self.calls < self.limit and not torch.cuda.is_current_stream_capturing()

    def add(self, outputs, references, rows: int) -> None:
        if self.diff is None:
            self.diff = torch.zeros(len(outputs), dtype=torch.int64, device=outputs[0].device)
        for i, (out, ref) in enumerate(zip(outputs, references)):
            self.diff[i] += (out.view(torch.uint8) != ref.view(torch.uint8)).sum()
        self.calls += 1
        self.rows += rows
        if self.calls % 1000 == 0 or self.calls == self.limit:
            logger.info(
                "%s check totals vs aiter (rank %d): calls=%d rows=%d bytes_compared=%d diff_bytes=%s",
                self.label,
                self.rank,
                self.calls,
                self.rows,
                len(outputs) * self.rows * ops.HIDDEN * 2,
                self.diff.tolist(),
            )


class OneKernelArRms:
    def __init__(self, group: ProcessGroup, device: torch.device):
        from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
            CustomAllReduceV2,
        )

        # The kernel only needs the pull plane's workspace; carv2 always builds a push plane, so keep it minimal.
        self.comm = CustomAllReduceV2(
            group,
            device,
            max_pull_size=ops.REGION_BYTES,
            max_pull_blocks=1,
            max_push_size=1024,
            max_push_blocks=1,
        )
        self.disabled = (
            self.comm.disabled
            or self.comm.world_size != ops.WORLD_SIZE
            or self.comm.max_pull_size < ops.REGION_BYTES
        )
        if self.comm.disabled:
            logger.warning("One-kernel AR+RMSNorm disabled: no custom all-reduce v2 for this group")
            return
        register_comm_cleanup(self.comm)
        self.rank = self.comm.rank
        # per-row call epochs; only this rank reads or writes them, so ordinary device memory
        self.epoch = torch.zeros(ops.MAX_ROWS, dtype=torch.int32, device=device)
        self.relaxed = envs.SGLANG_ROCM_ONE_KERNEL_AR_RMS_V2.get()
        self._check = _CheckTotals(
            "one-kernel AR+RMSNorm " + ("v2" if self.relaxed else "v1"),
            envs.SGLANG_ROCM_ONE_KERNEL_AR_RMS_V2_CHECK.get()
            if self.relaxed
            else envs.SGLANG_ROCM_ONE_KERNEL_AR_RMS_CHECK.get(),
            self.rank,
        )
        if self.rank == 0:
            logger.info(
                "One-kernel AR+RMSNorm on custom all-reduce v2: %d-byte region per rank, %s sync",
                ops.REGION_BYTES,
                "v2 (relaxed)" if self.relaxed else "v1 (release/acquire)",
            )

    def capture(self):
        return self.comm.capture()

    def supported(self, input: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> bool:
        return not self.disabled and ops.shapes_supported(input, residual, weight)

    def __call__(
        self, input: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float, reference_comm
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """(output, residual_out); ``reference_comm`` is AITER's CustomAllreduce, used by the check modes."""
        # AITER's eager path inside its capture() scope (graph warmups) gives no defined reference
        if not self._check.active() or reference_comm._IS_CAPTURING:
            return self._run(input, residual, weight, eps)
        ref = reference_comm.custom_fused_ar_rms(input.clone(), residual.clone(), weight, eps, False)
        outputs = self._run(input, residual, weight, eps)
        self._check.add(outputs, ref, input.shape[0])
        return outputs

    def _run(self, input, residual, weight, eps):
        return ops.fused_ar_rms(
            self.comm.obj,
            input,
            residual,
            weight,
            eps,
            epoch=self.epoch,
            peer_inputs=self.comm.graph_input_peers(input),
            relaxed=self.relaxed,
        )

    def moe_combine(
        self,
        shared: torch.Tensor,
        parts: torch.Tensor,
        records: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """RMSNorm(all_reduce(combine(parts, records) + shared) + residual): the Gluon MoE combine in the kernel."""
        return ops.moe_combine_ar_rms(
            self.comm.obj, shared, parts, records, residual, weight, eps, epoch=self.epoch
        )
