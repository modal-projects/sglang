"""Gluon MoE combine handed to the next fused all-reduce + RMSNorm (SGLANG_ROCM_MOE_AR_COMBINE=1, ROCm TP4).

At verify / decode M the GLM MXFP4 Gluon MoE ends with ``_shared_finish`` (the shared expert's down GEMM plus the
weighted sum of the 8 routed parts), and the layer boundary then runs the one-kernel AR + RMSNorm on its output.
With this mode the down kernel also runs the shared expert's tiles, ``_shared_finish`` is skipped, and the MoE output
tensor carries the routed parts until its consumer:
  - the one-kernel AR + RMSNorm (``fused_ar_rms``) does the combine inside the kernel (OneKernelArRms.moe_combine),
  - any other consumer first finishes it with ``combine_parts`` (``materialize``).
Both give the bits ``_shared_finish`` gives. A deferred output must be consumed before the next MoE layer defers.

SGLANG_ROCM_MOE_AR_COMBINE_CHECK=N: for the first N eager fused calls, also run the full MoE (with
``_shared_finish``) and AITER's two-kernel AR + RMSNorm on it, and count differing bytes of the MoE output, the norm
output and the residual output.
"""

import logging
from typing import Optional
from sglang.srt.environ import envs

import torch

logger = logging.getLogger(__name__)

ENABLED = envs.SGLANG_ROCM_MOE_AR_COMBINE.get()
_CHECK_LIMIT = envs.SGLANG_ROCM_MOE_AR_COMBINE_CHECK.get()
# the one-kernel AR + RMSNorm serves 11-256 rows (below 128 KB the boundary takes AITER's one-stage kernel)
_MIN_ROWS, _MAX_ROWS = 11, 256
_ATTR = "_glm_moe_deferred_combine"


class _Pending:
    __slots__ = ("parts", "records", "reference")

    def __init__(self, parts, records, reference):
        self.parts = parts
        self.records = records
        self.reference = reference


class _State:
    outstanding = 0
    calls = 0
    rows = 0
    materialized = 0
    diff = None  # [moe output, norm output, residual output] differing bytes, on device


def checking() -> bool:
    return _State.calls < _CHECK_LIMIT and not torch.cuda.is_current_stream_capturing()


def should_defer(*, rows: int, is_last_layer: bool, reduce_results: bool, native_shared: bool) -> bool:
    return (
        ENABLED
        and _MIN_ROWS <= rows <= _MAX_ROWS
        and not is_last_layer
        and not reduce_results
        and not native_shared
    )


def defer(out: torch.Tensor, parts: torch.Tensor, records: torch.Tensor, reference: Optional[torch.Tensor]):
    """Mark ``out`` (shared-expert rows only) as owing the routed combine."""
    if _State.outstanding:
        raise RuntimeError("a deferred Gluon MoE combine was never consumed")
    setattr(out, _ATTR, _Pending(parts, records, reference))
    _State.outstanding = 1


def _take(t: torch.Tensor) -> Optional[_Pending]:
    pending = t.__dict__.pop(_ATTR, None)
    if pending is not None:
        _State.outstanding = 0
    return pending


def materialize(t: torch.Tensor) -> torch.Tensor:
    """Finish a deferred MoE output in place (no-op for any other tensor)."""
    pending = _take(t)
    if pending is not None:
        from sglang.srt.layers.moe.gluon_kernels.glm_mxfp4.fused_moe_tp4_m128_4192 import combine_parts

        combine_parts(t, pending.parts, pending.records)
        _State.materialized += 1
    return t


def fused_ar_rms(
    one_kernel, ca_comm, input_: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
):
    """(output, residual_out) with the combine inside the one-kernel AR + RMSNorm, or None for a plain tensor; a
    deferred output that the kernel cannot take is materialized and None returned (the caller's path runs).

    ``one_kernel`` is the group's OneKernelArRms (or None); ``ca_comm`` is AITER's custom all-reduce, whose size
    cutoff gates the fused path and whose two-kernel path is the check mode's reference."""
    pending = _take(input_)
    if pending is None:
        return None
    from sglang.srt.environ import envs

    usable = (
        one_kernel is not None
        and one_kernel.relaxed
        and ca_comm is not None
        and not ca_comm.disabled
        and envs.SGLANG_ROCM_ONE_KERNEL_AR_RMS_V2.get()
        and ca_comm.should_custom_ar(input_)
        and one_kernel.supported(input_, residual, weight)
    )
    if not usable:
        from sglang.srt.layers.moe.gluon_kernels.glm_mxfp4.fused_moe_tp4_m128_4192 import combine_parts

        combine_parts(input_, pending.parts, pending.records)
        _State.materialized += 1
        return None
    # AITER's eager path inside its capture() scope (graph warmups) gives no defined reference
    if pending.reference is not None and checking() and not ca_comm._IS_CAPTURING:
        return _checked(one_kernel, ca_comm, input_, pending, residual, weight, eps)
    return one_kernel.moe_combine(input_, pending.parts, pending.records, residual, weight, eps)


def _checked(one_kernel, ca_comm, input_, pending, residual, weight, eps):
    from sglang.srt.layers.moe.gluon_kernels.glm_mxfp4.fused_moe_tp4_m128_4192 import combine_parts

    reference = pending.reference
    ref_out, ref_residual_out = ca_comm.custom_fused_ar_rms(
        reference.clone(), residual.clone(), weight, eps, False
    )
    combined = combine_parts(input_.clone(), pending.parts, pending.records)
    output, residual_out = one_kernel.moe_combine(
        input_, pending.parts, pending.records, residual, weight, eps
    )
    if _State.diff is None:
        _State.diff = torch.zeros(3, dtype=torch.int64, device=input_.device)
    _State.diff[0] += (combined.view(torch.uint8) != reference.view(torch.uint8)).sum()
    _State.diff[1] += (output.view(torch.uint8) != ref_out.view(torch.uint8)).sum()
    _State.diff[2] += (residual_out.view(torch.uint8) != ref_residual_out.view(torch.uint8)).sum()
    _State.calls += 1
    _State.rows += input_.shape[0]
    if _State.calls % 1000 == 0 or _State.calls == _CHECK_LIMIT:
        moe_diff, out_diff, res_diff = _State.diff.tolist()
        logger.info(
            "MoE combine + AR+RMSNorm check totals vs aiter (rank %d): calls=%d rows=%d moe_out_diff_bytes=%d "
            "out_diff_bytes=%d residual_out_diff_bytes=%d materialized=%d",
            ca_comm.rank,
            _State.calls,
            _State.rows,
            moe_diff,
            out_diff,
            res_diff,
            _State.materialized,
        )
    return output, residual_out
