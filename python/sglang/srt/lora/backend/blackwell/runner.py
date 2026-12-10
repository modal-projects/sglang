"""Compile and launch one BF16 fused projection (TLinear) on SGLang tensors."""

import logging
import time

import cuda.bindings.driver as cuda
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import from_dlpack

logger = logging.getLogger(__name__)

# Alignment required per kernel argument: 16 B for TMA / vectorized tensors, 4 B for
# 1D metadata slices (e.g. batch.scalings when max_loras_per_batch % 4 != 0).
_ARG_ALIGN = (
    16,  # w
    16,  # x
    16,  # a_buf
    16,  # b_mirror
    16,  # y
    16,  # z
    4,  # slots
    4,  # ranks
    4,  # scales
    4,  # ready
    4,  # epoch
    4,  # active_mask
    16,  # qn_w
    16,  # kn_w
    16,  # cs
    4,  # pos
    16,  # kc
    16,  # vc
    4,  # loc
    16,  # q
    16,  # gate
    4,  # axis
)


class FusedProjection:
    """One compiled BF16 TLinear (shape, batch size) and its stream-ordered launch scratch."""

    def __init__(self, op, device):
        self.op = op
        self.fn = None
        self.z = torch.zeros(
            op.q,
            max(op.T, op.n_mma),
            op.slices * 32,
            device=device,
            dtype=torch.float32,
        )
        self.ready = torch.zeros(1, device=device, dtype=torch.int32)
        self.epoch = torch.zeros(op.grid, device=device, dtype=torch.int32)
        self._all_slots = torch.full(
            (1,), (1 << op.n_slots) - 1, device=device, dtype=torch.int32
        )
        self._f32 = torch.zeros(16, device=device, dtype=torch.float32)
        self._i64 = torch.zeros(16, device=device, dtype=torch.int64)
        self._bf3 = torch.zeros(1, 1, 16, device=device, dtype=torch.bfloat16)
        self._bf2 = torch.zeros(1, 16, device=device, dtype=torch.bfloat16)
        self._axis = torch.zeros(64, device=device, dtype=torch.int32)

    @property
    def compiled(self):
        return self.fn is not None

    def __call__(
        self,
        w,
        x,
        a_buf,
        b_mirror,
        slots,
        ranks,
        scales,
        y,
        *,
        active_mask=None,
        io=None,
    ):
        """y = x @ w.T + per-token BF16 LoRA."""
        K = w.shape[1]
        refs = [
            w.unsqueeze(-1),
            x.unsqueeze(-1),
            a_buf.reshape(-1, K).unsqueeze(-1),
            b_mirror.unsqueeze(-1),
            y,
            self.z,
            slots,
            ranks,
            scales,
            self.ready,
            self.epoch,
            active_mask if active_mask is not None else self._all_slots,
        ]
        if io is not None:
            refs += [
                io["qn_w"],
                io["kn_w"],
                io["cs"],
                io["pos"],
                io["kc"],
                io["vc"],
                io["loc"],
                io["q"],
                io["gate"] if io.get("gate") is not None else io["q"],
                io["axis"] if io.get("axis") is not None else self._axis,
            ]
        else:
            refs += [
                self._f32,
                self._f32,
                self._f32.view(1, 16),
                self._i64,
                self._bf3,
                self._bf3,
                self._i64,
                self._bf2,
                self._bf2,
                self._axis,
            ]
        args = [
            from_dlpack(t, assumed_align=align)
            for t, align in zip(refs, _ARG_ALIGN, strict=True)
        ]
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        if self.fn is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "blackwell LoRA: kernel compile requested during graph capture"
                )
            t0 = time.perf_counter()
            self.fn = cute.compile(self.op, *args, stream)
            logger.info(
                "blackwell LoRA: compiled %r in %.1fs",
                self.op,
                time.perf_counter() - t0,
            )
        self.fn(*args, stream)
