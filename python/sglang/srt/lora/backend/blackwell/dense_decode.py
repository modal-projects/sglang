"""Blackwell (SM100/SM103) BF16 dense decode fast path for TritonV2LoRABackend.

Attached automatically on SM100/SM103 GPUs when ``max_loras_per_batch <= 8``,
``SGLANG_BLACKWELL_BF16_LORA != "0"``, and ``--enable-lora-overlap-loading`` is
disabled. Prefill, embeddings, pruned ``lm_head``, non-BF16 layers, SM90/H100/H200,
and any unsupported shapes fall through cleanly to ``TritonV2LoRABackend``.

Decode dispatch (1 <= T <= 256, max rank 32, <= 8 adapter slots):
  * ``SmallMLoRARunner`` (T <= 8, T*N*64 <= 6 MB, plus decode ``lm_head``);
  * ``MidHighTCLoRARunner`` (narrow-N / wide-K K >= 2*N, plus decode ``lm_head`` T > 8);
  * ``TLinear`` (single-kernel fused BF16 base + multi-LoRA, plus fused ``silu_mul``
    and ``qkv`` norm/RoPE/KV-cache epilogues).
"""

from __future__ import annotations

import importlib.util
import logging
import os
import weakref

import torch

from sglang.srt.lora.backend.blackwell.small_m_bf16 import (
    MidHighTCLoRARunner,
    SmallMLoRARunner,
)
from sglang.srt.lora.dense.plan import DenseLoraKind
from sglang.srt.lora.utils import Phase
from sglang.srt.model_executor.forward_context import get_token_to_kv_pool
from sglang.srt.runtime_context import get_exec, get_lora, get_parallel

logger = logging.getLogger(__name__)

MAX_TOKENS = min(512, int(os.environ.get("SGLANG_BLACKWELL_LORA_MAX_TOKENS", "512")))
RANK = 32
SMALL_M_MAX = 8
SMALL_M_B_BYTES_MAX = 6 * 1024 * 1024
SHARED_EXPERT_RESERVED_SMS = 20


def _deterministic_or_rl_active() -> bool:
    try:
        det = get_exec().deterministic
        return bool(
            det.enable_deterministic_inference or det.rl_on_policy_target is not None
        )
    except (ValueError, RuntimeError):
        return False


def enabled(device: torch.device | None = None, server_args=None) -> bool:
    if os.environ.get("SGLANG_BLACKWELL_BF16_LORA", "1") == "0":
        return False
    if not torch.cuda.is_available() or importlib.util.find_spec("cutlass") is None:
        return False
    dev = device if device is not None and device.type == "cuda" else None
    if torch.cuda.get_device_capability(dev)[0] != 10:
        return False
    try:
        if get_lora().enable_lora_overlap_loading:
            return False
    except (ValueError, RuntimeError):
        if getattr(server_args, "enable_lora_overlap_loading", False):
            return False
    try:
        exec_ctx = get_exec()
        if exec_ctx.overlap.enable_two_batch_overlap:
            return False
        det = exec_ctx.deterministic
        if det.enable_deterministic_inference or det.rl_on_policy_target is not None:
            return False
    except (ValueError, RuntimeError):
        if (
            getattr(server_args, "enable_two_batch_overlap", False)
            or getattr(server_args, "enable_deterministic_inference", False)
            or getattr(server_args, "rl_on_policy_target", None) is not None
        ):
            return False
    return True


def _rl_on_policy_active() -> bool:
    return _deterministic_or_rl_active()


class _MirrorEntry:
    def __init__(self, src: torch.Tensor, mirror: torch.Tensor):
        self.src = src
        self.mirror = mirror


class BlackwellBf16DenseDecode:
    """SM100/SM103 BF16 dense decode plan helper owned by TritonV2LoRABackend."""

    MAX_TOKENS = MAX_TOKENS
    SHARED_EXPERT_RESERVED_SMS = SHARED_EXPERT_RESERVED_SMS

    def __init__(self, backend):
        self._backend = backend
        device = backend.device
        n_slots = backend.max_loras_per_batch
        self.device = device
        self.max_loras_per_batch = n_slots

        self._kernels = {}
        self._mirrored: weakref.WeakSet = weakref.WeakSet()
        self._weights_version = None
        self._tlinear_max_grid: int | None = None

        self._pin_ring = None
        self._pin_cap = 0
        self._pin_idx = 0
        self._pin_events = [None] * 4
        self._pad_slots = torch.full((2,), -1, dtype=torch.int32, device=device)

        self._small_m = SmallMLoRARunner(device, max_t=SMALL_M_MAX)
        self._midhigh_tc = MidHighTCLoRARunner(device, max_t=MAX_TOKENS)
        self._tc_valid = False
        self._tc_bs = 0
        self._tc_n_segs = n_slots + 1
        # Place the runtime active-slot bitmask on a 16-byte boundary for CuTe from_dlpack.
        self._tc_mask_off = (n_slots + 5) & ~3
        self._tc_seg_buf = torch.zeros(
            self._tc_mask_off + 1, dtype=torch.int32, device=device
        )
        self._tc_seg_indptr = self._tc_seg_buf[: n_slots + 2]
        self._active_mask = self._tc_seg_buf[self._tc_mask_off : self._tc_mask_off + 1]
        self._active_mask.fill_((1 << n_slots) - 1)
        self._tc_seg_wi = torch.tensor(
            list(range(n_slots)) + [-1], dtype=torch.int32, device=device
        )
        self._tc_perm = torch.arange(MAX_TOKENS, dtype=torch.int32, device=device)
        self._tc_pin_ring = [
            (
                torch.zeros(self._tc_mask_off + 1, dtype=torch.int32, pin_memory=True),
                torch.zeros(MAX_TOKENS, dtype=torch.int32, pin_memory=True),
            )
            for _ in range(4)
        ]
        self._tc_pin_events = [None] * 4
        self._tc_pin_idx = 0
        self._decode_or_verify = False

    @property
    def active(self) -> bool:
        return self._decode_or_verify

    @classmethod
    def maybe_build(cls, backend, server_args=None) -> BlackwellBf16DenseDecode | None:
        if backend.max_loras_per_batch > 8 or not enabled(
            backend.device, server_args=server_args
        ):
            return None
        return cls(backend)

    def reset_batch_state(self) -> None:
        self._tc_valid = False
        self._decode_or_verify = False

    def fill_decode_batch(self, batch, weight_indices, lora_ranks, scalings) -> None:
        """Zero-alloc 4-slot pinned H2D ring for decode CUDA graphs (avoids cudaHostAlloc)."""
        slots = self.max_loras_per_batch
        requests = len(weight_indices)
        if requests > batch.weight_indices.numel():
            raise ValueError("LoRA requests exceed the graph metadata capacity")
        head = 2 * slots + requests
        if self._pin_ring is None or self._pin_cap < head:
            cap = max(head, 2 * slots + MAX_TOKENS)
            self._pin_ring = [
                torch.empty(cap, dtype=torch.int32, pin_memory=True) for _ in range(4)
            ]
            self._pin_events = [None] * 4
            self._pin_cap = cap
            self._pin_idx = 0
        idx = self._pin_idx
        self._pin_idx = (idx + 1) & 3
        ev = self._pin_events[idx]
        if ev is not None:
            ev.synchronize()
        host = self._pin_ring[idx]
        host_f = host[slots : 2 * slots].view(torch.float32)
        for i in range(slots):
            host[i] = lora_ranks[i]
            host_f[i] = scalings[i]
        off = 2 * slots
        for i in range(requests):
            host[off + i] = weight_indices[i]
        batch.packed[:head].copy_(host[:head], non_blocking=True)
        if ev is None:
            ev = torch.cuda.Event()
            self._pin_events[idx] = ev
        ev.record(torch.cuda.current_stream(self.device))

    def _prepare_tc_segments(
        self, weight_indices, bs: int, lora_ranks=None, tokens_per_request: int = 1
    ) -> None:
        """O(bs) zero-alloc counting sort by adapter slot + active-slot bitmask H2D."""
        if bs <= 0 or bs > MAX_TOKENS or tokens_per_request <= 0:
            self._tc_valid = False
            return
        n_slots = self.max_loras_per_batch
        n_segs = n_slots + 1
        counts = [0] * n_segs
        n_wi = len(weight_indices)
        for i in range(bs):
            r_i = i // tokens_per_request
            w_i = weight_indices[r_i] if r_i < n_wi else -1
            b = w_i if 0 <= w_i < n_slots else n_slots
            counts[b] += 1
        active_mask = 0
        for s in range(n_slots):
            if counts[s] > 0 and (lora_ranks is None or int(lora_ranks[s]) > 0):
                active_mask |= 1 << s
        idx = self._tc_pin_idx
        self._tc_pin_idx = (idx + 1) & 3
        ev = self._tc_pin_events[idx]
        if ev is not None:
            ev.synchronize()
        pin_indptr, pin_perm = self._tc_pin_ring[idx]
        offs = [0] * n_segs
        acc = 0
        pin_indptr[0] = 0
        for s in range(n_segs):
            offs[s] = acc
            acc += counts[s]
            pin_indptr[s + 1] = acc
        pin_indptr[self._tc_mask_off] = active_mask
        for i in range(bs):
            r_i = i // tokens_per_request
            w_i = weight_indices[r_i] if r_i < n_wi else -1
            b = w_i if 0 <= w_i < n_slots else n_slots
            pos = offs[b]
            pin_perm[pos] = i
            offs[b] = pos + 1
        self._tc_seg_buf.copy_(pin_indptr, non_blocking=True)
        self._tc_perm[:bs].copy_(pin_perm[:bs], non_blocking=True)
        if ev is None:
            ev = torch.cuda.Event()
            self._tc_pin_events[idx] = ev
        ev.record(torch.cuda.current_stream(self.device))
        self._tc_bs = bs
        self._tc_valid = True

    def on_prepare_batch(
        self,
        weight_indices,
        lora_ranks,
        *,
        use_prefill_cuda_graph: bool,
        override_num_tokens: int | None = None,
        is_decode_or_verify: bool | None = None,
        tokens_per_request: int = 1,
    ) -> None:
        self._tc_valid = False
        batch = self._backend.batch_info
        num_tokens = (
            override_num_tokens
            if override_num_tokens is not None
            else (0 if batch is None else batch.num_tokens)
        )
        allow_verify = os.environ.get("SGLANG_BLACKWELL_SPEC_VERIFY", "1") != "0"
        if is_decode_or_verify is None:
            is_decode_or_verify = self._backend.runner.phase is Phase.DECODE
        elif not allow_verify:
            is_decode_or_verify = self._backend.runner.phase is Phase.DECODE
        self._decode_or_verify = bool(
            batch is not None and is_decode_or_verify and not use_prefill_cuda_graph
        )
        if self._decode_or_verify and 1 <= num_tokens <= MAX_TOKENS:
            self._prepare_tc_segments(
                weight_indices,
                num_tokens,
                lora_ranks,
                tokens_per_request=tokens_per_request,
            )

    def sync_lora_weights(self, version) -> None:
        """Refresh LoRA-B mirrors after the memory pool loads or clears a slot."""
        if version == self._weights_version:
            return
        self._weights_version = version
        # Lazy import: mega_bf16 pulls in cutlass which may be absent in CPU tests.
        from sglang.srt.lora.backend.blackwell import mega_bf16

        mega_bf16.refresh_mirrors(version)
        for entry in list(self._mirrored):
            b, m = entry.src, entry.mirror
            if b.shape[1] != m.shape[0]:
                continue
            src = b.permute(1, 0, 2).reshape(b.shape[1], -1)
            if src.shape == m.shape:
                m.copy_(src)

    def _b_mirror(self, layer, lora_b):
        entry = getattr(layer, "_blackwell_b_entry", None)
        if entry is None or entry.src is not lora_b:
            if torch.cuda.is_current_stream_capturing():
                return None
            m = lora_b.permute(1, 0, 2).reshape(lora_b.shape[1], -1).contiguous()
            entry = _MirrorEntry(lora_b, m)
            layer._blackwell_b_entry = entry
            self._mirrored.add(entry)
        return entry.mirror

    def _decode_tokens(self, x) -> int | None:
        batch = self._backend.batch_info
        if (
            batch is None
            or not self._decode_or_verify
            or _deterministic_or_rl_active()
        ):
            return None
        if not isinstance(x, torch.Tensor) or x.dim() != 2 or x.dtype != torch.bfloat16:
            return None
        T = x.shape[0]
        if batch.num_tokens != T or not (1 <= T <= MAX_TOKENS):
            return None
        return T

    def _slots(self, T: int) -> torch.Tensor:
        """Per-token adapter slots (int32), padded to 2 rows for T=1 TMA."""
        batch = self._backend.batch_info
        ts = batch.token_slots
        if T == 1:
            if batch.use_cuda_graph and ts.numel() >= 2:
                return ts[:2]
            self._pad_slots[0].copy_(ts[0])
            return self._pad_slots
        return ts[:T]

    @staticmethod
    def _pad(x: torch.Tensor, T: int, layer=None) -> torch.Tensor:
        if T != 1:
            return x
        if layer is not None:
            buf = getattr(layer, "_bw_pad_x", None)
            if buf is None or buf.shape[1] != x.shape[1]:
                if not torch.cuda.is_current_stream_capturing():
                    buf = torch.zeros((2, x.shape[1]), dtype=x.dtype, device=x.device)
                    layer._bw_pad_x = buf
                else:
                    return torch.cat([x, torch.zeros_like(x)])
            buf[0].copy_(x[0])
            return buf
        return torch.cat([x, torch.zeros_like(x)])

    def _can_midhigh_tc(
        self, T: int, N: int, rows: tuple[int, ...], *, silu_mul: bool = False
    ) -> bool:
        slices = len(rows)
        if not (
            self._tc_valid and self._tc_bs == T and T <= MAX_TOKENS and slices <= 2
        ):
            return False
        if slices == 2 and not silu_mul and rows[0] % 32 != 0:
            return False
        return True

    def _use_midhigh_tc(
        self, T: int, N: int, K: int, rows: tuple[int, ...], *, silu_mul: bool = False
    ) -> bool:
        if not self._can_midhigh_tc(T, N, rows, silu_mul=silu_mul):
            return False
        return K >= 2 * N and (
            (N <= 512 and T >= 16)
            or (N <= 2048 and T >= 64)
            or (N <= 4096 and T >= 128)
        )

    def _run_small_m(self, x, base_fn, lora_a, lora_b, rows, T: int, *, silu_mul: bool):
        batch = self._backend.batch_info
        return self._small_m.forward(
            x.contiguous(),
            base_fn,
            lora_a,
            lora_b,
            batch.token_slots[:T],
            batch.lora_ranks,
            batch.scalings,
            rows,
            silu_mul=silu_mul,
        )

    def _run_midhigh_tc(self, x, base_fn, lora_a, lora_b, rows, *, silu_mul: bool):
        batch = self._backend.batch_info
        return self._midhigh_tc.forward(
            x.contiguous(),
            base_fn,
            lora_a,
            lora_b,
            self._tc_seg_indptr,
            self._tc_seg_wi,
            self._tc_perm,
            batch.lora_ranks,
            batch.scalings,
            self._tc_n_segs,
            rows,
            silu_mul=silu_mul,
        )

    def _maybe_midhigh_tc(
        self,
        x,
        base_fn,
        lora_a,
        lora_b,
        T: int,
        N: int,
        K: int,
        rows: tuple[int, ...],
        *,
        silu_mul: bool,
        force: bool,
    ):
        if base_fn is None or not lora_a.is_contiguous() or not lora_b.is_contiguous():
            return None
        ok = (
            self._can_midhigh_tc(T, N, rows, silu_mul=silu_mul)
            if force
            else self._use_midhigh_tc(T, N, K, rows, silu_mul=silu_mul)
        )
        if not ok:
            return None
        return self._run_midhigh_tc(x, base_fn, lora_a, lora_b, rows, silu_mul=silu_mul)

    def _fused_lm_head(self, x, base_fn, lora_a, lora_b, offsets):
        T = self._decode_tokens(x)
        if T is None or base_fn is None:
            return None
        if (
            lora_a.dtype != torch.bfloat16
            or lora_b.dtype != torch.bfloat16
            or lora_b.shape[-1] != RANK
            or lora_a.shape[0] > 8
            or lora_a.shape[1] != RANK
            or not lora_a.is_contiguous()
            or not lora_b.is_contiguous()
        ):
            return None
        rows = tuple(int(o) for o in offsets[1:])
        if len(rows) != 1 or rows[0] != lora_b.shape[1]:
            return None
        if 1 <= T <= SMALL_M_MAX:
            return self._run_small_m(
                x, base_fn, lora_a, lora_b, rows, T, silu_mul=False
            )
        if self._tc_valid and self._tc_bs == T:
            return self._run_midhigh_tc(
                x, base_fn, lora_a, lora_b, rows, silu_mul=False
            )
        return None

    def _fused_bf16(self, layer, x, base_fn, lora_a, lora_b, offsets):
        T = self._decode_tokens(x)
        if T is None:
            return None
        if (
            lora_a.dtype != torch.bfloat16
            or lora_b.dtype != torch.bfloat16
            or lora_b.shape[-1] != RANK
            or lora_a.shape[0] > 8
            or lora_a.shape[1] % RANK
        ):
            return None
        slices = lora_a.shape[1] // RANK
        N = lora_b.shape[1]
        K = lora_a.shape[2]
        rows = tuple(int(o) for o in offsets[1:])
        if len(rows) != slices or rows[-1] != N or x.shape[1] != K:
            return None
        base = layer.base_layer
        w = getattr(base, "weight", None)
        is_bf16_w = (
            w is not None
            and getattr(base, "bias", None) is None
            and w.dtype == torch.bfloat16
            and w.is_contiguous()
            and w.shape == (N, K)
        )
        # SmallM and MidHighTC delegate base GEMM to base_fn() and never read
        # base.weight, so they accelerate quantized (FP8/MXFP8/NVFP4) bases too.
        if (
            base_fn is not None
            and 1 <= T <= SMALL_M_MAX
            and T * N * 64 <= SMALL_M_B_BYTES_MAX
            and slices <= 3
            and lora_a.is_contiguous()
            and lora_b.is_contiguous()
        ):
            return self._run_small_m(
                x, base_fn, lora_a, lora_b, rows, T, silu_mul=False
            )
        if not is_bf16_w:
            return self._maybe_midhigh_tc(
                x, base_fn, lora_a, lora_b, T, N, K, rows, silu_mul=False, force=True
            )
        if self._tlinear_max_grid is None:
            out = self._maybe_midhigh_tc(
                x, base_fn, lora_a, lora_b, T, N, K, rows, silu_mul=False, force=False
            )
            if out is not None:
                return out
        kern = None
        if not any(r % 128 for r in rows[:-1]) and N % 128 == 0 and K % 128 == 0:
            kern = self._kernel(
                N,
                K,
                T,
                rows,
                lora_a.shape[0],
                max_sms=self._tlinear_max_grid,
                max_cluster=1 if self._tlinear_max_grid is not None else None,
            )
        if kern is None:
            if self._tlinear_max_grid is not None:
                return self._maybe_midhigh_tc(
                    x,
                    base_fn,
                    lora_a,
                    lora_b,
                    T,
                    N,
                    K,
                    rows,
                    silu_mul=False,
                    force=True,
                )
            return None
        mirror = self._b_mirror(layer, lora_b)
        if mirror is None:
            return None
        batch = self._backend.batch_info
        x_p = self._pad(x.contiguous(), T, layer)
        y = torch.empty(x_p.shape[0], N, device=x.device, dtype=torch.bfloat16)
        kern(
            w,
            x_p,
            lora_a,
            mirror,
            self._slots(T),
            batch.lora_ranks,
            batch.scalings,
            y,
            active_mask=self._active_mask if self._tc_valid else None,
        )
        return y[:T] if T != x_p.shape[0] else y

    def forward_with_base(
        self, layer, x, base_fn, lora_a, lora_b, offsets, *, kind: DenseLoraKind
    ):
        if kind is DenseLoraKind.LINEAR:
            return self._fused_bf16(layer, x, base_fn, lora_a, lora_b, offsets)
        if kind is DenseLoraKind.LM_HEAD:
            return self._fused_lm_head(x, base_fn, lora_a, lora_b, offsets)
        return None

    def _kernel(
        self,
        N,
        K,
        T,
        rows,
        n_slots,
        epi="linear",
        pairings=None,
        qkv=None,
        eps=1e-6,
        max_sms=None,
        max_cluster=None,
    ):
        # Lazy imports: cutlass/CuTe DSL is only required when compiling/running TLinear.
        from sglang.srt.lora.backend.blackwell import plans, tlinear
        from sglang.srt.lora.backend.blackwell.runner import FusedProjection

        T_run = max(T, 2)
        key = (
            N,
            K,
            T_run,
            rows,
            n_slots,
            epi,
            tuple(pairings or ()),
            qkv,
            eps,
            max_sms,
            max_cluster,
        )
        if key in self._kernels:
            kern = self._kernels[key]
        else:
            dev_sms = torch.cuda.get_device_properties(
                self.device
            ).multi_processor_count
            sms = min(dev_sms, max_sms) if max_sms is not None else dev_sms
            slices = len(rows)
            if pairings is None:
                pairings = ["none"]
                if slices == 2 and rows[0] * 2 == N:
                    pairings = ["halves", "none"]
                elif N % 256 == 0 and all(r % 256 == 0 for r in rows[:-1]):
                    pairings = ["none", "adjacent"]
            op = None
            for pairing in pairings:
                try:
                    ks, a_splits, cluster, tile_t = tlinear.plan_bf16_v1(
                        N,
                        K,
                        rows,
                        n_slots,
                        sms,
                        T_run,
                        pairing,
                        epi,
                        qkv=qkv,
                        max_cluster=max_cluster,
                    )
                    cand = tlinear.TLinear(
                        N,
                        K,
                        T_run,
                        rows,
                        ks,
                        a_splits,
                        None,
                        n_slots,
                        pairing=pairing,
                        cluster=cluster,
                        epi=epi,
                        qkv=qkv,
                        eps=eps,
                        tile_t=tile_t,
                    )
                    plans.check_one_wave(
                        "blackwell LoRA",
                        cand.grid,
                        cand.storage_bytes(),
                        sms,
                        tmem_cols=cand.tmem_cols,
                        cluster=cand.C,
                    )
                    op = cand
                    break
                except (ValueError, AssertionError):
                    continue
            kern = FusedProjection(op, self.device) if op is not None else None
            self._kernels[key] = kern
            if op is not None:
                logger.info(
                    "blackwell LoRA: %s N=%d K=%d T=%d -> %r", epi, N, K, T_run, op
                )
        if kern is None or (
            not kern.compiled and torch.cuda.is_current_stream_capturing()
        ):
            return None
        if max_sms is not None and (kern.op.C != 1 or kern.op.grid > max_sms):
            return None
        return kern

    def _bf16_lora(self, layer, slices: int):
        base = layer.base_layer
        w = getattr(base, "weight", None)
        a, b = layer.lora_a, layer.lora_b
        if (
            w is None
            or getattr(base, "bias", None) is not None
            or w.dtype != torch.bfloat16
            or not w.is_contiguous()
            or a.dtype != torch.bfloat16
            or b.dtype != torch.bfloat16
        ):
            return None
        if b.shape[-1] != RANK or a.shape[0] > 8 or a.shape[1] != slices * RANK:
            return None
        N, K = w.shape
        rows = tuple(int(o) for o in layer.lora_offsets[1:])
        if (
            len(rows) != slices
            or rows[-1] != N
            or any(r % 128 for r in rows[:-1])
            or K % 128
        ):
            return None
        return w, N, K, rows

    def forward_gate_up_swiglu(self, layer, x: torch.Tensor):
        T = self._decode_tokens(x)
        if T is None:
            return None
        got = self._bf16_lora(layer, 2)
        if got is None:
            return None
        w, N, K, rows = got
        if rows[0] * 2 != N:
            return None
        base_layer = layer.base_layer
        x_c = x.contiguous()
        base_fn = (
            (lambda: base_layer.quant_method.apply(base_layer, x_c, None))
            if hasattr(base_layer, "quant_method")
            else None
        )
        if (
            base_fn is not None
            and 1 <= T <= SMALL_M_MAX
            and T * N * 64 <= SMALL_M_B_BYTES_MAX
            and layer.lora_a.is_contiguous()
            and layer.lora_b.is_contiguous()
        ):
            return self._run_small_m(
                x_c, base_fn, layer.lora_a, layer.lora_b, rows, T, silu_mul=True
            )
        if self._tlinear_max_grid is None:
            out = self._maybe_midhigh_tc(
                x_c,
                base_fn,
                layer.lora_a,
                layer.lora_b,
                T,
                N,
                K,
                rows,
                silu_mul=True,
                force=False,
            )
            if out is not None:
                return out
        kern = self._kernel(
            N,
            K,
            T,
            rows,
            layer.lora_a.shape[0],
            epi="silu_mul",
            pairings=["halves"],
            max_sms=self._tlinear_max_grid,
            max_cluster=1 if self._tlinear_max_grid is not None else None,
        )
        if kern is None:
            if self._tlinear_max_grid is not None:
                return self._maybe_midhigh_tc(
                    x_c,
                    base_fn,
                    layer.lora_a,
                    layer.lora_b,
                    T,
                    N,
                    K,
                    rows,
                    silu_mul=True,
                    force=True,
                )
            return None
        mirror = self._b_mirror(layer, layer.lora_b)
        if mirror is None:
            return None
        batch = self._backend.batch_info
        x_p = self._pad(x_c, T, layer)
        y = torch.empty(x_p.shape[0], N // 2, device=x.device, dtype=torch.bfloat16)
        kern(
            w,
            x_p,
            layer.lora_a,
            mirror,
            self._slots(T),
            batch.lora_ranks,
            batch.scalings,
            y,
            active_mask=self._active_mask if self._tc_valid else None,
        )
        return y[:T] if T == 1 else y

    def forward_attention_inputs(self, layer, x: torch.Tensor, spec):
        T = self._decode_tokens(x)
        if T is None or self._tlinear_max_grid is not None or _rl_on_policy_active():
            return None
        got = self._bf16_lora(layer, 3)
        if got is None:
            return None
        w, N, K, rows = got
        hd, qh, kvh = spec.head_dim, spec.num_heads, spec.num_kv_heads
        rope = spec.rotary_emb
        if type(rope).__name__ not in ("RotaryEmbedding", "MRotaryEmbedding"):
            return None
        rot = getattr(rope, "rotary_dim", None)
        qw = qh * hd * (2 if spec.gated else 1)
        if hd not in (128, 256) or rot not in (64, 128) or rot > hd:
            return None
        if (
            not getattr(rope, "is_neox_style", False)
            or rows != (qw, qw + kvh * hd, N)
            or N != qw + 2 * kvh * hd
        ):
            return None
        positions = spec.positions
        axis_map = getattr(rope, "axis_map", None)
        mrope = positions.dim() == 2
        if mrope and (axis_map is None or positions.shape[0] != 3):
            return None
        eps = getattr(spec.q_norm, "variance_epsilon", None)
        if eps is None or eps != getattr(spec.k_norm, "variance_epsilon", None):
            return None
        if getattr(spec.forward_batch, "dcp_kv_mask", None) is not None:
            return None
        try:
            if get_parallel().attn_dcp_size > 1:
                return None
        except (ValueError, RuntimeError):
            pass
        pool = getattr(spec.forward_batch, "token_to_kv_pool", None)
        if pool is None:
            pool = get_token_to_kv_pool()
        pool_cls = type(pool).__name__
        if pool_cls == "HybridLinearKVPool":
            if (
                getattr(pool, "use_mla", False)
                or type(getattr(pool, "full_kv_pool", None)).__name__
                != "MHATokenToKVPool"
            ):
                return None
        elif pool_cls != "MHATokenToKVPool":
            return None
        k_cache, v_cache = pool.get_kv_buffer(spec.layer_id)
        if (
            k_cache.dtype != torch.bfloat16
            or v_cache.dtype != torch.bfloat16
            or k_cache.dim() != 3
            or v_cache.shape != k_cache.shape
            or tuple(k_cache.shape[1:]) != (kvh, hd)
            or k_cache.stride(-1) != 1
            or v_cache.stride(-1) != 1
        ):
            return None
        geo = (qh, kvh, hd, rot, bool(spec.gated), mrope)
        kern = self._kernel(
            N,
            K,
            T,
            rows,
            layer.lora_a.shape[0],
            epi="qkv",
            pairings=["adjacent"] if hd == 256 else ["none"],
            qkv=geo,
            eps=float(eps),
        )
        if kern is None:
            return None
        mirror = self._b_mirror(layer, layer.lora_b)
        if mirror is None:
            return None
        batch = self._backend.batch_info
        loc = spec.forward_batch.out_cache_loc[:T].to(torch.int64)
        pos = positions[..., :T].to(torch.int64)
        if T == 1:
            lbuf = getattr(layer, "_bw_pad_loc", None)
            if lbuf is None and not torch.cuda.is_current_stream_capturing():
                lbuf = torch.full((2,), -1, dtype=torch.int64, device=loc.device)
                layer._bw_pad_loc = lbuf
            if lbuf is not None:
                lbuf[0].copy_(loc[0])
                loc = lbuf
            else:
                loc = torch.cat([loc, torch.full_like(loc, -1)])
            pbuf = getattr(layer, "_bw_pad_pos", None)
            if (
                pbuf is None or pbuf.shape[:-1] != pos.shape[:-1]
            ) and not torch.cuda.is_current_stream_capturing():
                pbuf = torch.zeros(
                    (*pos.shape[:-1], 2), dtype=torch.int64, device=pos.device
                )
                layer._bw_pad_pos = pbuf
            if pbuf is not None and pbuf.shape[:-1] == pos.shape[:-1]:
                pbuf[..., 0].copy_(pos[..., 0])
                pos = pbuf
            else:
                pos = torch.cat([pos, torch.zeros_like(pos)], dim=-1)
        x_p = self._pad(x.contiguous(), T, layer)
        n_rows = x_p.shape[0]
        q = torch.empty(n_rows, qh * hd, device=x.device, dtype=torch.bfloat16)
        gate = torch.empty_like(q) if spec.gated else None
        qn_w = self._norm_gamma(spec.q_norm)
        kn_w = self._norm_gamma(spec.k_norm)
        cs = self._cos_sin(rope)
        axis = self._axis_map(rope, self.device) if mrope else None
        if qn_w is None or kn_w is None or cs is None or (mrope and axis is None):
            return None
        io = dict(
            qn_w=qn_w,
            kn_w=kn_w,
            cs=cs,
            pos=pos,
            kc=k_cache,
            vc=v_cache,
            loc=loc,
            q=q,
            gate=gate,
            axis=axis,
        )
        dummy = torch.empty(n_rows, 128, device=x.device, dtype=torch.bfloat16)
        kern(
            w,
            x_p,
            layer.lora_a,
            mirror,
            self._slots(T),
            batch.lora_ranks,
            batch.scalings,
            dummy,
            active_mask=self._active_mask if self._tc_valid else None,
            io=io,
        )
        if T == 1:
            q, gate = q[:1], (gate[:1] if gate is not None else None)
        return q, gate

    @staticmethod
    def _norm_gamma(norm):
        key = (norm.weight.data_ptr(), norm.weight._version)
        if getattr(norm, "_blackwell_gamma_key", None) != key:
            buf = getattr(norm, "_blackwell_gamma", None)
            needs_alloc = (
                buf is None
                or buf.shape != norm.weight.shape
                or buf.device != norm.weight.device
            )
            if needs_alloc and torch.cuda.is_current_stream_capturing():
                return None
            w = norm.weight.float()
            if type(norm).__name__ == "GemmaRMSNorm":
                w = w + 1.0
            if not needs_alloc:
                buf.copy_(w)
            else:
                norm._blackwell_gamma = w.contiguous()
            norm._blackwell_gamma_key = key
        return norm._blackwell_gamma

    @staticmethod
    def _cos_sin(rope):
        cs_src = rope.cos_sin_cache
        key = (cs_src.data_ptr(), cs_src._version)
        if getattr(rope, "_blackwell_cs_key", None) != key:
            buf = getattr(rope, "_blackwell_cs", None)
            needs_alloc = (
                buf is None or buf.shape != cs_src.shape or buf.device != cs_src.device
            )
            if needs_alloc and torch.cuda.is_current_stream_capturing():
                return None
            cs = cs_src.float()
            if not needs_alloc:
                buf.copy_(cs)
            else:
                rope._blackwell_cs = cs.contiguous()
            rope._blackwell_cs_key = key
        return rope._blackwell_cs

    @staticmethod
    def _axis_map(rope, device):
        am = getattr(rope, "_blackwell_axis", None)
        if am is None or am.device != device:
            if torch.cuda.is_current_stream_capturing():
                return None
            src = rope.axis_map
            if isinstance(src, torch.Tensor):
                am = src.to(device=device, dtype=torch.int32).contiguous()
            else:
                am = torch.tensor(list(src), dtype=torch.int32, device=device)
            rope._blackwell_axis = am
        return am
