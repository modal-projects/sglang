"""Blackwell (SM100/SM103) BF16 multi-LoRA decode backend built on TritonV2LoRABackend.

Subclasses ``TritonV2LoRABackend`` so prefill, embeddings, pruned ``lm_head``, and any
non-BF16 or unsupported shapes run natively on upstream's ``triton_v2`` dense runner.
For BF16 decode batches (1 <= T <= 256, max rank 32, <= 8 adapter slots), dispatches to:

  * ``SmallMLoRARunner`` (T <= 8, T*N*64 <= 6 MB, plus decode ``lm_head``);
  * ``MidHighTCLoRARunner`` (narrow-N / wide-K K >= 2*N, plus decode ``lm_head`` T > 8);
  * ``TLinear`` (single-kernel fused BF16 base + multi-LoRA, plus fused ``silu_mul``
    and ``qkv`` norm/RoPE/KV-cache epilogues).

Routed BF16 MoE decode is accelerated inside ``MoeLoraRunner`` via ``MegaBf16DecodeRunner``
(prefill stays on ``lora_cutedsl``).
"""

from __future__ import annotations

import logging
import os

import torch

from sglang.srt.lora.backend.triton_v2_backend import TritonV2LoRABackend
from sglang.srt.lora.dense.plan import DenseLoraKind
from sglang.srt.lora.utils import Phase
from sglang.srt.runtime_context import get_exec

logger = logging.getLogger(__name__)

MAX_TOKENS = int(os.environ.get("SGLANG_BLACKWELL_LORA_MAX_TOKENS", "256"))
RANK = 32
SMALL_M_MAX = int(os.environ.get("SGLANG_BLACKWELL_SMALL_M_MAX", "8"))
SMALL_M_B_BYTES_MAX = int(
    os.environ.get("SGLANG_BLACKWELL_SMALL_M_B_BYTES", str(6 * 1024 * 1024))
)


def _is_blackwell() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10


def _rl_on_policy_active() -> bool:
    try:
        return get_exec().deterministic.rl_on_policy_target is not None
    except ValueError:
        return False


class BlackwellLoRABackend(TritonV2LoRABackend):
    name = "blackwell"

    def __init__(self, max_loras_per_batch: int, device: torch.device, **kwargs):
        super().__init__(max_loras_per_batch, device, **kwargs)
        if not _is_blackwell():
            raise ValueError("--lora-backend blackwell requires an SM100/SM103 GPU")
        from sglang.srt.lora.backend.blackwell.small_m_bf16 import (
            MidHighTCLoRARunner,
            SmallMLoRARunner,
        )

        self._kernels = {}
        self._mirrored = []
        self._weights_version = None
        self._all_dense_ranks_32 = True
        self._tlinear_max_grid: int | None = None

        self._pin_ring = None
        self._pin_cap = 0
        self._pin_idx = 0
        self._pin_events = [None] * 4
        self._pad_slots = torch.full((2,), -1, dtype=torch.int32, device=device)

        self._small_m = SmallMLoRARunner(device, max_t=SMALL_M_MAX)
        n_slots = max_loras_per_batch
        self._midhigh_tc = MidHighTCLoRARunner(device, max_t=MAX_TOKENS)
        self._tc_valid = False
        self._tc_bs = 0
        self._tc_n_segs = n_slots + 1
        self._tc_seg_indptr = torch.zeros(n_slots + 2, dtype=torch.int32, device=device)
        self._tc_seg_wi = torch.tensor(
            list(range(n_slots)) + [-1], dtype=torch.int32, device=device
        )
        self._tc_perm = torch.arange(MAX_TOKENS, dtype=torch.int32, device=device)
        self._tc_pin_ring = [
            (
                torch.zeros(n_slots + 2, dtype=torch.int32, pin_memory=True),
                torch.zeros(MAX_TOKENS, dtype=torch.int32, pin_memory=True),
            )
            for _ in range(4)
        ]
        self._tc_pin_events = [None] * 4
        self._tc_pin_idx = 0

    @property
    def is_decode_active(self) -> bool:
        return (
            self.batch_info is not None
            and not self.batch_info.is_prefill
            and self.runner.phase is Phase.DECODE
        )

    def reset_batch_state(self):
        super().reset_batch_state()
        self._tc_valid = False
        self._all_dense_ranks_32 = True

    def _fill_batch(self, batch, weight_indices, lora_ranks, scalings, lengths) -> None:
        """Zero-alloc 4-slot pinned H2D ring for decode CUDA graphs (avoids cudaHostAlloc)."""
        if lengths is not None:
            super()._fill_batch(batch, weight_indices, lora_ranks, scalings, lengths)
            return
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

    def _prepare_tc_segments(self, weight_indices, bs: int) -> None:
        """O(bs) zero-alloc counting sort by adapter slot into static GPU segment buffers."""
        if bs <= 0 or bs > MAX_TOKENS:
            self._tc_valid = False
            return
        n_slots = self.max_loras_per_batch
        n_segs = n_slots + 1
        counts = [0] * n_segs
        n_wi = len(weight_indices)
        for i in range(bs):
            w_i = weight_indices[i] if i < n_wi else -1
            b = w_i if 0 <= w_i < n_slots else n_slots
            counts[b] += 1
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
        for i in range(bs):
            w_i = weight_indices[i] if i < n_wi else -1
            b = w_i if 0 <= w_i < n_slots else n_slots
            pos = offs[b]
            pin_perm[pos] = i
            offs[b] = pos + 1
        self._tc_seg_indptr.copy_(pin_indptr, non_blocking=True)
        self._tc_perm[:bs].copy_(pin_perm[:bs], non_blocking=True)
        if ev is None:
            ev = torch.cuda.Event()
            self._tc_pin_events[idx] = ev
        ev.record(torch.cuda.current_stream(self.device))
        self._tc_bs = bs
        self._tc_valid = True

    def prepare_lora_batch(
        self,
        forward_batch,
        weight_indices,
        lora_ranks,
        scalings,
        use_decode_cuda_graph: bool,
        use_prefill_cuda_graph: bool = False,
    ):
        self._tc_valid = False
        self._all_dense_ranks_32 = all(int(r) in (0, RANK) for r in lora_ranks)
        super().prepare_lora_batch(
            forward_batch,
            weight_indices,
            lora_ranks,
            scalings,
            use_decode_cuda_graph,
            use_prefill_cuda_graph=use_prefill_cuda_graph,
        )
        batch = self.batch_info
        if (
            batch is not None
            and self.runner.phase is Phase.DECODE
            and not use_prefill_cuda_graph
            and 1 <= batch.num_tokens <= MAX_TOKENS
        ):
            # Include any graph-padded tail rows in the -1 segment so silu_mul writes all rows.
            self._prepare_tc_segments(weight_indices, batch.num_tokens)

    def sync_lora_weights(self, version) -> None:
        """Refresh LoRA-B mirrors after the memory pool loads or clears a slot."""
        if version == self._weights_version:
            return
        self._weights_version = version
        from sglang.srt.lora.backend.blackwell import mega_bf16

        mega_bf16.refresh_mirrors(version)
        for layer in self._mirrored:
            b = layer.lora_b
            layer._blackwell_b_mirror.copy_(b.permute(1, 0, 2).reshape(b.shape[1], -1))

    def _b_mirror(self, layer, lora_b):
        m = getattr(layer, "_blackwell_b_mirror", None)
        if m is None or getattr(layer, "_blackwell_b_src", None) is not lora_b:
            if torch.cuda.is_current_stream_capturing():
                return None
            m = lora_b.permute(1, 0, 2).reshape(lora_b.shape[1], -1).contiguous()
            layer._blackwell_b_mirror = m
            layer._blackwell_b_src = lora_b
            if layer not in self._mirrored:
                self._mirrored.append(layer)
        return m

    def _decode_tokens(self, x) -> int | None:
        batch = self.batch_info
        if batch is None or self.runner.phase is not Phase.DECODE:
            return None
        if not isinstance(x, torch.Tensor) or x.dim() != 2 or x.dtype != torch.bfloat16:
            return None
        T = x.shape[0]
        if batch.num_tokens != T or not (1 <= T <= MAX_TOKENS):
            return None
        return T

    def _slots(self, T: int) -> torch.Tensor:
        """Per-token adapter slots (int32), padded to 2 rows for T=1 TMA."""
        ts = self.batch_info.token_slots
        if T == 1:
            if self.batch_info.use_cuda_graph and ts.numel() >= 2:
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

    def _use_midhigh_tc(
        self, T: int, N: int, K: int, rows: tuple[int, ...], *, silu_mul: bool = False
    ) -> bool:
        slices = len(rows)
        if not (
            self._tc_valid and self._tc_bs == T and T <= MAX_TOKENS and slices <= 2
        ):
            return False
        if slices == 2 and not silu_mul:
            bn = 64 if N <= 2048 else 128
            if rows[0] % bn != 0:
                return False
        return K >= 2 * N and (
            (N <= 512 and T >= 16)
            or (N <= 2048 and T >= 64)
            or (N <= 4096 and T >= 128)
        )

    def _run_small_m(self, x, base_fn, lora_a, lora_b, rows, T: int, *, silu_mul: bool):
        batch = self.batch_info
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
        batch = self.batch_info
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

    def _fused_lm_head(self, x, base_fn, lora_a, lora_b, offsets):
        T = self._decode_tokens(x)
        if T is None or base_fn is None:
            return None
        if (
            lora_b.shape[-1] != RANK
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
        base = layer.base_layer
        w = base.weight
        if getattr(base, "bias", None) is not None or w.dtype != torch.bfloat16:
            return None
        if not w.is_contiguous():
            return None
        N, K = w.shape
        if lora_b.shape[-1] != RANK or lora_a.shape[0] > 8 or lora_a.shape[1] % RANK:
            return None
        slices = lora_a.shape[1] // RANK
        rows = tuple(int(o) for o in offsets[1:])
        if len(rows) != slices or rows[-1] != N:
            return None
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
        if (
            base_fn is not None
            and self._use_midhigh_tc(T, N, K, rows)
            and lora_a.is_contiguous()
            and lora_b.is_contiguous()
        ):
            return self._run_midhigh_tc(
                x, base_fn, lora_a, lora_b, rows, silu_mul=False
            )
        if slices > 1 and not self._all_dense_ranks_32:
            return None
        if any(r % 128 for r in rows[:-1]) or N % 128 or K % 128:
            return None
        kern = self._kernel(N, K, T, rows, lora_a.shape[0])
        if kern is None or (
            not kern.compiled and torch.cuda.is_current_stream_capturing()
        ):
            return None
        if self._tlinear_max_grid is not None and (
            kern.op.C != 1 or kern.op.grid > self._tlinear_max_grid
        ):
            return None
        mirror = self._b_mirror(layer, lora_b)
        if mirror is None:
            return None
        batch = self.batch_info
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
        )
        return y[:T] if T != x_p.shape[0] else y

    def forward_with_base(
        self,
        layer,
        x,
        base_fn,
        lora_a,
        lora_b,
        output_offset,
        offsets,
        *,
        all_reduce=None,
        kind: DenseLoraKind = DenseLoraKind.LINEAR,
        pruned_batch_info=None,
    ):
        if pruned_batch_info is None and self.runner.phase is Phase.DECODE:
            y = None
            if kind is DenseLoraKind.LINEAR:
                y = self._fused_bf16(layer, x, base_fn, lora_a, lora_b, offsets)
            elif kind is DenseLoraKind.LM_HEAD:
                y = self._fused_lm_head(x, base_fn, lora_a, lora_b, offsets)
            if y is not None:
                return all_reduce(y) if all_reduce is not None else y
        return super().forward_with_base(
            layer,
            x,
            base_fn,
            lora_a,
            lora_b,
            output_offset,
            offsets,
            all_reduce=all_reduce,
            kind=kind,
            pruned_batch_info=pruned_batch_info,
        )

    def _kernel(
        self, N, K, T, rows, n_slots, epi="linear", pairings=None, qkv=None, eps=1e-6
    ):
        from sglang.srt.lora.backend.blackwell import plans, tlinear
        from sglang.srt.lora.backend.blackwell.runner import FusedProjection

        T_run = max(T, 2)
        key = (N, K, T_run, rows, n_slots, epi, tuple(pairings or ()), qkv, eps)
        if key in self._kernels:
            return self._kernels[key]
        sms = torch.cuda.get_device_properties(self.device).multi_processor_count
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
                    N, K, rows, n_slots, sms, T_run, pairing, epi, False, qkv=qkv
                )
                cand = tlinear.TLinear(
                    N,
                    K,
                    T_run,
                    rows,
                    "bf16",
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
            logger.info("blackwell LoRA: %s N=%d K=%d T=%d -> %r", epi, N, K, T_run, op)
        return kern

    def _bf16_lora(self, layer, slices: int):
        base = layer.base_layer
        w = base.weight
        a, b = layer.lora_a, layer.lora_b
        if getattr(base, "bias", None) is not None or w.dtype != torch.bfloat16:
            return None
        if not w.is_contiguous() or b.shape[-1] != RANK or a.shape[0] > 8:
            return None
        if a.shape[1] != slices * RANK:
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
        if (
            1 <= T <= SMALL_M_MAX
            and T * N * 64 <= SMALL_M_B_BYTES_MAX
            and layer.lora_a.is_contiguous()
            and layer.lora_b.is_contiguous()
            and hasattr(base_layer, "quant_method")
        ):
            x_c = x.contiguous()
            return self._run_small_m(
                x_c,
                lambda: base_layer.quant_method.apply(base_layer, x_c, None),
                layer.lora_a,
                layer.lora_b,
                rows,
                T,
                silu_mul=True,
            )
        if (
            self._use_midhigh_tc(T, N, K, rows, silu_mul=True)
            and layer.lora_a.is_contiguous()
            and layer.lora_b.is_contiguous()
            and hasattr(base_layer, "quant_method")
        ):
            x_c = x.contiguous()
            return self._run_midhigh_tc(
                x_c,
                lambda: base_layer.quant_method.apply(base_layer, x_c, None),
                layer.lora_a,
                layer.lora_b,
                rows,
                silu_mul=True,
            )
        if not self._all_dense_ranks_32:
            return None
        kern = self._kernel(
            N, K, T, rows, layer.lora_a.shape[0], epi="silu_mul", pairings=["halves"]
        )
        if kern is None or (
            not kern.compiled and torch.cuda.is_current_stream_capturing()
        ):
            return None
        if self._tlinear_max_grid is not None and (
            kern.op.C != 1 or kern.op.grid > self._tlinear_max_grid
        ):
            return None
        mirror = self._b_mirror(layer, layer.lora_b)
        if mirror is None:
            return None
        batch = self.batch_info
        x_p = self._pad(x.contiguous(), T, layer)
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
        )
        return y[:T] if T == 1 else y

    def forward_attention_inputs(self, layer, x: torch.Tensor, spec):
        T = self._decode_tokens(x)
        if (
            T is None
            or self._tlinear_max_grid is not None
            or not self._all_dense_ranks_32
            or _rl_on_policy_active()
        ):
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
        pool = getattr(spec.forward_batch, "token_to_kv_pool", None)
        if pool is None:
            from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

            pool = get_token_to_kv_pool()
        pool_cls = type(pool).__name__
        if pool_cls == "HybridLinearKVPool":
            if (
                getattr(pool, "use_mla", False)
                or getattr(pool, "is_unified_kv_pool", False)
                or getattr(spec.forward_batch, "out_cache_loc_full", None) is not None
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
        if kern is None or (
            not kern.compiled and torch.cuda.is_current_stream_capturing()
        ):
            return None
        mirror = self._b_mirror(layer, layer.lora_b)
        if mirror is None:
            return None
        batch = self.batch_info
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
        io = dict(
            qn_w=self._norm_gamma(spec.q_norm),
            kn_w=self._norm_gamma(spec.k_norm),
            cs=self._cos_sin(rope),
            pos=pos,
            kc=k_cache,
            vc=v_cache,
            loc=loc,
            q=q,
            gate=gate,
            axis=self._axis_map(rope, self.device) if mrope else None,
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
            io=io,
        )
        if T == 1:
            q, gate = q[:1], (gate[:1] if gate is not None else None)
        return q, gate

    @staticmethod
    def _norm_gamma(norm):
        key = (norm.weight.data_ptr(), norm.weight._version)
        if getattr(norm, "_blackwell_gamma_key", None) != key:
            w = norm.weight.float()
            if type(norm).__name__ == "GemmaRMSNorm":
                w = w + 1.0
            norm._blackwell_gamma = w.contiguous()
            norm._blackwell_gamma_key = key
        return norm._blackwell_gamma

    @staticmethod
    def _cos_sin(rope):
        cs_src = rope.cos_sin_cache
        key = (cs_src.data_ptr(), cs_src._version)
        if getattr(rope, "_blackwell_cs_key", None) != key:
            rope._blackwell_cs = cs_src.float().contiguous()
            rope._blackwell_cs_key = key
        return rope._blackwell_cs

    @staticmethod
    def _axis_map(rope, device):
        am = getattr(rope, "_blackwell_axis", None)
        if am is None or am.device != device:
            src = rope.axis_map
            if isinstance(src, torch.Tensor):
                am = src.to(device=device, dtype=torch.int32).contiguous()
            else:
                am = torch.tensor(list(src), dtype=torch.int32, device=device)
            rope._blackwell_axis = am
        return am
