"""Dense LoRA execution with request metadata shared by Linear and MoE layers."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import ClassVar

import torch

from sglang.kernels.ops.lora.dense.embedding_lora_a import embedding_lora_a_tokens_fwd
from sglang.srt.layers.dp_attention import (
    DpPaddingMode,
    dp_gather_replicate,
    dp_slot_in,
)
from sglang.srt.lora.backend.base_backend import (
    BaseLoRABackend,
    _compute_token_lora_mapping,
)
from sglang.srt.lora.dense.plan import DenseLoraKind
from sglang.srt.lora.dense.runner import DenseLoraRunner
from sglang.srt.lora.utils import (
    Phase,
    get_batch_token_counts,
    get_lm_head_pruned_lens,
    merge_and_chunk_segments,
)
from sglang.srt.lora.workspace import LoraWorkspace
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import LoRABatchLayout, get_forward, get_parallel


@dataclass
class _BatchInfo:
    packed: torch.Tensor
    lora_ranks: torch.Tensor
    scalings: torch.Tensor
    weight_indices: torch.Tensor
    seg_indptr: torch.Tensor
    token_slots: torch.Tensor
    use_cuda_graph: bool  # Static metadata for either graph family, including warmup.
    num_tokens: int = 0
    tokens_per_request: int = 0
    has_active_lora: bool = False  # Inkling's shared sink skips inactive eager batches.
    is_prefill: bool = False  # MoE plan phase; target verification uses decode.


@dataclass
class _LmHeadBatchInfo:
    seg_indptr: torch.Tensor
    weight_indices: torch.Tensor
    expected_tokens: int
    max_len: int
    token_slots: torch.Tensor | None = None
    use_cuda_graph: ClassVar[bool] = False


class TritonV2LoRABackend(BaseLoRABackend):
    name = "triton_v2"
    supports_dp_attention = True
    supports_prefill_cuda_graph = True
    skip_inactive_dense_lora = True

    def __init__(self, max_loras_per_batch: int, device: torch.device, **kwargs):
        super().__init__(max_loras_per_batch, device)
        self.lora_workspace = LoraWorkspace()
        self.runner = DenseLoraRunner(
            self.lora_workspace, max_loras=max_loras_per_batch, device=device
        )
        self.global_runner = DenseLoraRunner(
            LoraWorkspace(),
            max_loras=max_loras_per_batch,
            device=device,
            architecture=self.runner.architecture,
        )
        self.lm_head_runner: DenseLoraRunner | None = None
        self.decode_cuda_graph_batch_info: _BatchInfo | None = None
        self.decode_cuda_graph_global_batch_info: _BatchInfo | None = None
        self.global_batch_info: _BatchInfo | None = None
        self.has_global_active_lora: bool = False
        self._sm100 = None
        if max_loras_per_batch <= 8:
            # Deferred so non-Blackwell hosts avoid loading CuTeDSL/blackwell helpers.
            from sglang.srt.lora.backend.blackwell.dense_decode import (
                BlackwellBf16DenseDecode,
            )

            self._sm100 = BlackwellBf16DenseDecode.maybe_build(
                self, server_args=kwargs.get("server_args")
            )

    @property
    def sm100_enabled(self) -> bool:
        return self._sm100 is not None

    def is_decode_active_for(self, layout: LoRABatchLayout | None = None) -> bool:
        active = self.get_batch_info(layout)
        if active is None or active.is_prefill:
            return False
        runner = (
            self.global_runner if active is self.global_batch_info else self.runner
        )
        return runner.phase is Phase.DECODE

    @property
    def is_decode_active(self) -> bool:
        return self.is_decode_active_for()

    def get_batch_info(
        self, layout: LoRABatchLayout | None = None
    ) -> _BatchInfo | None:
        if layout is None:
            layout = get_forward().lora_batch_layout
        if layout is LoRABatchLayout.TP_GLOBAL and self.global_batch_info is not None:
            return self.global_batch_info
        return self.batch_info

    def validate_lora_targets(self, base_model, target_modules: set[str]) -> None:
        if "lm_head" in target_modules and self.lm_head_runner is None:
            # Pruned/chunked logits run outside the model graph on their own rows.
            self.lm_head_runner = DenseLoraRunner(
                LoraWorkspace(),
                max_loras=self.max_loras_per_batch,
                device=self.device,
                architecture=self.runner.architecture,
            )

    def reset_batch_state(self):
        super().reset_batch_state()
        self.global_batch_info = None
        self.has_global_active_lora = False
        self.runner.reset()
        self.global_runner.reset()
        if self.lm_head_runner is not None:
            self.lm_head_runner.reset()
        if self._sm100 is not None:
            self._sm100.reset_batch_state()

    def sync_lora_weights(self, version) -> None:
        if self._sm100 is not None:
            self._sm100.sync_lora_weights(version)

    def reset_routing_cache(self) -> None:
        self.runner.reset_routes()
        self.global_runner.reset_routes()
        if self.lm_head_runner is not None:
            self.lm_head_runner.reset_routes()

    def init_cuda_graph_moe_buffers(
        self, max_bs, max_loras, compute_dtype, moe_layer, *, prefill=False
    ):
        # V2 owns the metadata; the MoE workspace owns kernel scratch.
        pass

    def _new_batch(
        self, requests: int, tokens: int, *, graph: bool = False
    ) -> _BatchInfo:
        slots = self.max_loras_per_batch
        head = 2 * slots
        alloc = torch.zeros if graph else torch.empty
        packed = alloc(head + 2 * requests + 1, dtype=torch.int32, device=self.device)
        token_slots = torch.empty((tokens,), dtype=torch.int32, device=self.device)
        if graph:
            token_slots.fill_(-1)
        return _BatchInfo(
            packed=packed,
            lora_ranks=packed[:slots],
            scalings=packed[slots : 2 * slots].view(torch.float32),
            weight_indices=packed[head : head + requests],
            seg_indptr=packed[head + requests :],
            token_slots=token_slots,
            use_cuda_graph=graph,
        )

    def init_decode_cuda_graph_batch_info(
        self, max_bs_in_cuda_graph: int, num_tokens_per_req: int
    ):
        batch = self._new_batch(
            max_bs_in_cuda_graph,
            max_bs_in_cuda_graph * num_tokens_per_req,
            graph=True,
        )
        batch.tokens_per_request = num_tokens_per_req
        batch.seg_indptr.copy_(
            torch.arange(
                max_bs_in_cuda_graph + 1, dtype=torch.int32, device=self.device
            )
            * num_tokens_per_req
        )
        self.decode_cuda_graph_batch_info = batch

    def init_dp_attention_cuda_graph_batch_info(self, max_num_tokens: int) -> None:
        max_global_tokens = max_num_tokens * get_parallel().num_dp_ranks
        self.decode_cuda_graph_global_batch_info = self._new_batch(
            0, max_global_tokens, graph=True
        )

    def init_prefill_cuda_graph_batch_info(
        self, max_num_tokens: int, max_num_requests: int | None = None
    ):
        requests = max_num_tokens if max_num_requests is None else max_num_requests
        self.prefill_cuda_graph_batch_info = self._new_batch(
            requests, max_num_tokens, graph=True
        )
        self.prefill_cuda_graph_max_bs = requests
        self.prefill_cuda_graph_max_tokens = max_num_tokens

    def _fill_batch(
        self,
        batch: _BatchInfo,
        weight_indices: list[int],
        lora_ranks: list[int],
        scalings: list[float],
        lengths: list[int] | None,
    ) -> None:
        if lengths is None and self._sm100 is not None:
            self._sm100.fill_decode_batch(batch, weight_indices, lora_ranks, scalings)
            return
        slots = self.max_loras_per_batch
        requests = len(weight_indices)
        if requests > batch.weight_indices.numel():
            raise ValueError("LoRA requests exceed the graph metadata capacity")
        indptr = []
        if lengths is not None:
            indptr = [0]
            for length in lengths:
                indptr.append(indptr[-1] + length)
        head = 2 * slots + requests
        host = torch.empty(
            head + len(indptr),
            dtype=torch.int32,
            pin_memory=self.device.type == "cuda",
        )
        host[:slots] = torch.as_tensor(lora_ranks, dtype=torch.int32)
        host[slots : 2 * slots].view(torch.float32).copy_(
            torch.as_tensor(scalings, dtype=torch.float32)
        )
        if requests:
            host[2 * slots : head] = torch.as_tensor(weight_indices, dtype=torch.int32)
        batch.packed[:head].copy_(host[:head], non_blocking=True)
        if lengths is not None:
            host[head:] = torch.as_tensor(indptr, dtype=torch.int32)
            batch.seg_indptr[: requests + 1].copy_(host[head:], non_blocking=True)

    def prepare_lora_batch(
        self,
        forward_batch: ForwardBatch,
        weight_indices: list[int],
        lora_ranks: list[int],
        scalings: list[float],
        use_decode_cuda_graph: bool,
        use_prefill_cuda_graph: bool = False,
    ):
        self.global_batch_info = None
        self.has_global_active_lora = any(rank > 0 for rank in lora_ranks)

        if forward_batch.forward_mode.is_idle():
            if use_decode_cuda_graph:
                raise RuntimeError(
                    "IDLE forward mode should reach decode CUDA graph replay via "
                    "the padded capture-mode view"
                )
            batch = self._new_batch(0, 0, graph=False)
            self._fill_batch(batch, [], lora_ranks, scalings, [])
            batch.num_tokens = 0
            self.batch_info = batch
            self.runner.begin_batch(
                token_slots=batch.token_slots,
                lora_ranks=batch.lora_ranks,
                scalings=batch.scalings,
                num_tokens=0,
                phase=Phase.DECODE,
                graph_mode=False,
                is_prefill_graph=False,
            )
            if self.lm_head_runner is not None:
                self.lm_head_batch_info = None
                self.lm_head_pass_batch_infos = None
                self._lm_head_pass_idx = None
            if self._sm100 is not None:
                self._sm100.reset_batch_state()
            return

        requests = forward_batch.batch_size
        num_tokens, max_len = get_batch_token_counts(forward_batch)
        if use_decode_cuda_graph:
            batch = self.decode_cuda_graph_batch_info
            if batch is None:
                raise RuntimeError("LoRA decode graph metadata is not initialized")
            if max_len != batch.tokens_per_request:
                raise ValueError(
                    f"LoRA request width {max_len} does not match captured width "
                    f"{batch.tokens_per_request}"
                )
            lengths = None
        else:
            if use_prefill_cuda_graph:
                batch = self.prefill_cuda_graph_batch_info
                if batch is None:
                    raise RuntimeError("LoRA prefill graph metadata is not initialized")
            else:
                batch = self._new_batch(requests, num_tokens)
            lengths = (
                list(forward_batch.extend_seq_lens_cpu)
                if forward_batch.forward_mode.is_extend_without_speculative()
                else [max_len] * requests
            )
        if len(weight_indices) != requests:
            raise ValueError("LoRA needs one adapter slot per request")
        self._fill_batch(batch, weight_indices, lora_ranks, scalings, lengths)

        request_indptr = batch.seg_indptr[: requests + 1]
        request_slots = batch.weight_indices[:requests]
        # Map only unpadded request tokens so DP MAX_LEN padding clears to -1.
        live_tokens = sum(lengths) if lengths is not None else num_tokens
        _compute_token_lora_mapping(
            live_tokens,
            request_indptr,
            batch.lora_ranks,
            request_slots,
            batch.token_slots,
            max_len=max_len,
            bucket_len=batch.token_slots.numel(),
        )
        batch.num_tokens = num_tokens
        self.batch_info = batch
        self.runner.begin_batch(
            token_slots=batch.token_slots,
            lora_ranks=batch.lora_ranks,
            scalings=batch.scalings,
            num_tokens=num_tokens,
            phase=(
                Phase.PREFILL
                if forward_batch.forward_mode.is_extend()
                else Phase.DECODE
            ),
            graph_mode=batch.use_cuda_graph,
            is_prefill_graph=use_prefill_cuda_graph,
        )
        if self.lm_head_runner is not None:
            self.lm_head_batch_info, self.lm_head_pass_batch_infos = (
                self._prepare_lm_head_batch_info(forward_batch, weight_indices)
            )
            self._lm_head_pass_idx = None
        if self._sm100 is not None:
            sm100_tokens = None
            g_toks = forward_batch.global_num_tokens_cpu
            if not use_prefill_cuda_graph and g_toks is not None and len(g_toks) > 1:
                sm100_tokens = g_toks[dp_slot_in(g_toks)]
            is_prefill_phase = (
                forward_batch.forward_mode.is_extend()
                and not forward_batch.forward_mode.is_cuda_graph()
            )
            self._sm100.on_prepare_batch(
                weight_indices,
                lora_ranks,
                use_prefill_cuda_graph=use_prefill_cuda_graph,
                override_num_tokens=sm100_tokens,
                is_decode_or_verify=not is_prefill_phase,
                tokens_per_request=max_len,
            )

    def prepare_global_lora_batch(self, forward_batch: ForwardBatch) -> None:
        global_num_tokens = forward_batch.global_num_tokens_cpu
        if global_num_tokens is None or len(global_num_tokens) <= 1:
            self.global_batch_info = None
            return
        local_batch = self.batch_info
        assert local_batch is not None

        local_num_tokens = global_num_tokens[dp_slot_in(global_num_tokens)]
        num_global_tokens = sum(global_num_tokens)

        valid_local = min(local_batch.num_tokens, local_num_tokens)
        if local_batch.token_slots.numel() >= local_num_tokens and local_batch.use_cuda_graph:
            # Padded tail past local_batch.num_tokens is already -1 in graph mode.
            local_slots = local_batch.token_slots[:local_num_tokens].clone()
        else:
            local_slots = local_batch.token_slots[:valid_local]
            if valid_local < local_num_tokens:
                local_slots = torch.nn.functional.pad(
                    local_slots, (0, local_num_tokens - valid_local), value=-1
                )
            else:
                local_slots = local_slots.clone()
            if not local_batch.use_cuda_graph and local_num_tokens != local_batch.num_tokens:
                local_batch.token_slots = local_slots
                local_batch.num_tokens = local_num_tokens
                self.runner.begin_batch(
                    token_slots=local_batch.token_slots,
                    lora_ranks=local_batch.lora_ranks,
                    scalings=local_batch.scalings,
                    num_tokens=local_num_tokens,
                    phase=self.runner.phase,
                    graph_mode=False,
                    is_prefill_graph=False,
                )

        if local_batch.use_cuda_graph:
            global_batch = self.decode_cuda_graph_global_batch_info
            if global_batch is None:
                raise RuntimeError("DP-attention LoRA decode graph metadata is not initialized")
            if num_global_tokens > global_batch.token_slots.numel():
                raise ValueError(
                    f"Global DP-attention tokens ({num_global_tokens}) exceed graph "
                    f"capacity ({global_batch.token_slots.numel()})"
                )
        else:
            global_batch = self._new_batch(0, num_global_tokens, graph=False)

        global_batch.lora_ranks.copy_(local_batch.lora_ranks)
        global_batch.scalings.copy_(local_batch.scalings)
        dp_gather_replicate(
            global_batch.token_slots[:num_global_tokens],
            local_slots,
            forward_batch,
        )
        if (
            global_batch.use_cuda_graph
            and num_global_tokens < global_batch.token_slots.numel()
        ):
            global_batch.token_slots[num_global_tokens:].fill_(-1)

        global_is_extend = (
            forward_batch.forward_mode.is_extend()
            if global_batch.use_cuda_graph
            else bool(getattr(forward_batch, "is_extend_in_batch", False))
        )
        global_batch.num_tokens = num_global_tokens
        global_batch.has_active_lora = self.has_global_active_lora
        global_batch.is_prefill = global_is_extend and not global_batch.use_cuda_graph
        self.global_batch_info = global_batch
        self.global_runner.begin_batch(
            token_slots=global_batch.token_slots,
            lora_ranks=global_batch.lora_ranks,
            scalings=global_batch.scalings,
            num_tokens=num_global_tokens,
            phase=Phase.PREFILL if global_is_extend else Phase.DECODE,
            graph_mode=global_batch.use_cuda_graph,
            is_prefill_graph=False,
        )

        # TP-global LM head pruning for eager prefill/decode when DP LM head is off.
        if (
            self.lm_head_runner is None
            or local_batch.use_cuda_graph
            or get_parallel().enable_dp_lm_head
        ):
            return
        lp_counts = forward_batch.global_num_tokens_for_logprob_cpu
        if lp_counts is None or len(lp_counts) <= 1:
            return
        assert forward_batch.global_num_tokens_for_logprob_gpu is not None
        routing_fb = dataclasses.replace(
            forward_batch,
            global_num_tokens_cpu=lp_counts,
            global_num_tokens_gpu=forward_batch.global_num_tokens_for_logprob_gpu,
            dp_padding_mode=DpPaddingMode.SUM_LEN,
            dp_local_start_pos=None,
            dp_local_num_tokens=None,
        )
        local_lp_tokens = lp_counts[dp_slot_in(lp_counts)]
        if self.lm_head_batch_info is not None:
            local_lp_slots = _compute_token_lora_mapping(
                self.lm_head_batch_info.expected_tokens,
                self.lm_head_batch_info.seg_indptr,
                local_batch.lora_ranks,
                self.lm_head_batch_info.weight_indices,
                None,
                max_len=self.lm_head_batch_info.max_len,
            )[:local_lp_tokens]
        else:
            local_lp_slots = local_batch.token_slots[: min(local_batch.num_tokens, local_lp_tokens)]
        if local_lp_slots.shape[0] < local_lp_tokens:
            local_lp_slots = torch.nn.functional.pad(
                local_lp_slots, (0, local_lp_tokens - local_lp_slots.shape[0]), value=-1
            )
        else:
            local_lp_slots = local_lp_slots.clone()
        total_lp_tokens = sum(lp_counts)
        global_lp_slots = torch.empty(
            total_lp_tokens, dtype=torch.int32, device=self.device
        )
        dp_gather_replicate(global_lp_slots, local_lp_slots, routing_fb)
        empty_i32 = torch.empty(0, dtype=torch.int32, device=self.device)
        self.lm_head_batch_info = _LmHeadBatchInfo(
            seg_indptr=empty_i32,
            weight_indices=empty_i32,
            expected_tokens=total_lp_tokens,
            max_len=1 if total_lp_tokens else 0,
            token_slots=global_lp_slots,
        )
        self.lm_head_pass_batch_infos = None

    def _prepare_lm_head_batch_info(self, forward_batch, weight_indices):
        pruned_lens = get_lm_head_pruned_lens(forward_batch)
        if pruned_lens is None:
            return None, None
        pruned_total = sum(pruned_lens)
        full_pruned_info = self._build_lm_head_batch_info(
            merge_and_chunk_segments(weight_indices, pruned_lens, pruned_total)
        )
        pass_segments = self._get_lm_head_pass_segments(weight_indices, pruned_lens)
        return full_pruned_info, (
            [self._build_lm_head_batch_info(segments) for segments in pass_segments]
            if pass_segments is not None
            else None
        )

    def _build_lm_head_batch_info(self, segments) -> _LmHeadBatchInfo:
        weight_indices, lengths = segments
        indptr = [0]
        for length in lengths:
            indptr.append(indptr[-1] + length)
        host = torch.tensor(
            indptr + weight_indices,
            dtype=torch.int32,
            pin_memory=self.device.type == "cuda",
        )
        device = host.to(self.device, non_blocking=True)
        return _LmHeadBatchInfo(
            seg_indptr=device[: len(indptr)],
            weight_indices=device[len(indptr) :],
            expected_tokens=indptr[-1],
            max_len=max(lengths, default=0),
        )

    def _is_global_layout(self) -> bool:
        return (
            self.global_batch_info is not None
            and get_forward().lora_batch_layout is LoRABatchLayout.TP_GLOBAL
        )

    def _runner_for(
        self, pruned_batch_info: _LmHeadBatchInfo | None
    ) -> DenseLoraRunner:
        if pruned_batch_info is None:
            return self.global_runner if self._is_global_layout() else self.runner
        if self.lm_head_runner is None:
            raise RuntimeError("lm_head LoRA was not enabled in the target modules")
        batch = self.get_batch_info()
        assert batch is not None
        if pruned_batch_info.token_slots is not None:
            token_slots = pruned_batch_info.token_slots
        else:
            token_slots = _compute_token_lora_mapping(
                pruned_batch_info.expected_tokens,
                pruned_batch_info.seg_indptr,
                batch.lora_ranks,
                pruned_batch_info.weight_indices,
                None,
                max_len=pruned_batch_info.max_len,
            )
        phase = (
            self.global_runner.phase
            if batch is self.global_batch_info
            else self.runner.phase
        )
        self.lm_head_runner.begin_batch(
            token_slots=token_slots,
            lora_ranks=batch.lora_ranks,
            scalings=batch.scalings,
            num_tokens=pruned_batch_info.expected_tokens,
            phase=phase,
            graph_mode=False,
        )
        return self.lm_head_runner

    def forward_gate_up_swiglu(self, layer, x: torch.Tensor):
        if self._sm100 is None or self._is_global_layout():
            return None
        return self._sm100.forward_gate_up_swiglu(layer, x)

    def forward_attention_inputs(self, layer, x: torch.Tensor, spec):
        if self._sm100 is None or self._is_global_layout():
            return None
        return self._sm100.forward_attention_inputs(layer, x, spec)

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
        pruned_batch_info: _LmHeadBatchInfo | None = None,
    ):
        is_global = pruned_batch_info is None and self._is_global_layout()
        if (
            self._sm100 is not None
            and pruned_batch_info is None
            and not is_global
            and self._sm100.active
        ):
            y = self._sm100.forward_with_base(
                layer, x, base_fn, lora_a, lora_b, offsets, kind=kind
            )
            if y is not None:
                return all_reduce(y) if all_reduce is not None else y
        runner = self._runner_for(pruned_batch_info)
        plan = runner.plan_for(
            kind,
            lora_b.shape[-1],
            0 if kind is DenseLoraKind.EMBEDDING else lora_a.shape[-1],
            offsets[-1],
            num_tokens=x.shape[0],
        )
        a_fn = None
        if kind is DenseLoraKind.EMBEDDING:

            def a_fn():
                return embedding_lora_a_tokens_fwd(
                    input_ids=x,
                    weights=lora_a,
                    token_lora_mapping=runner.token_slots,
                    lora_ranks=runner.lora_ranks,
                    vocab_size=layer.vocab_size,
                    extra_embeddings=layer.new_embeddings_buffer,
                )

        return runner.apply(
            x,
            base_fn,
            plan,
            a=lora_a,
            b=lora_b,
            offsets=offsets,
            all_reduce=all_reduce,
            a_fn=a_fn,
        )

    def run_qkv_lora(self, *args, **kwargs):
        raise NotImplementedError("triton_v2 linear layers must use forward_with_base")

    def run_gate_up_lora(self, *args, **kwargs):
        raise NotImplementedError("triton_v2 linear layers must use forward_with_base")
