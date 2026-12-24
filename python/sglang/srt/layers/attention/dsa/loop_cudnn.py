# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""GLM LoopLM sparse MLA matching cuDNN's 64-head kernel.

The kernel rounds as it walks the key list, and it rescales the running softmax
of 32 heads together. A head's bits therefore depend on the order of the keys
and on the query's other heads. To reproduce a run of the same kernel over all
64 heads, each call here

* gives it every rank's heads, by exchanging the query over the attention TP
  group;
* lists the Top-K by logical position, then the current bank's causal window
  from its oldest token, each padded to whole 128-key blocks;
* reads both banks of a later cycle in one softmax, in place.
"""

from __future__ import annotations

import importlib.metadata
import logging
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.utils.weak import WeakIdKeyDictionary

from sglang.kernels.ops.attention.set_mla_kv_concat_q import can_use_set_mla_kv_concat_q
from sglang.kernels.ops.communication.all_to_all_push import (
    all_to_all_push,
    get_all_to_all_push_module,
)
from sglang.srt.configs.glm_loop import resolve_glm_loop_layout
from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (
    MultimemAllGatherer,
    recommended_max_tokens,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa import dsa_loop
from sglang.srt.layers.attention.dsa.loop_decode import decode_attention
from sglang.srt.layers.attention.dsa.utils import is_dsa_enable_prefill_cp
from sglang.srt.layers.communication.shard_q_exchange import get_shard_q_exchange
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    check_cuda_graph_backend,
)
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_memory,
    get_parallel,
    get_platform,
    get_spec,
)

if TYPE_CHECKING:
    from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)

CUDNN_FRONTEND_VERSION = "1.35.1"
NUM_HEADS = 64
KEY_BLOCK = 128
REPLICATED_MAX_ROWS = 128
TRITON_DECODE_MAX_ROWS = 13
# Bounds the exchange buffers, whose size grows with the rows of one call.
SPLIT_MAX_ROWS = 4096
_PADDING_SLOT = -1


def sparse_attention(
    query: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sinks: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    from cudnn.deepseek_sparse_attention import sparse_attention_forward_wrapper

    return sparse_attention_forward_wrapper(
        query, kv, indices, attn_sink=sinks, softmax_scale=scale
    )["out"]


def join_banks(banks: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, List[int]]:
    """One row tensor over the allocation that ``banks`` share, and the row each
    bank starts at. It copies nothing and keeps the allocation alive."""
    first = banks[0]
    dim = first.shape[1]
    storage = first.untyped_storage()._cdata
    if any(
        bank.untyped_storage()._cdata != storage
        or (bank.storage_offset() - first.storage_offset()) % dim
        for bank in banks
    ):
        raise RuntimeError(
            "cuDNN attention for GLM LoopLM needs a later cycle's KV buffer whole "
            "rows away from its cycle-0 buffer in the same allocation"
        )
    base = min(bank.storage_offset() for bank in banks)
    starts = [(bank.storage_offset() - base) // dim for bank in banks]
    rows = max(start + bank.shape[0] for start, bank in zip(starts, banks))
    return first.as_strided((rows, dim), (dim, 1), base), starts


def pad_keys(indices: torch.Tensor) -> torch.Tensor:
    missing = -indices.shape[1] % KEY_BLOCK
    return F.pad(indices, (0, missing), value=_PADDING_SLOT) if missing else indices


def _check_supported(
    backend: DeepseekSparseAttnBackend, model_runner: ModelRunner
) -> None:
    parallel = get_parallel()
    kernel = get_exec().kernel
    memory = get_memory()
    pool = model_runner.token_to_kv_pool
    runner_ids = backend.runner_ids
    requirements = {
        "SGLANG_OPT_GLM_LOOP_BATCH_INVARIANT=1": (
            envs.SGLANG_OPT_GLM_LOOP_BATCH_INVARIANT.get()
        ),
        "an SM100 or SM103 GPU": get_platform().is_sm100,
        "trtllm as both DSA backends": (
            kernel.dsa_prefill_backend == kernel.dsa_decode_backend == "trtllm"
        ),
        "a bfloat16 KV cache of 576-wide rows": (
            model_runner.kv_cache_dtype == torch.bfloat16
            and backend.kv_cache_dim == 576
            and backend.kv_lora_rank == 512
        ),
        f"{NUM_HEADS} attention heads": (
            backend.local_num_q_heads * parallel.attn_tp_size == NUM_HEADS
        ),
        "no pipeline or context parallelism": (
            parallel.pp_size == 1
            and backend.attn_dcp_size == 1
            and not is_dsa_enable_prefill_cp()
        ),
        "the fused Top-K transform": backend.use_fused_topk,
        "no prefill CUDA graph": (
            check_cuda_graph_backend("prefill", Backend.DISABLED)
        ),
        "no speculative decoding": get_spec().speculative_algorithm is None,
        # Restoring KV outside a forward pass bypasses slot position recording.
        "no PD disaggregation": get_disagg().disaggregation_mode == "null",
        "no hierarchical or host-side KV cache": not (
            memory.enable_hierarchical_cache or memory.enable_hisparse
        ),
        "a static KV pool (SGLANG_ENABLE_POST_CAPTURE_KV_SIZING=0)": not (
            pool.post_capture_active
            or (runner_ids is not None and runner_ids.is_translating)
        ),
    }
    missing = [name for name, met in requirements.items() if not met]
    if missing:
        raise ValueError(
            "SGLANG_OPT_GLM_LOOP_CUDNN_ATTENTION needs " + ", ".join(missing)
        )
    try:
        version = importlib.metadata.version("nvidia-cudnn-frontend")
    except importlib.metadata.PackageNotFoundError:
        version = None
    if version != CUDNN_FRONTEND_VERSION:
        raise RuntimeError(
            "SGLANG_OPT_GLM_LOOP_CUDNN_ATTENTION needs nvidia-cudnn-frontend=="
            f"{CUDNN_FRONTEND_VERSION}, found {version}"
        )


@triton.jit
def _sort_slots_by_position(Slots, Position, Padding, Out, STRIDE: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, 2048)
    pad = tl.load(Padding + row)
    slot = tl.load(Slots + row * STRIDE + lane)
    valid = (slot >= 0) & (pad == 0)
    pos = tl.load(Position + slot, valid, 0x7FFFFFFF)
    pair = (pos.to(tl.int64) << 32) | tl.where(valid, slot, -1).to(tl.uint32).to(
        tl.int64
    )
    tl.store(Out + row * 2048 + lane, tl.sort(pair).to(tl.int32))


def _ordered_slots(
    slots: torch.Tensor, positions: torch.Tensor, padding: torch.Tensor
) -> torch.Tensor:
    rows, width = slots.shape
    if (
        slots.is_cuda
        and positions.device == padding.device == slots.device
        and width == 2048
        and 0 < rows <= 128
        and slots.stride(1) == 1
        and slots.dtype == torch.int32
        and positions.is_contiguous()
        and positions.dtype == torch.int32
        and padding.is_contiguous()
        and padding.shape == (rows, 1)
        and padding.dtype == torch.bool
    ):
        out = torch.empty_like(slots, memory_format=torch.contiguous_format)
        _sort_slots_by_position[(rows,)](
            slots, positions, padding, out, slots.stride(0), num_warps=16
        )
        return out
    top = slots.masked_fill(padding, _PADDING_SLOT)
    order = positions[top.long()].argsort(dim=1)
    return pad_keys(top.gather(1, order))


class LoopCudnnAttention:
    def __init__(
        self,
        backend: DeepseekSparseAttnBackend,
        *,
        layout,
        num_slots: int,
        group,
    ) -> None:
        self._backend = backend
        self._group = group
        self._exchange = None
        self._push_comm = None
        heads = NUM_HEADS // group.world_size
        self._local_heads = slice(
            group.rank_in_group * heads, (group.rank_in_group + 1) * heads
        )
        self._sinks = torch.full((NUM_HEADS,), -torch.inf, device=backend.device)
        # Requests share live slots only in a common prefix, at the same position.
        self._slot_position = torch.zeros(
            num_slots + 1, dtype=torch.int32, device=backend.device
        )
        self._slot_position[_PADDING_SLOT] = torch.iinfo(torch.int32).max
        self._gather_heads: Optional[MultimemAllGatherer] = None
        self._padding_rows: Optional[torch.Tensor] = None
        self._windows: Dict[int, torch.Tensor] = {}
        self._even_bounds: Dict[int, torch.Tensor] = {}
        self._ordered = WeakIdKeyDictionary()
        self._loop_banks = {
            slot: join_banks([self._rows(cycle0_slot), self._rows(slot)])
            for slot, cycle0_slot in layout.alias_pairs
        }

    @classmethod
    def create(
        cls, backend: DeepseekSparseAttnBackend, model_runner: ModelRunner
    ) -> LoopCudnnAttention:
        _check_supported(backend, model_runner)
        pool = model_runner.token_to_kv_pool
        attention = cls(
            backend,
            layout=resolve_glm_loop_layout(model_runner.model_config.hf_config),
            num_slots=pool.size + pool.page_size,
            group=get_parallel().attn_tp_group,
        )
        attention._exchange = get_shard_q_exchange(attention._group.device_group)
        if attention._exchange is not None:
            head_bytes = backend.local_num_q_heads * torch.bfloat16.itemsize
            attention._exchange.reserve(
                SPLIT_MAX_ROWS, head_bytes * 576, head_bytes * 512, backend.device
            )
        ca = attention._group.ca_comm
        comm = None if ca is None or ca.disabled else getattr(ca, "obj", None)
        plane = getattr(comm, "push", None)
        query_bytes = backend.local_num_q_heads * 576 * torch.bfloat16.itemsize
        capacity = REPLICATED_MAX_ROWS * query_bytes
        if plane is not None and plane.slot_bytes >= capacity:
            attention._push_comm = comm
            get_all_to_all_push_module(comm.world_size)
        if get_parallel().tp_group.ranks == attention._group.ranks:
            attention._gather_heads = MultimemAllGatherer(
                recommended_max_tokens(include_prefill=False, floor=REPLICATED_MAX_ROWS)
            )
            attention._gather_heads.prebuild(
                hidden_size=backend.local_num_q_heads * 576, dtype=torch.bfloat16
            )
        # Compiling is not possible while a CUDA graph is being captured.
        can_use_set_mla_kv_concat_q(512 * 2, 64 * 2, mrope=True)
        kv = torch.zeros((1, 576), dtype=torch.bfloat16, device=backend.device)
        sparse_attention(
            kv.expand(1, NUM_HEADS, 576).contiguous(),
            kv,
            pad_keys(torch.zeros((1, 1), dtype=torch.int32, device=backend.device)),
            attention._sinks,
            1.0,
        )
        logger.info(
            "GLM LoopLM attention uses cuDNN frontend %s with CuTe DSL %s "
            "and Triton for small decode batches. "
            "Prefill exchange %s, small decode push available %s",
            CUDNN_FRONTEND_VERSION,
            importlib.metadata.version("nvidia-cutlass-dsl"),
            "NCCL" if attention._exchange is None else "peer push",
            attention._push_comm is not None,
        )
        return attention

    def _rows(self, layer_id: int) -> torch.Tensor:
        cache = self._backend.kv_layers.layer(layer_id).key()
        return self._backend.sparse_rows(cache).rows_2d

    def forward(
        self,
        *,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        query: torch.Tensor,
        slots: torch.Tensor,
        selection: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        """``[rows, heads, 512]`` for this rank's ``[rows, heads, 576]`` query.

        ``slots`` are the physical Top-K slots, -1 where empty, and
        ``selection`` the tensor every layer that shares them was handed.
        With peer exchange, the returned view is valid until the next ``exchange_q``.
        """
        rows = query.shape[0]
        if layer.layer_id == 0:
            self._start_forward(forward_batch, rows)
        if rows == 0:
            return query.new_empty((rows, query.shape[1], 512))

        kv, banks = self._rows(layer.layer_id), None
        if layer.loop_prefix_layer_id is not None:
            kv, banks = self._loop_banks[layer.layer_id]
            if banks[1] not in self._windows:
                self._windows[banks[1]] = self._window(
                    layer, forward_batch, rows, banks[1]
                )

        def attend(all_heads: torch.Tensor, block: slice) -> torch.Tensor:
            keys = self._keys(selection, slots, block, banks)
            if (
                forward_batch.forward_mode.is_decode()
                and all_heads.is_cuda
                and 0 < all_heads.shape[0] <= TRITON_DECODE_MAX_ROWS
                and keys.shape[1] in (2048, 2176)
                and all_heads.dtype == torch.bfloat16
            ):
                return decode_attention(all_heads, kv, keys, scale)
            return sparse_attention(all_heads, kv, keys, self._sinks, scale)

        even_split = (
            self._exchange is not None
            and rows >= 2 * self._group.world_size
            and rows % self._group.world_size == 0
        )
        push = (
            self._push_comm is not None
            and forward_batch.forward_mode.is_decode()
            and rows <= REPLICATED_MAX_ROWS
        )
        if not even_split and (
            rows <= REPLICATED_MAX_ROWS or torch.cuda.is_current_stream_capturing()
        ):
            all_heads = (
                self._push_q(query, rows, peer_row_stride=0)
                if push
                else self._all_heads(query)
            )
            out = attend(all_heads, slice(0, rows))
            return out[:, self._local_heads].contiguous()
        if push:
            return self._attend_pushed(query, attend)
        if rows <= SPLIT_MAX_ROWS:
            return self._attend_split(query, 0, rows, attend)
        out = query.new_empty((rows, query.shape[1], 512))
        for start in range(0, rows, SPLIT_MAX_ROWS):
            stop = min(start + SPLIT_MAX_ROWS, rows)
            out[start:stop] = self._attend_split(query, start, stop, attend)
        return out

    def _all_heads(self, query: torch.Tensor) -> torch.Tensor:
        if self._gather_heads is None:
            return self._group.all_gather(query, dim=1)
        rows, heads, dim = query.shape
        flat = query.contiguous().view(rows, heads * dim)
        return self._gather_heads(flat).view(rows, NUM_HEADS, dim)

    def _push_q(
        self, query: torch.Tensor, count: int, *, peer_row_stride: int
    ) -> torch.Tensor:
        return all_to_all_push(
            self._push_comm,
            query.contiguous(),
            (count, NUM_HEADS, query.shape[2]),
            rows=count,
            source=(peer_row_stride, 1),
            target=(1, self._group.world_size),
        )

    def _attend_pushed(self, query: torch.Tensor, attend) -> torch.Tensor:
        rows, heads, _ = query.shape
        world = self._group.world_size
        count = rows // world
        first = self._group.rank_in_group * count
        all_heads = self._push_q(query, count, peer_row_stride=count)
        return all_to_all_push(
            self._push_comm,
            attend(all_heads, slice(first, first + count)).contiguous(),
            (rows, heads, 512),
            rows=count,
            source=(1, world),
            target=(count, 1),
        )

    def _window(
        self,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        rows: int,
        start: int,
    ) -> torch.Tensor:
        window, _, _ = dsa_loop._current_bank_window(
            self._backend,
            layer=layer,
            forward_batch=forward_batch,
            num_rows=rows,
            dtype=torch.int32,
            leading_in_range=False,
        )
        return pad_keys(
            (window + start).masked_fill_(
                (window < 0) | self._padding_rows, _PADDING_SLOT
            )
        )

    def _attend_split(self, query, start: int, stop: int, attend) -> torch.Tensor:
        world, rank = self._group.world_size, self._group.rank_in_group
        rows = stop - start
        per_rank = -(-rows // world)
        first = min(rank * per_rank, rows)
        last = min(first + per_rank, rows)
        block = slice(start + first, start + last)
        query = query[start:stop]
        if self._exchange is not None:
            if rows not in self._even_bounds:
                bounds = torch.arange(
                    world + 1, dtype=torch.int32, device=query.device
                ).mul_(per_rank)
                self._even_bounds[rows] = bounds.clamp_(max=rows)
            all_heads = self._exchange.exchange_q(
                query,
                self._even_bounds[rows],
                max_count=per_rank,
                count=last - first,
            )
            borrowed_output = self._exchange.exchange_out(
                attend(all_heads, block), row0=first, rows=rows
            )
            return borrowed_output
        group = self._group.device_group
        all_heads = self._backend._shard_q_scatter_nccl(query, group, world, per_rank)
        result = attend(all_heads[: last - first], block)
        result = F.pad(result, (0, 0, 0, 0, 0, per_rank - result.shape[0]))
        return self._backend._shard_q_gather_nccl(result, group, world, rows)

    def _start_forward(self, forward_batch: ForwardBatch, rows: int) -> None:
        self._ordered.clear()
        self._windows.clear()
        self._even_bounds.clear()
        loc = forward_batch.out_cache_loc
        positions = forward_batch.positions[: loc.numel()]
        self._slot_position[loc.long()] = positions.to(torch.int32)
        self._padding_rows = ~dsa_loop.valid_query_rows(forward_batch, rows)[:, None]

    def _keys(
        self,
        selection: torch.Tensor,
        slots: torch.Tensor,
        block: slice,
        banks: Optional[Sequence[int]],
    ) -> torch.Tensor:
        """``block``'s keys in token order, then its window when ``banks`` gives
        the row each bank starts at. The kernel returns zeros for a row without
        keys, which is what a padding row gets."""
        lists = self._ordered.setdefault(selection, {})
        if (block.start, None) not in lists:
            lists[block.start, None] = _ordered_slots(
                slots[block], self._slot_position, self._padding_rows[block]
            )
        if banks is None:
            return lists[block.start, None]
        prefix_start, window_start = banks
        key = (block.start, (prefix_start, window_start))
        if key not in lists:
            top = lists[block.start, None]
            if prefix_start:
                top = torch.where(top < 0, _PADDING_SLOT, top + prefix_start)
            lists[key] = torch.cat((top, self._windows[window_start][block]), dim=1)
        return lists[key]
