from __future__ import annotations

import contextlib
import logging
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple, Union

import torch
from einops import rearrange

from sglang.kernels.fused_op import BaseFusedOp
from sglang.kernels.ops.attention.dsa.fp8_fused_writer_hip import (
    aiter_fused_fp8_qk_write,
    aiter_fused_fp8_writer_available,
    fused_fp8_writer_geometry_supported,
    prepare_aiter_rope_caches,
)
from sglang.kernels.ops.kvcache.dsa_fused_store_index_cache import (
    can_use_dsa_fused_store,
    fused_store_index_k_cache,
)
from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype, is_fp8_fnuz
from sglang.srt.compilation.compilation_config import register_split_op
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import (
    BaseIndexerMetadata,
    DSAIndexerMetadata,
)
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.layers.attention.dsa.dsa_npu_indexer import DSANPUIndexerMixin
from sglang.srt.layers.attention.dsa.dsa_prefill_cuda_graph import (
    GRAPH_WEIGHTS_PROJ_LORA_ERROR,
    _is_in_piecewise_or_breakable_cuda_graph,
    bcg_dsa_indexer_prefill_split,
    pcg_dsa_indexer_prefill_split,
)
from sglang.srt.layers.attention.dsa.paged_mqa_logits_backend import (
    DSAPagedMQALogitsBackend,
)
from sglang.srt.layers.attention.dsa.utils import (
    aiter_can_use_preshuffle_paged_mqa,
    gfx950_fused_indexer_runtime_ok,
    gfx950_model_shape_supported,
    hadamard_preserved,
    is_dsa_enable_prefill_cp,
    is_graph_dsa_split_op_surface,
    resolve_fp8_mqa_logits_fn,
    resolve_fp8_paged_mqa_logits_fn,
    resolve_num_sms,
    resolve_paged_mqa_logits_metadata_fn,
)
from sglang.srt.layers.attention.graph_variants import DSA_DENSE
from sglang.srt.layers.attention.mqa_logits_utils import (
    MQA_LOGITS_BYTES_PER_ELEM,
    MQA_LOGITS_MAX_BYTES_ROCM,
    MQA_LOGITS_STATIC_SKIP_ELEMS,
    MQA_LOGITS_TOTAL_MEM_FRACTION,
    mqa_logits_budget_bytes,
    mqa_logits_free_mem_fraction,
    mqa_logits_should_chunk,
    mqa_logits_static_budget_bytes,
)
from sglang.srt.layers.layernorm import LayerNorm, RMSNorm
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.runtime_context import (
    get_device,
    get_exec,
    get_parallel,
)
from sglang.srt.state_capturer.indexer_topk import (
    maybe_capture_indexer_topk,
)
from sglang.srt.utils import (
    add_prefix,
    ceil_align,
    get_bool_env_var,
    is_cuda,
    is_gfx95_supported,
    is_gfx1250_supported,
    is_hip,
    is_npu,
    is_xpu,
)
from sglang.srt.utils.custom_op import register_custom_op

logger = logging.getLogger(__name__)

# Opt-in prefill indexer row split (SGLANG_DSA_INDEXER_ROW_SPLIT=1): the indexer weights are replicated, so every
# attention-TP rank otherwise scores all prefill rows. Each rank instead runs the logits + top-k for one contiguous
# block of rows and an all-gather assembles the full result. Rows are independent, so the indices are bit-identical;
# SGLANG_DSA_INDEXER_ROW_SPLIT_CHECK=N compares the first N split calls per rank against the replicated path.
_ROW_SPLIT = envs.SGLANG_DSA_INDEXER_ROW_SPLIT.get()
_ROW_SPLIT_MIN_ROWS = envs.SGLANG_DSA_INDEXER_ROW_SPLIT_MIN_ROWS.get()
_ROW_SPLIT_CHECK = [envs.SGLANG_DSA_INDEXER_ROW_SPLIT_CHECK.get()]
# Opt-in target-verify indexer request split (SGLANG_DSA_VERIFY_INDEXER_SPLIT=1): every attention-TP rank otherwise
# scores all verify rows against each request's whole index-K context and runs their top-k. Each rank instead takes
# one contiguous block of ceil(bs / tp) requests (K-reuse logits + top-k v2 on views of its rows), and an all-gather
# assembles the top-k. Rows are independent and HIP's top-k v2 has no cross-row (cluster) path, so the indices are
# bit-identical. SGLANG_DSA_VERIFY_INDEXER_SPLIT_MIN_BS: smallest batch that splits. SGLANG_DSA_VERIFY_INDEXER_SPLIT_CHECK=N
# compares the first N eager split calls per rank against the replicated path.
_VERIFY_SPLIT = envs.SGLANG_DSA_VERIFY_INDEXER_SPLIT.get()
_VERIFY_SPLIT_MIN_BS = envs.SGLANG_DSA_VERIFY_INDEXER_SPLIT_MIN_BS.get()
_VERIFY_SPLIT_CHECK = [envs.SGLANG_DSA_VERIFY_INDEXER_SPLIT_CHECK.get()]
# SGLANG_DSA_VERIFY_SPLIT_HOIST=1: the split's per-forward inputs (each request's last seqlen, its page-table row, the top-k
# plan, the -1 padded local buffer) are built in the first indexer layer of a forward and reused by the later ones,
# instead of two copies and a fill per indexer layer. Rebuilt at the first layer of every forward, so graph capture
# records the build once per replay.
_VERIFY_SPLIT_HOIST = envs.SGLANG_DSA_VERIFY_SPLIT_HOIST.get()
_verify_split_prep = {"first_layer": None, "key": None, "val": None}
# SGLANG_DSA_VERIFY_SPLIT_BALANCED=1 (with the verify split and its hoist): the ranks take count-capped LPT shares of the
# requests by context length instead of contiguous blocks (contiguous blocks leave the slowest rank's indexer 1.3x the
# mean on mixed contexts, and every top-k all-gather waits for it). The logits kernel reads its requests' q rows through
# a request map and one all-gather writes each top-k row to its request's row, so no kernel is added per layer.
# SGLANG_DSA_VERIFY_SPLIT_BALANCED_CHECK=N checks the first N eager calls per rank: own logits against the replicated
# logits bit for bit, own rows' selected slots against the replicated top-k values, and the gather against aiter's.
_VERIFY_SPLIT_BALANCED = envs.SGLANG_DSA_VERIFY_SPLIT_BALANCED.get()
_VERIFY_SPLIT_BALANCED_CHECK = [envs.SGLANG_DSA_VERIFY_SPLIT_BALANCED_CHECK.get()]
_verify_balanced_prep = {"first_layer": None, "key": None, "val": None}
_verify_balanced_check_stats = {
    "calls": 0, "rows": 0, "own_rows": 0, "rows_differing": 0, "logit_elems_differing": 0, "gather_elems_differing": 0,
    "peer_rows_view_differing": 0,
}
_VERIFY_SPLIT_BALANCED_LOGGED = [False]
# SGLANG_DSA_TOPK_GATHER_CHECK=N: the first N eager verify-split gathers also run the int32 (RCCL) gather and count
# differing slots against the float32-view aiter gather.
_TOPK_GATHER_CHECK = [envs.SGLANG_DSA_TOPK_GATHER_CHECK.get()]
_topk_gather_check_totals = {"calls": 0, "elems": 0, "bad": 0}


def _check_topk_gather(group, gathered, local):
    _TOPK_GATHER_CHECK[0] -= 1
    ref = torch.empty_like(gathered)
    group.all_gather_into_tensor(ref, local)
    bad = int((ref != gathered).sum())
    st = _topk_gather_check_totals
    st["calls"] += 1
    st["elems"] += gathered.numel()
    st["bad"] += bad
    if bad or st["calls"] % 500 == 0 or _TOPK_GATHER_CHECK[0] == 0:
        logger.info(
            f"DSA top-k gather check: differing slots {bad}; totals calls {st['calls']} elems {st['elems']} bad {st['bad']}"
        )
_VERIFY_SPLIT_LOGGED = [False]
# Opt-in (SGLANG_DSA_DRAFT_INDEXER_SPLIT=1): the same split for the paged aiter indexer path the EAGLE draft uses (draft
# decode and draft extend): every row is its own request there, so each attention-TP rank scores ceil(rows / tp)
# rows and an all-gather assembles the top-k. Bit-identical rows (the draft only proposes; the target verifies).
_DRAFT_SPLIT = envs.SGLANG_DSA_DRAFT_INDEXER_SPLIT.get()
_DRAFT_SPLIT_MIN_ROWS = envs.SGLANG_DSA_DRAFT_INDEXER_SPLIT_MIN_ROWS.get()
_DRAFT_SPLIT_LOGGED = [False]
# SGLANG_DSA_DRAFT_SPLIT_AITER_GATHER=1: the draft split's top-k all-gather on AITER's custom all-gather (float32 view)
_DRAFT_SPLIT_AITER_GATHER = envs.SGLANG_DSA_DRAFT_SPLIT_AITER_GATHER.get()
_DRAFT_SPLIT_CHECK = [envs.SGLANG_DSA_DRAFT_INDEXER_SPLIT_CHECK.get()]
_draft_split_check_stats = {"calls": 0, "rows": 0, "rows_differing": 0, "logit_elems_differing": 0}
_verify_split_check_stats = {"calls": 0, "rows": 0, "rows_differing": 0}
_FUSED_FP8_WRITER_LOGGED = False

_is_cuda = is_cuda()
_is_hip = is_hip()

# Every per-call decline in _gfx950_fused_decode falls through to the standard
# path, which is silent by construction. Without a trace, a config that turns
# the feature off -- rows past the row cap is the easy one to hit -- looks
# identical to one where it is on, and an A/B measures two identical arms.
_FUSED_DECLINE_LOGGED: set = set()


def _decline_fused(reason: str) -> None:
    """Log the first occurrence of each distinct decline reason, then stay quiet."""
    if reason not in _FUSED_DECLINE_LOGGED:
        _FUSED_DECLINE_LOGGED.add(reason)
        logger.info("gfx950 fused DSA indexer declined this call: %s", reason)


_is_npu = is_npu()
_is_xpu = is_xpu()

if not _is_npu:
    from sglang.kernels.ops.attention.dsa import (
        aiter_paged_mqa_logits,
        cutedsl_paged_mqa_logits,
        deepgemm_paged_mqa_logits_native,
        deepgemm_paged_mqa_logits_split,
    )
else:
    aiter_paged_mqa_logits = None
    cutedsl_paged_mqa_logits = None
    deepgemm_paged_mqa_logits_native = None
    deepgemm_paged_mqa_logits_split = None

if _is_cuda:
    from sglang.kernels.ops.attention.dsa import pick_dsl_expand
else:
    pick_dsl_expand = None

_use_aiter = get_bool_env_var("SGLANG_USE_AITER") and _is_hip
_is_fp8_fnuz = is_fp8_fnuz()
_is_gfx95_supported = is_gfx95_supported()
_is_gfx1250_supported = is_gfx1250_supported()
# Whether the aiter preshuffle paged-MQA path (page_size=64 + Preshuffle=True +
# KVBlockSize=64) can be used. Falls back to the legacy page_size=1 / KVBlockSize=1
# path when the gluon kernel is unavailable (Triton<3.5 and no AOT bundle).
_use_aiter_preshuffle = aiter_can_use_preshuffle_paged_mqa()
# SGLANG_DSA_GFX950_EXACT_PREPARE=1: verify rows above the fused indexer's 48-row cap run the layers' own wq_b / wk /
# weights_proj GEMMs and k_norm as the standard chain does; one kernel then replaces rope, Hadamard, act_quant and
# index-K quant + store with the standard chain's arithmetic, bit for bit, and the standard compiled head gate runs on
# its q scale (see _gfx950_exact_prepare).
_GFX950_EXACT_PREPARE = envs.SGLANG_DSA_GFX950_EXACT_PREPARE.get()
# SGLANG_DSA_GFX950_EXACT_PREPARE_FUSED=1: the exact prepare kernel also runs k_norm (aiter's ck LayerNorm, op for op)
# on the wk output and the compiled head gate on the weights_proj output, so each verify indexer layer launches two
# fewer kernels. SGLANG_DSA_GFX950_EXACT_PREPARE_FUSED_CHECK=N compares the first N eager calls per rank byte for byte
# (q fp8, q scale, head-gate weights, the written index-K pages) against the unfused chain.
_GFX950_EXACT_PREPARE_FUSED = envs.SGLANG_DSA_GFX950_EXACT_PREPARE_FUSED.get()
_GFX950_EXACT_PREPARE_FUSED_CHECK = [envs.SGLANG_DSA_GFX950_EXACT_PREPARE_FUSED_CHECK.get()]
_prepare_fused_check_stats = {"calls": 0, "rows": 0, "q": 0, "q_scale": 0, "weights": 0, "kv": 0, "gemm_rerun": 0}
# Target-verify rows of a request share one K cache: score them in one program per request (K loaded once) instead of
# one program per row. Same per-token math as the aiter call; CHECK runs both on eager calls and logs any difference.
_dsa_reuse_logits = _use_aiter_preshuffle and envs.SGLANG_DSA_REUSE_LOGITS.get()
_dsa_reuse_logits_check = _dsa_reuse_logits and envs.SGLANG_DSA_REUSE_LOGITS_CHECK.get()
_dsa_reuse_check_stats = {"calls": 0, "mismatch_calls": 0, "max_abs": 0.0}
if _use_aiter and not _use_aiter_preshuffle:
    logger.warning(
        "ROCm DSA indexer: aiter preshuffle paged-MQA path is unavailable "
        "(needs Triton>=3.5.0 or AITER_ENABLE_AOT_GLUON_PA_MQA_LOGITS=1); "
        "falling back to legacy page_size=1 / KVBlockSize=1 path."
    )
if _is_cuda:
    try:
        import deep_gemm
    except ImportError as e:
        deep_gemm = e

if _is_xpu:
    from sgl_kernel import fp8_mqa_logits as sgl_fp8_mqa_logits
    from sgl_kernel import fp8_paged_mqa_logits as sgl_fp8_paged_mqa_logits

if _use_aiter:
    from aiter.ops.cache import indexer_k_quant_and_cache

from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.cp.base import get_cp_strategy
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.rotary_embedding import get_rope_wrapper
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_token_to_kv_pool,
)
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.speculative.narrow_draft_extend import narrow_draft_extend_select

if TYPE_CHECKING:
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool


DUAL_STREAM_TOKEN_THRESHOLD = 1024 if _is_cuda else 0


if _is_cuda or _is_hip:
    # Plain-torch graph helpers: usable wherever the split-op surface is.
    from sglang.srt.layers.attention.dsa.head_gate import (
        logits_head_gate_graph,
        scale_head_gate_graph,
    )

if _is_cuda:
    from sglang.kernels.ops.attention.dsa.indexer_k import (
        fused_k_indexer_norm_rope,
        fused_k_indexer_norm_rope_store,
    )
    from sglang.kernels.ops.attention.dsa.indexer_q import (
        fused_q_indexer_rope_first_quant,
    )

    @register_custom_op(mutates_args=["topk_indices"])
    @register_split_op()
    def broadcast_indexer_topk_from_rank0_(topk_indices: torch.Tensor) -> None:
        _broadcast_indexer_topk_from_rank0_impl(topk_indices)


def _broadcast_indexer_topk_from_rank0_impl(topk_indices: torch.Tensor) -> None:
    group = get_parallel().attn_tp_group
    if group.world_size == 1:
        return

    # PyNCCL is the faster path under capture, but it is not a precondition:
    # a split attn-TP group is built without one (parallel_state.py), and the
    # process-group broadcast captures and replays correctly.
    if (
        topk_indices.device.type == "cuda"
        and torch.cuda.is_current_stream_capturing()
        and group.pynccl_comm is not None
    ):
        with group.pynccl_comm.change_state(enable=True):
            group.pynccl_comm.broadcast(topk_indices, src=0)
    else:
        group.broadcast(topk_indices, src=0)


def _broadcast_indexer_topk_from_rank0(
    topk_indices: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    # Sync only the finalized indexer output. Internal topk_transform calls can
    # be chunked differently across ranks, which would make collectives diverge.
    if topk_indices is None or not envs.SGLANG_DSA_TOPK_BROADCAST.get():
        return topk_indices

    if is_in_tc_piecewise_cuda_graph():
        broadcast_indexer_topk_from_rank0_(topk_indices)
    else:
        _broadcast_indexer_topk_from_rank0_impl(topk_indices)
    return topk_indices


def _make_eager_idle_topk_result(
    x: torch.Tensor, index_topk: int, return_indices: bool
) -> Optional[torch.Tensor]:
    if not return_indices:
        return None
    return torch.full(
        (x.shape[0], index_topk),
        -1,
        dtype=torch.int32,
        device=x.device,
    )


def rotate_activation(x: torch.Tensor) -> torch.Tensor:
    if _is_hip:
        from fast_hadamard_transform import hadamard_transform
    elif _is_xpu:
        from sgl_kernel import hadamard_transform
    else:
        from sglang.kernels.ops.quantization.hadamard import hadamard_transform

    hidden_size = x.size(-1)
    assert (hidden_size & (hidden_size - 1)) == 0, (
        "Hidden size must be a power of 2 for Hadamard transform."
    )
    return hadamard_transform(x, scale=hidden_size**-0.5)


class Indexer(DSANPUIndexerMixin, BaseFusedOp):
    _MQA_LOGITS_BYTES_PER_ELEM = MQA_LOGITS_BYTES_PER_ELEM
    _MQA_LOGITS_STATIC_SKIP_ELEMS = MQA_LOGITS_STATIC_SKIP_ELEMS
    _MQA_LOGITS_TOTAL_MEM_FRACTION = MQA_LOGITS_TOTAL_MEM_FRACTION
    _MQA_LOGITS_MAX_BYTES_ROCM = MQA_LOGITS_MAX_BYTES_ROCM
    # One measured budget per device for the process lifetime.
    _mqa_logits_budget_bytes: Dict[int, int] = {}

    @staticmethod
    def _mqa_logits_free_mem_fraction() -> float:
        return mqa_logits_free_mem_fraction()

    def __init__(
        self,
        hidden_size: int,
        index_n_heads: int,
        index_head_dim: int,
        rope_head_dim: int,
        index_topk: int,
        q_lora_rank: int,
        max_position_embeddings: int,
        rope_theta: float,
        layer_id: int,
        scale_fmt: Optional[str],
        block_size: int = 128,
        rope_scaling: Optional[Dict[str, Any]] = None,
        is_neox_style: bool = True,
        prefix: str = "",
        quant_config: Optional[QuantizationConfig] = None,
        alt_stream: Optional[torch.cuda.Stream] = None,
        config=None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.n_heads = index_n_heads
        self.head_dim = index_head_dim
        self.rope_head_dim = rope_head_dim
        self.index_topk = index_topk
        self.q_lora_rank = q_lora_rank
        self.layer_id = layer_id
        self.is_neox_style = is_neox_style
        self.block_size = block_size
        self.scale_fmt = scale_fmt
        self.use_dsa_indexer_fusion = (
            _is_cuda
            and not envs.SGLANG_DISABLE_DSA_INDEXER_FUSION.get()
            and not is_neox_style
        )
        index_k_uses_rmsnorm = (
            config is not None
            and getattr(config, "index_k_norm_type", "layer") == "rms"
        )
        aiter_fused_fp8_requested = (
            _is_hip
            and _use_aiter
            and not envs.SGLANG_DISABLE_AITER_FUSED_FP8_DSA_INDEXER.get()
        )
        self.use_aiter_fused_fp8_writer = (
            aiter_fused_fp8_requested
            and not index_k_uses_rmsnorm
            and fused_fp8_writer_geometry_supported(
                self.head_dim, self.rope_head_dim, self.block_size
            )
            and aiter_fused_fp8_writer_available()
        )
        self.alt_stream = alt_stream
        self.dsa_enable_prefill_cp = is_dsa_enable_prefill_cp()
        if _is_cuda:
            self.sm_count = resolve_num_sms()
            self.half_device_sm_count = ceil_align(self.sm_count // 2, 8)
            pp_size = get_parallel().pp_size
            self.logits_with_pp_recv = (
                pp_size > 1 and not get_parallel().pp_group.is_last_rank
            )
        else:
            self.logits_with_pp_recv = False

        self.wq_b = ReplicatedLinear(
            self.q_lora_rank,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wq_b", prefix),
        )

        if self.use_dsa_indexer_fusion:
            self.wk_weights_proj = ReplicatedLinear(
                self.hidden_size,
                self.head_dim + self.n_heads,
                bias=False,
                params_dtype=torch.bfloat16,
                prefix=add_prefix("wk_weights_proj", prefix),
            )
        else:
            self.wk = ReplicatedLinear(
                self.hidden_size,
                self.head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("wk", prefix),
            )
            self.weights_proj = ReplicatedLinear(
                self.hidden_size,
                self.n_heads,
                bias=False,
                params_dtype=torch.bfloat16,
                prefix=add_prefix("weights_proj", prefix),
            )
        if index_k_uses_rmsnorm:
            self.k_norm = RMSNorm(self.head_dim)
        else:
            self.k_norm = LayerNorm(
                self.head_dim,
                dtype=(
                    torch.float32
                    if self.use_aiter_fused_fp8_writer
                    else (torch.bfloat16 if _use_aiter else torch.float32)
                ),
            )
        self.rotary_emb = get_rope_wrapper(
            rope_head_dim,
            rotary_dim=rope_head_dim,
            max_position=max_position_embeddings,
            base=rope_theta,  # type: ignore
            rope_scaling=rope_scaling,
            is_neox_style=is_neox_style,
            device=get_device().device,
        )
        if self.use_aiter_fused_fp8_writer and not (
            hasattr(self.rotary_emb, "cos_cache")
            and hasattr(self.rotary_emb, "sin_cache")
        ):
            self.use_aiter_fused_fp8_writer = False
            self.k_norm = LayerNorm(self.head_dim, dtype=torch.bfloat16)
        if (
            aiter_fused_fp8_requested
            and not self.use_aiter_fused_fp8_writer
            and envs.SGLANG_DISABLE_AITER_FUSED_FP8_DSA_INDEXER.is_set()
        ):
            logger.warning(
                "SGLANG_DISABLE_AITER_FUSED_FP8_DSA_INDEXER=0 but unsupported; "
                "using the legacy ROCm indexer writer"
            )
        elif self.use_aiter_fused_fp8_writer:
            self._fused_fp8_rope_cache_key = None
            self._fused_fp8_cos_cache = None
            self._fused_fp8_sin_cache = None
        self.softmax_scale = self.head_dim**-0.5
        self.num_init_tokens = self.num_local_tokens = 0
        if config is not None:
            self.num_init_tokens = getattr(config, "index_init_tokens", 0)
            self.num_local_tokens = getattr(config, "index_local_tokens", 0)

        self.paged_mqa_logits_backend = DSAPagedMQALogitsBackend.resolve(
            get_exec().kernel.dsa_paged_mqa_logits_backend
        )

        # gfx950 fused decode indexer. All three conditions below must hold; the
        # runtime half is dsa/utils.gfx950_fused_indexer_runtime_ok.
        gfx950_shape_ok = gfx950_model_shape_supported(
            head_dim=self.head_dim,
            rope_head_dim=self.rope_head_dim,
            n_heads=self.n_heads,
            index_topk=self.index_topk,
            q_lora_rank=self.q_lora_rank,
            hidden_size=self.hidden_size,
            quant_block=self.block_size,
            scale_fmt=self.scale_fmt,
            is_neox_style=is_neox_style,
            k_norm=self.k_norm,
            num_init_tokens=self.num_init_tokens,
            num_local_tokens=self.num_local_tokens,
        )
        # Node 2 takes bf16 head weights, so weights_proj must be bf16. wq_b and
        # wk must be both bf16 (merged into the fused GEMV) or both block-FP8
        # (their own GEMMs run); Gfx950FusedIndexer._constants and run() handle
        # no mix of the two. Resolve every module defensively:
        # use_dsa_indexer_fusion builds wk_weights_proj and leaves wk/weights_proj
        # undefined, and a quantised checkpoint may name its parameter something
        # other than `weight`, so neither the modules nor their `.weight` can be
        # assumed to exist.
        wk_w = getattr(getattr(self, "wk", None), "weight", None)
        wp_w = getattr(getattr(self, "weights_proj", None), "weight", None)
        wq_b_w = getattr(getattr(self, "wq_b", None), "weight", None)
        gfx950_weights_ok = (
            wk_w is not None
            and wp_w is not None
            and wq_b_w is not None
            and wp_w.dtype == torch.bfloat16
            and wk_w.dtype == wq_b_w.dtype
            and wk_w.dtype in (torch.bfloat16, fp8_dtype)
        )
        if gfx950_shape_ok and not gfx950_weights_ok:
            logger.info(
                "gfx950 fused DSA indexer disabled: needs bf16 weights_proj and "
                "wk/wq_b both bf16 or both fp8, got wk=%s weights_proj=%s wq_b=%s",
                getattr(wk_w, "dtype", None),
                getattr(wp_w, "dtype", None),
                getattr(wq_b_w, "dtype", None),
            )
        # Order matters: gfx950_fused_indexer_runtime_ok() ends by JIT-building
        # four HIP extensions, so it goes last. Evaluated first it would compile
        # them on every gfx950 server -- minutes, serialised across TP ranks on
        # torch's build lock -- for models the shape gate then rejects anyway.
        self.use_gfx950_fused_indexer = (
            not self.use_dsa_indexer_fusion
            and gfx950_shape_ok
            and gfx950_weights_ok
            and gfx950_fused_indexer_runtime_ok()
        )
        self._gfx950_fused = None
        if (
            # Only when asked for by name: unset, this path is a default.
            get_exec().kernel.enable_dsa_fused_indexer is True
            and not self.use_gfx950_fused_indexer
        ):
            logger.info(
                "gfx950 fused DSA indexer not used on this layer: "
                "dsa_indexer_fusion=%s shape_supported=%s weights_supported=%s",
                self.use_dsa_indexer_fusion,
                gfx950_shape_ok,
                gfx950_weights_ok,
            )
        if self.use_gfx950_fused_indexer:
            # The fused kernels write Hadamard-rotated index-K, and prefill must
            # write the same format; the AITER fused FP8 writer skips the rotation.
            self.use_aiter_fused_fp8_writer = False
            self.k_norm = LayerNorm(self.head_dim, dtype=torch.bfloat16)
            # Off rather than fatal: without the fused path both phases share a format.
            self.use_gfx950_fused_indexer = hadamard_preserved(self)
        if self.use_gfx950_fused_indexer:
            from sglang.srt.layers.attention.dsa.gfx950_fused_indexer import (
                Gfx950FusedIndexer,
                prealloc_workspace,
            )

            self._gfx950_fused = Gfx950FusedIndexer(self)
            self._derived_weight_cache_error = (
                "Online weight updates are not supported while the gfx950 fused "
                "DSA indexer is enabled: it keeps one-time copies of k_norm (and "
                "of [wk ; weights_proj] on bf16 checkpoints). Restart with "
                "--no-enable-dsa-fused-indexer to allow online updates."
            )

            # Take the workspace here, while weights load, so calculate_pool_sizes still
            # sees the real free memory. Deferring it left the pools sized against memory
            # that was about to be taken.
            _PAGE_SLACK = 4  # pages of headroom over the derived width
            max_ctx = getattr(config, "max_position_embeddings", 0) or 0
            extra = 4
            try:
                from sglang.srt.runtime_context import get_spec

                if get_spec().speculative_num_draft_tokens is not None:
                    extra += int(get_spec().speculative_num_draft_tokens)
            except Exception:  # spec config not available: the +4 still applies
                pass
            if max_ctx:
                pages = -(-(max_ctx + extra) // 64) + _PAGE_SLACK
                max_ctx = pages * 64
            if max_ctx:
                prealloc_workspace(
                    device=torch.device("cuda", torch.cuda.current_device()),
                    max_cols=max_ctx,
                    fp8_dtype=fp8_dtype,
                )

        # After the gfx950 fused indexer's gate, which may turn the writer off.
        global _FUSED_FP8_WRITER_LOGGED
        if self.use_aiter_fused_fp8_writer and not _FUSED_FP8_WRITER_LOGGED:
            logger.info("Enabled AITER fused FP8 DSA indexer writer")
            _FUSED_FP8_WRITER_LOGGED = True

    @contextlib.contextmanager
    def _with_real_sm_count(self):
        # When pipeline parallelism is enabled, each PP rank initiates a recv operation after the _pp_launch_batch
        # request to receive the PP proxy tensor or output from the previous stage, occupying one SM resource.
        # Model execution runs in parallel with the recv operation, so the SMs available to the indexer must be reduced
        # by 1. Currently, the last rank starts the send result + recv request only after waiting for execution results.
        if self.logits_with_pp_recv:
            pp_recv_sm_count = 1
            with deep_gemm_wrapper.configure_deep_gemm_num_sms(
                self.sm_count - pp_recv_sm_count
            ):
                yield
        else:
            yield

    @property
    def _indexer_cos_sin_cache(self) -> torch.Tensor:
        return self.rotary_emb.cos_sin_cache

    def _weights_proj_bf16_in_fp32_out(
        self, x: Union[torch.Tensor, Tuple[torch.Tensor, ...]]
    ) -> torch.Tensor:
        # aiter (ROCm gfx95): extract the passthrough bf16 tensor from the
        # 3-tuple (fp8, scale, bf16) produced by fused_rms_fp8_group_quant,
        # avoiding an expensive FP8-to-bf16 dequantization.
        if _use_aiter and _is_gfx95_supported and isinstance(x, tuple) and len(x) == 3:
            x = x[2]
        if _is_cuda:
            return torch.mm(x, self.weights_proj.weight.t(), out_dtype=torch.float32)

        weights, _ = self.weights_proj(x)
        if _is_hip:
            # Return bf16; multiplying with q_scale promotes back to fp32.
            return weights
        return weights.float()

    @torch.compile(dynamic=True)
    def _project_and_scale_head_gates(
        self, x: Union[torch.Tensor, Tuple[torch.Tensor, ...]]
    ):
        weights = self._weights_proj_bf16_in_fp32_out(x)
        weights = weights * self.n_heads**-0.5
        return weights

    @torch.compile(dynamic=True)
    def _get_logits_head_gate(
        self, x: Union[torch.Tensor, Tuple[torch.Tensor, ...]], q_scale: torch.Tensor
    ):
        weights = self._weights_proj_bf16_in_fp32_out(x)
        weights = weights * self.n_heads**-0.5
        weights = weights.unsqueeze(-1) * q_scale * self.softmax_scale
        return weights

    @torch.compile(dynamic=True)
    def _apply_q_scale_and_softmax_scale(
        self, weights: torch.Tensor, q_scale: torch.Tensor
    ):
        return weights.unsqueeze(-1) * q_scale * self.softmax_scale

    @torch.compile(dynamic=True)
    def _scale_head_gates(self, weights_raw: torch.Tensor, q_scale: torch.Tensor):
        weights = weights_raw * self.n_heads**-0.5
        return weights.unsqueeze(-1) * q_scale * self.softmax_scale

    def _fused_k_weights(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        kw, _ = self.wk_weights_proj(x)
        return kw.split([self.head_dim, self.n_heads], dim=-1)

    def _aiter_fused_fp8_active(self, forward_batch: ForwardBatch) -> bool:
        if not self.use_aiter_fused_fp8_writer:
            return False
        if is_cp_active(forward_batch) or forward_batch.attn_cp_metadata is not None:
            return False
        # Layer-split needs a no-write fused mode for non-owners; fall back.
        return not hasattr(get_token_to_kv_pool(), "_is_layer_owned")

    def _aiter_fused_fp8_rope_caches(
        self, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (str(device), dtype)
        if self._fused_fp8_rope_cache_key != key:
            self._fused_fp8_cos_cache, self._fused_fp8_sin_cache = (
                prepare_aiter_rope_caches(
                    self.rotary_emb.cos_cache,
                    self.rotary_emb.sin_cache,
                    device=device,
                    dtype=dtype,
                )
            )
            self._fused_fp8_rope_cache_key = key
        return self._fused_fp8_cos_cache, self._fused_fp8_sin_cache

    def _aiter_fused_fp8_prepare_and_store(
        self,
        x: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        *,
        num_tokens: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        query, _ = self.wq_b(q_lora)
        query = query.view(-1, self.n_heads, self.head_dim)
        key, _ = self.wk(x)
        weights_raw = self._weights_proj_bf16_in_fp32_out(x)

        out_cache_loc = forward_batch.out_cache_loc
        if num_tokens is not None:
            query = query[:num_tokens]
            key = key[:num_tokens]
            weights_raw = weights_raw[:num_tokens]
            positions = positions[:num_tokens]
            out_cache_loc = out_cache_loc[:num_tokens]
        if out_cache_loc.dtype != torch.int64:
            out_cache_loc = out_cache_loc.to(torch.int64)
        if not out_cache_loc.is_contiguous():
            out_cache_loc = out_cache_loc.contiguous()

        pool = get_token_to_kv_pool()
        if hasattr(pool, "invalidate_index_buffer_for_layer"):
            pool.invalidate_index_buffer_for_layer(layer_id)
        kv_cache = (
            pool.get_index_k_with_scale_buffer(layer_id=layer_id)
            .view(-1, pool.index_page_size, self.head_dim + 4)
            .view(fp8_dtype)
        )

        q_fp8 = torch.empty_like(query, dtype=fp8_dtype)
        weights = torch.empty_like(weights_raw, dtype=torch.float32)
        cos_cache, sin_cache = self._aiter_fused_fp8_rope_caches(
            query.device, query.dtype
        )
        aiter_fused_fp8_qk_write(
            query,
            q_fp8,
            weights_raw,
            weights,
            key,
            kv_cache,
            out_cache_loc,
            self.k_norm.weight,
            self.k_norm.bias,
            positions,
            cos_cache,
            sin_cache,
            self.k_norm.variance_epsilon,
            self.block_size,
            self.scale_fmt,
            self.softmax_scale * self.n_heads**-0.5,
            preshuffle=_use_aiter_preshuffle,
            is_neox=self.is_neox_style,
            # Padded graph rows still need Q/gate; only K write is skipped.
            compute_all_q_rope=True,
        )
        return q_fp8, weights.unsqueeze(-1)

    def _maybe_rotate(self, x: torch.Tensor) -> torch.Tensor:
        # CUDA and HIP fused writers omit Hadamard; skip it on fallbacks too so
        # the index-K cache matches the fused path that decode reads back.
        if self.use_dsa_indexer_fusion or self.use_aiter_fused_fp8_writer:
            return x
        return rotate_activation(x)

    def _gfx950_fused_decode(
        self,
        x,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        metadata: Optional[BaseIndexerMetadata],
        in_graph: bool,
    ) -> Optional[torch.Tensor]:
        """Per-call half of the gate plus the four launches. Returns the (rows,
        index_topk) physical-slot tensor, or None to mean this call is not served
        here -- forward_cuda then continues into the standard path unchanged."""
        from sglang.srt.layers.attention.dsa.gfx950_fused_indexer import (
            CACHE_TOK_STRIDE,
            MAX_ROWS,
            PAGE_SIZE,
        )
        from sglang.srt.mem_cache.dsa_cache_layer_split import (
            LayerSplitDSATokenToKVPool,
        )

        if metadata is None or in_graph:
            return None
        # draft-extend-v2 rows are an extend chunk, not one query per row.
        if not (
            forward_batch.forward_mode.is_decode_or_idle()
            or forward_batch.forward_mode.is_target_verify()
        ):
            return None
        # These kernels emit physical page_size=1 slots, which is what the caller
        # wants only while the fused top-k transform is in play. When the topk is
        # forced unfused -- SGLANG_DSA_FUSE_TOPK=0, hisparse on decode, or a PD
        # seed without local-slot remap -- the attention backend transforms the
        # indexer's output itself and therefore expects logical positions, so
        # handing it slots would index the page table with slot ids and corrupt
        # the gather with no error anywhere.
        if metadata.force_unfused_topk:
            _decline_fused("the top-k transform is forced unfused")
            return None
        # CP gathers K outside the kernel, which this path writes itself.
        if forward_batch.attn_cp_metadata is not None:
            _decline_fused("context parallelism gathers K outside the kernel")
            return None
        # bf16 hidden states, or the (fp8, scale, bf16) tuple of the gfx95 fused
        # RMSNorm + quant; run() hands each GEMM the form it takes.
        x_bf16 = x[2] if isinstance(x, tuple) and len(x) == 3 else x
        if not isinstance(x_bf16, torch.Tensor) or x_bf16.dtype != torch.bfloat16:
            _decline_fused("hidden states carry no bf16 copy")
            return None
        # LoRA owns base+delta; the weights this path consumes are base only --
        # wk/weights_proj pre-merged into one bf16 tensor and wq_b taken straight
        # from the module. All three are LoRA-targetable (lora/utils.py maps
        # indexer.wq_b alongside indexer.wk and indexer.weights_proj), so an
        # adapter on any of them has to fall through to the standard path.
        if any(
            getattr(getattr(self, name, None), "set_lora", False)
            for name in ("weights_proj", "wk", "wq_b")
        ):
            _decline_fused("a LoRA adapter owns wk / weights_proj / wq_b")
            return None

        pool = get_token_to_kv_pool()
        if pool.index_page_size != PAGE_SIZE:
            _decline_fused(f"pool page_size is {pool.index_page_size}, not {PAGE_SIZE}")
            return None
        # DSA cache layer split: the standard path stores index-K per layer, and the
        # fused path addresses the same buffer directly.
        if isinstance(pool, LayerSplitDSATokenToKVPool):
            # Ordering, not ownership, is what rules this out. The read buffer is
            # materialised before state.run() writes this step's K, and for a
            # split pool materialising it *is* the owner broadcast (invalidate()
            # clears remote_layer_id, so get_broadcastable_buffer copies straight
            # away). The current token would therefore be missing from the very
            # logits that rank it. The standard path stores first and reads
            # after; matching that here means splitting run() in two, so decline
            # instead -- this combination is untested for this path anyway.
            _decline_fused("the DSA cache layer-split pool needs store-then-read")
            return None

        rows = x_bf16.shape[0]
        if not (1 <= rows <= MAX_ROWS):
            _decline_fused(f"row count is outside [1, {MAX_ROWS}]")
            return None
        # Per-token lengths; decode aliases this to the per-request tensor.
        seqlens = metadata.get_seqlens_expanded()
        page_table_64 = metadata.get_page_table_64()
        if seqlens.shape[0] != rows:
            return None
        if page_table_64 is None or page_table_64.shape[0] == 0:
            return None
        if not page_table_64.is_contiguous() or page_table_64.dtype != torch.int32:
            return None
        out_cache_loc = forward_batch.out_cache_loc
        if (
            out_cache_loc.dtype != torch.int64
            or positions.dtype != torch.int64
            or out_cache_loc.shape[0] < rows
            or positions.shape[0] < rows
            or not out_cache_loc.is_contiguous()
            or not positions.is_contiguous()
        ):
            return None

        state = self._gfx950_fused
        if not state.ensure_workspace(
            device=x_bf16.device,
            max_cols=page_table_64.shape[1] * PAGE_SIZE,
            fp8_dtype=fp8_dtype,
        ):
            return None

        # Draft rows share their request's table; broadcast into the
        # preallocated buffer, since no allocation is legal under capture.
        n_pt, blocks = page_table_64.shape
        if n_pt < rows:
            if rows % n_pt or rows * blocks > state.workspace.page_table.numel():
                return None
            dst = state.workspace.page_table[: rows * blocks].view(rows, blocks)
            dst.view(n_pt, rows // n_pt, blocks).copy_(page_table_64.unsqueeze(1))
            page_table_64 = dst
        else:
            page_table_64 = page_table_64[:rows]

        if hasattr(pool, "invalidate_index_buffer_for_layer"):
            pool.invalidate_index_buffer_for_layer(layer_id)
        # The owned/read buffer split the standard path uses.
        kv_write = pool.get_index_k_with_scale_buffer(layer_id=layer_id).view(fp8_dtype)
        kv_read = self._get_index_k_read_buffer(pool, layer_id).view(fp8_dtype)
        return state.run(
            x=x,
            q_lora=q_lora,
            positions=positions[:rows],
            out_cache_loc=out_cache_loc[:rows],
            kv_cache=kv_write.view(-1, PAGE_SIZE, CACHE_TOK_STRIDE),
            kv_cache_read=kv_read,
            seqlens_int32=seqlens,
            row_ends_int32=seqlens,
            page_table_64=page_table_64,
            rows=rows,
        )

    def _gfx950_exact_prepare(
        self,
        x,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        metadata: Optional[BaseIndexerMetadata],
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Verify/decode rows beyond the fused indexer's 48-row cap, bit-identical to the standard chain those rows
        take: the same wq_b / wk GEMM calls and k_norm, one kernel (prepare_exact.cuh) for aiter rope,
        fast_hadamard_transform on q and k, act_quant(q) and indexer_k_quant_and_cache(k) with the standard chain's
        formulas and bf16 rounding points, then the standard compiled head gate (its own weights_proj GEMM) on the
        kernel's q scale. Returns (q_fp8, head-gate weights) for the standard logits/top-k path, or None to fall back
        to the standard chain."""
        from sglang.srt.layers.attention.dsa.gfx950_fused_indexer import (
            CACHE_TOK_STRIDE,
            MAX_ROWS,
            PAGE_SIZE,
            _rope_2d,
        )
        from sglang.kernels.ops.attention.dsa.hip_gfx950.loader import (
            prepare_exact_module,
        )

        if metadata is None or self._gfx950_fused is None:
            return None
        if not (
            forward_batch.forward_mode.is_decode_or_idle()
            or forward_batch.forward_mode.is_target_verify()
        ):
            return None
        if metadata.force_unfused_topk or forward_batch.attn_cp_metadata is not None:
            return None
        if isinstance(x, tuple) and len(x) != 3:
            return None
        x_bf16 = x[2] if isinstance(x, tuple) else x
        if not isinstance(x_bf16, torch.Tensor) or x_bf16.dtype != torch.bfloat16:
            return None
        rows = x_bf16.shape[0]
        if rows <= MAX_ROWS:  # the four-kernel path owns these rows (it declined for another reason)
            return None
        from sglang.srt.mem_cache.dsa_cache_layer_split import (
            LayerSplitDSATokenToKVPool,
        )

        pool = get_token_to_kv_pool()
        if pool.index_page_size != PAGE_SIZE or isinstance(pool, LayerSplitDSATokenToKVPool):
            return None
        out_cache_loc = forward_batch.out_cache_loc
        if (
            out_cache_loc.dtype != torch.int64
            or positions.dtype != torch.int64
            or out_cache_loc.shape[0] < rows
            or positions.shape[0] < rows
        ):
            return None
        # The standard chain's own node-1 calls (_get_q_k_bf16), in its order; wq_b may have run paired with q_b.
        paired = self.__dict__.pop("paired_wq_b", None)
        if paired is not None and paired[0] is q_lora:
            query = paired[1]
        else:
            query, _ = self.wq_b(q_lora)
        key, _ = self.wk(x_bf16)
        cos2d, sin2d = _rope_2d(self.rotary_emb, self.rope_head_dim)
        if _GFX950_EXACT_PREPARE_FUSED and self._exact_prepare_fusable(key):
            return self._gfx950_exact_prepare_fused(
                x=x, query=query, key=key, rows=rows, positions=positions, out_cache_loc=out_cache_loc, pool=pool,
                layer_id=layer_id, cos2d=cos2d, sin2d=sin2d,
            )
        key = self.k_norm(key)
        q_fp8 = torch.empty((rows, self.n_heads, self.head_dim), dtype=fp8_dtype, device=x_bf16.device)
        # [rows, heads, 1] fp32, as act_quant returns it for the [rows, heads, 128] query
        q_scale = torch.empty((rows, self.n_heads, 1), dtype=torch.float32, device=x_bf16.device)
        if hasattr(pool, "invalidate_index_buffer_for_layer"):
            pool.invalidate_index_buffer_for_layer(layer_id)
        kv_write = pool.get_index_k_with_scale_buffer(layer_id=layer_id).view(fp8_dtype)
        prepare_exact_module().indexer_prepare_exact(
            query[:rows].view(rows, self.n_heads, self.head_dim),
            q_fp8,
            q_scale,
            key[:rows],
            kv_write.view(-1, PAGE_SIZE, CACHE_TOK_STRIDE),
            out_cache_loc[:rows].contiguous(),
            positions[:rows].contiguous(),
            cos2d,
            sin2d,
            float(self.head_dim) ** -0.5,
        )
        # The standard chain's head gate, unchanged (x as the standard path hands it over).
        return q_fp8, self._get_logits_head_gate(x, q_scale)

    def _exact_prepare_fusable(self, key: torch.Tensor) -> bool:
        """The fused kernel replays aiter's bf16 N = 128 ck LayerNorm instance and the HIP head gate (bf16 weights_proj
        output, fp32 gate); anything else keeps the unfused chain."""
        from sglang.srt.layers.layernorm import LayerNorm, _has_aiter_layer_norm

        norm = self.k_norm
        return (
            _is_hip
            and _has_aiter_layer_norm
            and isinstance(norm, LayerNorm)
            and norm.elementwise_affine
            and norm.use_bias
            and norm.hidden_size == 128
            and norm.weight.dtype == torch.bfloat16
            and norm.bias.dtype == torch.bfloat16
            and key.dtype == torch.bfloat16
            and key.dim() == 2
            and key.stride(1) == 1
            and not self.use_dsa_indexer_fusion
        )

    def _gfx950_exact_prepare_fused(
        self, *, x, query, key, rows, positions, out_cache_loc, pool, layer_id, cos2d, sin2d
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """_gfx950_exact_prepare with k_norm and the head gate folded into the prepare kernel (same GEMM calls)."""
        from sglang.kernels.ops.attention.dsa.hip_gfx950.loader import (
            prepare_exact_fused_module,
        )
        from sglang.srt.layers.attention.dsa.gfx950_fused_indexer import (
            CACHE_TOK_STRIDE,
            PAGE_SIZE,
        )

        weights_raw = self._weights_proj_bf16_in_fp32_out(x)
        if hasattr(pool, "invalidate_index_buffer_for_layer"):
            pool.invalidate_index_buffer_for_layer(layer_id)
        kv_write = pool.get_index_k_with_scale_buffer(layer_id=layer_id).view(fp8_dtype)
        kv3 = kv_write.view(-1, PAGE_SIZE, CACHE_TOK_STRIDE)
        slots = out_cache_loc[:rows].contiguous()
        pos = positions[:rows].contiguous()
        check = _GFX950_EXACT_PREPARE_FUSED_CHECK[0] > 0 and not torch.cuda.is_current_stream_capturing()
        if check:
            ref = self._exact_prepare_fused_reference(
                x=x, query=query, key=key, weights_raw=weights_raw, rows=rows, slots=slots, pos=pos, kv3=kv3,
                cos2d=cos2d, sin2d=sin2d,
            )
        dev = query.device
        q_fp8 = torch.empty((rows, self.n_heads, self.head_dim), dtype=fp8_dtype, device=dev)
        q_scale = torch.empty((rows, self.n_heads, 1), dtype=torch.float32, device=dev)
        weights = torch.empty((rows, self.n_heads, 1), dtype=torch.float32, device=dev)
        prepare_exact_fused_module().indexer_prepare_exact_fused(
            query[:rows].view(rows, self.n_heads, self.head_dim),
            q_fp8,
            q_scale,
            key[:rows],
            kv3,
            slots,
            pos,
            cos2d,
            sin2d,
            self.k_norm.weight,
            self.k_norm.bias,
            float(self.k_norm.variance_epsilon),
            weights_raw[:rows],
            weights,
            float(self.n_heads**-0.5),
            float(self.softmax_scale),
            float(self.head_dim) ** -0.5,
        )
        if check:
            self._exact_prepare_fused_compare(ref=ref, q_fp8=q_fp8, q_scale=q_scale, weights=weights, kv3=kv3, rows=rows)
        return q_fp8, weights

    def _exact_prepare_fused_reference(self, *, x, query, key, weights_raw, rows, slots, pos, kv3, cos2d, sin2d):
        """The unfused chain (k_norm, prepare_exact, compiled head gate) into scratch outputs; snapshots the index-K
        pages it writes (the fused kernel then rewrites the same slots). wk and weights_proj run FlyDSL split-K GEMMs
        whose bf16 atomics make them differ from call to call, so the reference reuses the fused path's GEMM outputs:
        the head gate is the compiled _scale_head_gates (the same pointwise tail as _get_logits_head_gate)."""
        from sglang.kernels.ops.attention.dsa.hip_gfx950.loader import (
            prepare_exact_module,
        )

        dev = query.device
        q_fp8 = torch.empty((rows, self.n_heads, self.head_dim), dtype=fp8_dtype, device=dev)
        q_scale = torch.empty((rows, self.n_heads, 1), dtype=torch.float32, device=dev)
        prepare_exact_module().indexer_prepare_exact(
            query[:rows].view(rows, self.n_heads, self.head_dim), q_fp8, q_scale, self.k_norm(key)[:rows], kv3,
            slots, pos, cos2d, sin2d, float(self.head_dim) ** -0.5,
        )
        weights = self._scale_head_gates(weights_raw[:rows], q_scale)
        rerun = self._weights_proj_bf16_in_fp32_out(x)
        gemm_rerun_diff = int((rerun.view(torch.int16) != weights_raw.view(torch.int16)).sum())
        pages = torch.unique(slots[slots >= 0] // kv3.shape[1])
        return q_fp8, q_scale, weights, pages, kv3[pages].view(torch.uint8).clone(), gemm_rerun_diff

    def _exact_prepare_fused_compare(self, *, ref, q_fp8, q_scale, weights, kv3, rows) -> None:
        _GFX950_EXACT_PREPARE_FUSED_CHECK[0] -= 1
        r_q, r_qs, r_w, pages, r_kv, gemm_rerun_diff = ref
        st = _prepare_fused_check_stats
        st["calls"] += 1
        st["rows"] += rows
        d = (
            int((r_q.view(torch.uint8) != q_fp8.view(torch.uint8)).sum()),
            int((r_qs.view(torch.int32) != q_scale.view(torch.int32)).sum()),
            int((r_w.reshape(rows, -1).view(torch.int32) != weights.reshape(rows, -1).view(torch.int32)).sum()),
            int((r_kv != kv3[pages].view(torch.uint8)).sum()),
        )
        for k, v in zip(("q", "q_scale", "weights", "kv"), d):
            st[k] += v
        st["gemm_rerun"] += gemm_rerun_diff
        if any(d) or st["calls"] % 500 == 0 or _GFX950_EXACT_PREPARE_FUSED_CHECK[0] == 0:
            logger.info(
                f"DSA fused exact prepare check: rows {rows} differing q_fp8 {d[0]} q_scale {d[1]} weights {d[2]} "
                f"kv bytes {d[3]}; totals calls {st['calls']} rows {st['rows']} q_fp8 {st['q']} q_scale "
                f"{st['q_scale']} weights {st['weights']} kv bytes {st['kv']} (weights_proj GEMM rerun differing "
                f"elements {st['gemm_rerun']}: the split-K GEMM's own call-to-call nondeterminism, informational)"
            )

    def _should_skip_logits_computation(self, forward_batch: ForwardBatch) -> bool:
        # topk_transform selects every valid page slot when kv_len <= index_topk;
        # logits are unnecessary in that case.
        fb = forward_batch

        # Prefill/extend.
        if fb.forward_mode.is_extend_without_speculative():
            if fb.seq_lens_cpu is None or fb.seq_lens_cpu.numel() == 0:
                return False
            return int(fb.seq_lens_cpu.max().item()) <= self.index_topk

        # Decode/idle.
        if fb.forward_mode.is_decode_or_idle():
            if get_is_capture_mode():
                # Graph replay freezes this branch; use the capture variant,
                # not capture-time sequence lengths.
                from sglang.srt.model_executor.runner_utils.capture_mode import (
                    get_capture_attention_variant,
                )

                # No variant means the full indexer path for any context length.
                return get_capture_attention_variant() == DSA_DENSE
            # Eager k-only decode skip is validated on ROCm only.
            if not _is_hip:
                return False
            if fb.seq_lens_cpu is not None and fb.seq_lens_cpu.numel() > 0:
                max_kv_len = int(fb.seq_lens_cpu.max().item())
            elif fb.seq_lens is not None and fb.seq_lens.numel() > 0:
                max_kv_len = int(fb.seq_lens.max().item())
            else:
                return False
            return max_kv_len <= self.index_topk

        return False

    def _get_q_k_bf16(
        self,
        q_lora: torch.Tensor,
        x: torch.Tensor,
        positions: torch.Tensor,
        enable_dual_stream: bool,
        forward_batch: ForwardBatch,
    ):
        # fused_rms_fp8_group_quant with output_unquantized_inp1=True produces a
        # (fp8, scale, bf16) 3-tuple; extract the bf16 for the unquantized wk layer.
        if isinstance(x, tuple):
            if len(x) >= 3:
                x = x[2]
            else:
                raise ValueError(
                    f"_get_q_k_bf16 received a {len(x)}-tuple; expected a plain tensor "
                    "or a 3-tuple (fp8, scale, bf16) from fused_rms_fp8_group_quant."
                )
        weights_raw = None
        if enable_dual_stream:
            current_stream = torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)

            with deep_gemm_wrapper.configure_deep_gemm_num_sms(
                self.half_device_sm_count
            ):
                query, _ = self.wq_b(q_lora)
                query = rearrange(query, "l (h d) -> l h d", d=self.head_dim)
                q_rope, _ = torch.split(
                    query,
                    [self.rope_head_dim, self.head_dim - self.rope_head_dim],
                    dim=-1,
                )
            with torch.cuda.stream(self.alt_stream):
                if self.use_dsa_indexer_fusion:
                    key, weights_raw = self._fused_k_weights(x)
                else:
                    key, _ = self.wk(x)
                key = self.k_norm(key)

                k_rope, _ = torch.split(
                    key,
                    [self.rope_head_dim, self.head_dim - self.rope_head_dim],
                    dim=-1,
                )

            current_stream.wait_stream(self.alt_stream)
        else:
            query, _ = self.wq_b(q_lora)
            query = rearrange(query, "l (h d) -> l h d", d=self.head_dim)
            q_rope, _ = torch.split(
                query, [self.rope_head_dim, self.head_dim - self.rope_head_dim], dim=-1
            )
            if self.use_dsa_indexer_fusion:
                key, weights_raw = self._fused_k_weights(x)
            else:
                key, _ = self.wk(x)
            key = self.k_norm(key)
            k_rope, _ = torch.split(
                key, [self.rope_head_dim, self.head_dim - self.rope_head_dim], dim=-1
            )

        q_rope, k_rope = self.rotary_emb(positions, q_rope, k_rope)

        self._update_rope_guarded(query[..., : self.rope_head_dim], q_rope)
        self._update_rope_guarded(key[..., : self.rope_head_dim], k_rope)

        if enable_dual_stream:
            current_stream = torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)
            query = self._maybe_rotate(query)

            with torch.cuda.stream(self.alt_stream):
                key = self._maybe_rotate(key)
            current_stream.wait_stream(self.alt_stream)
        elif self.alt_stream is not None and is_cp_active(forward_batch):
            key = self._maybe_rotate(key)
            current_stream = torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)
            query = self._maybe_rotate(query)

            # Gather the full key on alt_stream so the CP all-gather overlaps
            # with the query rotate above on the current stream.
            with torch.cuda.stream(self.alt_stream):
                key = get_cp_strategy().materialize_full_indexer_k_cache(
                    key, forward_batch
                )
            current_stream.wait_stream(self.alt_stream)
            return query, key, weights_raw
        else:
            query = self._maybe_rotate(query)
            key = self._maybe_rotate(key)

        # allgather+rerrange
        if is_cp_active(forward_batch):
            key = get_cp_strategy().materialize_full_indexer_k_cache(key, forward_batch)
        return query, key, weights_raw

    def _get_k_bf16(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        *,
        apply_hadamard: bool = True,
    ):
        # fused_rms_fp8_group_quant with output_unquantized_inp1=True produces a
        # (fp8, scale, bf16) 3-tuple; extract the bf16 for the unquantized wk layer.
        if isinstance(x, tuple):
            if len(x) >= 3:
                x = x[2]
            else:
                raise ValueError(
                    f"_get_k_bf16 received a {len(x)}-tuple; expected a plain tensor "
                    "or a 3-tuple (fp8, scale, bf16) from fused_rms_fp8_group_quant."
                )
        # Non-fusion path only; self.wk does not exist when fusion is on.
        key, _ = self.wk(x)
        key = self.k_norm(key)
        k_rope, _ = torch.split(
            key, [self.rope_head_dim, self.head_dim - self.rope_head_dim], dim=-1
        )

        # Rotary may update both inputs in place, so the K-only path must not
        # alias its dummy query with the key.
        if _is_cuda or _is_hip or _is_xpu:
            dummy_q_rope = torch.empty_like(k_rope)
        else:
            dummy_q_rope = k_rope
        _, k_rope = self.rotary_emb(positions, dummy_q_rope, k_rope)
        self._update_rope_guarded(key[..., : self.rope_head_dim], k_rope)
        if apply_hadamard:
            key = rotate_activation(key)

        return key

    def _fused_k_prepare_and_store(
        self,
        key_raw: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        act_quant,
        out_cache_loc: Optional[torch.Tensor] = None,
    ) -> None:
        if out_cache_loc is None:
            out_cache_loc = forward_batch.out_cache_loc
        pool = get_token_to_kv_pool()
        page_size = pool.index_page_size
        if hasattr(pool, "invalidate_index_buffer_for_layer"):
            pool.invalidate_index_buffer_for_layer(layer_id)
        if hasattr(pool, "_is_layer_owned") and not pool._is_layer_owned(layer_id):
            return
        if (
            not _is_fp8_fnuz
            and out_cache_loc is not None
            and can_use_dsa_fused_store(torch.bfloat16, out_cache_loc.dtype, page_size)
        ):
            fused_k_indexer_norm_rope_store(
                key_raw,
                pool.get_index_k_with_scale_buffer(layer_id=layer_id),
                out_cache_loc,
                self.k_norm.weight,
                self.k_norm.bias,
                self.k_norm.variance_epsilon,
                self._indexer_cos_sin_cache,
                positions,
                page_size,
            )
            return

        # Fallback: separate K kernel + store kernel.
        key = fused_k_indexer_norm_rope(
            key_raw,
            self.k_norm.weight,
            self.k_norm.bias,
            self.k_norm.variance_epsilon,
            self._indexer_cos_sin_cache,
            positions,
        )
        self._store_index_k_cache(
            forward_batch=forward_batch,
            layer_id=layer_id,
            key=key,
            act_quant=act_quant,
            out_cache_loc=out_cache_loc,
        )

    def _fused_q_prepare_and_store(
        self,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        act_quant,
        *,
        num_tokens: Optional[int] = None,
        enable_dual_stream: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # num_tokens (graph split-op contract) slices q/k/positions/out_cache_loc
        # to the unpadded count; the returned q_fp8/weights are sliced to match.
        q_scale_gate = self.softmax_scale * self.n_heads**-0.5
        out_cache_loc = forward_batch.out_cache_loc
        if num_tokens is not None:
            positions = positions[:num_tokens]
            out_cache_loc = out_cache_loc[:num_tokens]

        if self.alt_stream is None or not enable_dual_stream:
            kw, _ = self.wk_weights_proj(x)
            key, weights_raw = kw.split([self.head_dim, self.n_heads], dim=-1)
            if num_tokens is not None:
                key = key[:num_tokens]
                weights_raw = weights_raw[:num_tokens]
            self._fused_k_prepare_and_store(
                key,
                positions,
                forward_batch,
                layer_id,
                act_quant,
                out_cache_loc=out_cache_loc,
            )
            q = self.wq_b(q_lora)[0].view(-1, self.n_heads, self.head_dim)
            if num_tokens is not None:
                q = q[:num_tokens]
            return fused_q_indexer_rope_first_quant(
                q.contiguous(),
                weights_raw,
                q_scale_gate,
                self._indexer_cos_sin_cache,
                positions,
            )

        # Two overlap stages: wq_b GEMM (alt) || wk_weights_proj GEMM (current),
        # then fused Q kernel (current) || fused K kernel + cache store (alt).
        # wait_stream calls are ordered by issue position so each side waits only
        # on the GEMMs it consumes, not on the other side's fused kernel.
        current_stream = torch.cuda.current_stream()
        self.alt_stream.wait_stream(current_stream)
        with torch.cuda.stream(self.alt_stream):
            q = self.wq_b(q_lora)[0].view(-1, self.n_heads, self.head_dim)
            if num_tokens is not None:
                q = q[:num_tokens]

        kw, _ = self.wk_weights_proj(x)
        key, weights_raw = kw.split([self.head_dim, self.n_heads], dim=-1)
        if num_tokens is not None:
            key = key[:num_tokens]
            weights_raw = weights_raw[:num_tokens]

        current_stream.wait_stream(self.alt_stream)
        self.alt_stream.wait_stream(current_stream)
        q_fp8, weights = fused_q_indexer_rope_first_quant(
            q.contiguous(),
            weights_raw,
            q_scale_gate,
            self._indexer_cos_sin_cache,
            positions,
        )
        with torch.cuda.stream(self.alt_stream):
            self._fused_k_prepare_and_store(
                key,
                positions,
                forward_batch,
                layer_id,
                act_quant,
                out_cache_loc=out_cache_loc,
            )

        current_stream.wait_stream(self.alt_stream)
        return q_fp8, weights

    @staticmethod
    def _update_rope_guarded(dst: torch.Tensor, src: torch.Tensor) -> None:
        # On AMD with in-place RoPE kernels, self-aliasing can occur;
        # skip write-back when src/dst tensors point to a single memory.
        # data_ptr() is not comparable inside torch.compile, so skip the guard there.
        if not torch.compiler.is_compiling() and src.data_ptr() == dst.data_ptr():
            return
        dst.copy_(src)

    @staticmethod
    def _get_index_k_read_buffer(pool, layer_id: int) -> torch.Tensor:
        # Read path: prefer the owner-broadcast scratch buffer under DSA cache
        # layer split; fall back to the owned buffer for plain pools. Stores go
        # through get_index_k_with_scale_buffer() (owned buffer) instead.
        if hasattr(pool, "get_broadcastable_index_k_with_scale_buffer"):
            return pool.get_broadcastable_index_k_with_scale_buffer(layer_id)
        return pool.get_index_k_with_scale_buffer(layer_id=layer_id)

    @staticmethod
    def _pad_heads_for_deep_gemm(q_fp8, weights):
        """Pad q and weights to 32 heads when num_heads < 32,
        so that block_q = 128/num_heads doesn't exceed seq_len_alignment(4)."""
        num_heads = q_fp8.shape[1]
        if num_heads >= 32:
            return q_fp8, weights, num_heads
        target_heads = 32
        q_fp8 = torch.nn.functional.pad(q_fp8, (0, 0, 0, target_heads - num_heads))
        weights = torch.nn.functional.pad(weights, (0, target_heads - num_heads))
        return q_fp8, weights, num_heads

    def _mask_init_and_local_tokens(
        self,
        logits: torch.Tensor,
        lengths: torch.Tensor,
        row_starts: Optional[torch.Tensor] = None,
    ):
        if self.num_init_tokens == 0 and self.num_local_tokens == 0:
            return logits
        if row_starts is None:
            row_starts = lengths.new_zeros(lengths.shape[0])
        num_init_tokens = self.num_init_tokens
        num_local_tokens = self.num_local_tokens
        if num_init_tokens > 0:
            init_idxs = (
                torch.arange(
                    num_init_tokens, dtype=lengths.dtype, device=lengths.device
                )[None, :]
                + row_starts[:, None]
            )
            init_idxs.clamp_max_(logits.shape[-1] - 1)
            logits.scatter_(dim=1, index=init_idxs, value=float("inf"))
        if num_local_tokens > 0:
            local_idxs = (
                lengths[:, None]
                - 1
                + row_starts[:, None]
                - torch.arange(
                    num_local_tokens, dtype=lengths.dtype, device=lengths.device
                )[None, :]
            )
            local_idxs.clamp_min_(0)
            logits.scatter_(dim=1, index=local_idxs, value=float("inf"))
        return logits

    def _get_topk_paged(
        self,
        forward_batch: ForwardBatch,
        layer_id: int,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        metadata: BaseIndexerMetadata,
    ) -> torch.Tensor:
        if TYPE_CHECKING:
            assert isinstance(get_token_to_kv_pool(), DSATokenToKVPool)

        page_size = get_token_to_kv_pool().index_page_size
        # NOTE(dark): blocksize = 64 is hardcoded in deep_gemm
        if _is_hip:
            if _use_aiter_preshuffle:
                assert page_size % 16 == 0, (
                    f"HIP preshuffle requires page_size to be a multiple of 16, got {page_size}"
                )
            else:
                assert page_size == 1, (
                    f"HIP legacy DSA path requires page_size == 1, got {page_size}"
                )
        elif _is_xpu:
            assert page_size in (
                64,
                128,
            ), f"XPU DSA only supports page_size 64 or 128, got {page_size}"
        else:
            assert page_size == 64, "only support page size 64"
        # NOTE(dark): this support extend/decode/decode+graph
        if _is_hip and not _use_aiter_preshuffle:
            block_tables = metadata.get_page_table_1()
        else:
            block_tables = metadata.get_page_table_64()

        max_seq_len = block_tables.shape[1] * page_size
        kv_cache_fp8 = self._get_index_k_read_buffer(get_token_to_kv_pool(), layer_id)

        blocksize = page_size
        if (
            forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        ):
            seqlens_32 = metadata.get_seqlens_expanded()
        else:
            seqlens_32 = metadata.get_seqlens_int32()
        # Reuse pre-computed schedule metadata if available (from init_forward_metadata),
        # otherwise fall back to computing it here.
        schedule_metadata = getattr(metadata, "paged_mqa_schedule_metadata", None)
        assert len(q_fp8.shape) == 3
        # attn_tp_size > 1 or MAX_LEN padding mode can leave padding in the
        # hidden states; q_offset is the real (unpadded) q length.
        q_offset = sum(metadata.get_dsa_extend_len_cpu())

        B = metadata.get_seqlens_int32().shape[0]
        next_n = q_offset // B if B > 0 else 0
        use_cute_dsl = (
            self.paged_mqa_logits_backend.is_cutedsl()
            and not forward_batch.forward_mode.is_draft_extend_v2()
        )
        dsl_expand_factor, dsl_atom = 1, 1
        if (
            use_cute_dsl
            and forward_batch.forward_mode.is_target_verify()
            and next_n >= 2
        ):
            assert pick_dsl_expand is not None, "CuTe DSL paged MQA is CUDA-only."
            dsl_expand_factor, dsl_atom = pick_dsl_expand(
                next_n,
                batch_size=B,
                max_ctx=max_seq_len,
                num_sms=self.sm_count,
                kernel_atoms=(1, 2, 3, 4),
                num_heads=self.n_heads,
            )
        ctx_2d = getattr(metadata, "paged_mqa_ctx_lens_2d", None)
        use_dg_native = (
            not use_cute_dsl
            and _is_cuda
            and forward_batch.forward_mode.is_target_verify()
            and next_n >= 2
            and ctx_2d is not None
            and ctx_2d.shape == (B, next_n)
        )

        if use_dg_native:
            seqlens_32_2d = ctx_2d
        elif ctx_2d is not None:
            if ctx_2d.size(1) == 1:
                seqlens_32_2d = ctx_2d
            else:
                seqlens_32_2d = ctx_2d.reshape(-1).contiguous().view(-1, 1)
        elif seqlens_32.dim() == 2:
            if seqlens_32.size(1) == 1:
                seqlens_32_2d = seqlens_32.contiguous()
            else:
                seqlens_32_2d = seqlens_32.reshape(-1).contiguous().view(-1, 1)
        else:
            seqlens_32_2d = seqlens_32.contiguous().view(-1, 1)
        if _is_cuda:
            if schedule_metadata is None:
                schedule_metadata = resolve_paged_mqa_logits_metadata_fn()(
                    seqlens_32_2d, blocksize, self.sm_count
                )

        assert len(kv_cache_fp8.shape) == 2
        block_kv = page_size
        num_heads_kv = 1
        head_dim_with_sf = 132
        kv_cache_fp8 = kv_cache_fp8.view(
            kv_cache_fp8.shape[0], block_kv, num_heads_kv, head_dim_with_sf
        )
        assert len(weights.shape) == 3
        weights = weights.squeeze(2)

        narrow_sel = narrow_draft_extend_select(forward_batch)
        if narrow_sel is not None:
            return self._get_topk_narrow_rows(
                q_fp8=q_fp8.view(torch.uint8).index_select(0, narrow_sel).view(q_fp8.dtype),
                kv_cache_fp8=kv_cache_fp8,
                weights=weights.index_select(0, narrow_sel),
                seqlens_rows=seqlens_32.reshape(-1).index_select(0, narrow_sel),
                block_tables=block_tables.index_select(0, narrow_sel),
                max_seq_len=max_seq_len,
                block_kv=block_kv,
                metadata=metadata,
            )

        # SM100 DeepGEMM paged MQA requires batch_size <= num_sms; chunk larger batches.
        def _chunked_fp8_paged_mqa_logits(
            q: torch.Tensor,
            kv_cache: torch.Tensor,
            w: torch.Tensor,
            context_lens: torch.Tensor,
            block_table: torch.Tensor,
            mqa_schedule_metadata: torch.Tensor,
            max_len: int,
            clean_logits: bool = False,
        ) -> torch.Tensor:
            batch_size, chunk_next_n = q.shape[:2]
            if batch_size == 0:
                return torch.empty((0, max_len), dtype=torch.float32, device=q.device)
            if batch_size <= self.sm_count:
                return resolve_fp8_paged_mqa_logits_fn()(
                    q,
                    kv_cache,
                    w,
                    context_lens,
                    block_table,
                    mqa_schedule_metadata,
                    max_len,
                    clean_logits=clean_logits,
                )
            logits_chunks = []
            for start in range(0, batch_size, self.sm_count):
                end = min(start + self.sm_count, batch_size)
                chunk_context_lens = context_lens[start:end]
                chunk_schedule_metadata = resolve_paged_mqa_logits_metadata_fn()(
                    chunk_context_lens, blocksize, self.sm_count
                )
                logits_chunks.append(
                    resolve_fp8_paged_mqa_logits_fn()(
                        q[start:end],
                        kv_cache,
                        w[start * chunk_next_n : end * chunk_next_n],
                        chunk_context_lens,
                        block_table[start:end],
                        chunk_schedule_metadata,
                        max_len,
                        clean_logits=clean_logits,
                    )
                )
            return torch.cat(logits_chunks, dim=0)

        reuse_rows = (
            _dsa_reuse_logits
            and self.paged_mqa_logits_backend.is_aiter()
            and forward_batch.forward_mode.is_target_verify()
            and next_n >= 2
            and block_kv == 64
            and B > 0
            and q_fp8.shape[0] == B * next_n
            and block_tables.shape[0] == B * next_n
            and seqlens_32.numel() == B * next_n
        )
        if (
            reuse_rows
            and _VERIFY_SPLIT
            and B >= _VERIFY_SPLIT_MIN_BS
            and get_parallel().attn_tp_group.world_size > 1
            and isinstance(metadata, DSAIndexerMetadata)
            and metadata.topk_backend.should_use_topk_v2()
            and envs.SGLANG_DSA_FUSE_TOPK.get()
            and not metadata.force_unfused_topk
            and metadata.topk_transform_method == TopkTransformMethod.PAGED
            and self.index_topk <= 2048
        ):
            return self._get_topk_verify_request_split(
                q_fp8=q_fp8,
                kv_cache_fp8=kv_cache_fp8,
                weights=weights,
                seqlens_32=seqlens_32,
                block_tables=block_tables,
                max_seq_len=max_seq_len,
                next_n=next_n,
                B=B,
                metadata=metadata,
            )
        if reuse_rows:
            from sglang.kernels.ops.attention.dsa.gfx950_reuse_paged_mqa_logits import (
                reuse_paged_mqa_logits,
            )

            # rows are request-major with the request's next_n draft tokens consecutive (repeat_interleave'd page
            # table, seqlens_expand); the last row of each request carries the full context length
            logits = reuse_paged_mqa_logits(
                q_fp8,
                kv_cache_fp8,
                weights,
                seqlens_32.reshape(B, next_n)[:, -1].contiguous(),
                block_tables[::next_n].contiguous(),
                max_seq_len,
                next_n,
            )
            if _dsa_reuse_logits_check and not torch.cuda.is_current_stream_capturing():
                ref = aiter_paged_mqa_logits(
                    q_fp8,
                    kv_cache_fp8,
                    weights,
                    seqlens_32,
                    block_tables,
                    max_seq_len,
                    preshuffle=_use_aiter_preshuffle,
                    kv_block_size=block_kv,
                )
                lens = seqlens_32.reshape(-1).long()
                cols = torch.arange(logits.shape[1], device=logits.device)
                valid = cols[None, :] < lens[:, None]
                diff = torch.where(valid, (logits - ref).abs(), torch.zeros_like(logits)).max().item()
                st = _dsa_reuse_check_stats
                st["calls"] += 1
                st["mismatch_calls"] += int(diff > 0)
                st["max_abs"] = max(st["max_abs"], diff)
                if st["calls"] % 200 == 0 or diff > 0:
                    logger.info(
                        "DSA reuse logits check: calls %d, calls with a difference %d, max |diff| %.3g "
                        "(this call: bs %d next_n %d max_len %d diff %.3g)",
                        st["calls"], st["mismatch_calls"], st["max_abs"], B, next_n, max_seq_len, diff,
                    )
        elif (
            self.paged_mqa_logits_backend.is_aiter()
            and _DRAFT_SPLIT
            and not forward_batch.forward_mode.is_target_verify()
            and q_fp8.shape[0] >= _DRAFT_SPLIT_MIN_ROWS
            and get_parallel().attn_tp_group.world_size > 1
            and isinstance(metadata, DSAIndexerMetadata)
            and metadata.topk_backend.should_use_topk_v2()
            and envs.SGLANG_DSA_FUSE_TOPK.get()
            and not metadata.force_unfused_topk
            and metadata.topk_transform_method == TopkTransformMethod.PAGED
            and self.index_topk <= 2048
            and block_tables.shape[0] == q_fp8.shape[0]
            and seqlens_32.numel() == q_fp8.shape[0]
        ):
            return self._get_topk_rows_split_aiter(
                q_fp8=q_fp8,
                kv_cache_fp8=kv_cache_fp8,
                weights=weights,
                seqlens_rows=seqlens_32.reshape(-1),
                block_tables=block_tables,
                max_seq_len=max_seq_len,
                block_kv=block_kv,
                metadata=metadata,
            )
        elif self.paged_mqa_logits_backend.is_aiter():
            logits = aiter_paged_mqa_logits(
                q_fp8,
                kv_cache_fp8,
                weights,
                seqlens_32,
                block_tables,
                max_seq_len,
                preshuffle=_use_aiter_preshuffle,
                kv_block_size=block_kv,
            )
        elif _is_xpu:
            logits = sgl_fp8_paged_mqa_logits(
                q_fp8[:q_offset],
                kv_cache_fp8,
                weights[:q_offset],
                seqlens_32_2d,
                block_tables,
                None,
                max_seq_len,
                clean_logits=False,
            )
        elif use_cute_dsl:
            logits = cutedsl_paged_mqa_logits(
                q_fp8,
                kv_cache_fp8,
                weights,
                metadata.get_seqlens_int32(),
                block_tables,
                schedule_metadata,
                max_seq_len,
                q_offset=q_offset,
                B=B,
                next_n=next_n,
                is_target_verify=forward_batch.forward_mode.is_target_verify(),
                dsl_expand_factor=dsl_expand_factor,
                dsl_atom=dsl_atom,
                blocksize=blocksize,
                sm_count=self.sm_count,
                get_paged_mqa_logits_metadata_fn=resolve_paged_mqa_logits_metadata_fn(),
            )
        elif use_dg_native:
            logits = deepgemm_paged_mqa_logits_native(
                _chunked_fp8_paged_mqa_logits,
                q_fp8,
                kv_cache_fp8,
                weights,
                seqlens_32_2d,
                block_tables,
                schedule_metadata,
                max_seq_len,
                q_offset=q_offset,
                B=B,
                next_n=next_n,
            )
        else:
            logits = deepgemm_paged_mqa_logits_split(
                _chunked_fp8_paged_mqa_logits,
                q_fp8,
                kv_cache_fp8,
                weights,
                seqlens_32_2d,
                block_tables,
                schedule_metadata,
                max_seq_len,
                q_offset=q_offset,
            )

        # NOTE(dark): logits should be cleaned in topk_transform
        self._mask_init_and_local_tokens(logits, seqlens_32)
        topk_result = metadata.topk_transform(logits, self.index_topk)
        # Restore possible padding exist in the hidden states.
        if not _is_hip and q_offset < q_fp8.shape[0]:
            pad_len = q_fp8.shape[0] - q_offset
            padding = torch.full(
                (pad_len, topk_result.shape[1]),
                -1,
                dtype=topk_result.dtype,
                device=topk_result.device,
            )
            topk_result = torch.cat([topk_result, padding], dim=0)
        return topk_result

    def _verify_rows_topk(
        self,
        *,
        q_fp8: torch.Tensor,
        kv_cache_fp8: torch.Tensor,
        weights: torch.Tensor,
        seqlens_rows: torch.Tensor,
        page_table_rows: torch.Tensor,
        max_seq_len: int,
        next_n: int,
        page_size: int,
        out: torch.Tensor,
        seqlens_last: Optional[torch.Tensor] = None,
        page_table_req: Optional[torch.Tensor] = None,
        plan: Optional[torch.Tensor] = None,
    ) -> None:
        """K-reuse logits + top-k v2 for whole requests' verify rows (request-major, next_n consecutive rows)."""
        from sglang.kernels.ops.attention.dsa.gfx950_reuse_paged_mqa_logits import (
            reuse_paged_mqa_logits,
        )
        from sglang.kernels.ops.attention.dsv4.topk import (
            plan_topk_v2,
            topk_transform_paged_v2,
        )

        n_req = seqlens_rows.shape[0] // next_n
        if seqlens_last is None:
            seqlens_last = seqlens_rows.reshape(n_req, next_n)[:, -1].contiguous()
            page_table_req = page_table_rows[::next_n].contiguous()
            plan = plan_topk_v2(seqlens_rows)
        logits = reuse_paged_mqa_logits(
            q_fp8,
            kv_cache_fp8,
            weights,
            seqlens_last,
            page_table_req,
            max_seq_len,
            next_n,
        )
        self._mask_init_and_local_tokens(logits, seqlens_rows)
        topk_transform_paged_v2(logits, seqlens_rows, page_table_rows, out, page_size, plan)

    def _hoisted_verify_split_prep(self, *, seqlens_rows, block_tables, rows, begin, stop, c, next_n, metadata):
        from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2

        st = _verify_split_prep
        if st["first_layer"] is None or self.layer_id < st["first_layer"]:
            st["first_layer"] = self.layer_id
        key = (
            metadata.attn_metadata, begin, stop, c, next_n, seqlens_rows.data_ptr(), block_tables.data_ptr(),
            tuple(block_tables.shape), self.index_topk,
        )
        if self.layer_id != st["first_layer"] and st["key"] is not None and all(
            x is y if i == 0 else x == y for i, (x, y) in enumerate(zip(st["key"], key))
        ):
            return st["val"]
        local = torch.empty((c * next_n, self.index_topk), device=seqlens_rows.device, dtype=torch.int32)
        n_rows = (stop - begin) * next_n
        if n_rows < local.shape[0]:
            local[n_rows:].fill_(-1)
        seqlens_last = page_table_req = plan = None
        if stop > begin:
            seq_rows = seqlens_rows[rows]
            seqlens_last = seq_rows.reshape(stop - begin, next_n)[:, -1].contiguous()
            page_table_req = block_tables[rows][::next_n].contiguous()
            plan = plan_topk_v2(seq_rows)
        st["key"] = key
        st["val"] = (local, seqlens_last, page_table_req, plan)
        return st["val"]

    def _get_topk_verify_request_split(
        self,
        *,
        q_fp8: torch.Tensor,
        kv_cache_fp8: torch.Tensor,
        weights: torch.Tensor,
        seqlens_32: torch.Tensor,
        block_tables: torch.Tensor,
        max_seq_len: int,
        next_n: int,
        B: int,
        metadata: DSAIndexerMetadata,
    ) -> torch.Tensor:
        """Target verify: score requests [rank * c, (rank + 1) * c) on each attention-TP rank, then all-gather the top-k.

        c = ceil(B / tp) depends only on B, so every rank joins the collective with the same buffer size; a short last
        block is padded with -1 rows that the gather's [:B * next_n] slice drops.
        """
        group = get_parallel().attn_tp_group
        world, rank = group.world_size, group.rank_in_group
        c = -(-B // world)
        begin, stop = min(rank * c, B), min((rank + 1) * c, B)
        rows = slice(begin * next_n, stop * next_n)
        seqlens_rows = seqlens_32.reshape(-1)
        page_size = metadata.attn_metadata.page_size
        if _VERIFY_SPLIT_BALANCED and _VERIFY_SPLIT_HOIST and self._balanced_split_usable(group, c * next_n):
            return self._get_topk_verify_balanced_split(
                q_fp8=q_fp8, kv_cache_fp8=kv_cache_fp8, weights=weights, seqlens_32=seqlens_32,
                block_tables=block_tables, max_seq_len=max_seq_len, next_n=next_n, B=B, c=c, group=group,
                page_size=page_size, metadata=metadata,
            )
        if _VERIFY_SPLIT_HOIST:
            local, seqlens_last, page_table_req, plan = self._hoisted_verify_split_prep(
                seqlens_rows=seqlens_rows, block_tables=block_tables, rows=rows, begin=begin, stop=stop, c=c,
                next_n=next_n, metadata=metadata,
            )
        else:
            local = torch.full(
                (c * next_n, self.index_topk), -1, device=q_fp8.device, dtype=torch.int32
            )
            seqlens_last = page_table_req = plan = None
        if stop > begin:
            self._verify_rows_topk(
                q_fp8=q_fp8[rows],
                kv_cache_fp8=kv_cache_fp8,
                weights=weights[rows],
                seqlens_rows=seqlens_rows[rows],
                page_table_rows=block_tables[rows],
                max_seq_len=max_seq_len,
                next_n=next_n,
                page_size=page_size,
                out=local[: (stop - begin) * next_n],
                seqlens_last=seqlens_last,
                page_table_req=page_table_req,
                plan=plan,
            )
        gathered = torch.empty(
            (c * next_n * world, self.index_topk), device=q_fp8.device, dtype=torch.int32
        )
        # The aiter custom all-gather takes float dtypes only (int32 falls back to RCCL); top-k slots are copied
        # bit for bit, so gather them as float32 views.
        group.all_gather_into_tensor(gathered.view(torch.float32), local.view(torch.float32))
        if _TOPK_GATHER_CHECK[0] > 0 and not torch.cuda.is_current_stream_capturing():
            _check_topk_gather(group, gathered, local)
        topk_result = gathered[: B * next_n]
        if not _VERIFY_SPLIT_LOGGED[0]:
            _VERIFY_SPLIT_LOGGED[0] = True
            logger.info(
                f"DSA verify indexer request split active: rank {rank}/{world} bs {B} next_n {next_n} "
                f"requests [{begin}, {stop}) per-rank block {c}"
            )
        if _VERIFY_SPLIT_CHECK[0] > 0 and not torch.cuda.is_current_stream_capturing() and stop > begin:
            _VERIFY_SPLIT_CHECK[0] -= 1
            self._check_verify_split(
                own_slots=local[: (stop - begin) * next_n],
                q_fp8=q_fp8,
                kv_cache_fp8=kv_cache_fp8,
                weights=weights,
                seqlens_32=seqlens_32,
                block_tables=block_tables,
                max_seq_len=max_seq_len,
                next_n=next_n,
                B=B,
                rows=rows,
                page_size=page_size,
                rank=rank,
            )
        return topk_result

    def _balanced_split_usable(self, group, local_rows: int) -> bool:
        from sglang.kernels.ops.communication.dsa_verify_balanced_split_hip import (
            allgather_rows_supported,
        )

        probe = torch.empty((local_rows, self.index_topk), dtype=torch.int32, device="meta")
        return group.world_size == 4 and allgather_rows_supported(group.ca_comm, probe)

    def _hoisted_balanced_prep(self, *, seqlens_rows, block_tables, c, next_n, metadata, world, rank):
        """The balanced split's per-forward inputs, built at the first indexer layer of a forward (as the hoisted
        contiguous split's are) and reused by the later ones."""
        from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2
        from sglang.kernels.ops.communication.dsa_verify_balanced_split_hip import (
            balanced_split_prep,
        )

        st = _verify_balanced_prep
        if st["first_layer"] is None or self.layer_id < st["first_layer"]:
            st["first_layer"] = self.layer_id
        key = (
            metadata.attn_metadata, c, next_n, seqlens_rows.data_ptr(), block_tables.data_ptr(),
            tuple(block_tables.shape), self.index_topk,
        )
        if self.layer_id != st["first_layer"] and st["key"] is not None and all(
            x is y if i == 0 else x == y for i, (x, y) in enumerate(zip(st["key"], key))
        ):
            return st["val"]
        split = balanced_split_prep(
            seqlens_rows, block_tables, next_n=next_n, world=world, rank=rank, cap=c
        )
        plan = plan_topk_v2(split.seqlens_local)
        local = torch.empty((c * next_n, self.index_topk), device=seqlens_rows.device, dtype=torch.int32)
        st["key"] = key
        st["val"] = (split, plan, local)
        return st["val"]

    def _get_topk_verify_balanced_split(
        self, *, q_fp8, kv_cache_fp8, weights, seqlens_32, block_tables, max_seq_len, next_n, B, c, group, page_size,
        metadata,
    ) -> torch.Tensor:
        """Each rank scores its LPT share of the requests (K-reuse logits through the request map + top-k v2) and one
        all-gather writes every top-k row to its request's row of the [B * next_n, topk] result."""
        from sglang.kernels.ops.attention.dsa.gfx950_reuse_paged_mqa_logits import (
            reuse_paged_mqa_logits,
        )
        from sglang.kernels.ops.attention.dsv4.topk import topk_transform_paged_v2
        from sglang.kernels.ops.communication.dsa_verify_balanced_split_hip import (
            allgather_rows,
        )
        from sglang.srt.distributed.parallel_state import _AITER_CAPTURE_COPY_IN

        world, rank = group.world_size, group.rank_in_group
        split, plan, local = self._hoisted_balanced_prep(
            seqlens_rows=seqlens_32.reshape(-1), block_tables=block_tables, c=c, next_n=next_n, metadata=metadata,
            world=world, rank=rank,
        )
        logits = reuse_paged_mqa_logits(
            q_fp8, kv_cache_fp8, weights, split.ctx_local, split.pt_req_local, max_seq_len, next_n,
            req_idx=split.req_ids,
        )
        self._mask_init_and_local_tokens(logits, split.seqlens_local)
        topk_transform_paged_v2(logits, split.seqlens_local, split.pt_rows_local, local, page_size, plan)
        ca = group.ca_comm
        capturing = torch.cuda.is_current_stream_capturing()
        if ca._IS_CAPTURING and not capturing:
            # graph warmup runs no collective, as the custom all-gather path does
            topk_result = torch.zeros((B * next_n, self.index_topk), device=q_fp8.device, dtype=torch.int32)
        else:
            staged = not capturing or envs.SGLANG_MEMORY_SAVER_CUDA_GRAPH.get() or _AITER_CAPTURE_COPY_IN
            topk_result = allgather_rows(ca, local, split.dst_rows, B * next_n, staged)
        if not _VERIFY_SPLIT_BALANCED_LOGGED[0]:
            _VERIFY_SPLIT_BALANCED_LOGGED[0] = True
            logger.info(f"DSA verify indexer balanced split active: rank {rank}/{world} bs {B} next_n {next_n} cap {c}")
        if _VERIFY_SPLIT_BALANCED_CHECK[0] > 0 and not capturing:
            _VERIFY_SPLIT_BALANCED_CHECK[0] -= 1
            self._check_balanced_split(
                topk_result=topk_result, local=local, logits=logits, split=split, q_fp8=q_fp8,
                kv_cache_fp8=kv_cache_fp8, weights=weights, seqlens_32=seqlens_32, block_tables=block_tables,
                max_seq_len=max_seq_len, next_n=next_n, B=B, page_size=page_size, rank=rank, group=group,
            )
        return topk_result

    def _check_balanced_split(
        self, *, topk_result, local, logits, split, q_fp8, kv_cache_fp8, weights, seqlens_32, block_tables,
        max_seq_len, next_n, B, page_size, rank, group, chunk: int = 56,
    ) -> None:
        """Balanced split check, H001's criterion plus the gather. Each rank scores its own rows against its own
        index-K cache and head gates (wk / weights_proj are call-to-call nondeterministic split-K GEMMs, so ranks hold
        different bits and only the owner's view of a row is defined):
        (1) own logits rows equal the replicated logits of their requests bit for bit on every valid column;
        (2) own rows' selected slots map back (through the page table) to exactly the replicated top-k values;
        (3) the row-mapped all-gather equals the aiter all-gather of the same local buffers, permuted, bit for bit.
        Peer rows checked against this rank's replicated logits are logged as cross-rank GEMM nondeterminism only."""
        lens_all = seqlens_32.reshape(-1)
        full = self._mask_init_and_local_tokens(
            self._reuse_logits_all_rows(q_fp8, kv_cache_fp8, weights, seqlens_32, block_tables, max_seq_len, next_n, B),
            lens_all,
        )
        req = split.req_ids.long()
        dev = req.device
        own = (req >= 0).nonzero().flatten()
        src = (req[own][:, None] * next_n + torch.arange(next_n, device=dev)[None, :]).reshape(-1)
        loc = (own[:, None] * next_n + torch.arange(next_n, device=dev)[None, :]).reshape(-1)
        logits_diff = 0
        if src.numel():
            width = int(lens_all[src].max().item())
            valid = torch.arange(width, device=dev)[None, :] < lens_all[src].long()[:, None]
            logits_diff = int(
                ((logits[loc, :width].view(torch.int32) != full[src, :width].view(torch.int32)) & valid).sum()
            )
        bad = self._topk_rows_value_mismatch(
            topk_result=topk_result, full=full, lens_all=lens_all, block_tables=block_tables,
            n_pages=kv_cache_fp8.shape[0], next_n=next_n, B=B, page_size=page_size, chunk=chunk,
        )
        own_bad = int(bad[src].sum()) if src.numel() else 0
        peer_bad = int(bad.sum()) - own_bad
        # (3) reference: aiter all-gather of the same local buffers, rows placed by the same map in torch
        gathered = torch.empty((local.shape[0] * group.world_size, local.shape[1]), dtype=local.dtype, device=dev)
        group.all_gather_into_tensor(gathered.view(torch.float32), local.view(torch.float32))
        expect = torch.empty((B * next_n + 1, local.shape[1]), dtype=local.dtype, device=dev)
        expect[split.dst_rows.long()] = gathered
        gather_diff = int((expect[: B * next_n] != topk_result).sum())
        st = _verify_balanced_check_stats
        st["calls"] += 1
        st["rows"] += B * next_n
        st["own_rows"] += int(src.numel())
        st["rows_differing"] += own_bad
        st["logit_elems_differing"] += logits_diff
        st["gather_elems_differing"] += gather_diff
        st["peer_rows_view_differing"] += peer_bad
        if logits_diff or own_bad or gather_diff or st["calls"] % 500 == 0 or _VERIFY_SPLIT_BALANCED_CHECK[0] == 0:
            logger.info(
                f"DSA verify balanced split check: rank {rank} bs {B} own rows {int(src.numel())} logit elements "
                f"differing {logits_diff}, own rows whose selected top-k values differ {own_bad}, gather elements "
                f"differing {gather_diff}; totals calls {st['calls']} gathered rows {st['rows']} own rows "
                f"{st['own_rows']} own rows differing {st['rows_differing']} logit elements differing "
                f"{st['logit_elems_differing']} gather elements differing {st['gather_elems_differing']} (peer rows "
                f"differing from this rank's view {st['peer_rows_view_differing']}: cross-rank GEMM nondeterminism)"
            )

    def _topk_rows_value_mismatch(
        self, *, topk_result, full, lens_all, block_tables, n_pages, next_n, B, page_size, chunk
    ) -> torch.Tensor:
        """[B * next_n] bool: the row's selected slots do not map back (through an inverse page map per request) to
        exactly its top-k values of `full` (tie order is the top-k kernel's own, so it is not compared)."""
        dev = topk_result.device
        lens_req = lens_all.reshape(B, next_n)[:, -1].long()
        bt_req = block_tables[::next_n].long()
        blk = torch.arange(bt_req.shape[1], device=dev)
        valid_blk = blk[None, :] < ((lens_req + page_size - 1) // page_size)[:, None]
        inv = torch.full((B, n_pages + 1), -1, dtype=torch.long, device=dev)
        inv.scatter_(1, torch.where(valid_blk, bt_req, n_pages), blk.expand(B, -1).contiguous())
        inv[:, n_pages] = -1
        neg = torch.tensor(float("-inf"), device=dev)
        bad = torch.zeros(B * next_n, dtype=torch.bool, device=dev)
        for r0 in range(0, B * next_n, chunk):
            r1 = min(r0 + chunk, B * next_n)
            lens = lens_all[r0:r1].long()
            width = max(int(lens.max().item()), 1)
            vals = full[r0:r1, :width]
            sel = topk_result[r0:r1].long()
            rq = torch.arange(r0, r1, device=dev) // next_n
            page_blk = inv[rq[:, None], (sel // page_size).clamp(0, n_pages)]
            col = page_blk * page_size + sel % page_size
            found = (sel >= 0) & (page_blk >= 0) & (col < lens[:, None])
            s_sel = torch.where(found, sel, -1).sort(dim=1).values
            dup = ((s_sel[:, 1:] == s_sel[:, :-1]) & (s_sel[:, 1:] >= 0)).any(dim=1)
            k_eff = torch.clamp(lens, max=self.index_topk)
            sel_vals = torch.where(found, vals.gather(1, col.clamp(0, width - 1)), neg).sort(dim=1, descending=True).values
            valid = torch.arange(width, device=dev)[None, :] < lens[:, None]
            ref_vals = torch.where(valid, vals, neg).topk(min(self.index_topk, width), dim=1).values
            kk = ref_vals.shape[1]
            within = torch.arange(kk, device=dev)[None, :] < k_eff[:, None]
            bad[r0:r1] = ((sel_vals[:, :kk] != ref_vals) & within).any(dim=1) | (found.sum(dim=1) != k_eff) | dup
        return bad

    def _get_topk_rows_split_aiter(
        self, *, q_fp8, kv_cache_fp8, weights, seqlens_rows, block_tables, max_seq_len, block_kv, metadata
    ) -> torch.Tensor:
        """Draft paged aiter path: rank r scores rows [r * c, (r + 1) * c), c = ceil(rows / tp), then all-gather."""
        from sglang.kernels.ops.attention.dsv4.topk import (
            plan_topk_v2,
            topk_transform_paged_v2,
        )

        group = get_parallel().attn_tp_group
        world, rank = group.world_size, group.rank_in_group
        n_rows = q_fp8.shape[0]
        c = -(-n_rows // world)
        begin, stop = min(rank * c, n_rows), min((rank + 1) * c, n_rows)
        local = torch.full((c, self.index_topk), -1, device=q_fp8.device, dtype=torch.int32)
        if stop > begin:
            own_lens = seqlens_rows[begin:stop]
            logits = aiter_paged_mqa_logits(
                q_fp8[begin:stop],
                kv_cache_fp8,
                weights[begin:stop],
                own_lens,
                block_tables[begin:stop],
                max_seq_len,
                preshuffle=_use_aiter_preshuffle,
                kv_block_size=block_kv,
            )
            self._mask_init_and_local_tokens(logits, own_lens)
            topk_transform_paged_v2(
                logits,
                own_lens,
                block_tables[begin:stop],
                local[: stop - begin],
                metadata.attn_metadata.page_size,
                plan_topk_v2(own_lens),
            )
        gathered = torch.empty((c * world, self.index_topk), device=q_fp8.device, dtype=torch.int32)
        if _DRAFT_SPLIT_AITER_GATHER:
            # int32 is not on AITER's all-gather dtype list (NCCL); a float32 view of the same bytes is (a bit copy)
            group.all_gather_into_tensor(gathered.view(torch.float32), local.view(torch.float32))
        else:
            group.all_gather_into_tensor(gathered, local)
        if not _DRAFT_SPLIT_LOGGED[0]:
            _DRAFT_SPLIT_LOGGED[0] = True
            logger.info(f"DSA draft indexer row split active: rank {rank}/{world} rows {n_rows} per-rank block {c}")
        if _DRAFT_SPLIT_CHECK[0] > 0 and stop > begin and not torch.cuda.is_current_stream_capturing():
            _DRAFT_SPLIT_CHECK[0] -= 1
            self._check_draft_split(
                own_slots=local[: stop - begin], q_fp8=q_fp8, kv_cache_fp8=kv_cache_fp8, weights=weights,
                seqlens_rows=seqlens_rows, block_tables=block_tables, max_seq_len=max_seq_len, block_kv=block_kv,
                begin=begin, stop=stop, page_size=metadata.attn_metadata.page_size, rank=rank,
            )
        return gathered[:n_rows]

    def _get_topk_narrow_rows(
        self, *, q_fp8, kv_cache_fp8, weights, seqlens_rows, block_tables, max_seq_len, block_kv, metadata
    ) -> torch.Tensor:
        """Narrow draft-extend: the selected rows' logits + top-k (physical slots), with each row's own causal length
        and page-table row. Same kernels as the wide draft path: the TP row split when it applies, else every rank
        scores every row."""
        from sglang.kernels.ops.attention.dsv4.topk import (
            plan_topk_v2,
            topk_transform_paged_v2,
        )

        assert (
            self.paged_mqa_logits_backend.is_aiter()
            and isinstance(metadata, DSAIndexerMetadata)
            and metadata.topk_backend.should_use_topk_v2()
            and envs.SGLANG_DSA_FUSE_TOPK.get()
            and not metadata.force_unfused_topk
            and metadata.topk_transform_method == TopkTransformMethod.PAGED
            and self.index_topk <= 2048
        ), "narrow draft-extend needs the aiter paged logits + fused paged top-k v2 path"
        n_rows = q_fp8.shape[0]
        if (
            _DRAFT_SPLIT
            and n_rows >= _DRAFT_SPLIT_MIN_ROWS
            and get_parallel().attn_tp_group.world_size > 1
        ):
            return self._get_topk_rows_split_aiter(
                q_fp8=q_fp8,
                kv_cache_fp8=kv_cache_fp8,
                weights=weights,
                seqlens_rows=seqlens_rows,
                block_tables=block_tables,
                max_seq_len=max_seq_len,
                block_kv=block_kv,
                metadata=metadata,
            )
        out = torch.full((n_rows, self.index_topk), -1, device=q_fp8.device, dtype=torch.int32)
        logits = aiter_paged_mqa_logits(
            q_fp8,
            kv_cache_fp8,
            weights,
            seqlens_rows,
            block_tables,
            max_seq_len,
            preshuffle=_use_aiter_preshuffle,
            kv_block_size=block_kv,
        )
        self._mask_init_and_local_tokens(logits, seqlens_rows)
        topk_transform_paged_v2(
            logits,
            seqlens_rows,
            block_tables,
            out,
            metadata.attn_metadata.page_size,
            plan_topk_v2(seqlens_rows),
        )
        return out

    def _check_draft_split(
        self, *, own_slots, q_fp8, kv_cache_fp8, weights, seqlens_rows, block_tables, max_seq_len, block_kv,
        begin, stop, page_size, rank,
    ) -> None:
        """Draft split check: own rows' logits from the split call vs the replicated (all-rows) aiter call, bit for bit,
        and the split's selected slots map back to exactly the row's top-k logit values."""
        n_rows = q_fp8.shape[0]
        full = aiter_paged_mqa_logits(
            q_fp8, kv_cache_fp8, weights, seqlens_rows, block_tables, max_seq_len,
            preshuffle=_use_aiter_preshuffle, kv_block_size=block_kv,
        )
        self._mask_init_and_local_tokens(full, seqlens_rows)
        own_lens = seqlens_rows[begin:stop]
        own = aiter_paged_mqa_logits(
            q_fp8[begin:stop], kv_cache_fp8, weights[begin:stop], own_lens, block_tables[begin:stop], max_seq_len,
            preshuffle=_use_aiter_preshuffle, kv_block_size=block_kv,
        )
        self._mask_init_and_local_tokens(own, own_lens)
        lens = own_lens.long()
        width = max(int(lens.max().item()), 1)
        cols = torch.arange(width, device=own.device)
        valid = cols[None, :] < lens[:, None]
        own_v, full_v = own[:, :width], full[begin:stop, :width]
        logits_diff = int(((own_v.view(torch.int32) != full_v.view(torch.int32)) & valid).sum())
        pages = block_tables[begin:stop][:, : (width + page_size - 1) // page_size].long()
        col_slot = (pages[:, cols // page_size] * page_size + cols % page_size).masked_fill(~valid, -1)
        sorted_slot, order = col_slot.sort(dim=1)
        sel = own_slots.long()
        pos = torch.searchsorted(sorted_slot, sel.clamp(min=0)).clamp(max=width - 1)
        found = (sorted_slot.gather(1, pos) == sel) & (sel >= 0)
        k_eff = torch.clamp(lens, max=self.index_topk)
        neg = torch.tensor(float("-inf"), device=own.device)
        sel_vals = torch.where(found, own_v.gather(1, order.gather(1, pos)), neg).sort(dim=1, descending=True).values
        ref_vals = torch.where(valid, own_v, neg).topk(min(self.index_topk, width), dim=1).values
        kk = ref_vals.shape[1]
        within = torch.arange(kk, device=own.device)[None, :] < k_eff[:, None]
        bad_rows = int(((sel_vals[:, :kk] != ref_vals) & within).any(dim=1).sum() + (found.sum(dim=1) != k_eff).sum())
        st = _draft_split_check_stats
        st["calls"] += 1; st["rows"] += stop - begin; st["rows_differing"] += bad_rows
        st["logit_elems_differing"] += logits_diff
        if logits_diff or bad_rows or st["calls"] % 500 == 0:
            logger.info(
                f"DSA draft indexer split check: rank {rank} rows {n_rows} own {stop - begin} logits differing "
                f"{logits_diff}, rows with differing top-k values {bad_rows}; total calls {st['calls']} rows "
                f"{st['rows']} rows differing {st['rows_differing']} logit elements differing {st['logit_elems_differing']}"
            )

    def _check_verify_split(
        self, *, own_slots, q_fp8, kv_cache_fp8, weights, seqlens_32, block_tables, max_seq_len, next_n, B, rows,
        page_size, rank,
    ) -> None:
        """Split check on this rank's rows: (1) the split logits equal the replicated path's bit for bit on every valid
        column; (2) the split's selected slots map back (through the page table) to logit columns whose values are
        exactly the row's top-k values. Tie order inside top-k v2 is the deployed kernel's own, so it is not compared."""
        from sglang.kernels.ops.attention.dsa.gfx950_reuse_paged_mqa_logits import (
            reuse_paged_mqa_logits,
        )

        lens_all = seqlens_32.reshape(-1)
        full = self._mask_init_and_local_tokens(
            self._reuse_logits_all_rows(
                q_fp8, kv_cache_fp8, weights, seqlens_32, block_tables, max_seq_len, next_n, B
            ),
            seqlens_32,
        )[rows]
        lens = lens_all[rows].long()
        n_req = lens.shape[0] // next_n
        own = reuse_paged_mqa_logits(
            q_fp8[rows],
            kv_cache_fp8,
            weights[rows],
            lens_all[rows].reshape(n_req, next_n)[:, -1].contiguous(),
            block_tables[rows][::next_n].contiguous(),
            max_seq_len,
            next_n,
        )
        self._mask_init_and_local_tokens(own, lens_all[rows])
        width = int(lens.max().item())
        cols = torch.arange(width, device=own.device)
        valid = cols[None, :] < lens[:, None]
        own_v, full_v = own[:, :width], full[:, :width]
        logits_diff = int(((own_v.view(torch.int32) != full_v.view(torch.int32)) & valid).sum())
        # column -> physical slot for every valid column, then invert the split's selected slots
        pages = block_tables[rows][:, : (width + page_size - 1) // page_size].long()
        col_slot = (pages[:, cols // page_size] * page_size + cols % page_size).masked_fill(~valid, -1)
        sorted_slot, order = col_slot.sort(dim=1)
        sel = own_slots.long()
        pos = torch.searchsorted(sorted_slot, sel.clamp(min=0)).clamp(max=width - 1)
        found = (sorted_slot.gather(1, pos) == sel) & (sel >= 0)
        sel_col = order.gather(1, pos)
        k_eff = torch.clamp(lens, max=self.index_topk)
        neg = torch.tensor(float("-inf"), device=own.device)
        sel_vals = torch.where(found, own_v.gather(1, sel_col), neg).sort(dim=1, descending=True).values
        ref_vals = torch.where(valid, own_v, neg).topk(min(self.index_topk, width), dim=1).values
        kk = ref_vals.shape[1]
        within = torch.arange(kk, device=own.device)[None, :] < k_eff[:, None]
        bad_rows = int(
            ((sel_vals[:, :kk] != ref_vals) & within).any(dim=1).sum()
            + (found.sum(dim=1) != k_eff).sum()
        )
        st = _verify_split_check_stats
        st["calls"] += 1
        st["rows"] += lens.shape[0]
        st["rows_differing"] += bad_rows
        st["logit_elems_differing"] = st.get("logit_elems_differing", 0) + logits_diff
        if logits_diff or bad_rows or st["calls"] % 500 == 0:
            logger.info(
                f"DSA verify indexer split check: rank {rank} bs {B} own rows {lens.shape[0]} "
                f"logits elements differing {logits_diff}, rows whose selected top-k values differ {bad_rows}; "
                f"total calls {st['calls']} rows {st['rows']} rows differing {st['rows_differing']} "
                f"logit elements differing {st['logit_elems_differing']}"
            )

    def _reuse_logits_all_rows(
        self, q_fp8, kv_cache_fp8, weights, seqlens_32, block_tables, max_seq_len, next_n, B
    ) -> torch.Tensor:
        """The replicated path's logits, exactly as _get_topk_paged computes them (for the split check)."""
        from sglang.kernels.ops.attention.dsa.gfx950_reuse_paged_mqa_logits import (
            reuse_paged_mqa_logits,
        )

        return reuse_paged_mqa_logits(
            q_fp8,
            kv_cache_fp8,
            weights,
            seqlens_32.reshape(B, next_n)[:, -1].contiguous(),
            block_tables[::next_n].contiguous(),
            max_seq_len,
            next_n,
        )

    def _get_mqa_logits_budget_bytes(self, device_index: int) -> int:
        cached_budget = self._mqa_logits_budget_bytes.get(device_index)
        if cached_budget is not None:
            return cached_budget

        # Graph capture cannot sync the host; use the static guard and do not
        # cache it, so the first eager prefill still measures the real budget.
        if get_is_capture_mode():
            return mqa_logits_static_budget_bytes(device_index=device_index)

        budget_bytes = mqa_logits_budget_bytes(
            device_index=device_index, allow_sync=True
        )
        self._mqa_logits_budget_bytes[device_index] = budget_bytes
        return budget_bytes

    def _get_topk_ragged(
        self,
        enable_dual_stream: bool,
        forward_batch: ForwardBatch,
        layer_id: int,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        metadata: BaseIndexerMetadata,
        topk_result: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if TYPE_CHECKING:
            assert isinstance(get_token_to_kv_pool(), DSATokenToKVPool)

        assert forward_batch.forward_mode.is_extend_without_speculative()

        page_size = get_token_to_kv_pool().index_page_size
        if _is_hip:
            if _use_aiter_preshuffle:
                assert page_size % 16 == 0, (
                    f"HIP preshuffle requires page_size to be a multiple of 16, got {page_size}"
                )
            else:
                assert page_size == 1, (
                    f"HIP legacy DSA path requires page_size == 1, got {page_size}"
                )
        else:
            if _is_xpu:
                assert page_size in (
                    64,
                    128,
                ), f"XPU DSA requires page_size 64 or 128, got {page_size}"
            else:
                assert page_size == 64, "only support page size 64"

        assert len(weights.shape) == 3
        assert (
            forward_batch.seq_lens_cpu is not None
            and forward_batch.extend_seq_lens_cpu is not None
        )
        weights = weights.squeeze(-1)

        if _is_hip and not _use_aiter_preshuffle:
            block_tables = metadata.get_page_table_1()
        else:
            block_tables = metadata.get_page_table_64()

        assert (
            forward_batch.seq_lens_cpu is not None
            and forward_batch.extend_seq_lens_cpu is not None
        )

        batch_size = len(block_tables)
        token_nums, _, _ = q_fp8.shape
        device = q_fp8.device
        device_index = device.index
        assert device_index is not None, "q_fp8 must be on an indexed CUDA device"

        if topk_result is None:
            topk_result = torch.full(
                (token_nums, self.index_topk), -1, device=device, dtype=torch.int32
            )
        if batch_size == 0:
            return topk_result

        ks, ke = metadata.get_indexer_kvcache_range()

        indexer_seq_lens_cpu = metadata.get_indexer_seq_len_cpu()
        seq_len_sum = torch.sum(indexer_seq_lens_cpu).item()
        max_seq_len = torch.max(indexer_seq_lens_cpu).item()
        k_fp8, k_scale = get_token_to_kv_pool().get_index_k_scale_buffer(
            layer_id,
            metadata.get_indexer_seq_len(),
            block_tables,
            seq_len_sum,
            max_seq_len,
        )
        if _is_fp8_fnuz:
            k_fp8 = k_fp8.view(torch.float8_e4m3fnuz)
        else:
            k_fp8 = k_fp8.view(torch.float8_e4m3fn)

        k_scale = k_scale.view(torch.float32).squeeze(-1)
        kv_fp8 = (k_fp8, k_scale)

        # Check if we need to chunk to avoid OOM
        seq_lens_expanded = metadata.get_seqlens_expanded()
        token_to_batch_idx = metadata.get_token_to_batch_idx()
        q_offset = ks.shape[0]
        k_offset = k_fp8.shape[0]
        if (
            _ROW_SPLIT
            and _is_hip
            and q_offset >= _ROW_SPLIT_MIN_ROWS
            and get_parallel().attn_tp_group.world_size > 1
        ):
            return self._get_topk_ragged_row_split(
                q_fp8,
                weights,
                kv_fp8,
                ks,
                ke,
                seq_lens_expanded,
                token_to_batch_idx,
                metadata,
                topk_result,
                q_offset,
                k_offset,
                device_index,
            )

        need_chunk, logits_budget_bytes = mqa_logits_should_chunk(
            num_rows=q_offset,
            num_cols=k_offset,
            get_budget_bytes=lambda: self._get_mqa_logits_budget_bytes(device_index),
            rocm=_is_hip,
        )

        if not need_chunk:
            assert q_fp8[:q_offset].shape[0] != 0
            with self._with_real_sm_count():
                if _is_hip:
                    from aiter.ops.triton.fp8_mqa_logits import fp8_mqa_logits

                    kv, scale = kv_fp8
                    # Match the CUDA deep_gemm path (clean_logits=False): the topk
                    # transform masks invalid positions via ks/ke/lengths, so the
                    # -inf pre-fill of the [tokens x seq_len_kv] logits buffer is
                    # redundant and grows quadratically with context length.
                    logits = fp8_mqa_logits(
                        q_fp8[:q_offset],
                        kv,
                        scale,
                        weights[:q_offset],
                        ks,
                        ke,
                        clean_logits=False,
                    )
                elif _is_xpu:
                    logits = sgl_fp8_mqa_logits(
                        q_fp8[:q_offset],
                        kv_fp8,
                        weights[:q_offset],
                        ks,
                        ke,
                        clean_logits=False,
                    )
                else:
                    q_padded, w_padded, _ = self._pad_heads_for_deep_gemm(
                        q_fp8[:q_offset], weights[:q_offset]
                    )
                    logits = resolve_fp8_mqa_logits_fn()(
                        q_padded,
                        kv_fp8,
                        w_padded,
                        ks,
                        ke,
                        clean_logits=False,
                    )
            assert logits.shape[0] == len(seq_lens_expanded)
            assert logits.shape[1] == k_offset

            self._mask_init_and_local_tokens(logits, seq_lens_expanded, ks)
            raw_topk_result = metadata.topk_transform(logits, self.index_topk, ks=ks)
            topk_result[:q_offset] = raw_topk_result
            return topk_result

        bytes_per_row = k_offset * self._MQA_LOGITS_BYTES_PER_ELEM
        max_rows = max(1, int(logits_budget_bytes // max(bytes_per_row, 1)))
        max_rows = min(max_rows, q_offset)

        global_topk_offset = metadata.attn_metadata.topk_indices_offset
        cu_seqlens_q_full = None
        if global_topk_offset is None:
            cu_seqlens_q_full = torch.ones(q_offset, dtype=torch.int32, device=device)

        assert seq_lens_expanded.shape[0] == q_offset, (
            f"seq_lens_expanded length mismatch: {seq_lens_expanded.shape[0]} != {q_offset}"
        )
        if global_topk_offset is not None:
            assert global_topk_offset.shape[0] >= q_offset, (
                f"topk_indices_offset too short: {global_topk_offset.shape[0]} < {q_offset}"
            )

        start = 0
        while start < q_offset:
            end = min(start + max_rows, q_offset)

            with self._with_real_sm_count():
                if _is_hip:
                    from aiter.ops.triton.fp8_mqa_logits import fp8_mqa_logits

                    kv, scale = kv_fp8
                    # clean_logits=False: topk transform handles masking (see above)
                    logits_chunk = fp8_mqa_logits(
                        q_fp8[start:end],
                        kv,
                        scale,
                        weights[start:end],
                        ks[start:end],
                        ke[start:end],
                        clean_logits=False,
                    )
                elif _is_xpu:
                    logits_chunk = sgl_fp8_mqa_logits(
                        q_fp8[start:end],
                        kv_fp8,
                        weights[start:end],
                        ks[start:end],
                        ke[start:end],
                        clean_logits=False,
                    )
                else:
                    q_padded, w_padded, _ = self._pad_heads_for_deep_gemm(
                        q_fp8[start:end], weights[start:end]
                    )
                    logits_chunk = resolve_fp8_mqa_logits_fn()(
                        q_padded,
                        kv_fp8,
                        w_padded,
                        ks[start:end],
                        ke[start:end],
                        clean_logits=False,
                    )

            lengths_chunk = seq_lens_expanded[start:end]
            self._mask_init_and_local_tokens(logits_chunk, lengths_chunk, ks[start:end])

            # RAGGED: use global offset; PAGED: construct local cu_seqlens_q per chunk
            if global_topk_offset is not None:
                # RAGGED path
                topk_offset_chunk = global_topk_offset[start:end]
                cu_seqlens_q_chunk = None
                batch_idx_chunk = None
            else:
                # PAGED path: treat each token as a length-1 sequence
                topk_offset_chunk = None
                cu_seqlens_q_chunk = cu_seqlens_q_full[start:end]
                batch_idx_chunk = token_to_batch_idx[start:end]

            raw_topk_chunk = metadata.topk_transform(
                logits_chunk,
                self.index_topk,
                ks=ks[start:end],
                cu_seqlens_q=cu_seqlens_q_chunk,
                ke_offset=lengths_chunk,
                batch_idx_list=batch_idx_chunk,
                topk_indices_offset_override=topk_offset_chunk,
            )
            topk_result[start:end] = raw_topk_chunk
            start = end

        return topk_result

    def _topk_rows(
        self,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        kv_fp8: Tuple[torch.Tensor, torch.Tensor],
        ks: torch.Tensor,
        ke: torch.Tensor,
        seq_lens_expanded: torch.Tensor,
        token_to_batch_idx: Optional[torch.Tensor],
        metadata: BaseIndexerMetadata,
        start: int,
        end: int,
    ) -> torch.Tensor:
        """Logits + top-k for rows [start, end), with the chunked path's per-row-range top-k contract."""
        from aiter.ops.triton.fp8_mqa_logits import fp8_mqa_logits

        kv, scale = kv_fp8
        with self._with_real_sm_count():
            logits = fp8_mqa_logits(
                q_fp8[start:end],
                kv,
                scale,
                weights[start:end],
                ks[start:end],
                ke[start:end],
                clean_logits=False,
            )
        lengths = seq_lens_expanded[start:end]
        self._mask_init_and_local_tokens(logits, lengths, ks[start:end])
        global_topk_offset = metadata.attn_metadata.topk_indices_offset
        if global_topk_offset is not None:
            return metadata.topk_transform(
                logits,
                self.index_topk,
                ks=ks[start:end],
                cu_seqlens_q=None,
                ke_offset=lengths,
                batch_idx_list=None,
                topk_indices_offset_override=global_topk_offset[start:end],
            )
        return metadata.topk_transform(
            logits,
            self.index_topk,
            ks=ks[start:end],
            cu_seqlens_q=torch.ones(end - start, dtype=torch.int32, device=q_fp8.device),
            ke_offset=lengths,
            batch_idx_list=token_to_batch_idx[start:end],
            topk_indices_offset_override=None,
        )

    def _get_topk_ragged_row_split(
        self,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        kv_fp8: Tuple[torch.Tensor, torch.Tensor],
        ks: torch.Tensor,
        ke: torch.Tensor,
        seq_lens_expanded: torch.Tensor,
        token_to_batch_idx: Optional[torch.Tensor],
        metadata: BaseIndexerMetadata,
        topk_result: torch.Tensor,
        q_offset: int,
        k_offset: int,
        device_index: int,
    ) -> torch.Tensor:
        """Score rows [rank * R, (rank + 1) * R) on each attention-TP rank, then all-gather the top-k.

        Blocks depend only on q_offset, so every rank joins the collective the same way; the logits memory chunking
        inside a block is local.
        """
        group = get_parallel().attn_tp_group
        world, rank = group.world_size, group.rank_in_group
        rows = -(-q_offset // world)
        begin, stop = rank * rows, min((rank + 1) * rows, q_offset)
        budget = min(
            self._get_mqa_logits_budget_bytes(device_index),
            self._MQA_LOGITS_MAX_BYTES_ROCM,
        )
        max_rows = max(1, budget // max(k_offset * self._MQA_LOGITS_BYTES_PER_ELEM, 1))
        local = torch.full(
            (rows, self.index_topk), -1, device=q_fp8.device, dtype=torch.int32
        )
        for start in range(begin, stop, max_rows):
            end = min(start + max_rows, stop)
            local[start - begin : end - begin] = self._topk_rows(
                q_fp8, weights, kv_fp8, ks, ke, seq_lens_expanded,
                token_to_batch_idx, metadata, start, end,
            )
        gathered = torch.empty(
            (rows * world, self.index_topk), device=q_fp8.device, dtype=torch.int32
        )
        group.all_gather_into_tensor(gathered.view(torch.float32), local.view(torch.float32))
        topk_result[:q_offset] = gathered[:q_offset]

        if _ROW_SPLIT_CHECK[0] > 0:
            _ROW_SPLIT_CHECK[0] -= 1
            full = torch.cat(
                [
                    self._topk_rows(
                        q_fp8, weights, kv_fp8, ks, ke, seq_lens_expanded,
                        token_to_batch_idx, metadata, s, min(s + max_rows, q_offset),
                    )
                    for s in range(0, q_offset, max_rows)
                ]
            )
            split = topk_result[:q_offset]
            exact = int((full != split).any(dim=1).sum())
            as_sets = int(
                (full.sort(dim=1).values != split.sort(dim=1).values).any(dim=1).sum()
            )
            logger.info(
                f"DSA indexer row-split check: rank {rank} rows {q_offset} keys {k_offset} "
                f"rows differing exact={exact} as_sets={as_sets}"
            )
        return topk_result

    def _forward_cuda_k_only(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        act_quant,
        metadata: BaseIndexerMetadata,
        return_indices: bool = True,
        *,
        num_tokens: Optional[int] = None,
        topk_result: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        # Shared by the eager path and the graph DSA split-op dispatch. The two
        # keyword args carry the graph contract and default to the eager behavior:
        #   - num_tokens: slice key/out_cache_loc to the unpadded count (the graph
        #     runs at a static padded shape). None => full (eager) shape.
        #   - topk_result: pre-allocated padded buffer to fill in place (a downstream
        #     captured graph reads it at a fixed address). None => return a fresh,
        #     naturally-sized tensor.
        assert (
            forward_batch.forward_mode.is_extend_without_speculative()
            or forward_batch.forward_mode.is_decode_or_idle()
        )
        x_meta = x[0] if isinstance(x, tuple) else x

        # Fast path: only compute and store k cache, skip all q and weights ops.
        # num_tokens (graph contract) slices to the unpadded count.
        out_cache_loc = None
        if num_tokens is not None:
            assert num_tokens <= forward_batch.out_cache_loc.shape[0]
            out_cache_loc = forward_batch.out_cache_loc[:num_tokens]
        elif not forward_batch.out_cache_loc.is_contiguous():
            forward_batch.out_cache_loc = forward_batch.out_cache_loc.contiguous()

        # Keep K in the same no-Hadamard space as the fused Q/K writer.
        if self._aiter_fused_fp8_active(forward_batch):
            key = self._get_k_bf16(x, positions, apply_hadamard=False)
            if num_tokens is not None:
                key = key[:num_tokens]
            self._store_index_k_cache(
                forward_batch=forward_batch,
                layer_id=layer_id,
                key=key,
                act_quant=act_quant,
                out_cache_loc=out_cache_loc,
            )
        elif self.use_dsa_indexer_fusion:
            key_raw, _ = self._fused_k_weights(x)
            if num_tokens is not None:
                assert num_tokens <= key_raw.shape[0]
                key_raw = key_raw[:num_tokens]
                positions = positions[:num_tokens]
            self._fused_k_prepare_and_store(
                key_raw,
                positions,
                forward_batch,
                layer_id,
                act_quant,
                out_cache_loc=out_cache_loc,
            )
        else:
            key = self._get_k_bf16(x, positions)
            if num_tokens is not None:
                assert num_tokens <= key.shape[0]
                key = key[:num_tokens]
            self._store_index_k_cache(
                forward_batch=forward_batch,
                layer_id=layer_id,
                key=key,
                act_quant=act_quant,
                out_cache_loc=out_cache_loc,
            )

        # MHA doesn't need topk_indices
        if not return_indices:
            return None

        # MLA: use dummy logits with topk kernel's fast path to generate indices
        # When length <= 2048, naive_topk_cuda directly generates [0,1,...,length-1,-1,...]
        seq_lens_expanded = metadata.get_seqlens_expanded()
        dummy_logits = torch.zeros(
            seq_lens_expanded.shape[0],
            self.index_topk,
            dtype=torch.float32,
            device=x_meta.device,
        )
        raw_topk_result = metadata.topk_transform(dummy_logits, self.index_topk)
        if topk_result is not None:
            # PCG/BCG: fill the valid prefix of the padded static buffer and
            # leave padded rows at the -1 sentinel.
            topk_result[: raw_topk_result.shape[0]] = raw_topk_result
            return None
        return raw_topk_result

    def _store_index_k_cache(
        self,
        forward_batch: ForwardBatch,
        layer_id: int,
        key: torch.Tensor,
        *,
        act_quant=None,  # fallback only
        out_cache_loc: Optional[torch.Tensor] = None,
    ) -> None:
        """
        Store DSA indexer K cache for current step.

        Preferred: fused_store_index_k_cache(key, cache, out_cache_loc, page_size)
        Fallback : act_quant(key) + token_to_kv_pool.set_index_k_scale_buffer(...)

        out_cache_loc will default to forward_batch.out_cache_loc if not provided.
        """

        if out_cache_loc is None:
            out_cache_loc = forward_batch.out_cache_loc

        pool = get_token_to_kv_pool()
        if hasattr(pool, "invalidate_index_buffer_for_layer"):
            pool.invalidate_index_buffer_for_layer(layer_id)
        if hasattr(pool, "_is_layer_owned") and not pool._is_layer_owned(layer_id):
            return

        if (
            _is_cuda
            and (not _is_fp8_fnuz)
            and can_use_dsa_fused_store(
                key.dtype,
                out_cache_loc.dtype,
                pool.index_page_size,
            )
        ):
            # NOTE: wrapper already normalizes shape/contiguity and asserts dtypes.
            buf = pool.get_index_k_with_scale_buffer(layer_id=layer_id)
            fused_store_index_k_cache(
                key,
                buf,
                out_cache_loc,
                pool.index_page_size,
            )
            return

        # Fast path: AITER fused quant + cache store
        # When _use_aiter_preshuffle is True we use the new MFMA 16x16 preshuffle
        # layout (page_size>=16). Otherwise we fall back to the legacy row-major
        # layout with page_size=1; the same kv_cache.view works for both cases
        # because page_size is 1 there.
        if _use_aiter:
            page_size = pool.index_page_size
            buf = pool.get_index_k_with_scale_buffer(layer_id=layer_id)
            kv_cache = buf.view(-1, page_size, 132).view(fp8_dtype)
            out_loc = forward_batch.out_cache_loc
            if not out_loc.is_contiguous():
                out_loc = out_loc.contiguous()
            indexer_k_quant_and_cache(
                key,
                kv_cache,
                out_loc,
                self.block_size,
                self.scale_fmt,
                preshuffle=_use_aiter_preshuffle,
            )
            return

        # Fallback: original path
        assert act_quant is not None
        k_fp8, k_scale = act_quant(key, self.block_size, self.scale_fmt)

        if not out_cache_loc.is_contiguous():
            out_cache_loc = out_cache_loc.contiguous()

        pool.set_index_k_scale_buffer(
            layer_id=layer_id,
            loc=out_cache_loc,
            index_k=k_fp8,
            index_k_scale=k_scale,
        )

    def forward_native(self, *args, **kwargs):
        # The indexer has no pure-torch reference path; it only runs on
        # platforms with a dedicated forward below.
        raise NotImplementedError("Indexer has no native (pure-torch) path")

    def forward_xpu(
        self,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        return_indices: bool = True,
    ) -> Optional[torch.Tensor]:
        return self.forward_cuda(
            x, q_lora, positions, forward_batch, layer_id, return_indices
        )

    def forward_cuda(
        self,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        return_indices: bool = True,
    ) -> Optional[torch.Tensor]:
        # A padded eager IDLE rank has no real requests and therefore no valid
        # DSA page-table rows to index. Return invalid rows with the physical DP
        # shape so later MLP/EP collectives still agree across ranks.
        x_meta = x[0] if isinstance(x, tuple) else x
        if (
            _is_cuda
            and forward_batch.forward_mode.is_idle()
            and not get_is_capture_mode()
        ):
            topk_result = _make_eager_idle_topk_result(
                x_meta, self.index_topk, return_indices
            )
            topk_result = _broadcast_indexer_topk_from_rank0(topk_result)
            return maybe_capture_indexer_topk(layer_id, topk_result)

        if _is_hip and not _is_gfx1250_supported:
            from sglang.kernels.ops.quantization.act_quant_tilelang import act_quant
        elif not _is_npu:
            from sglang.kernels.ops.quantization.act_quant_triton import act_quant

        if TYPE_CHECKING:
            assert isinstance(get_token_to_kv_pool(), DSATokenToKVPool)

        in_piecewise_or_breakable_cuda_graph = (
            _is_in_piecewise_or_breakable_cuda_graph()
        )

        # In piecewise/breakable CUDA graph mode, metadata is fetched inside
        # custom ops via get_tc_piecewise_forward_context() to prevent Dynamo
        # from guarding on forward_metadata identity, which changes each replay
        # when init_forward_metadata creates a new ForwardMetadata object.
        if not in_piecewise_or_breakable_cuda_graph:
            metadata = get_attn_backend().get_indexer_metadata(layer_id, forward_batch)
            if metadata is None:
                return None
        else:
            metadata = None

        enable_dual_stream = (
            self.alt_stream is not None
            and get_is_capture_mode()
            and q_lora.shape[0] > 0
            and q_lora.shape[0] <= DUAL_STREAM_TOKEN_THRESHOLD
        )

        # Determine if should skip topk based on sequence length
        # We can only skip the logits computation if cuda graph is not involved
        skip_logits_computation = False
        if not in_piecewise_or_breakable_cuda_graph:
            skip_logits_computation = self._should_skip_logits_computation(
                forward_batch
            )

        # Optimization: fast path when skipping topk computation
        if skip_logits_computation and (not self.dsa_enable_prefill_cp):
            topk_result = self._forward_cuda_k_only(
                x,
                positions,
                forward_batch,
                layer_id,
                act_quant,
                metadata,
                return_indices,
            )
            topk_result = _broadcast_indexer_topk_from_rank0(topk_result)
            return maybe_capture_indexer_topk(layer_id, topk_result)

        # gfx950 fused decode indexer (4 kernels). Returns None -- and touches
        # nothing -- whenever any part of its gate is false, so the standard path
        # below is reached completely unchanged.
        if self.use_gfx950_fused_indexer:
            fused_topk = self._gfx950_fused_decode(
                x,
                q_lora,
                positions,
                forward_batch,
                layer_id,
                metadata,
                in_piecewise_or_breakable_cuda_graph,
            )
            if fused_topk is not None:
                fused_topk = _broadcast_indexer_topk_from_rank0(
                    fused_topk if return_indices else None
                )
                return maybe_capture_indexer_topk(layer_id, fused_topk)

        # When weights_proj is LoRA-wrapped, use an eager module call so the
        # wrapper owns base+delta and no LoRA kernel runs under torch.compile.
        # Fusion folds weights_proj into wk_weights_proj, so weights_proj is
        # absent then; short-circuit before touching it.
        weights_proj_lora = not self.use_dsa_indexer_fusion and getattr(
            self.weights_proj, "set_lora", False
        )

        exact = None
        if (
            _GFX950_EXACT_PREPARE
            and self.use_gfx950_fused_indexer
            and not in_piecewise_or_breakable_cuda_graph
            and not weights_proj_lora
        ):
            exact = self._gfx950_exact_prepare(
                x, q_lora, positions, forward_batch, layer_id, metadata
            )
        if exact is not None:
            q_fp8, weights = exact
        elif (
            self._aiter_fused_fp8_active(forward_batch)
            and not in_piecewise_or_breakable_cuda_graph
            and not weights_proj_lora
        ):
            q_fp8, weights = self._aiter_fused_fp8_prepare_and_store(
                x, q_lora, positions, forward_batch, layer_id
            )
        elif (
            self.use_dsa_indexer_fusion
            and not in_piecewise_or_breakable_cuda_graph
            and forward_batch.attn_cp_metadata is None
        ):
            q_fp8, weights = self._fused_q_prepare_and_store(
                x, q_lora, positions, forward_batch, layer_id, act_quant
            )
        elif (
            is_graph_dsa_split_op_surface(forward_batch)
            and not self.dsa_enable_prefill_cp
        ):
            # Default path for non-CP prefill under PCG/BCG: run the whole indexer
            # (q/k proj, head gate, k-cache store, topk) as a single eager split op
            # instead of capturing it piecemeal in the graph. The split op is
            # fusion-aware, so this also covers the fused path here.
            if weights_proj_lora:
                raise RuntimeError(GRAPH_WEIGHTS_PROJ_LORA_ERROR)
            if return_indices:
                topk_result = torch.full(
                    (x_meta.shape[0], self.index_topk),
                    -1,
                    device=x_meta.device,
                    dtype=torch.int32,
                )
            else:
                topk_result = torch.empty(
                    (0, self.index_topk), device=x_meta.device, dtype=torch.int32
                )
            graph_dispatch_fn = (
                bcg_dsa_indexer_prefill_split
                if is_in_breakable_cuda_graph()
                else pcg_dsa_indexer_prefill_split
            )
            # ROCm aiter fused RMSNorm+quant hands over (x, x_s[, x_bf16]).
            x_parts = x if isinstance(x, tuple) else (x,)
            graph_dispatch_fn(
                layer_id=layer_id,
                x=x_parts[0],
                q_lora=q_lora,
                positions=positions,
                topk_result=topk_result,
                x_s=x_parts[1] if len(x_parts) > 1 else None,
                x_bf16=x_parts[2] if len(x_parts) > 2 else None,
            )
            result = _broadcast_indexer_topk_from_rank0(
                topk_result if return_indices else None
            )
            return maybe_capture_indexer_topk(layer_id, result)

        elif enable_dual_stream and forward_batch.forward_mode.is_decode_or_idle():
            current_stream = torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)
            if not self.use_dsa_indexer_fusion:
                if weights_proj_lora:
                    weights = self.weights_proj(x)[0].float() * self.n_heads**-0.5
                else:
                    weights = self._project_and_scale_head_gates(x)
            query, key, weights_raw = self._get_q_k_bf16(
                q_lora, x, positions, enable_dual_stream, forward_batch=forward_batch
            )
            q_fp8, q_scale = act_quant(query, self.block_size, self.scale_fmt)
            with torch.cuda.stream(self.alt_stream):
                self._store_index_k_cache(
                    forward_batch=forward_batch,
                    layer_id=layer_id,
                    key=key,
                    act_quant=act_quant,
                )
            current_stream.wait_stream(self.alt_stream)
            if self.use_dsa_indexer_fusion:
                weights = self._scale_head_gates(weights_raw, q_scale)
            else:
                weights = self._apply_q_scale_and_softmax_scale(weights, q_scale)
        else:
            query, key, weights_raw = self._get_q_k_bf16(
                q_lora,
                x,
                positions,
                enable_dual_stream,
                forward_batch=forward_batch,
            )

            if enable_dual_stream:
                current_stream = torch.cuda.current_stream()
                self.alt_stream.wait_stream(current_stream)

                q_fp8, q_scale = act_quant(query, self.block_size, self.scale_fmt)
                with torch.cuda.stream(self.alt_stream):
                    self._store_index_k_cache(
                        forward_batch=forward_batch,
                        layer_id=layer_id,
                        key=key,
                        act_quant=act_quant,
                    )
                current_stream.wait_stream(self.alt_stream)
            elif not in_piecewise_or_breakable_cuda_graph:
                q_fp8, q_scale = act_quant(query, self.block_size, self.scale_fmt)
                self._store_index_k_cache(
                    forward_batch=forward_batch,
                    layer_id=layer_id,
                    key=key,
                    act_quant=act_quant,
                )
            else:
                # Graph paths not handled by the full DSA indexer split op
                # still need q_fp8 for paged topk and q_scale for
                # logits_head_gate_graph. K-cache storage is handled by the
                # full graph split path when prefill requires it.
                q_fp8, q_scale = act_quant(query, self.block_size, self.scale_fmt)

            # aiter (ROCm gfx95): the 3-tuple (fp8, scale, bf16) from
            # fused_rms_fp8_group_quant is passed directly to _get_logits_head_gate,
            # which extracts the bf16 tensor via _weights_proj_bf16_in_fp32_out,
            # completely skipping the FP8 dequantization path below.
            if (
                _use_aiter
                and _is_gfx95_supported
                and isinstance(x, tuple)
                and len(x) == 3
            ):
                x_for_gate = x
            elif isinstance(x, tuple):
                assert len(x) in (
                    2,
                    3,
                ), "For tuple input, only (x, x_s) or (x, x_s, y) formats are accepted"
                x_q, x_s = x[0], x[1]
                if (
                    x_s is not None
                    and x_q.dim() == 2
                    and x_s.dim() == 2
                    and x_q.shape[0] == x_s.shape[0]
                ):
                    m, n = x_q.shape
                    ng = x_s.shape[1]
                    if ng > 0 and n % ng == 0:
                        group = n // ng
                        x_for_gate = (
                            x_q.to(torch.float32)
                            .view(m, ng, group)
                            .mul_(x_s.to(torch.float32).unsqueeze(-1))
                            .view(m, n)
                            .to(torch.bfloat16)
                        )
                    else:
                        x_for_gate = x_q.to(torch.bfloat16)
                else:
                    x_for_gate = x_q.to(torch.bfloat16)
            else:
                x_for_gate = x

            if in_piecewise_or_breakable_cuda_graph:
                if self.use_dsa_indexer_fusion:
                    weights = scale_head_gate_graph(
                        weights_raw,
                        self.n_heads**-0.5,
                        self.softmax_scale,
                        q_scale,
                    )
                else:
                    if weights_proj_lora:
                        raise RuntimeError(GRAPH_WEIGHTS_PROJ_LORA_ERROR)
                    weights = logits_head_gate_graph(
                        x_for_gate,
                        self.weights_proj.weight,
                        self.n_heads**-0.5,
                        self.softmax_scale,
                        q_scale,
                    )
            elif self.use_dsa_indexer_fusion:
                weights = self._scale_head_gates(weights_raw, q_scale)
            elif weights_proj_lora:
                weights = self.weights_proj(x_for_gate)[0].float() * self.n_heads**-0.5
                weights = self._apply_q_scale_and_softmax_scale(weights, q_scale)
            else:
                weights = self._get_logits_head_gate(x_for_gate, q_scale)

        if _is_cuda or _is_hip or _is_xpu:
            # In piecewise/breakable CUDA graph, any access to seq_lens_cpu
            # creates a Dynamo shape guard. These graph modes never have empty
            # batches.
            if not in_piecewise_or_breakable_cuda_graph:
                if forward_batch.seq_lens.numel() == 0:
                    # this seems b/c max-pad, no worries?
                    # if x.shape[0] != 0:
                    #     print(
                    #         "HACK: seq_lens empty but x not empty, hackily return all-invalid topk_result"
                    #     )
                    topk_result = torch.full(
                        (x_meta.shape[0], self.index_topk),
                        -1,
                        dtype=torch.int,
                        device=x_meta.device,
                    )
                    topk_result = _broadcast_indexer_topk_from_rank0(topk_result)
                    return maybe_capture_indexer_topk(layer_id, topk_result)

            if (
                forward_batch.forward_mode.is_decode_or_idle()
                or forward_batch.forward_mode.is_target_verify()
                or forward_batch.forward_mode.is_draft_extend_v2()
            ):
                topk_result = self._get_topk_paged(
                    forward_batch, layer_id, q_fp8, weights, metadata
                )
            else:
                # In-graph (PCG/BCG) non-CP prefill is handled earlier by the
                # graph DSA split-op dispatch, so only the eager path reaches
                # here.
                assert not in_piecewise_or_breakable_cuda_graph, (
                    "Internal error: in-graph DSA prefill must go through the "
                    "graph DSA split-op dispatch"
                )
                topk_result = self._get_topk_ragged(
                    enable_dual_stream,
                    forward_batch,
                    layer_id,
                    q_fp8,
                    weights,
                    metadata,
                )
        else:
            raise NotImplementedError("DSA indexer only supports CUDA, HIP, and NPU")
        topk_result = _broadcast_indexer_topk_from_rank0(topk_result)
        return maybe_capture_indexer_topk(layer_id, topk_result)
