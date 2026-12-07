"""Startup report for the opt-in ROCm gfx950 decode-path features of the GLM-5.3 (DSA + MoE + EAGLE) deployment.

Each feature is requested through Envs and quietly falls back when the topology or server arguments do not fit
(attention TP size, DP attention, HiSparse, EAGLE topk, ...). This logs once, on TP rank 0 of the target worker,
which features are requested and whether their preconditions hold, so a fallback shows up in the startup log.
"""

from __future__ import annotations

import logging
import os

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_memory, get_parallel, get_spec

logger = logging.getLogger(__name__)


def _on(name: str) -> bool:
    """Requested state of an Envs flag (bools, or ints where > 0 enables the path)."""
    value = getattr(envs, name).get()
    return value > 0 if isinstance(value, int) and not isinstance(value, bool) else bool(value)


def _raw_on(name: str) -> bool:
    """Flags still read directly by kernel modules (kernels may not import srt)."""
    return os.environ.get(name, "0") not in ("", "0")


def _features() -> list[tuple[str, bool, str | None]]:
    par = get_parallel()
    attn_tp, attn_dp, tp = par.attn_tp_size, par.attn_dp_size, par.tp_size
    hisparse = bool(get_memory().enable_hisparse)
    spec = get_spec()
    eagle_topk1 = spec.speculative_algorithm is not None and (spec.speculative_eagle_topk or 1) == 1
    unfused = "HiSparse forces the unfused top-k at decode and verify" if hisparse else None

    def need(cond: bool, reason: str) -> str | None:
        return None if cond else reason

    return [
        ("dsa-indexer-kernels",
         any(_on(f) for f in ("SGLANG_DSA_REUSE_LOGITS", "SGLANG_DSA_GFX950_EXACT_PREPARE", "SGLANG_DSA_TOPK_V2_TUNED")),
         None),
        ("dsa-indexer-tp-split",
         any(_on(f) for f in ("SGLANG_DSA_INDEXER_ROW_SPLIT", "SGLANG_DSA_VERIFY_INDEXER_SPLIT",
                              "SGLANG_DSA_DRAFT_INDEXER_SPLIT")),
         need(attn_tp > 1, "attention TP size is 1") or unfused),
        ("dsa-verify-balanced-split", _on("SGLANG_DSA_VERIFY_SPLIT_BALANCED"),
         need(attn_tp == 4, f"built for attention TP 4 (have {attn_tp})") or unfused),
        ("mla-decode-kernels",
         _on("SGLANG_ROCM_BMM_ROPE_DECODE_MAX_M") or _raw_on("SGLANG_SPARSE_MLA_REDUCE_ABSORB"), None),
        ("gluon-moe-glm53",
         _on("SGLANG_GLUON_NEXTN_DECODE") or os.environ.get("SGLANG_GLUON_MOE_DECODE_ROUTER_MAX_M") is not None,
         None),
        ("skinny-gemm",
         any(_on(f) for f in ("SGLANG_SKINNY_BF16_GEMM_MAX_M", "SGLANG_SKINNY_BF16_GEMM_REORDERED",
                              "SGLANG_SKINNY_QB_WQB_PAIR")),
         need(attn_tp == 4, f"tables are keyed to TP4 per-rank shapes (attention TP {attn_tp})")),
        ("fused-ar-rmsnorm",
         _on("SGLANG_ROCM_ONE_KERNEL_AR_RMS") or _on("SGLANG_ROCM_ONE_KERNEL_AR_RMS_V2"),
         need(tp == 4 and attn_dp == 1, f"needs TP4 without DP attention (tp {tp}, attention DP {attn_dp})")),
        ("moe-combine-in-ar", _on("SGLANG_ROCM_MOE_AR_COMBINE"),
         need(tp == 4 and attn_dp == 1, "needs the fused all-reduce + RMSNorm (TP4, no DP attention)")),
        ("eagle-draft",
         any(_on(f) for f in ("SGLANG_ROCM_DRAFT_LM_HEAD_FP8", "SGLANG_GATHER_CAST_LOGITS",
                              "SGLANG_ROCM_DRAFT_TOPK1_SELECT", "SGLANG_LAZY_BUMP_ALLOCATOR"))
         or _raw_on("SGLANG_ROCM_FUSED_DRAFT_PROPOSAL"),
         need(spec.speculative_algorithm is not None, "speculative decoding is off")),
        ("vocab-sharded-draft", _on("SGLANG_VOCAB_SHARD_SPEC_SAMPLING"),
         need(eagle_topk1 and attn_dp == 1, "needs EAGLE topk 1 without DP attention")),
        ("narrow-draft-extend", _on("SGLANG_NARROW_DRAFT_EXTEND"),
         need(eagle_topk1 and attn_dp == 1, "needs EAGLE topk 1 without DP attention")
         or ("disabled under HiSparse" if hisparse else None)),
        ("exact-top-p", _on("SGLANG_ROCM_EXACT_TOP_P"), None),
        ("prefer-quick-reduce", envs.SGLANG_PREFER_QUICK_REDUCE.get(),
         None if os.environ.get("ROCM_QUICK_REDUCE_QUANTIZATION", "FP") == "FP"
         else f"lossy: quick-reduce quantizes large all-reduces to {os.environ['ROCM_QUICK_REDUCE_QUANTIZATION']}"),
    ]


def log_rocm_decode_feature_report() -> None:
    try:
        if get_parallel().tp_rank != 0:
            return
        rows = _features()
    except Exception as e:  # diagnostics only: never block startup
        logger.warning("decode feature report unavailable: %s", e)
        return
    for name, requested, note in rows:
        if not requested:
            state = "off"
        elif note is None:
            state = "requested, preconditions hold"
        elif note.startswith("lossy"):
            state = f"requested ({note})"
        else:
            state = f"requested but inactive: {note}"
        logger.info("[decode-features] %-26s %s", name, state)
