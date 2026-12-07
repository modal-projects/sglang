"""Vocab-sharded draft distribution for EAGLE chain rejection sampling under TP (SGLANG_VOCAB_SHARD_SPEC_SAMPLING=1).

The draft lm_head is vocab-parallel. Instead of all-gathering every draft step's logits to vocab width, each rank keeps
its shard: the draft proposal exchanges per-split statistics only (bit-identical X, q(X) and q slices; see
kernels/ops/speculative/vocab_shard_sampling.py) and the draft distribution stays sharded, laid out
``[bs, steps, S + QX_PAD]`` with q(X) in column S. The verify's target side is unchanged; the chain sampler reads
q(X) from column S and all-gathers only the q row at the first rejected position.

SGLANG_VOCAB_SHARD_SPEC_SAMPLING_CHECK=N (eager only, e.g. with --disable-cuda-graph) also runs the gathered path on
the same inputs for N draft proposals and N verify calls and counts differing outputs.
"""

import contextlib
import logging
from typing import Optional
from sglang.srt.environ import envs

import torch

from sglang.kernels.ops.speculative.vocab_shard_sampling import (
    QX_PAD,
    chain_speculative_sampling_sharded,
    reference_draft_proposal,
    shard_splits,
    sharded_draft_proposal,
)

logger = logging.getLogger(__name__)

_REQUESTED = envs.SGLANG_VOCAB_SHARD_SPEC_SAMPLING.get()
_CHECK = envs.SGLANG_VOCAB_SHARD_SPEC_SAMPLING_CHECK.get()
_CHECK_LOG_EVERY = 200


class _State:
    vocab: Optional[int] = None  # set by configure() when the sharded path is on
    shard_width: Optional[int] = None
    rank: int = 0
    world: int = 1
    group = None
    draft_logits_sharded: bool = False
    check = {
        "draft_calls": 0, "draft_rows": 0, "draft_diff_rows": 0, "draft_x_diff": 0, "draft_qx_diff": 0,
        "draft_q_diff_bytes": 0,
        "verify_calls": 0, "verify_rows": 0, "verify_req": 0, "verify_diff_req": 0, "verify_rank0_disagree": 0,
    }


def requested() -> bool:
    return _REQUESTED


def configure(*, vocab: int, shard_width: int, tp_group, reason_off: Optional[str]) -> bool:
    """Turn the sharded path on for this process; called once by the draft worker before graph capture."""
    world = tp_group.world_size
    if reason_off is None and shard_splits(vocab, shard_width, world) is None:
        reason_off = f"vocab {vocab} / shard {shard_width} / tp {world} does not tile the 64 proposal splits"
    if reason_off is not None:
        logger.warning("SGLANG_VOCAB_SHARD_SPEC_SAMPLING off: %s", reason_off)
        return False
    _State.vocab, _State.shard_width = vocab, shard_width
    _State.rank, _State.world, _State.group = tp_group.rank_in_group, world, tp_group
    logger.info(
        "Vocab-sharded speculative sampling on: vocab %d, shard %d, tp %d, check %d", vocab, shard_width, world,
        _CHECK,
    )
    return True


def shard_width() -> Optional[int]:
    return _State.shard_width


@contextlib.contextmanager
def draft_logits_sharded(active: bool):
    """While active, the draft LogitsProcessor returns its local vocab shard instead of gathering."""
    prev = _State.draft_logits_sharded
    _State.draft_logits_sharded = bool(active) and _State.shard_width is not None
    try:
        yield
    finally:
        _State.draft_logits_sharded = prev


def draft_logits_sharded_active() -> bool:
    return _State.draft_logits_sharded


def is_shard_logits(logits: torch.Tensor) -> bool:
    return (
        _State.shard_width is not None
        and logits.dim() == 2
        and logits.shape[-1] == _State.shard_width
        and logits.shape[-1] != _State.vocab
    )


def is_sharded_draft_probs(draft_probs: Optional[torch.Tensor]) -> bool:
    return (
        draft_probs is not None
        and _State.shard_width is not None
        and draft_probs.dim() == 3
        and draft_probs.shape[-1] == _State.shard_width + QX_PAD
    )


def as_shard_probs(probs: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """A draft distribution in this rank's columns: vocab-width ones (e.g. the prefill draft extend's) are sliced."""
    s = _State.shard_width
    if probs is None or s is None or probs.shape[-1] == s:
        return probs
    assert probs.shape[-1] == _State.vocab, probs.shape
    return probs[..., _State.rank * s : (_State.rank + 1) * s].contiguous()


def new_draft_probs(batch_size: int, steps: int, device) -> torch.Tensor:
    return torch.empty(
        (batch_size, steps, _State.shard_width + QX_PAD), dtype=torch.float32, device=device
    )


def _all_gather(out: torch.Tensor, inp: torch.Tensor):
    _State.group.all_gather_into_tensor(out, inp)


def _checking() -> bool:
    return _CHECK > 0 and not torch.cuda.is_current_stream_capturing()


def sample_draft_proposal_sharded(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: Optional[torch.Tensor],
    probs_out: Optional[torch.Tensor] = None,
    qx_out: Optional[torch.Tensor] = None,
):
    """(q shard [bs, S], q(X) [bs, 1], X [bs, 1]) from this rank's draft logits shard."""
    probs, qx, x, draws = sharded_draft_proposal(
        logits, temperatures.reshape(-1).contiguous(), top_ks, _State.vocab, _State.rank, _State.world,
        _all_gather, probs_out=probs_out, qx_out=qx_out,
    )
    if _checking() and _State.check["draft_calls"] < _CHECK:
        _check_draft(logits, temperatures, top_ks, draws, probs, qx, x)
    return probs, qx, x


def _gather_cols(local: torch.Tensor) -> torch.Tensor:
    """[rows, S] per rank -> vocab-major [rows, world * S]."""
    rows, s = local.shape
    out = torch.empty((_State.world, rows, s), dtype=local.dtype, device=local.device)
    _all_gather(out.view(-1, s), local.contiguous())
    return out.permute(1, 0, 2).reshape(rows, _State.world * s)


def _check_draft(logits, temperatures, top_ks, draws, probs, qx, x):
    """Gathered-path proposal on the stitched logits and the stitched draws this path consumed."""
    s, r = _State.shard_width, _State.rank
    full_logits = _gather_cols(logits).float()
    full_draws = _gather_cols(draws[:, r * s : (r + 1) * s])
    ref_probs, ref_qx, ref_x = reference_draft_proposal(
        full_logits, temperatures.reshape(-1).contiguous(), top_ks, full_draws
    )
    x_diff = (ref_x.view(-1) != x.view(-1))
    qx_diff = (ref_qx.view(-1).view(torch.int32) != qx.reshape(-1).view(torch.int32))
    q_diff = (ref_probs[:, r * s : (r + 1) * s].view(torch.int32) != probs.view(torch.int32))
    c = _State.check
    c["draft_calls"] += 1
    c["draft_rows"] += logits.shape[0]
    c["draft_diff_rows"] += int((x_diff | qx_diff | q_diff.any(dim=-1)).sum().item())
    c["draft_x_diff"] += int(x_diff.sum().item())
    c["draft_qx_diff"] += int(qx_diff.sum().item())
    c["draft_q_diff_bytes"] += 4 * int(q_diff.sum().item())
    _maybe_log("draft_calls")


def chain_sampling_sharded(
    *,
    predicts,
    accept_index,
    accept_token_num,
    candidates,
    retrive_index,
    uniform_samples,
    uniform_samples_for_final_sampling,
    target_probs,
    draft_probs,
):
    """Chain rejection sampling (non-block) against the sharded draft distribution; same outputs as the gathered path."""
    if _checking() and _State.check["verify_calls"] < _CHECK:
        ref = (predicts.clone(), accept_index.clone(), accept_token_num.clone())
    else:
        ref = None
    acc0 = chain_speculative_sampling_sharded(
        predicts, accept_index, accept_token_num, candidates, retrive_index, uniform_samples,
        uniform_samples_for_final_sampling, target_probs, draft_probs, _State.shard_width, _State.rank,
        _State.world, _all_gather,
    )
    if ref is not None:
        _check_verify(ref, predicts, accept_index, accept_token_num, acc0, candidates, retrive_index,
                      uniform_samples, uniform_samples_for_final_sampling, target_probs, draft_probs)


def _check_verify(ref, predicts, accept_index, accept_token_num, acc0, candidates, retrive_index, uniform_samples,
                  uniform_samples_final, target_probs, draft_probs):
    from sglang.kernels.ops.speculative.reject_sampling import chain_speculative_sampling_triton

    bs, steps, _ = draft_probs.shape
    s = _State.shard_width
    full_q = _gather_cols(draft_probs[:, :, :s].reshape(bs * steps, s)).view(bs, steps, -1)
    ref_pred, ref_acc_idx, ref_acc_num = ref
    chain_speculative_sampling_triton(
        predicts=ref_pred, accept_index=ref_acc_idx, accept_token_num=ref_acc_num, candidates=candidates,
        retrive_index=retrive_index, retrive_next_token=None, retrive_next_sibling=None,
        uniform_samples=uniform_samples, uniform_samples_for_final_sampling=uniform_samples_final,
        target_probs=target_probs, draft_probs=full_q, threshold_single=1.0, threshold_acc=1.0, deterministic=True,
    )
    pred_bad = (ref_pred.view(bs, -1) != predicts.view(bs, -1)).any(dim=-1)
    bad = pred_bad | (ref_acc_idx != accept_index).any(dim=-1) | (ref_acc_num != accept_token_num)
    c = _State.check
    c["verify_calls"] += 1
    c["verify_rows"] += int(target_probs.shape[0] * target_probs.shape[1])
    c["verify_req"] += bs
    c["verify_diff_req"] += int(bad.sum().item())
    c["verify_rank0_disagree"] += int((acc0 != accept_token_num).sum().item())
    _maybe_log("verify_calls")


def _maybe_log(key):
    c = _State.check
    if c[key] % _CHECK_LOG_EVERY == 0 or c[key] == _CHECK:
        logger.info("VSCHECK rank=%d %s", _State.rank, " ".join(f"{k}={v}" for k, v in c.items()))
