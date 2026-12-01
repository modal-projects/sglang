"""Speculative verify (DFlash and EAGLE) must filter its target distribution
exactly as the pytorch sampler does, so rejection sampling stays lossless."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.sampler import (
    resolve_sampling_backend,
    top_k_top_p_min_p_sampling_from_probs_torch,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

TOP_K_ALL = 1 << 30


def _sampling_info(top_ks, top_ps, min_ps=None, seed=None, vocab=None):
    need_min_p = min_ps is not None
    return SimpleNamespace(
        temperatures=torch.ones(len(top_ks), 1),
        top_ks=torch.tensor(top_ks, dtype=torch.int32),
        top_ps=torch.tensor(top_ps),
        min_ps=torch.tensor(min_ps if need_min_p else [0.0] * len(top_ks)),
        sampling_seed=seed,
        sampling_mask_batch_indices=None,
        facts=SamplingFacts(
            need_top_k=any(k < vocab for k in top_ks),
            need_top_p=any(p < 1.0 for p in top_ps),
            need_min_p=need_min_p,
            max_top_k=max(top_ks) if max(top_ks) < vocab else None,
        ),
    )


def _sampler_support(probs, info, rows_per_request):
    """The renormalized weights the pytorch sampler itself keeps."""
    per_row = lambda t: torch.repeat_interleave(t, rows_per_request, dim=0)
    _, weights, token_ids, _ = top_k_top_p_min_p_sampling_from_probs_torch(
        probs.clone(),
        per_row(info.top_ks),
        per_row(info.top_ps),
        per_row(info.min_ps),
        info.facts.need_min_p,
        None,
        torch.zeros(probs.shape[0], dtype=torch.int64),
        return_filtered_probs=True,
    )
    weights = torch.zeros_like(probs).scatter_(-1, token_ids.long(), weights)
    return weights / weights.sum(-1, keepdim=True)


def _eagle(probs, info, rows_per_request):
    from sglang.srt.speculative.eagle_utils import _filter_verify_target_probs

    return _filter_verify_target_probs(probs.clone(), info, rows_per_request)


def _dflash(probs, info, rows_per_request):
    from sglang.srt.speculative.dflash_utils import (
        build_speculative_verify_target_probs,
    )

    bs = info.top_ks.shape[0]
    return build_speculative_verify_target_probs(
        next_token_logits=probs.log(),
        sampling_info=info,
        draft_token_num=rows_per_request,
        bs=bs,
    ).view(probs.shape)


# Tokens 1 and 2 tie and the top-p cutoff falls between them: the sampler keeps
# exactly one (the first in sort order); a pivot threshold would keep both.
_TIE = torch.tensor([[0.6, 0.2, 0.2, 1e-9]])

CASES = {
    "top_p_tie": (_TIE.repeat(2, 1), dict(top_ks=[TOP_K_ALL], top_ps=[0.7])),
    "top_k": (
        torch.softmax(
            torch.randn(6, 64, generator=torch.Generator().manual_seed(0)) * 3, -1
        ),
        dict(top_ks=[5, 9], top_ps=[0.9, 1.0]),
    ),
    "min_p": (
        torch.softmax(
            torch.randn(4, 32, generator=torch.Generator().manual_seed(1)), -1
        ),
        dict(top_ks=[TOP_K_ALL, 7], top_ps=[1.0, 0.8], min_ps=[0.3, 0.1]),
    ),
}


@pytest.mark.parametrize("verify", [_eagle, _dflash], ids=["eagle", "dflash"])
@pytest.mark.parametrize("case", CASES)
def test_verify_target_probs_match_the_pytorch_sampler(verify, case):
    probs, params = CASES[case]
    vocab = probs.shape[-1]
    info = _sampling_info(**params, vocab=vocab)
    rows_per_request = probs.shape[0] // info.top_ks.shape[0]

    with get_context().override_server_args(sampling_backend="pytorch"):
        target = verify(probs, info, rows_per_request)

    expected = _sampler_support(probs, info, rows_per_request)
    torch.testing.assert_close(target, expected, rtol=0, atol=1e-6)
    assert torch.equal(target > 0, expected > 0)
    if case == "top_p_tie":
        assert (target > 0).sum(-1).tolist() == [2, 2]


def test_seeded_batches_use_the_pytorch_filter_under_any_backend():
    info = _sampling_info(top_ks=[TOP_K_ALL], top_ps=[0.7], seed=torch.ones(1), vocab=4)
    with get_context().override_server_args(sampling_backend="flashinfer"):
        assert resolve_sampling_backend(info) == "pytorch"
        target = _eagle(_TIE.repeat(2, 1), info, 2)
    assert (target > 0).sum(-1).tolist() == [2, 2]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
