"""The torch sampler's bounded sort, in-place prefix sum, and identity renormalization
skips must stay bit-exact against the allocating reference forms."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers import sampler as sampler_module
from sglang.srt.layers.sampler import (
    Sampler,
    top_k_top_p_min_p_filter_sorted_probs_torch,
    top_k_top_p_min_p_sampling_from_probs_torch,
)
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.test.test_utils import CustomTestCase

VOCAB_SIZE = 4096
BATCH_SIZE = 8


def _probs(seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.softmax(
        torch.randn(BATCH_SIZE, VOCAB_SIZE, generator=gen) * 3.0, dim=-1
    )


def _run(probs, top_ks, top_ps, min_ps, need_min_p, max_top_k):
    """Return (token ids, the weights handed to multinomial).

    multinomial is replaced by argmax so both sorts can be compared on the same draw.
    """
    seen = {}

    def _argmax(weights, num_samples):
        seen["weights"] = weights.clone()
        return weights.argmax(dim=-1, keepdim=True)

    with mock.patch("torch.multinomial", side_effect=_argmax):
        token_ids = top_k_top_p_min_p_sampling_from_probs_torch(
            probs.clone(),
            top_ks,
            top_ps,
            min_ps,
            need_min_p,
            None,
            torch.zeros(BATCH_SIZE, dtype=torch.int64),
            max_top_k=max_top_k,
        )
    return token_ids, seen["weights"]


class TestTorchSamplingTopKBound(CustomTestCase):
    def test_bounded_sort_matches_full_sort(self):
        cases = (
            # (top_ks, top_ps, min_ps, need_min_p)
            ([20] * BATCH_SIZE, [1.0] * BATCH_SIZE, [0.0] * BATCH_SIZE, False),
            (
                [1, 2, 5, 20, 50, 100, 7, 64],
                [1.0] * BATCH_SIZE,
                [0.0] * BATCH_SIZE,
                False,
            ),
            ([20] * BATCH_SIZE, [0.95, 0.5, 0.8, 1.0] * 2, [0.0] * BATCH_SIZE, False),
            ([40] * BATCH_SIZE, [0.9] * BATCH_SIZE, [0.0, 0.05] * 4, True),
        )
        for i, (top_ks, top_ps, min_ps, need_min_p) in enumerate(cases):
            with self.subTest(case=i):
                probs = _probs(seed=i)
                top_ks = torch.tensor(top_ks, dtype=torch.int32)
                top_ps = torch.tensor(top_ps, dtype=torch.float32)
                min_ps = torch.tensor(min_ps, dtype=torch.float32)
                max_top_k = int(top_ks.max())

                full_ids, full_weights = _run(
                    probs, top_ks, top_ps, min_ps, need_min_p, max_top_k=None
                )
                bounded_ids, bounded_weights = _run(
                    probs, top_ks, top_ps, min_ps, need_min_p, max_top_k=max_top_k
                )

                self.assertEqual(full_weights.shape[-1], VOCAB_SIZE)
                self.assertEqual(bounded_weights.shape[-1], max_top_k)
                self.assertTrue(torch.all(full_weights[:, max_top_k:] == 0))
                torch.testing.assert_close(
                    bounded_weights, full_weights[:, :max_top_k], rtol=0, atol=0
                )
                torch.testing.assert_close(bounded_ids, full_ids, rtol=0, atol=0)

    def test_return_filtered_probs_keeps_full_sort(self):
        probs = _probs(seed=0)
        top_ks = torch.full((BATCH_SIZE,), 20, dtype=torch.int32)

        _, filtered_probs, token_ids, _ = top_k_top_p_min_p_sampling_from_probs_torch(
            probs.clone(),
            top_ks,
            torch.ones(BATCH_SIZE),
            torch.zeros(BATCH_SIZE),
            False,
            None,
            torch.zeros(BATCH_SIZE, dtype=torch.int64),
            return_filtered_probs=True,
            max_top_k=20,
        )
        self.assertEqual(filtered_probs.shape[-1], VOCAB_SIZE)
        self.assertEqual(token_ids.shape[-1], VOCAB_SIZE)


def _min_p_info(need_top_p: bool, need_top_k: bool) -> SamplingBatchInfo:
    return SamplingBatchInfo(
        vocab_size=VOCAB_SIZE,
        device="cpu",
        top_ps=torch.full((BATCH_SIZE,), 0.9 if need_top_p else 1.0),
        top_ks=torch.full(
            (BATCH_SIZE,), 16 if need_top_k else TOP_K_ALL, dtype=torch.int32
        ),
        min_ps=torch.full((BATCH_SIZE,), 0.05),
        facts=SamplingFacts(
            need_top_p=need_top_p, need_top_k=need_top_k, need_min_p=True
        ),
    )


class TestMinPIdentityRenormSkip(CustomTestCase):
    """The flashinfer min-p branch must renormalize only when a row asks for it."""

    def test_only_requested_renorms_run(self):
        probs = _probs(seed=0)
        positions = torch.zeros(BATCH_SIZE, dtype=torch.int64)
        flashinfer_exec = SimpleNamespace(
            kernel=SimpleNamespace(sampling_backend="flashinfer")
        )
        for need_top_p, need_top_k in (
            (False, False),
            (True, False),
            (False, True),
            (True, True),
        ):
            with self.subTest(need_top_p=need_top_p, need_top_k=need_top_k):
                calls = []

                def _record(_probs, _limits, name):
                    calls.append(name)
                    return _probs

                captured = {}

                def _min_p(_probs, min_ps):
                    captured["probs"] = _probs
                    return torch.zeros(BATCH_SIZE, dtype=torch.int32)

                with (
                    mock.patch.object(
                        sampler_module, "get_exec", return_value=flashinfer_exec
                    ),
                    mock.patch.object(
                        sampler_module,
                        "top_p_renorm_prob",
                        mock.Mock(side_effect=lambda p, t: _record(p, t, "top_p")),
                        create=True,
                    ),
                    mock.patch.object(
                        sampler_module,
                        "top_k_renorm_prob",
                        mock.Mock(side_effect=lambda p, t: _record(p, t, "top_k")),
                        create=True,
                    ),
                    mock.patch.object(
                        sampler_module, "min_p_sampling_from_probs", _min_p, create=True
                    ),
                ):
                    Sampler.__new__(Sampler)._sample_from_probs(
                        probs,
                        _min_p_info(need_top_p, need_top_k),
                        positions,
                        simple_sampling_case=False,
                    )

                expected = []
                if need_top_p:
                    expected.append("top_p")
                if need_top_k:
                    expected.append("top_k")
                self.assertEqual(calls, expected)
                self.assertTrue(torch.equal(captured["probs"], probs))
                if not expected:
                    # No renorm means no full [B, V] copy: min-p sees the input.
                    self.assertIs(captured["probs"], probs)


def _reference_filter(probs_sort, top_ks, top_ps, min_ps, need_min_p):
    """The allocating form of the filter, which the in-place form must match."""
    probs_sum = torch.cumsum(probs_sort, dim=-1)
    probs_sort[
        torch.arange(0, probs_sort.shape[-1], device=probs_sort.device).view(1, -1)
        >= top_ks.view(-1, 1)
    ] = 0.0
    excl_sum = (probs_sum - probs_sort).cummax(dim=-1).values
    probs_sort[(top_ps.view(-1, 1) < 1.0) & (excl_sum > top_ps.view(-1, 1))] = 0.0
    if need_min_p:
        min_p_thresholds = probs_sort[:, 0] * min_ps
        probs_sort[probs_sort < min_p_thresholds.view(-1, 1)] = 0.0
    return probs_sort


class TestFilterInPlacePrefixSum(CustomTestCase):
    def test_matches_the_allocating_form_bit_for_bit(self):
        sorted_probs = _probs(seed=5).sort(dim=-1, descending=True).values
        cases = (
            # (top_k, top_p, min_p, need_min_p)
            (TOP_K_ALL, 1.0, 0.0, False),
            (20, 0.9, 0.05, True),
            (TOP_K_ALL, 0.5, 0.0, False),
            (8, 1.0, 0.1, True),
        )
        for i, (top_k, top_p, min_p, need_min_p) in enumerate(cases):
            with self.subTest(case=i):
                top_ks = torch.full((BATCH_SIZE,), top_k, dtype=torch.int32)
                top_ps = torch.full((BATCH_SIZE,), top_p)
                min_ps = torch.full((BATCH_SIZE,), min_p)
                expected = _reference_filter(
                    sorted_probs.clone(), top_ks, top_ps, min_ps, need_min_p
                )
                actual = sorted_probs.clone()
                top_k_top_p_min_p_filter_sorted_probs_torch(
                    actual, top_ks, top_ps, min_ps, need_min_p
                )
                self.assertTrue(torch.equal(actual, expected))


def _cpu_seeded_sampling_available() -> bool:
    """Whether the CPU murmur hash that seeded sampling needs is registered."""
    try:
        import sgl_kernel  # noqa: F401

        torch.ops.sgl_kernel.murmur_hash32_cpu.default
    except Exception:
        return False
    return True


class TestSamplingTokenIdGather(CustomTestCase):
    """Deferring the int32 cast must not change the sampled token ids."""

    TOP_KS = torch.tensor([16, 32, 4, TOP_K_ALL, 8, 64, 2, 12], dtype=torch.int32)
    TOP_PS = torch.tensor([0.9, 1.0] * 4)
    MIN_PS = torch.tensor([0.0, 0.05] * 4)

    def _sample(self, probs, seeds, return_filtered_probs):
        return top_k_top_p_min_p_sampling_from_probs_torch(
            probs.clone(),
            self.TOP_KS,
            self.TOP_PS,
            self.MIN_PS,
            True,
            seeds,
            torch.arange(BATCH_SIZE, dtype=torch.int64),
            return_filtered_probs=return_filtered_probs,
        )

    def test_unseeded_ids_match_with_and_without_filtered_probs(self):
        probs = _probs(seed=7)
        torch.manual_seed(99)
        plain = self._sample(probs, None, False)
        torch.manual_seed(99)
        filtered, _, probs_idx, _ = self._sample(probs, None, True)
        self.assertEqual(plain.dtype, torch.int32)
        self.assertEqual(probs_idx.dtype, torch.int32)
        self.assertTrue(torch.equal(plain, filtered))

    @unittest.skipUnless(
        _cpu_seeded_sampling_available(), "needs sgl_kernel's CPU murmur hash"
    )
    def test_seeded_ids_match_with_and_without_filtered_probs(self):
        probs = _probs(seed=11)
        seeds = torch.arange(BATCH_SIZE, dtype=torch.int64) + 7
        plain = self._sample(probs, seeds, False)
        filtered, _, _, _ = self._sample(probs, seeds, True)
        self.assertEqual(plain.dtype, torch.int32)
        self.assertEqual(filtered.dtype, torch.int32)
        self.assertTrue(torch.equal(plain, filtered))


class TestTopPNonMonotonicCumsum(CustomTestCase):
    """Regression tests for float32 cumsum holes and support_logprobs accounting."""

    @staticmethod
    def _hillis_steele_4(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        assert dim in (-1, x.ndim - 1) and x.shape[-1] == 4
        s1 = x.clone()
        s1[..., 1:] = x[..., 1:] + x[..., :-1]
        s2 = s1.clone()
        s2[..., 2:] = s1[..., 2:] + s1[..., :-2]
        return s2

    @staticmethod
    def _make_sampler(max_tokens: int = 8) -> Sampler:
        sampler = Sampler.__new__(Sampler)
        torch.nn.Module.__init__(sampler)
        sampler.sampling_mask_max_tokens = max_tokens
        sampler.tp_sync_group = None
        sampler.cp_sync_group = None
        return sampler

    def test_hillis_steele_nonmonotonic_cumsum_no_holes(self):
        from sglang.srt.layers.logits_processor import SamplingMaskStatus
        from sglang.srt.layers.sampler import (
            _SamplingMaskCapture,
            top_p_normalize_probs_torch,
        )

        top_p_lt1 = float(torch.tensor(1.0 - 2.0**-23, dtype=torch.float32).item())
        top_p_95 = float(torch.tensor(0.95, dtype=torch.float32).item())
        cases = (
            (
                "top_p_1_skip",
                torch.tensor(
                    [[0.75, 0.25 + 2.0**-24, 2.0**-25, 2.0**-30]], dtype=torch.float32
                ),
                1.0,
                False,
                4,
            ),
            (
                "top_p_1_mixed_batch",
                torch.tensor(
                    [[0.75, 0.25 + 2.0**-24, 2.0**-25, 2.0**-30]], dtype=torch.float32
                ),
                1.0,
                True,
                4,
            ),
            (
                "top_p_lt_1",
                torch.tensor(
                    [[0.75, 0.25 - 2.0**-23 + 2.0**-25, 2.0**-26, 2.0**-31]],
                    dtype=torch.float32,
                ),
                top_p_lt1,
                True,
                2,
            ),
            (
                "top_p_0_95",
                torch.tensor(
                    [[0.5, 0.44999998807907104, 2.2351741790771484e-08, 2.0**-31]],
                    dtype=torch.float32,
                ),
                top_p_95,
                True,
                2,
            ),
        )
        sampler = self._make_sampler()

        for name, probs, top_p, need_top_p, expected_len in cases:
            with self.subTest(case=name):
                raw_excl = self._hillis_steele_4(probs) - probs
                self.assertGreater(raw_excl[0, 2].item(), top_p)
                self.assertLessEqual(raw_excl[0, 3].item(), top_p)

                top_ks = torch.tensor([4], dtype=torch.int32)
                top_ps = torch.tensor([top_p], dtype=torch.float32)
                min_ps = torch.zeros(1, dtype=torch.float32)
                positions = torch.zeros(1, dtype=torch.int64)

                with mock.patch(
                    "sglang.srt.layers.sampler.torch.cumsum",
                    side_effect=self._hillis_steele_4,
                ) as cumsum_mock:
                    sampled, filtered, token_ids, selected_w = (
                        top_k_top_p_min_p_sampling_from_probs_torch(
                            probs.clone(),
                            top_ks,
                            top_ps,
                            min_ps,
                            False,
                            None,
                            positions,
                            return_filtered_probs=True,
                            need_top_p_sampling=need_top_p,
                        )
                    )
                    if not need_top_p:
                        cumsum_mock.assert_not_called()

                    normed = top_p_normalize_probs_torch(probs.clone(), top_ps)

                self.assertTrue(bool((filtered[0, :expected_len] > 0).all().item()))
                self.assertTrue(bool((filtered[0, expected_len:] == 0).all().item()))
                self.assertTrue(bool((normed[0, :expected_len] > 0).all().item()))
                self.assertTrue(bool((normed[0, expected_len:] == 0).all().item()))

                capture = _SamplingMaskCapture(
                    weights=filtered,
                    token_ids=token_ids,
                    selected_weight=selected_w,
                    batch_rows=torch.tensor([0]),
                )
                out = sampler._build_sampling_mask_output(
                    sampled,
                    capture,
                    support_capture_indices=torch.tensor([0]),
                )
                self.assertEqual(out.statuses.tolist(), [SamplingMaskStatus.OK])
                self.assertEqual(out.lengths.tolist(), [expected_len])
                lps = out.support_logprobs[0, :expected_len]
                self.assertEqual(lps.dtype, torch.float32)
                self.assertTrue(bool(torch.isfinite(lps).all().item()))
                self.assertTrue(bool((lps <= 0.0).all().item()))
                self.assertAlmostEqual(
                    float(lps.double().exp().sum().item()), 1.0, places=6
                )
                self.assertEqual(out.selected_logprobs.dtype, torch.float32)
                self.assertTrue(bool((out.selected_logprobs <= 0.0).all().item()))

    def test_top_p_one_never_drops_positive_tokens_from_softmax_rounding(self):
        # _probs(seed=5) produces float32 cumsum(p) - p > 1.0 on multiple rows.
        probs = _probs(seed=5)
        probs_sort = probs.sort(dim=-1, descending=True).values
        raw_excl = probs_sort.cumsum(dim=-1) - probs_sort
        self.assertTrue(bool(((raw_excl > 1.0) & (probs_sort > 0)).any().item()))

        filtered = probs_sort.clone()
        top_k_top_p_min_p_filter_sorted_probs_torch(
            filtered,
            top_ks=torch.full((BATCH_SIZE,), VOCAB_SIZE, dtype=torch.int32),
            top_ps=torch.ones(BATCH_SIZE, dtype=torch.float32),
            min_ps=torch.zeros(BATCH_SIZE, dtype=torch.float32),
            need_min_p_sampling=False,
            need_top_p_sampling=True,
        )
        self.assertTrue(torch.equal(filtered, probs_sort))

    def test_build_sampling_mask_output_tiny_tail_and_invalid_inputs(self):
        from sglang.srt.layers.logits_processor import SamplingMaskStatus
        from sglang.srt.layers.sampler import _SamplingMaskCapture

        sampler = self._make_sampler(max_tokens=4096)
        weights = torch.full((1, 4096), 2.5e-8, dtype=torch.float32)
        weights[0, 0] = 0.5
        weights[0, 4095] = 2.0**-149  # float32 min positive subnormal
        token_ids = torch.arange(4096, dtype=torch.int32).unsqueeze(0)
        out = sampler._build_sampling_mask_output(
            torch.tensor([4095]),
            _SamplingMaskCapture(weights, token_ids, weights[:, 4095], torch.tensor([0])),
            support_capture_indices=torch.tensor([0]),
        )
        self.assertEqual(out.statuses.tolist(), [SamplingMaskStatus.OK])
        self.assertEqual(out.lengths.tolist(), [4096])
        lps = out.support_logprobs[0, :4096]
        self.assertTrue(bool(torch.isfinite(lps).all().item()))
        self.assertTrue(bool((lps <= 0.0).all().item()))
        self.assertAlmostEqual(float(lps.double().exp().sum().item()), 1.0, delta=1e-6)

        sampler_small = self._make_sampler(max_tokens=4)
        for name, bad_weights, bad_ids in (
            (
                "interior_zero_hole",
                torch.tensor([[0.7, 0.0, 0.3, 0.0]], dtype=torch.float32),
                torch.tensor([[0, 1, 2, 3]], dtype=torch.int32),
            ),
            (
                "nan_sorted_capture",
                torch.tensor([[float("nan"), 0.7, 0.3, 0.0]], dtype=torch.float32),
                torch.tensor([[0, 1, 2, 3]], dtype=torch.int32),
            ),
            (
                "nan_vocab_capture",
                torch.tensor([[float("nan"), 0.7, 0.3, 0.0]], dtype=torch.float32),
                None,
            ),
        ):
            with self.subTest(case=name):
                sampled_tok = 0 if name == "interior_zero_hole" else 1
                bad_out = sampler_small._build_sampling_mask_output(
                    torch.tensor([sampled_tok]),
                    _SamplingMaskCapture(
                        weights=bad_weights,
                        token_ids=bad_ids,
                        selected_weight=torch.tensor([0.7], dtype=torch.float32),
                        batch_rows=torch.tensor([0]),
                    ),
                    support_capture_indices=torch.tensor([0]),
                )
                self.assertEqual(bad_out.statuses.tolist(), [SamplingMaskStatus.INVALID])


if __name__ == "__main__":
    unittest.main()
