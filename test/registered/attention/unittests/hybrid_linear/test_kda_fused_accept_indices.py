"""KDA verify scratch is sized by request capacity, independent of Mamba slots."""

import unittest

import torch

from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend
from sglang.srt.layers.attention.linear.kernels.kda_flashinfer import (
    build_fused_accept_indices,
)
from sglang.srt.layers.attention.linear.utils import LinearAttnKernelBackend
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
from sglang.srt.runtime_context import get_context, get_spec
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=11, stage="base-b", runner_config="1-gpu-large")


class TestBuildFusedAcceptIndices(CustomTestCase):
    def test_real_slots_address_their_scratch_rows(self):
        for scratch_steps, draft_token_num in ((4, 4), (8, 4), (33, 33)):
            slots = torch.tensor([20, 33, 17], dtype=torch.int32)
            rows = torch.tensor([1, 3, 2], dtype=torch.int32)
            pool = torch.arange(4, dtype=torch.int32) + 1
            indices, nat = build_fused_accept_indices(
                scratch_rows=rows,
                slots=slots,
                scratch_steps=scratch_steps,
                draft_token_num=draft_token_num,
                accept_lens_pool=pool,
            )
            self.assertEqual(indices.shape, (3, draft_token_num))
            self.assertEqual(indices.dtype, torch.int32)
            step = torch.arange(draft_token_num, dtype=torch.int32)
            expected = rows[:, None] * scratch_steps + step[None, :]
            self.assertTrue(torch.equal(indices, expected))
            self.assertEqual(nat.dtype, torch.int32)
            self.assertTrue(torch.equal(nat, rows + 1))

    def test_padded_slot_rows_stay_fully_negative(self):
        # T == scratch_steps is the tight case: the largest step must still
        # land below zero for slot -1.
        for scratch_steps, draft_token_num in ((4, 4), (8, 8), (8, 4), (33, 33)):
            slots = torch.tensor([2, -1, 5, 0], dtype=torch.int32)
            rows = torch.tensor([3, 4, 2, 0], dtype=torch.int32)
            pool = torch.full((8,), 3, dtype=torch.int32)
            indices, nat = build_fused_accept_indices(
                scratch_rows=rows,
                slots=slots,
                scratch_steps=scratch_steps,
                draft_token_num=draft_token_num,
                accept_lens_pool=pool,
            )
            padded_rows = indices[(slots < 0) | (rows == 0)]
            self.assertTrue(
                (padded_rows < 0).all(),
                f"padded row leaked a non-negative index "
                f"({scratch_steps=}, {draft_token_num=}): {padded_rows.tolist()}",
            )
            real_rows = indices[(slots >= 0) & (rows > 0)]
            self.assertTrue((real_rows >= 0).all())
            # nat gather clamps padded slots in-bounds (value unused).
            self.assertEqual(nat.shape[0], 4)

    def test_nat_gather_reads_pool_values(self):
        slots = torch.tensor([1, 4, -1], dtype=torch.int32)
        pool = torch.tensor([9, 2, 9, 9, 5, 9], dtype=torch.int32)
        _, nat = build_fused_accept_indices(
            scratch_rows=torch.tensor([1, 4, 0]),
            slots=slots,
            scratch_steps=4,
            draft_token_num=4,
            accept_lens_pool=pool,
        )
        self.assertEqual(nat[0].item(), 2)
        self.assertEqual(nat[1].item(), 4)
        # Padded row clamps to pool row 0; the value is never consumed but the
        # gather itself must stay in-bounds.
        self.assertEqual(nat[2].item(), 4)


class TestFusedAcceptPerForwardCache(CustomTestCase):
    """The verify indices are built once per forward and shared by every KDA
    layer. That sharing is only sound while the cache dies with the forward: a
    cache that outlived it would seed the next batch from the previous batch's
    request rows, which is a silent wrong-state bug (no shape or index error).
    """

    def test_adaptive_speculation_requires_committed_state(self) -> None:
        verify = LinearAttnKernelBackend.FLASHINFER
        with get_context().override_server_args(
            speculative_algorithm="EAGLE",
            speculative_adaptive=False,
            disable_radix_cache=True,
            enable_linear_replayssm_spec=False,
        ):
            self.assertTrue(KDAAttnBackend._can_fuse_accept_state(verify))
            with get_spec().override(speculative_adaptive=True):
                self.assertFalse(KDAAttnBackend._can_fuse_accept_state(verify))

    def test_graph_capture_rebuilds_warmup_indices(self) -> None:
        backend = KDAAttnBackend.__new__(KDAAttnBackend)
        backend.accept_lens_pool = torch.tensor([1, 2, 3], dtype=torch.int32)
        metadata = ForwardMetadata(
            query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
            mamba_cache_indices=torch.tensor([15], dtype=torch.int32),
        )
        backend.forward_metadata = metadata
        rows = torch.tensor([1], dtype=torch.int32)
        scratch = torch.empty(3, 4)

        def gather() -> tuple[torch.Tensor, torch.Tensor]:
            return backend._fused_accept_indices(
                scratch_rows=rows,
                cache_indices=metadata.mamba_cache_indices,
                query_start_loc=metadata.query_start_loc,
                intermediate_state_cache=scratch,
                draft_token_num=4,
            )

        indices, accepted = gather()
        self.assertIs(gather()[0], indices)
        self.assertIs(gather()[1], accepted)
        rows.fill_(2)
        backend.init_forward_metadata_in_graph(None)
        self.assertIsNone(metadata.fused_accept_state_indices)
        self.assertIsNone(metadata.fused_accept_num_accepted)
        indices, accepted = gather()
        self.assertEqual(indices.tolist(), [[8, 9, 10, 11]])
        self.assertEqual(accepted.tolist(), [3])

    def test_metadata_starts_uncached(self):
        """A forward's metadata must arrive with no indices carried over: the
        backend keys 'build once' on these being None."""
        metadata = ForwardMetadata(
            query_start_loc=torch.zeros(2, dtype=torch.int32),
            mamba_cache_indices=torch.zeros(1, dtype=torch.int32),
        )
        self.assertIsNone(metadata.fused_accept_state_indices)
        self.assertIsNone(metadata.fused_accept_num_accepted)


if __name__ == "__main__":
    unittest.main()
