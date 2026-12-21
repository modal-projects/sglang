import math

import torch

from sglang.srt.layers.logits_processor import SamplingMaskStatus
from sglang.srt.speculative.spec_sampling_mask import SpeculativeSamplingMaskCapture


def test_sampling_support_is_packed_for_committed_tokens():
    capture = SpeculativeSamplingMaskCapture(
        target_probs=torch.tensor(
            [
                [
                    [0.0, 0.25, 0.0, 0.75, 0.0],
                    [0.1, 0.0, 0.2, 0.0, 0.7],
                    [1.0, 0.0, 0.0, 0.0, 0.0],
                ],
                [
                    [0.0, 0.0, 0.4, 0.6, 0.0],
                    [0.0, 1.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0, 0.0],
                ],
            ]
        ),
        batch_indices=torch.tensor([0]),
        max_top_k=5,
    )

    output = capture.build_output(
        out_tokens=torch.tensor([[3, 4, 0], [3, 1, 2]]),
        commit_lens=torch.tensor([2, 3]),
    )

    assert output.num_accept_tokens.tolist() == [2]
    assert output.lengths.tolist() == [[2, 3, 1]]
    assert set(output.token_ids[0, 0, :2].tolist()) == {1, 3}
    assert set(output.token_ids[0, 1, :3].tolist()) == {0, 2, 4}
    assert math.isclose(
        output.selected_logprobs[0, 0].item(), math.log(0.75), rel_tol=1e-6
    )
    assert math.isclose(
        output.selected_logprobs[0, 1].item(), math.log(0.7), rel_tol=1e-6
    )
    assert output.statuses.tolist() == [
        [SamplingMaskStatus.OK, SamplingMaskStatus.OK, SamplingMaskStatus.OK]
    ]


def test_mixed_greedy_rows_emit_singleton_support():
    capture = SpeculativeSamplingMaskCapture(
        target_probs=torch.tensor(
            [
                [[0.0, 0.25, 0.0, 0.75]],
                [[0.0, 0.25, 0.0, 0.75]],
            ]
        ),
        batch_indices=torch.tensor([0, 1]),
        max_top_k=4,
        greedy_mask=torch.tensor([True, False]),
    )

    output = capture.build_output(
        out_tokens=torch.tensor([[3], [3]]),
        commit_lens=torch.tensor([1, 1]),
    )

    assert output.token_ids[0, 0, :1].tolist() == [3]
    assert output.lengths[0].tolist() == [1]
    assert output.selected_logprobs[0].tolist() == [0.0]
    assert set(output.token_ids[1, 0, :2].tolist()) == {1, 3}
    assert output.lengths[1].tolist() == [2]


def test_zero_selected_probability_is_invalid():
    capture = SpeculativeSamplingMaskCapture(
        target_probs=torch.tensor([[[0.0, 1.0]]]),
        batch_indices=torch.tensor([0]),
        max_top_k=2,
    )

    output = capture.build_output(
        out_tokens=torch.tensor([[0]]),
        commit_lens=torch.tensor([1]),
    )

    assert output.statuses.tolist() == [[SamplingMaskStatus.INVALID]]


def test_support_logprobs_follow_requested_rows_and_token_order():
    capture = SpeculativeSamplingMaskCapture(
        target_probs=torch.tensor([[[0.25, 0.75]], [[0.4, 0.6]]]),
        batch_indices=torch.tensor([0, 1]),
        max_top_k=2,
        support_capture_indices=torch.tensor([1]),
    )
    output = capture.build_output(
        out_tokens=torch.tensor([[1], [0]]), commit_lens=torch.tensor([1, 1])
    )
    assert output.support_logprobs.shape == (1, 1, 2)
    probabilities = torch.tensor([0.4, 0.6])[output.token_ids[1].long()]
    torch.testing.assert_close(output.support_logprobs[0].exp(), probabilities)


def test_greedy_support_logprobs_are_zero():
    capture = SpeculativeSamplingMaskCapture(
        target_probs=None,
        batch_indices=torch.tensor([0]),
        max_top_k=1,
        support_capture_indices=torch.tensor([0]),
    )
    output = capture.build_output(
        out_tokens=torch.tensor([[3, 4]]), commit_lens=torch.tensor([2])
    )
    assert output.support_logprobs.tolist() == [[[0.0], [0.0]]]
    assert output.token_ids.tolist() == [[[3], [4]]]


def test_eagle_accept_index_packs_tree_path_and_support_logprobs():
    # Batch size 2, draft_token_num 3, max_tree_depth 2; req 0 selects slots [0, 2], req 1 selects [3, -1].
    target_probs = torch.tensor(
        [
            [
                [0.0, 0.2, 0.8, 0.0],
                [0.5, 0.5, 0.0, 0.0],
                [0.1, 0.0, 0.0, 0.9],
            ],
            [
                [0.0, 0.3, 0.7, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
            ],
        ]
    )
    predict = torch.tensor([2, 0, 3, 2, 0, 0], dtype=torch.int32)
    accept_index = torch.tensor([[0, 2], [3, -1]], dtype=torch.int32)
    capture = SpeculativeSamplingMaskCapture(
        target_probs=target_probs,
        batch_indices=torch.tensor([0, 1]),
        max_top_k=4,
        greedy_mask=torch.tensor([False, True]),
        support_capture_indices=torch.tensor([0]),
    )
    output = capture.build_output(
        out_tokens=predict,
        commit_lens=torch.tensor([2, 1]),
        accept_index=accept_index,
    )
    assert output.num_accept_tokens.tolist() == [2, 1]
    assert output.lengths[0].tolist() == [2, 2]
    assert output.lengths[1, 0].item() == 1
    assert math.isclose(output.selected_logprobs[0, 0].item(), math.log(0.8), rel_tol=1e-6)
    assert math.isclose(output.selected_logprobs[0, 1].item(), math.log(0.9), rel_tol=1e-6)
    assert output.selected_logprobs[1, 0].item() == 0.0
    assert output.support_logprobs.shape == (1, 2, 4)
    torch.testing.assert_close(
        output.support_logprobs[0, 0, :2].exp(),
        torch.tensor([0.8, 0.2]),
    )
    torch.testing.assert_close(
        output.support_logprobs[0, 1, :2].exp(),
        torch.tensor([0.9, 0.1]),
    )


def test_support_logprobs_renormalize_fp32_overshoot():
    # FlashInfer top_k/top_p renorm can emit probabilities slightly > 1.0 or off-sum by ~1e-4.
    capture = SpeculativeSamplingMaskCapture(
        target_probs=torch.tensor([[[1.0000002, 0.0, 0.0]]]),
        batch_indices=torch.tensor([0]),
        max_top_k=3,
        support_capture_indices=torch.tensor([0]),
    )
    output = capture.build_output(
        out_tokens=torch.tensor([[0]]), commit_lens=torch.tensor([1])
    )
    assert output.selected_logprobs[0, 0].item() <= 0.0
    assert output.support_logprobs[0, 0, 0].item() <= 0.0
    assert math.isclose(output.support_logprobs[0, 0, 0].exp().item(), 1.0, abs_tol=1e-6)

