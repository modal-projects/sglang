"""Qwen4-exp PLE hashes placeholder ids at media positions, not radix pad values."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from sglang.srt.managers.schedule_batch import (
    MM_PAD_SHIFT_VALUE,
    MultimodalDataItem,
    MultimodalInputs,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.models.qwen3_vl import Qwen3VLForConditionalGeneration
from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration
from sglang.srt.multimodal.modality import Modality
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

IMAGE_ID, VIDEO_ID, LAST_VOCAB_ID = 248056, 248057, 248319
IMAGE_PADS = (MM_PAD_SHIFT_VALUE + 7, MM_PAD_SHIFT_VALUE + (1 << 61))
VIDEO_PAD = MM_PAD_SHIFT_VALUE + 3


def _forward_batch(mode: ForwardMode, input_ids: torch.Tensor) -> SimpleNamespace:
    mm_inputs = MultimodalInputs(
        mm_items=[
            MultimodalDataItem(
                modality=Modality.IMAGE, pad_value=IMAGE_PADS[0], pad_values=IMAGE_PADS
            ),
            MultimodalDataItem(modality=Modality.VIDEO, pad_value=VIDEO_PAD),
        ],
        im_token_id=IMAGE_ID,
        video_token_id=VIDEO_ID,
    )
    batch = SimpleNamespace(
        forward_mode=mode,
        _original_forward_mode=None,
        input_ids=input_ids,
        mm_inputs=[None, mm_inputs],
    )
    batch.contains_mm_inputs = lambda: any(
        item is not None for item in batch.mm_inputs or []
    )
    return batch


class TestQwen4ExpPlaceholderIds(CustomTestCase):
    def _ids_the_language_model_reads(self, mode: ForwardMode) -> list:
        model = Qwen4ExpForConditionalGeneration.__new__(
            Qwen4ExpForConditionalGeneration
        )
        nn.Module.__init__(model)
        model.model = SimpleNamespace(last_hc_hidden_states=None)
        input_ids = torch.tensor(
            [11, *IMAGE_PADS, IMAGE_PADS[0], 12, VIDEO_PAD, 0, MM_PAD_SHIFT_VALUE + 5]
        )
        forward_batch = _forward_batch(mode, input_ids)
        seen = {}

        def multimodal_routine(self, input_ids, forward_batch, **kwargs):
            input_ids.clamp_(min=0, max=LAST_VOCAB_ID)
            forward_batch.mm_inputs = None
            seen["ids"] = forward_batch.input_ids.tolist()

        with mock.patch.object(
            Qwen3VLForConditionalGeneration, "forward", multimodal_routine
        ):
            model.forward(
                input_ids=input_ids, positions=None, forward_batch=forward_batch
            )
        self.assertIs(forward_batch.input_ids, input_ids)
        return seen["ids"]

    def test_prefill_reads_each_modality_placeholder_at_its_pad_values(self):
        self.assertEqual(
            self._ids_the_language_model_reads(ForwardMode.EXTEND),
            [11, IMAGE_ID, IMAGE_ID, IMAGE_ID, 12, VIDEO_ID, 0, MM_PAD_SHIFT_VALUE + 5],
        )

    def test_decode_reads_the_batch_ids_unchanged(self):
        self.assertEqual(
            self._ids_the_language_model_reads(ForwardMode.DECODE),
            [11, *[LAST_VOCAB_ID] * 3, 12, LAST_VOCAB_ID, 0, LAST_VOCAB_ID],
        )


if __name__ == "__main__":
    unittest.main()
