"""Decode logits returned in the LM head's dtype, without the fp32 copy."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.configs.glm_loop import GlmLoopTextConfig
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")

# The LM head has more rows than the vocabulary, as when its rows are padded.
ROWS, HIDDEN, VOCAB, LM_HEAD_ROWS = 3, 8, 37, 40


def _decode_logits(*, in_lm_head_dtype):
    """The logits of one LM head, and the graph buffer the forward was given."""
    generator = torch.Generator().manual_seed(0)
    hidden_states = torch.randn((ROWS, HIDDEN), generator=generator).to(
        device="cuda", dtype=torch.bfloat16
    )
    lm_head = torch.nn.Linear(HIDDEN, LM_HEAD_ROWS, bias=False).requires_grad_(False)
    lm_head.weight.copy_(torch.randn((LM_HEAD_ROWS, HIDDEN), generator=generator))
    lm_head.to(device="cuda", dtype=torch.bfloat16)
    graph_buffer = torch.empty((ROWS, VOCAB), dtype=torch.float32, device="cuda")
    config = SimpleNamespace(vocab_size=VOCAB, final_logit_softcapping=None)
    with published_topology():
        output = LogitsProcessor(config)(
            torch.zeros(ROWS, dtype=torch.int64, device="cuda"),
            hidden_states,
            lm_head,
            LogitsMetadata(
                forward_mode=ForwardMode.DECODE,
                next_token_logits_buffer=graph_buffer,
                logits_in_lm_head_dtype=in_lm_head_dtype,
            ),
        )
    return output.next_token_logits, graph_buffer


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class TestLogitsInLmHeadDtype(CustomTestCase):
    @torch.inference_mode()
    def test_glm_loop_suffix_matches_full_prompt(self) -> None:
        config = GlmLoopTextConfig(vocab_size=154880 // 8)
        generator = torch.Generator(device="cuda").manual_seed(54)
        x = torch.empty(20, config.hidden_size, device="cuda", dtype=torch.bfloat16)
        x.normal_(generator=generator)
        weight = x.new_empty(config.vocab_size, config.hidden_size).normal_(
            std=config.hidden_size**-0.5, generator=generator
        )
        ids = torch.arange(len(x), device=x.device)
        head = SimpleNamespace(weight=weight)
        with (
            published_topology(enable_fp32_lm_head=True),
            envs.SGLANG_OPT_GLM_LOOP_BATCH_INVARIANT.override(True),
        ):
            processor = LogitsProcessor(config)
            scores = []
            for start in (0, 15):
                result = processor(
                    ids,
                    x,
                    head,
                    LogitsMetadata(
                        forward_mode=ForwardMode.EXTEND,
                        extend_return_logprob=True,
                        extend_seq_lens_cpu=[len(x)],
                        extend_logprob_start_lens_cpu=[start],
                        extend_logprob_pruned_lens_cpu=[len(x) - start],
                        extend_input_logprob_token_ids_gpu=ids[start:],
                    ),
                )
                result.finalize_input_logprobs()
                scores.append(result.input_token_logprobs)
            self.assertTrue(torch.equal(scores[0][-5:-1], scores[1][:-1]))
            full = result.next_token_logits
            self.assertEqual(full.dtype, torch.float32)
            for rows in (1, 16, 17):
                with self.subTest(rows=rows):
                    buffer = full.new_empty(rows, config.vocab_size)
                    result = processor(
                        ids[-rows:],
                        x[-rows:],
                        head,
                        LogitsMetadata(
                            forward_mode=ForwardMode.DECODE,
                            next_token_logits_buffer=buffer,
                        ),
                    )
                    self.assertIs(result.next_token_logits, buffer)
                    self.assertTrue(torch.equal(buffer[-1:], full))

    def test_same_values_as_the_fp32_copy(self):
        """The reader must not depend on whether the forward copied the logits to fp32."""
        fp32_copy, _ = _decode_logits(in_lm_head_dtype=False)
        logits, graph_buffer = _decode_logits(in_lm_head_dtype=True)
        self.assertEqual(logits.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(logits.float(), fp32_copy))
        # Every graph size writes into the one buffer instead of keeping its own logits.
        self.assertEqual(
            logits.untyped_storage().data_ptr(),
            graph_buffer.untyped_storage().data_ptr(),
        )


if __name__ == "__main__":
    unittest.main()
