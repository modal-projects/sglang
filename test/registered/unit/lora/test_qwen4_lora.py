import unittest
from types import SimpleNamespace

import torch

from sglang.srt.models.qwen4_exp import (
    Qwen4ExpForConditionalGeneration,
    Qwen4ExpVLModel,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestQwen4LoRADimensions(CustomTestCase):
    def test_gated_attention_and_moe_dimensions(self) -> None:
        text = Qwen4ExpVLModel.__new__(Qwen4ExpVLModel)
        torch.nn.Module.__init__(text)
        text.config = SimpleNamespace(
            model_type="qwen4_exp_text",
            hidden_size=2048,
            head_dim=256,
            num_attention_heads=16,
            num_key_value_heads=2,
            num_experts=256,
            moe_intermediate_size=512,
            shared_expert_intermediate_size=512,
            vocab_size=248320,
        )
        model = Qwen4ExpForConditionalGeneration.__new__(
            Qwen4ExpForConditionalGeneration
        )
        torch.nn.Module.__init__(model)
        model.model = text
        for gated, qkv_output in ((True, 9216), (False, 5120)):
            text.config.attn_output_gate = gated
            expected = {
                "qkv_proj": (2048, qkv_output),
                "o_proj": (4096, 2048),
                "gate_up_proj": (2048, 1024),
                "down_proj": (512, 2048),
                "gate_up_proj_moe": (2048, 1024),
                "down_proj_moe": (512, 2048),
                "lm_head": (2048, 248320),
            }
            for name, dimensions in expected.items():
                with self.subTest(gated=gated, module=name):
                    self.assertEqual(model.get_hidden_dim(name, 3), dimensions)
        self.assertTrue(model.should_apply_lora("lm_head"))
        self.assertTrue(model.should_apply_lora("model.layers.3.self_attn.qkv_proj"))
        self.assertFalse(model.should_apply_lora("visual.blocks.0.attn.qkv"))


if __name__ == "__main__":
    unittest.main()
