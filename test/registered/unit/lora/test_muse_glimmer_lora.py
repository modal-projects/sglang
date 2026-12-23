# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Unit tests for Muse Glimmer LoRA target resolution, dims, weight remapping, and vision exclusion."""

import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.configs.muse_glimmer import MuseGlimmerConfig  # noqa: E402
from sglang.srt.layers.vocab_parallel_embedding import (  # noqa: E402
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.lora.lora import LoRAAdapter  # noqa: E402
from sglang.srt.lora.lora_config import (  # noqa: E402
    LoRAConfig,
    get_normalized_target_modules,
)
from sglang.srt.lora.lora_manager import LoRAManager  # noqa: E402
from sglang.srt.lora.lora_slot_weights import (  # noqa: E402
    AdapterFileTensor,
    SlotPlacementTracer,
)
from sglang.srt.lora.mem_pool import _fused_member_slot  # noqa: E402
from sglang.srt.lora.utils import (  # noqa: E402
    _KNOWN_LORA_TARGET_MODULES,
    ATTN_TP_LORA_MODULE_NAMES,
    auto_detect_lora_target_modules,
    get_hidden_dim,
    get_target_module_name,
)
from sglang.srt.models.muse_glimmer import (  # noqa: E402
    MuseGlimmerForCausalLM,
    MuseGlimmerForConditionalGeneration,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _MockLinearBase(torch.nn.Module):
    pass


def _hf_vlm_config() -> MuseGlimmerConfig:
    return MuseGlimmerConfig.from_dict(
        {
            "model_type": "muse_glimmer",
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "text_config": {
                "model_type": "muse_glimmer_text",
                "vocab_size": 202048,
                "hidden_size": 6656,
                "intermediate_size": 19968,
                "num_hidden_layers": 2,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "hidden_activation": "silu",
                "rope_parameters": {"rope_theta": 500000.0},
                "layer_rope_theta": [500000.0, 0.0],
                "layer_types": ["sliding_attention", "full_attention"],
                "final_logit_softcapping": 20.0,
                "qk_scale_factor": 3.87,
                "use_attn_output_gate": True,
            },
            "vision_config": {
                "model_type": "muse_glimmer_vision",
                "hidden_size": 1536,
                "intermediate_size": 8960,
                "num_hidden_layers": 2,
                "num_attention_heads": 16,
                "rope_parameters": {"rope_theta": 10000.0},
                "layer_types": ["window_attention", "full_attention"],
            },
        }
    )


def _mock_muse_glimmer_model(
    cls=MuseGlimmerForConditionalGeneration,
    *,
    include_vision: bool = True,
    include_output_gate: bool = True,
):
    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    model.config = _hf_vlm_config()
    embed = VocabParallelEmbedding.__new__(VocabParallelEmbedding)
    lm_head = ParallelLMHead.__new__(ParallelLMHead)
    modules = [
        ("model.embed_tokens", embed),
        ("model.layers.0.self_attn.qkv_proj", _MockLinearBase()),
        ("model.layers.0.self_attn.o_proj", _MockLinearBase()),
        ("model.layers.0.mlp.gate_up_proj", _MockLinearBase()),
        ("model.layers.0.mlp.down_proj", _MockLinearBase()),
        ("lm_head", lm_head),
    ]
    if include_output_gate:
        modules.insert(
            3, ("model.layers.0.self_attn.output_gate_proj", _MockLinearBase())
        )
    if include_vision:
        modules.extend(
            [
                ("vision_tower.patch_embedder.patch_embedding", _MockLinearBase()),
                ("vision_tower.layers.0.attn.qkv_proj", _MockLinearBase()),
                ("vision_tower.layers.0.attn.out_proj", _MockLinearBase()),
                ("vision_tower.layers.0.attn.proj", _MockLinearBase()),
                ("vision_tower.layers.0.mlp.fc1", _MockLinearBase()),
                ("vision_tower.layers.0.mlp.fc2", _MockLinearBase()),
                ("vision_adapter.fc1", _MockLinearBase()),
                ("vision_adapter.fc2", _MockLinearBase()),
                ("vision_projection", _MockLinearBase()),
            ]
        )
    model.named_modules = lambda: modules
    return model


class TestMuseGlimmerLoRA(CustomTestCase):
    def test_target_normalization_disambiguates_attention_and_mlp_gates(self):
        model = _mock_muse_glimmer_model()

        self.assertIn("output_gate_proj", _KNOWN_LORA_TARGET_MODULES)
        self.assertIn("output_gate_proj", ATTN_TP_LORA_MODULE_NAMES)

        # Bare gate_proj targets only MLP gate_up_proj; self_attn.gate_proj maps
        # to output_gate_proj with zero collision.
        self.assertEqual(
            get_normalized_target_modules(["gate_proj"], base_model=model),
            {"gate_up_proj"},
        )
        self.assertEqual(
            get_normalized_target_modules(
                [
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "self_attn.gate_proj",
                    "mlp.gate_proj",
                    "mlp.up_proj",
                    "mlp.down_proj",
                ],
                base_model=model,
            ),
            {"qkv_proj", "o_proj", "output_gate_proj", "gate_up_proj", "down_proj"},
        )
        self.assertEqual(
            get_normalized_target_modules(
                [
                    "model.language_model.layers.0.self_attn.gate_proj",
                    "model.language_model.layers.0.mlp.gate_proj",
                ],
                base_model=model,
            ),
            {"output_gate_proj", "gate_up_proj"},
        )
        self.assertEqual(
            get_normalized_target_modules(
                ["output_gate_proj", "self_attn.output_gate_proj"],
                base_model=model,
            ),
            {"output_gate_proj"},
        )
        # Shorthand strings stay sentinel until auto_detect_lora_target_modules.
        self.assertEqual(
            get_normalized_target_modules("all", base_model=model), {"all"}
        )
        self.assertEqual(
            get_normalized_target_modules("all-linear", base_model=model), {"all"}
        )

    def test_auto_detect_targets_includes_output_gate_and_excludes_vision(self):
        model = _mock_muse_glimmer_model(include_vision=True, include_output_gate=True)
        with patch("sglang.srt.layers.linear.LinearBase", _MockLinearBase):
            detected = auto_detect_lora_target_modules(model)
        self.assertEqual(
            detected,
            {
                "qkv_proj",
                "o_proj",
                "output_gate_proj",
                "gate_up_proj",
                "down_proj",
                "embed_tokens",
                "lm_head",
            },
        )

        no_gate_model = _mock_muse_glimmer_model(
            include_vision=False, include_output_gate=False
        )
        with patch("sglang.srt.layers.linear.LinearBase", _MockLinearBase):
            detected_no_gate = auto_detect_lora_target_modules(no_gate_model)
        self.assertNotIn("output_gate_proj", detected_no_gate)

    def test_get_hidden_dim_uses_text_dims_for_all_targets(self):
        model = _mock_muse_glimmer_model()
        text_cfg = model.config.get_text_config()
        self.assertEqual(text_cfg.hidden_size, 6656)
        self.assertEqual(text_cfg.num_attention_heads, 32)
        self.assertEqual(text_cfg.num_key_value_heads, 2)
        self.assertEqual(text_cfg.head_dim, 128)
        self.assertEqual(text_cfg.intermediate_size, 19968)

        expected = {
            "qkv_proj": (6656, 128 * (32 + 2 * 2)),
            "o_proj": (32 * 128, 6656),
            "output_gate_proj": (6656, 32 * 128),
            "gate_up_proj": (6656, 19968 * 2),
            "down_proj": (19968, 6656),
            "embed_tokens": (202048, 6656),
            "lm_head": (6656, 202048),
        }
        for module_name, dims in expected.items():
            with self.subTest(module_name=module_name):
                self.assertEqual(
                    get_hidden_dim(module_name, text_cfg, model, layer_idx=0), dims
                )

    def test_peft_adapter_key_normalization_and_slot_routing(self):
        model = _mock_muse_glimmer_model()
        target_modules = {
            "qkv_proj",
            "o_proj",
            "output_gate_proj",
            "gate_up_proj",
            "down_proj",
            "embed_tokens",
            "lm_head",
        }
        prefix = "base_model.model.model.language_model.layers.0."
        raw_tensors = {
            prefix + "self_attn.q_proj.lora_A.weight": torch.full((2, 8), 1.0),
            prefix + "self_attn.k_proj.lora_A.weight": torch.full((2, 8), 2.0),
            prefix + "self_attn.v_proj.lora_A.weight": torch.full((2, 8), 3.0),
            prefix + "self_attn.o_proj.lora_A.weight": torch.full((2, 8), 4.0),
            prefix + "self_attn.gate_proj.lora_A.weight": torch.full((2, 8), 5.0),
            prefix + "self_attn.gate_proj.lora_B.weight": torch.full((8, 2), 6.0),
            prefix + "mlp.gate_proj.lora_A.weight": torch.full((2, 8), 7.0),
            prefix + "mlp.up_proj.lora_A.weight": torch.full((2, 8), 8.0),
            prefix + "mlp.down_proj.lora_A.weight": torch.full((2, 8), 9.0),
            "base_model.model.model.language_model.embed_tokens.lora_embedding_A": torch.full(
                (2, 16), 10.0
            ),
            "base_model.model.lm_head.lora_A.weight": torch.full((2, 8), 11.0),
        }

        adapter = LoRAAdapter(
            uid="muse-glimmer-peft",
            config=LoRAConfig.from_dict(
                dict(
                    peft_type="LORA",
                    r=2,
                    lora_alpha=4,
                    target_modules=[
                        "q_proj",
                        "k_proj",
                        "v_proj",
                        "o_proj",
                        "self_attn.gate_proj",
                        "mlp.gate_proj",
                        "mlp.up_proj",
                        "mlp.down_proj",
                        "embed_tokens",
                        "lm_head",
                    ],
                )
            ),
            base_hf_config=SimpleNamespace(num_hidden_layers=2),
            load_config=None,
            lora_backend=None,
            base_model=model,
        )
        adapter.initialize_weights_from_tensors(raw_tensors)

        mapped_prefix = "base_model.model.model.layers.0."
        layer_weights = adapter.layers[0].weights
        attn_gate_a = mapped_prefix + "self_attn.output_gate_proj.lora_A.weight"
        attn_gate_b = mapped_prefix + "self_attn.output_gate_proj.lora_B.weight"
        mlp_gate_a = mapped_prefix + "mlp.gate_proj.lora_A.weight"
        mlp_up_a = mapped_prefix + "mlp.up_proj.lora_A.weight"
        q_a = mapped_prefix + "self_attn.q_proj.lora_A.weight"
        k_a = mapped_prefix + "self_attn.k_proj.lora_A.weight"
        v_a = mapped_prefix + "self_attn.v_proj.lora_A.weight"
        o_a = mapped_prefix + "self_attn.o_proj.lora_A.weight"
        down_a = mapped_prefix + "mlp.down_proj.lora_A.weight"

        self.assertIn(attn_gate_a, layer_weights)
        self.assertIn(attn_gate_b, layer_weights)
        self.assertIn(mlp_gate_a, layer_weights)
        torch.testing.assert_close(
            layer_weights[attn_gate_a],
            raw_tensors[prefix + "self_attn.gate_proj.lora_A.weight"],
        )
        torch.testing.assert_close(
            layer_weights[mlp_gate_a],
            raw_tensors[prefix + "mlp.gate_proj.lora_A.weight"],
        )

        # Attention output gate routes directly to output_gate_proj; MLP gate_proj
        # routes to gate_up_proj slot 0 and up_proj to slot 1.
        self.assertIsNone(_fused_member_slot(attn_gate_a))
        self.assertEqual(
            get_target_module_name(attn_gate_a, target_modules), "output_gate_proj"
        )
        self.assertEqual(_fused_member_slot(mlp_gate_a), ("gate_up_proj", 0))
        self.assertEqual(_fused_member_slot(mlp_up_a), ("gate_up_proj", 1))
        self.assertEqual(_fused_member_slot(q_a), ("qkv_proj", 0))
        self.assertEqual(_fused_member_slot(k_a), ("qkv_proj", 1))
        self.assertEqual(_fused_member_slot(v_a), ("qkv_proj", 2))
        self.assertEqual(get_target_module_name(o_a, target_modules), "o_proj")
        self.assertEqual(get_target_module_name(down_a, target_modules), "down_proj")

        self.assertIn(
            "base_model.model.model.embed_tokens.lora_embedding_A",
            adapter.embedding_layers,
        )
        self.assertIn("base_model.model.lm_head.lora_A.weight", adapter.embedding_layers)

        # Already-SGLang-named keys are idempotent.
        self.assertEqual(
            MuseGlimmerForCausalLM.remap_lora_weight_name(attn_gate_a), attn_gate_a
        )

        # Verify SlotPlacementTracer (off-loop /update_lora_adapter & BPXZ prepare path)
        # groups language_model.layers.0.* keys under layer 0 and remaps via LoRAAdapter.
        file_tensors = [
            AdapterFileTensor(name, "adapter_model.safetensors", tuple(t.shape))
            for name, t in raw_tensors.items()
        ]
        tracer = SlotPlacementTracer(file_tensors, num_layers=2)
        traced_adapter = LoRAAdapter(
            uid=SlotPlacementTracer.UID,
            config=adapter.config,
            base_hf_config=SimpleNamespace(num_hidden_layers=2),
            load_config=None,
            lora_backend=None,
            base_model=model,
        )
        traced_adapter.initialize_weights_from_tensors(tracer.placeholders(0))
        self.assertIn(attn_gate_a, traced_adapter.layers[0].weights)
        self.assertIn(mlp_gate_a, traced_adapter.layers[0].weights)

    def test_should_apply_lora_excludes_vision_modules(self):
        model = _mock_muse_glimmer_model(include_vision=True, include_output_gate=True)

        for name in (
            "model.layers.0.self_attn.qkv_proj",
            "model.layers.0.self_attn.o_proj",
            "model.layers.0.self_attn.output_gate_proj",
            "model.layers.0.mlp.gate_up_proj",
            "model.layers.0.mlp.down_proj",
        ):
            self.assertTrue(model.should_apply_lora(name), name)

        for name in (
            "vision_tower.patch_embedder.patch_embedding",
            "vision_tower.layers.0.attn.qkv_proj",
            "vision_tower.layers.0.attn.proj",
            "vision_tower.layers.0.mlp.fc1",
            "vision_tower.layers.0.mlp.fc2",
            "vision_adapter.fc1",
            "vision_adapter.fc2",
            "vision_projection",
            "perception_emb_norm",
        ):
            self.assertFalse(model.should_apply_lora(name), name)

        manager = LoRAManager.__new__(LoRAManager)
        manager.base_model = model
        manager.base_hf_config = SimpleNamespace(num_hidden_layers=2)
        manager.target_modules = {
            "qkv_proj",
            "o_proj",
            "output_gate_proj",
            "gate_up_proj",
            "down_proj",
            "embed_tokens",
            "lm_head",
        }
        inkling_module = types.ModuleType("sglang.srt.models.inkling_common.dense_mlp")
        inkling_module.InklingBatchDenseMLP = type("InklingBatchDenseMLP", (), {})

        with (
            patch.object(manager, "set_lora_module", side_effect=lambda name, _: name),
            patch.dict(
                sys.modules,
                {"sglang.srt.models.inkling_common.dense_mlp": inkling_module},
            ),
        ):
            manager.init_lora_modules()

        self.assertEqual(
            set(manager.lora_modules[0]),
            {
                "model.layers.0.self_attn.qkv_proj",
                "model.layers.0.self_attn.o_proj",
                "model.layers.0.self_attn.output_gate_proj",
                "model.layers.0.mlp.gate_up_proj",
                "model.layers.0.mlp.down_proj",
            },
        )
        self.assertEqual(manager.embed_tokens_module, "model.embed_tokens")
        self.assertEqual(manager.lm_head_module, "lm_head")


if __name__ == "__main__":
    unittest.main()
