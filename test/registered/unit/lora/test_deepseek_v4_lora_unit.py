"""Unit tests for DeepSeek-V4 and GLM-5.3 LoRA target mapping, normalization, and quantized handoffs.

Usage:
    python -m pytest test/registered/unit/lora/test_deepseek_v4_lora_unit.py -v
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.arg_groups.fields.lora import SUPPORTED_LORA_TARGET_MODULES
from sglang.srt.environ import envs
from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
from sglang.srt.layers.quantization.fp8_utils import Mxfp8DenseGemmBackend
from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput
from sglang.srt.lora import deepseek_v4_targets as v4_lora
from sglang.srt.lora.layers import (
    BaseLayerWithLoRA,
    ReplicatedLinearWithLoRA,
    check_lora_input,
)
from sglang.srt.lora.lora import LoRAAdapter
from sglang.srt.lora.lora_config import LoRAConfig, get_normalized_target_modules
from sglang.srt.lora.lora_manager import LoRAManager
from sglang.srt.lora.utils import get_target_module_name
from sglang.srt.models.deepseek_v2 import DeepseekV2MLP, DeepseekV2MoE
from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM, MQALayer
from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration

PHASE1_TARGETS = ["wq_a", "wkv", "wq_b", "wo_b", "w1", "w2", "w3"]
PHASE1_MODULES = {
    "self_attn.wqkv_a",
    "self_attn.wq_b",
    "self_attn.wo_b",
    "shared_experts.gate_up_proj",
    "shared_experts.down_proj",
}
V4_ALIASES = SimpleNamespace(lora_target_module_aliases=v4_lora.TARGET_MODULE_ALIASES)

V41_DIMS = dict(
    hidden_size=5120,
    q_lora_rank=1280,
    head_dim=512,
    num_attention_heads=64,
    o_groups=8,
    o_lora_rank=1024,
    moe_intermediate_size=2304,
    n_shared_experts=1,
    num_hidden_layers=2,
    vocab_size=129280,
)


def _small_config():
    return SimpleNamespace(
        hidden_size=16,
        q_lora_rank=6,
        head_dim=4,
        num_attention_heads=2,
        o_groups=2,
        o_lora_rank=3,
        moe_intermediate_size=5,
        n_shared_experts=1,
        num_hidden_layers=2,
        vocab_size=32,
    )


def _make_v4_model(config):
    model = object.__new__(DeepseekV4ForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = config
    model.quant_config = None
    model.num_fused_shared_experts = 0
    model.model = None
    return model


def _mxfp8_linear():
    linear = torch.nn.Linear(16, 8, bias=False)
    method = Fp8LinearMethod.__new__(Fp8LinearMethod)
    method.mxfp8_dense_backend = Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL
    method.use_mxfp8 = True
    method.block_fp8_as_mxfp8 = False
    linear.quant_method = method
    return linear


def _mqa_layer(**linears):
    layer = object.__new__(MQALayer)
    torch.nn.Module.__init__(layer)
    layer.fuse_wqa_wkv = True
    for name, linear in linears.items():
        setattr(layer, name, linear)
    return layer


class TestTargetNormalization(unittest.TestCase):
    def test_parent_qualified_cli_and_idempotent_targets(self):
        cli = [
            "attn.wq_a",
            "attn.wkv",
            "attn.wq_b",
            "attn.wo_b",
            "ffn.shared_experts.w1",
            "ffn.shared_experts.w2",
            "ffn.shared_experts.w3",
        ]
        self.assertTrue(set(cli) <= set(SUPPORTED_LORA_TARGET_MODULES))
        self.assertEqual(get_normalized_target_modules(cli, V4_ALIASES), PHASE1_MODULES)
        # Already-normalized names (e.g. error-hint suggestions) round-trip idempotently.
        self.assertEqual(
            get_normalized_target_modules(sorted(PHASE1_MODULES), V4_ALIASES),
            PHASE1_MODULES,
        )

    def test_other_models_keep_generic_mapping(self):
        self.assertEqual(get_normalized_target_modules(["wq_b"]), {"indexer.wq_b"})
        self.assertEqual(
            get_normalized_target_modules(["gate_proj"], torch.nn.Linear(1, 1)),
            {"gate_up_proj"},
        )

    def test_targets_respect_segment_boundaries(self):
        targets = get_normalized_target_modules(PHASE1_TARGETS, V4_ALIASES)
        expected = {
            "model.layers.3.self_attn.wqkv_a": "self_attn.wqkv_a",
            "model.layers.3.self_attn.wq_b": "self_attn.wq_b",
            "model.layers.3.self_attn.wo_b": "self_attn.wo_b",
            "model.layers.3.mlp.shared_experts.gate_up_proj": (
                "shared_experts.gate_up_proj"
            ),
            "model.layers.3.mlp.shared_experts.down_proj": "shared_experts.down_proj",
        }
        for module_name, target in expected.items():
            self.assertEqual(get_target_module_name(module_name, targets), target)

        colliding = [
            "model.layers.3.self_attn.indexer.wq_b",
            "model.layers.3.self_attn.indexer.compressor.wkv",
            "model.layers.3.engram.wkv",
            "model.layers.3.mlp.experts.0.w1",
            "model.layers.3.mlp.experts.0.gate_up_proj",
            "model.layers.3.mlp.experts.0.down_proj",
        ]
        for module_name in colliding:
            with self.assertRaises(ValueError):
                get_target_module_name(module_name, targets)

        # GLM-5.3 b_proj must not match f_b_proj / g_b_proj / q_b_proj / kv_b_proj.
        for other in ("f_b_proj", "g_b_proj", "q_b_proj", "kv_b_proj"):
            with self.assertRaises(ValueError):
                get_target_module_name(
                    f"model.layers.0.self_attn.{other}.lora_A.weight", {"b_proj"}
                )
        self.assertEqual(
            get_target_module_name(
                "model.layers.0.self_attn.b_proj.lora_A.weight", {"b_proj"}
            ),
            "b_proj",
        )


class TestFuseWqaWkv(unittest.TestCase):
    prefix = "base_model.model.layers.0.self_attn"

    def test_stacked_slices_reproduce_each_projection(self):
        torch.manual_seed(0)
        hidden, q_dim, kv_dim, r = 8, 6, 4, 2
        aq, bq = torch.randn(r, hidden), torch.randn(q_dim, r)
        akv, bkv = torch.randn(r, hidden), torch.randn(kv_dim, r)
        weights = {
            f"{self.prefix}.wq_a.lora_A.weight": aq,
            f"{self.prefix}.wq_a.lora_B.weight": bq,
            f"{self.prefix}.wkv.lora_A.weight": akv,
            f"{self.prefix}.wkv.lora_B.weight": bkv,
        }
        v4_lora.fuse_wqa_wkv_weights(weights, q_dim, kv_dim)
        self.assertEqual(
            set(weights),
            {
                f"{self.prefix}.wqkv_a.lora_A.weight",
                f"{self.prefix}.wqkv_a.lora_B.weight",
            },
        )
        af = weights[f"{self.prefix}.wqkv_a.lora_A.weight"]
        bf = weights[f"{self.prefix}.wqkv_a.lora_B.weight"]
        x = torch.randn(3, hidden)
        got = torch.cat((x @ af[:r].T @ bf[:q_dim].T, x @ af[r:].T @ bf[q_dim:].T), 1)
        want = torch.cat((x @ aq.T @ bq.T, x @ akv.T @ bkv.T), 1)
        torch.testing.assert_close(got, want)

    def test_missing_side_is_zero(self):
        hidden, q_dim, kv_dim, r = 8, 6, 4, 2
        akv, bkv = torch.ones(r, hidden), torch.ones(kv_dim, r)
        weights = {
            f"{self.prefix}.wkv.lora_A.weight": akv,
            f"{self.prefix}.wkv.lora_B.weight": bkv,
        }
        v4_lora.fuse_wqa_wkv_weights(weights, q_dim, kv_dim)
        af = weights[f"{self.prefix}.wqkv_a.lora_A.weight"]
        bf = weights[f"{self.prefix}.wqkv_a.lora_B.weight"]
        self.assertTrue(torch.equal(af[:r], torch.zeros_like(akv)))
        self.assertTrue(torch.equal(af[r:], akv))
        self.assertTrue(torch.equal(bf[:q_dim], torch.zeros(q_dim, r)))
        self.assertTrue(torch.equal(bf[q_dim:], bkv))


class TestModelHooks(unittest.TestCase):
    def setUp(self):
        self.model = _make_v4_model(SimpleNamespace(**V41_DIMS))

    def test_validation(self):
        targets = get_normalized_target_modules(PHASE1_TARGETS, self.model)
        parallel = SimpleNamespace(attn_cp_size=1)
        with (
            mock.patch(
                "sglang.srt.models.deepseek_v4.get_parallel", return_value=parallel
            ),
            envs.SGLANG_OPT_FUSE_WQA_WKV.override(True),
        ):
            self.model.validate_lora_target_modules(targets)
            with self.assertRaisesRegex(ValueError, "does not support target modules"):
                self.model.validate_lora_target_modules(targets | {"indexer.wq_b"})
            with envs.SGLANG_OPT_FUSE_WQA_WKV.override(False):
                with self.assertRaisesRegex(ValueError, "SGLANG_OPT_FUSE_WQA_WKV=1"):
                    self.model.validate_lora_target_modules(targets)
            self.model.num_fused_shared_experts = 1
            with self.assertRaisesRegex(ValueError, "unfused shared experts"):
                self.model.validate_lora_target_modules(targets)
            self.model.num_fused_shared_experts = 0
            # MegaMOE in-kernel shared-expert fusion must also reject shared-expert LoRA.
            fused_moe = torch.nn.Module()
            fused_moe.mega_shared_l1_weights = torch.empty(1)
            self.model.model = fused_moe
            with self.assertRaisesRegex(ValueError, "unfused shared experts"):
                self.model.validate_lora_target_modules(targets)
            self.model.model = None
            parallel.attn_cp_size = 2
            with self.assertRaisesRegex(ValueError, "context parallelism"):
                self.model.validate_lora_target_modules(targets)
            parallel.attn_cp_size = 1
            self.model.quant_config = object()
            with mock.patch("sglang.srt.models.deepseek_v4._is_cuda", True):
                self.model.validate_lora_target_modules(targets)
            with mock.patch("sglang.srt.models.deepseek_v4._is_cuda", False):
                with self.assertRaisesRegex(ValueError, "requires CUDA"):
                    self.model.validate_lora_target_modules(targets)

    def test_glm5_next_kda_hidden_dim_and_none_guard(self):
        m = object.__new__(Glm5NextForConditionalGeneration)
        torch.nn.Module.__init__(m)
        m.config = SimpleNamespace(
            hidden_size=4096,
            linear_attn_config={"num_heads": 64, "head_dim": 128},
            is_kda_layer=lambda idx: idx == 0,
        )
        # KDA-specific projections resolve on both KDA and DSA layer indices.
        for layer_idx in (0, 3):
            self.assertEqual(m.get_hidden_dim("f_a_proj", layer_idx), (4096, 128))
            self.assertEqual(m.get_hidden_dim("g_b_proj", layer_idx), (128, 8192))
            self.assertEqual(m.get_hidden_dim("b_proj", layer_idx), (4096, 64))
        self.assertEqual(m.get_hidden_dim("qkv_proj", 0), (4096, 24576))
        # Config without linear_attn_config must not crash with TypeError.
        m.config = SimpleNamespace(
            hidden_size=4096,
            intermediate_size=12288,
            num_attention_heads=32,
            linear_attn_config=None,
        )
        self.assertEqual(m.get_hidden_dim("down_proj", 0), (12288, 4096))


class TestQuantizedBaseHandoffs(unittest.TestCase):
    """A LoRA-wrapped projection on a quantized base must receive BF16 activations."""

    def test_fused_mxfp8_producers_skip_lora_consumers(self):
        wqkv_a = _mxfp8_linear()
        wqkv_a.deepgemm_mxfp8_input = True
        wo_b = _mxfp8_linear()
        wo_b.deepgemm_mxfp8_input = True
        wq_b = _mxfp8_linear()
        base = _mqa_layer(wqkv_a=wqkv_a, wo_b=wo_b, wq_b=wq_b)
        self.assertTrue(base.accepts_mxfp8_swizzled_input())
        self.assertTrue(base.accepts_deepgemm_mxfp8_input())
        self.assertTrue(base.use_flashinfer_mxfp8_wo_b)
        self.assertTrue(base._wq_b_uses_flashinfer_mxfp8())

        wrapped = _mqa_layer(
            wqkv_a=BaseLayerWithLoRA(wqkv_a, None),
            wo_b=BaseLayerWithLoRA(wo_b, None),
            wq_b=BaseLayerWithLoRA(wq_b, None),
        )
        self.assertFalse(wrapped.accepts_mxfp8_swizzled_input())
        self.assertFalse(wrapped.accepts_deepgemm_mxfp8_input())
        self.assertFalse(wrapped.use_flashinfer_mxfp8_wo_b)
        self.assertFalse(wrapped._wq_b_uses_flashinfer_mxfp8())
        self.assertFalse(wrapped._mega_mxfp8_output(64))

    def test_quantized_activation_into_lora_layer_fails(self):
        lora = BaseLayerWithLoRA(_mxfp8_linear(), None)
        bf16 = torch.zeros(2, 16, dtype=torch.bfloat16)
        fp8 = bf16.to(torch.float8_e4m3fn)
        swizzled = Mxfp8SwizzledInput(fp8, torch.zeros(2, 1, dtype=torch.uint8))

        check_lora_input(lora, bf16)
        check_lora_input(lora.base_layer, swizzled)
        for x in (swizzled, fp8):
            with self.assertRaisesRegex(RuntimeError, "quantized activation"):
                check_lora_input(lora, x)

    def test_shared_expert_prequant_and_zero_allocator_skip_lora(self):
        # compute_shared_moe_prequant_eligible must not crash on BaseLayerWithLoRA.
        moe = object.__new__(DeepseekV2MoE)
        torch.nn.Module.__init__(moe)
        moe.num_fused_shared_experts = 0
        moe.shared_experts_is_fp8 = True
        moe.shared_experts_weight_block_size = [128, 128]
        moe.shared_experts = SimpleNamespace(
            gate_up_proj=BaseLayerWithLoRA(_mxfp8_linear(), None)
        )
        eligible, reason = moe.compute_shared_moe_prequant_eligible()
        self.assertFalse(eligible)
        self.assertIn("LoRA", reason)

        # gemm_output_zero_allocator fast path must not pass a 3-tuple into LoRA gate_up_proj.
        mlp = object.__new__(DeepseekV2MLP)
        torch.nn.Module.__init__(mlp)
        mlp.tp_size = 1
        mlp.is_replicated = False
        mlp.swiglu_limit = None
        mlp.allow_fused_down = False
        mlp.use_fused_clamp_act_mul = False
        mlp.act_fn = lambda t: t[:, : t.shape[-1] // 2]
        uint8_base = torch.nn.Module()
        uint8_base.weight = torch.nn.Parameter(
            torch.zeros(32, 16, dtype=torch.uint8), requires_grad=False
        )
        seen = []

        class _StubLoRA(BaseLayerWithLoRA):
            def forward(self, inp):
                seen.append(inp)
                return torch.zeros(inp.shape[0], 32, dtype=inp.dtype), None

        mlp.gate_up_proj = _StubLoRA(uint8_base, None)
        mlp.down_proj = lambda inp: (inp, None)
        x = torch.zeros(2, 16, dtype=torch.bfloat16)
        alloc = SimpleNamespace(
            allocate=lambda _: (_ for _ in ()).throw(
                AssertionError("should not allocate")
            )
        )
        mlp.forward(x, gemm_output_zero_allocator=alloc)
        self.assertEqual(len(seen), 1)
        self.assertIs(seen[0], x)


class TestFusedQkvAFirstOutputDim(unittest.TestCase):
    """LoRAManager marks where q_a ends in the fused q_a + kv_a LoRA B."""

    def test_v4_and_mla(self):
        for leaf, target in (
            ("wqkv_a", "self_attn.wqkv_a"),
            ("fused_qkv_a_proj_with_mqa", "fused_qkv_a_proj_with_mqa"),
        ):
            with self.subTest(leaf):
                attn = torch.nn.Module()
                attn.add_module(leaf, torch.nn.Linear(16, 10, bias=False))
                model = torch.nn.Module()
                model.layers = torch.nn.ModuleList([torch.nn.Module()])
                model.layers[0].self_attn = attn

                manager = LoRAManager.__new__(LoRAManager)
                manager.base_model = model
                manager.base_hf_config = SimpleNamespace(
                    num_hidden_layers=1, q_lora_rank=6
                )
                manager.target_modules = {target}
                with mock.patch.object(
                    manager,
                    "set_lora_module",
                    side_effect=lambda *_: ReplicatedLinearWithLoRA.__new__(
                        ReplicatedLinearWithLoRA
                    ),
                ):
                    manager.init_lora_modules()

                lora_module = manager.lora_modules[0][f"layers.0.self_attn.{leaf}"]
                self.assertEqual(lora_module.first_output_dim, 6)


class TestAdapterNormalization(unittest.TestCase):
    """Checkpoint-named PEFT tensors end up in the buffers' module layout."""

    def test_peft_adapter_from_checkpoint_names(self):
        config = _small_config()
        model = _make_v4_model(config)
        r, layer = 2, 1
        prefix = f"base_model.model.layers.{layer}"
        torch.manual_seed(0)
        shapes = {
            "attn.wq_a": (config.q_lora_rank, config.hidden_size),
            "attn.wkv": (config.head_dim, config.hidden_size),
            "attn.wq_b": (
                config.num_attention_heads * config.head_dim,
                config.q_lora_rank,
            ),
            "attn.wo_b": (config.hidden_size, config.o_groups * config.o_lora_rank),
            "ffn.shared_experts.w1": (
                config.moe_intermediate_size,
                config.hidden_size,
            ),
            "ffn.shared_experts.w3": (
                config.moe_intermediate_size,
                config.hidden_size,
            ),
            "ffn.shared_experts.w2": (
                config.hidden_size,
                config.moe_intermediate_size,
            ),
        }
        tensors = {}
        for module, (out_dim, in_dim) in shapes.items():
            tensors[f"{prefix}.{module}.lora_A.weight"] = torch.randn(r, in_dim)
            tensors[f"{prefix}.{module}.lora_B.weight"] = torch.randn(out_dim, r)

        lora_config = LoRAConfig.from_dict(
            {
                "peft_type": "LORA",
                "r": r,
                "lora_alpha": r,
                "target_modules": PHASE1_TARGETS,
            }
        )
        targets = get_normalized_target_modules(lora_config.target_modules, model)
        with (
            mock.patch(
                "sglang.srt.models.deepseek_v4.get_parallel",
                return_value=SimpleNamespace(attn_cp_size=1),
            ),
            envs.SGLANG_OPT_FUSE_WQA_WKV.override(True),
        ):
            model.validate_lora_target_modules(targets)
            adapter = LoRAAdapter(
                "a", lora_config, config, None, None, base_model=model
            )
            adapter.initialize_weights_from_tensors(tensors)

        names = set(adapter.layers[layer].weights)
        m = f"{prefix}.self_attn"
        s = f"{prefix}.mlp.shared_experts"
        self.assertEqual(
            names,
            {
                f"{m}.wqkv_a.lora_A.weight",
                f"{m}.wqkv_a.lora_B.weight",
                f"{m}.wq_b.lora_A.weight",
                f"{m}.wq_b.lora_B.weight",
                f"{m}.wo_b.lora_A.weight",
                f"{m}.wo_b.lora_B.weight",
                f"{s}.gate_up_proj.lora_A.weight",
                f"{s}.gate_up_proj.lora_B.weight",
                f"{s}.down_proj.lora_A.weight",
                f"{s}.down_proj.lora_B.weight",
            },
        )
        weights = adapter.layers[layer].weights
        self.assertEqual(weights[f"{m}.wqkv_a.lora_A.weight"].shape, (2 * r, 16))
        self.assertEqual(weights[f"{m}.wqkv_a.lora_B.weight"].shape, (6 + 4, r))
        self.assertEqual(weights[f"{s}.gate_up_proj.lora_B.weight"].shape, (2 * 5, r))
        for name in names:
            get_target_module_name(name, targets)
        self.assertEqual(adapter.layers[0].weights, {})

    def test_w3_only_and_sglang_native_wqkv_a(self):
        config = _small_config()
        model = _make_v4_model(config)
        r = 2
        prefix = "base_model.model.layers.0"
        weights = {
            f"{prefix}.ffn.shared_experts.w3.lora_A.weight": torch.ones(r, 16),
            f"{prefix}.ffn.shared_experts.w3.lora_B.weight": torch.ones(5, r),
            f"{prefix}.self_attn.wqkv_a.lora_A.weight": torch.ones(r, 16),
            f"{prefix}.self_attn.wqkv_a.lora_B.weight": torch.ones(10, r),
        }
        lora_config = LoRAConfig.from_dict(
            {
                "peft_type": "LORA",
                "r": r,
                "lora_alpha": r,
                "target_modules": ["self_attn.wqkv_a", "ffn.shared_experts.w3"],
            }
        )
        adapter = LoRAAdapter("b", lora_config, config, None, None, base_model=model)
        adapter.initialize_weights_from_tensors(weights)
        got = adapter.layers[0].weights
        self.assertEqual(
            got[f"{prefix}.self_attn.wqkv_a.lora_A.weight"].shape, (2 * r, 16)
        )
        self.assertEqual(
            got[f"{prefix}.mlp.shared_experts.gate_up_proj.lora_B.weight"].shape,
            (2 * 5, r),
        )
        self.assertTrue(
            torch.equal(
                got[f"{prefix}.mlp.shared_experts.gate_up_proj.lora_B.weight"][:5],
                torch.zeros(5, r),
            )
        )


if __name__ == "__main__":
    unittest.main()
