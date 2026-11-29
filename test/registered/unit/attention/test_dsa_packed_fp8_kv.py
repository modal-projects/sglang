import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from triton.runtime.interpreter import InterpretedFunction

from sglang.kernels.ops.attention.dsa import dequant_k_cache
from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestPackedFP8KV(CustomTestCase):
    def test_physical_slots_in_sparse_attention(self):
        cache = torch.ones(8, 1, 656).to(torch.float8_e4m3fn)
        values = torch.arange(1, 9).view(8, 1, 1)
        cache[..., 512:528].view(torch.float32).copy_(values)
        cache[..., 528:].view(torch.bfloat16).copy_(-values)
        slots = torch.tensor([[7, -1, 2], [2, 0, -1]], dtype=torch.int32)
        local = torch.tensor([[0, -1, 2], [3, 4, -1]], dtype=torch.int32)
        selected = torch.tensor([8, 1, 3, 3, 1, 1], dtype=torch.bfloat16).view(-1, 1, 1)
        expected = torch.cat(
            (selected.expand(-1, 1, 512), -selected.expand(-1, 1, 64)), dim=-1
        )

        backend = DeepseekSparseAttnBackend.__new__(DeepseekSparseAttnBackend)
        backend.dsa_prefill_impl = backend.dsa_decode_impl = "flashmla_sparse"
        backend.dsa_kv_cache_store_fp8 = True
        backend.use_mha = False
        backend.use_fused_topk = True
        backend.dsa_topk_backend = DSATopKBackend.SGL_KERNEL
        backend.dsa_index_kpool = 1
        backend.hisparse_coordinator = None
        backend.forward_metadata = SimpleNamespace(dsa_cache_seqlens_int32=None)
        backend.token_to_kv_pool = SimpleNamespace(get_key_buffer=lambda _: cache)
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=1,
            head_dim=576,
            v_head_dim=512,
            scaling=1.0,
            is_cross_attention=False,
        )
        q = torch.zeros(2, 1, 576, dtype=torch.bfloat16)
        backend._forward_flashmla_sparse = lambda kv_cache, page_table_1, **_: (
            kv_cache,
            page_table_1,
        )
        kernel = dequant_k_cache._dequantize_k_cache_paged_kernel
        with patch.object(
            dequant_k_cache,
            "_dequantize_k_cache_paged_kernel",
            InterpretedFunction(kernel.fn),
        ):
            for forward, mode in (
                (backend.forward_extend, ForwardMode.TARGET_VERIFY),
                (backend.forward_decode, ForwardMode.DECODE),
            ):
                with self.subTest(mode=mode):
                    rows, indices = forward(
                        q,
                        None,
                        None,
                        layer,
                        SimpleNamespace(forward_mode=mode),
                        topk_indices=slots,
                    )
                    torch.testing.assert_close(rows, expected)
                    torch.testing.assert_close(indices, local)

    def test_empty_selection(self):
        cache = torch.empty(8, 1, 656, dtype=torch.float8_e4m3fn)
        slots = torch.empty(0, 3, dtype=torch.int32)
        rows, local = dequant_k_cache.dequant_selected(cache, slots)
        torch.testing.assert_close(rows, torch.empty(0, 1, 576, dtype=torch.bfloat16))
        torch.testing.assert_close(local, slots)


if __name__ == "__main__":
    unittest.main()
