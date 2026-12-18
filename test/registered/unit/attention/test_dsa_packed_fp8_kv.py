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


def _reference_sparse_mla(
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table_1: torch.Tensor,
    sm_scale: float,
    v_head_dim: int,
    topk_length: torch.Tensor | None = None,
    **_,
) -> torch.Tensor:
    kv = kv_cache.squeeze(1)
    num_tokens, num_heads, _ = q_all.shape
    topk = page_table_1.shape[-1]
    if topk_length is not None and topk_length.shape[0] != num_tokens:
        topk_length = None
    out = torch.zeros(num_tokens, num_heads, v_head_dim, dtype=q_all.dtype)
    for t in range(num_tokens):
        limit = topk if topk_length is None else min(topk, int(topk_length[t]))
        idx = page_table_1[t, :limit]
        valid = idx >= 0
        if not valid.any():
            continue
        gathered = kv[idx[valid]].float()
        scores = torch.matmul(q_all[t].float(), gathered.T) * sm_scale
        weights = torch.softmax(scores, dim=-1)
        out[t] = torch.matmul(weights, gathered[:, :v_head_dim]).to(q_all.dtype)
    return out


def _make_backend(
    cache: torch.Tensor, topk_length=None, prefill_impl="flashmla_sparse"
):
    backend = DeepseekSparseAttnBackend.__new__(DeepseekSparseAttnBackend)
    backend.dsa_prefill_impl = prefill_impl
    backend.dsa_decode_impl = "flashmla_sparse"
    backend.dsa_kv_cache_store_fp8 = True
    backend.use_mha = False
    backend.use_fused_topk = True
    backend.dsa_topk_backend = DSATopKBackend.SGL_KERNEL
    backend.dsa_index_kpool = 1
    backend.hisparse_coordinator = None
    backend.forward_metadata = SimpleNamespace(dsa_cache_seqlens_int32=topk_length)
    backend.token_to_kv_pool = SimpleNamespace(get_key_buffer=lambda _: cache)
    return backend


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

        backend = _make_backend(cache)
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

        empty_cache = torch.empty(0, 1, 656, dtype=torch.float8_e4m3fn)
        non_empty_slots = torch.tensor([[0, -1, 3]], dtype=torch.int32)
        rows, local = dequant_k_cache.dequant_selected(empty_cache, non_empty_slots)
        torch.testing.assert_close(rows, torch.empty(0, 1, 576, dtype=torch.bfloat16))
        torch.testing.assert_close(local, torch.full_like(non_empty_slots, -1))

    def test_out_of_range_slots_are_masked(self):
        base_cache = torch.ones(8, 1, 656).to(torch.float8_e4m3fn)
        values = torch.arange(1, 9).view(8, 1, 1)
        base_cache[..., 512:528].view(torch.float32).copy_(values)
        base_cache[..., 528:].view(torch.bfloat16).copy_(-values)
        slots = torch.tensor([[7, 8, -1, 999], [-5, 0, 2, 8]], dtype=torch.int32)
        expected_local = torch.tensor(
            [[0, -1, -1, -1], [-1, 5, 6, -1]], dtype=torch.int32
        )
        selected = torch.tensor([8, 1, 1, 1, 1, 1, 3, 1], dtype=torch.bfloat16).view(
            -1, 1, 1
        )
        expected_rows = torch.cat(
            (selected.expand(-1, 1, 512), -selected.expand(-1, 1, 64)), dim=-1
        )
        kernel = dequant_k_cache._dequantize_k_cache_paged_kernel
        with patch.object(
            dequant_k_cache,
            "_dequantize_k_cache_paged_kernel",
            InterpretedFunction(kernel.fn),
        ):
            for cache in (base_cache, base_cache.view(2, 4, 1, 656)):
                with self.subTest(cache_shape=tuple(cache.shape)):
                    rows, local = dequant_k_cache.dequant_selected(cache, slots)
                    self.assertEqual(local.dtype, torch.int32)
                    torch.testing.assert_close(rows, expected_rows)
                    torch.testing.assert_close(local, expected_local)

    def test_chunked_sparse_attention_bounds_workspace_and_matches_direct(self):
        self.assertEqual(dequant_k_cache.dequant_selected_chunk_size(4096, 2048), 256)
        self.assertEqual(dequant_k_cache.dequant_selected_chunk_size(256, 2048), 256)

        gen = torch.Generator().manual_seed(0)
        num_physical = 32
        cache = torch.empty(num_physical, 1, 656, dtype=torch.float8_e4m3fn)
        cache[..., :512].copy_(
            torch.randn(num_physical, 1, 512, generator=gen).to(torch.float8_e4m3fn)
        )
        cache[..., 512:528].view(torch.float32).copy_(
            torch.rand(num_physical, 1, 4, generator=gen) + 0.25
        )
        cache[..., 528:].view(torch.bfloat16).copy_(
            torch.randn(num_physical, 1, 64, generator=gen, dtype=torch.bfloat16)
        )

        num_tokens, num_heads, topk = 17, 2, 6
        q = torch.randn(num_tokens, num_heads, 576, generator=gen, dtype=torch.bfloat16)
        # Mix shared slots, -1 sentinels, and >= num_physical out-of-range sentinels.
        slots = torch.randint(
            0, num_physical, (num_tokens, topk), generator=gen, dtype=torch.int32
        )
        slots[1::3, -1] = -1
        slots[2::3, -2] = num_physical
        slots[0, -1] = num_physical + 10
        slots[4, :] = -1
        # Share slots heavily across adjacent rows (as in target verification).
        slots[5:9] = slots[5]

        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=num_heads,
            head_dim=576,
            v_head_dim=512,
            scaling=576**-0.5,
            is_cross_attention=False,
        )
        kernel = dequant_k_cache._dequantize_k_cache_paged_kernel
        with patch.object(
            dequant_k_cache,
            "_dequantize_k_cache_paged_kernel",
            InterpretedFunction(kernel.fn),
        ):
            direct_kv, direct_idx = dequant_k_cache.dequant_selected(cache, slots)
            lengths_cases = (
                torch.tensor(
                    [6, 5, 4, 6, 6, 3, 6, 2, 6, 5, 1, 6, 4, 6, 6, 3, 5],
                    dtype=torch.int32,
                ),
                None,
                torch.full((num_tokens + 1,), 4, dtype=torch.int32),
            )
            with patch.object(dequant_k_cache, "DEQUANT_SELECTED_MAX_ROWS", 24):
                for topk_length in lengths_cases:
                    expected = _reference_sparse_mla(
                        q,
                        direct_kv,
                        direct_idx,
                        sm_scale=layer.scaling,
                        v_head_dim=layer.v_head_dim,
                        topk_length=topk_length,
                    )
                    for prefill_impl, forward_name, mode in (
                        (
                            "flashmla_sparse",
                            "forward_extend",
                            ForwardMode.TARGET_VERIFY,
                        ),
                        (
                            "triton_sparse_mla",
                            "forward_extend",
                            ForwardMode.SPLIT_PREFILL,
                        ),
                        ("flashmla_sparse", "forward_decode", ForwardMode.DECODE),
                    ):
                        with self.subTest(
                            mode=mode,
                            impl=prefill_impl,
                            has_len=(
                                None if topk_length is None else topk_length.shape[0]
                            ),
                        ):
                            chunk_rows: list[int] = []

                            def _recording_attn(_rows=chunk_rows, **kwargs):
                                _rows.append(kwargs["kv_cache"].shape[0])
                                return _reference_sparse_mla(**kwargs)

                            backend = _make_backend(
                                cache,
                                topk_length=topk_length,
                                prefill_impl=prefill_impl,
                            )
                            backend._forward_flashmla_sparse = _recording_attn
                            backend._forward_triton_sparse_mla = _recording_attn
                            out = getattr(backend, forward_name)(
                                q,
                                None,
                                None,
                                layer,
                                SimpleNamespace(forward_mode=mode),
                                topk_indices=slots,
                            )
                            self.assertEqual(chunk_rows, [24, 24, 24, 24, 6])
                            self.assertTrue(torch.equal(out, expected))


if __name__ == "__main__":
    unittest.main()
