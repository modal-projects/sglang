"""MLA chunked-prefix prefill must return natural-log LSEs to merge_state.

For a request with a cached prefix, trtllm_mla attends the new tokens and the
prefix in two ragged kernel calls and forward_mha combines them with
merge_state, which weighs each part by exp(lse). The trtllm-gen kernel writes a
base-2 LSE, so a merge of its raw output over-weights the larger part and the
result differs from single-pass attention. Q/K/V go through the backend's
prefill hook and merge_state; the LSE and the merged output must match an fp32
reference of the whole sequence.

Runs on SM100 only, where these kernels exist.

    python -m pytest test/registered/attention/test_trtllm_mla_chunked_prefix_merge.py -v
"""

import math
import types
import unittest

import torch

from sglang.srt.utils import is_sm100_supported
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="4-gpu-b200")

_HEADS = 16
_QK_HEAD_DIM = 192
_V_HEAD_DIM = 128
_PREFIX = 256
_NEW = 256


def _reference(q, k, v, scaling):
    """fp32 attention of the new tokens over prefix + new, causal."""
    s = torch.einsum("qhd,khd->hqk", q.float(), k.float()) * scaling
    q_pos = torch.arange(_NEW, device=q.device)[:, None] + _PREFIX
    k_pos = torch.arange(_PREFIX + _NEW, device=q.device)[None, :]
    s = s.masked_fill(k_pos > q_pos, float("-inf"))
    out = torch.einsum("hqk,khd->qhd", torch.softmax(s, dim=-1), v.float())
    return out, torch.logsumexp(s, dim=-1).transpose(0, 1)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
@unittest.skipUnless(is_sm100_supported(), "trtllm-gen ragged prefill requires SM100")
class TestTRTLLMMLAChunkedPrefixMerge(CustomTestCase):
    def test_prefix_and_new_token_passes_merge_to_single_pass(self):
        from sglang.srt.layers.attention.merge_state import merge_state
        from sglang.srt.layers.attention.trtllm_mla_backend import TRTLLMMLABackend

        torch.manual_seed(0)
        dev = "cuda"
        n = _PREFIX + _NEW
        q = (torch.randn(_NEW, _HEADS, _QK_HEAD_DIM, device=dev) * 1.5).bfloat16()
        k = (torch.randn(n, _HEADS, _QK_HEAD_DIM, device=dev) * 1.5).bfloat16()
        # Opposite-sign values make the merged output sensitive to the merge weights.
        v = torch.randn(n, _HEADS, _V_HEAD_DIM, device=dev) * 0.1
        v[:_PREFIX] += 1.0
        v[_PREFIX:] -= 1.0
        v = v.bfloat16()

        # The prefill hook reads only these fields of the backend.
        backend = TRTLLMMLABackend.__new__(TRTLLMMLABackend)
        backend.data_type = torch.bfloat16
        backend.workspace_buffer = torch.zeros(
            150 * 1024 * 1024, dtype=torch.int8, device=dev
        )
        layer = types.SimpleNamespace(scaling=1.0 / math.sqrt(_QK_HEAD_DIM))

        def run(k_part, v_part, causal):
            cu_q = torch.tensor([0, _NEW], dtype=torch.int32, device=dev)
            kv_len = k_part.shape[0]
            return backend._run_prefill_kernel(
                q=q,
                k=k_part,
                v=v_part,
                layer=layer,
                batch_size=1,
                cum_seq_lens_q=cu_q,
                max_q_len=_NEW,
                seq_lens_kv=torch.tensor([kv_len], dtype=torch.int32, device=dev),
                cum_seq_lens_kv=torch.tensor(
                    [0, kv_len], dtype=torch.int32, device=dev
                ),
                max_kv_len=kv_len,
                is_causal=causal,
                return_lse=True,
                out_buffer=torch.empty(
                    _NEW, _HEADS, _V_HEAD_DIM, dtype=torch.bfloat16, device=dev
                ),
            )

        out_new, lse_new = run(k[_PREFIX:], v[_PREFIX:], causal=True)
        out_prefix, lse_prefix = run(k[:_PREFIX], v[:_PREFIX], causal=False)
        merged = torch.empty_like(out_new)
        merged_lse = torch.empty_like(lse_new)
        merge_state(out_prefix, lse_prefix, out_new, lse_new, merged, merged_lse)

        want_out, want_lse = _reference(q, k, v, layer.scaling)
        torch.testing.assert_close(merged_lse, want_lse, atol=1e-2, rtol=0)
        torch.testing.assert_close(merged.float(), want_out, atol=3e-2, rtol=0)


if __name__ == "__main__":
    unittest.main()
