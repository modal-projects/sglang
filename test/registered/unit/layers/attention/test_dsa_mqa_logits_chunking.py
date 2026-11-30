"""Contract tests for the MQA-logits chunk decision shared by the DSA and DSV4
indexers.

On ROCm the `[num_q x num_k]` fp32 logits tensor goes to aiter's
`fp8_mqa_logits`, which only compiles below 2 GiB, so the budget that decides
chunking is a correctness bound there and not only an out-of-memory guard.

`Indexer` decides that with a budget; `IndexerKPool` splits the query rows
around its aiter call. Both are stubbed down to CPU-sized inputs.
"""

import sys
import types
from unittest import mock

import pytest

torch = pytest.importorskip("torch")

from sglang.srt.layers.attention.dsa import dsa_indexer, dsa_indexer_kpool  # noqa: E402
from sglang.srt.layers.attention.dsa.dsa_dcp import (  # noqa: E402
    SPARSE_MLA_MAX_ROWS_PER_LAUNCH,
)
from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import (  # noqa: E402
    DSAIndexerMetadata,
)
from sglang.srt.layers.attention.dsa.dsa_topk_backend import (  # noqa: E402
    DSATopKBackend,
    TopkTransformMethod,
)
from sglang.srt.layers.attention.dsa_backend import (  # noqa: E402
    _trtllm_sparse_mla_in_row_chunks,
)
from sglang.srt.layers.attention.mqa_logits_utils import (  # noqa: E402
    MQA_LOGITS_BF16_BYTES_PER_ELEM,
    MQA_LOGITS_BYTES_PER_ELEM,
    MQA_LOGITS_MAX_BYTES_ROCM,
    MQA_LOGITS_MAX_INT32_ELEMS,
    MQA_LOGITS_SCRATCH_MAX_BYTES,
    mqa_logits_aligned_rows_per_chunk,
    mqa_logits_alloc_bytes,
    mqa_logits_max_rows_for_int32,
    mqa_logits_paged_chunk_units,
    mqa_logits_row_bytes,
    mqa_logits_scratch_pool_ctx,
    mqa_logits_should_chunk,
    reset_mqa_logits_scratch_pools,
)
from sglang.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

CEILING = MQA_LOGITS_MAX_BYTES_ROCM
# More than any single logits tensor here needs, so it never decides a case.
HUGE_MEM_BUDGET = 64 * 2**30


def _decide(num_q, num_k, mem_budget=HUGE_MEM_BUDGET, is_hip=True):
    return mqa_logits_should_chunk(
        num_rows=num_q,
        num_cols=num_k,
        get_budget_bytes=lambda: mem_budget,
        rocm=is_hip,
    )


def test_the_ceiling_is_the_largest_logits_aiter_still_takes():
    # 16384 x 32768 x 4 bytes is exactly 2 GiB, and aiter compares `bytes <
    # 2 GiB`, so that shape has to chunk and one KV token less must not.
    assert _decide(16_384, 32_768) == (True, CEILING)
    assert _decide(16_384, 32_767) == (False, CEILING)


def test_a_smaller_memory_budget_still_wins():
    one_gib = 2**30
    assert _decide(16_384, 32_767, mem_budget=one_gib) == (True, one_gib)


def test_off_rocm_the_budget_is_untouched():
    # Elsewhere the logits go to DeepGEMM, which has no such limit.
    assert _decide(16_384, 32_768, is_hip=False) == (False, HUGE_MEM_BUDGET)


def _kpool_mqa_logits(num_q, num_k, cap_bytes):
    """Run `IndexerKPool._fp8_mqa_logits` over a stub that returns each row's
    index plus its `starts`, so a misordered reassembly or an unsliced per-row
    argument shows up in the logits."""
    rows_per_call = []

    def _kernel(q_fp8, k_fp8, k_scale, weights, starts, ends, *, clean_logits):
        rows = q_fp8.shape[0]
        assert weights.shape[0] == rows
        assert starts.shape[0] == rows
        assert ends.shape[0] == rows
        rows_per_call.append(rows)
        row_value = q_fp8[:, 0, 0] + starts
        return row_value.unsqueeze(1).expand(-1, k_fp8.shape[0]).contiguous()

    aiter_kernel_module = types.ModuleType("aiter.ops.triton.fp8_mqa_logits")
    aiter_kernel_module.fp8_mqa_logits = _kernel
    stub_modules = {
        name: types.ModuleType(name)
        for name in ("aiter", "aiter.ops", "aiter.ops.triton")
    }
    stub_modules["aiter.ops.triton.fp8_mqa_logits"] = aiter_kernel_module

    q_fp8 = torch.arange(num_q, dtype=torch.float32).view(num_q, 1, 1).expand(-1, 4, 8)
    k_fp8 = torch.zeros(num_k, 8, dtype=torch.float32)
    with (
        mock.patch.dict(sys.modules, stub_modules),
        mock.patch.object(dsa_indexer_kpool, "is_hip", lambda: True),
        mock.patch.object(dsa_indexer_kpool, "MQA_LOGITS_MAX_BYTES_ROCM", cap_bytes),
    ):
        logits = dsa_indexer_kpool.IndexerKPool._fp8_mqa_logits(
            q_fp8,
            k_fp8,
            torch.ones(num_k),
            torch.ones(num_q, 4),
            torch.arange(num_q, dtype=torch.float32) * 10,
            torch.full((num_q,), num_k, dtype=torch.int32),
            clean_logits=True,
        )
    return logits, rows_per_call


def test_kpool_splits_the_query_rows_to_stay_under_the_aiter_cap():
    """Above 2 GiB of logits the aiter kernel abort()s the process instead of
    raising, so the k-pool wrapper must never hand it a larger tensor. aiter
    pads each row to 256 columns, so the cap counts padded rows."""
    num_q, num_k = 8, 4
    row_bytes = mqa_logits_row_bytes(num_k)
    logits, rows_per_call = _kpool_mqa_logits(num_q, num_k, 3 * row_bytes + 1)

    assert rows_per_call == [3, 3, 2]
    rows = torch.arange(num_q, dtype=torch.float32)
    assert torch.equal(logits, (rows + rows * 10).unsqueeze(1).expand(-1, num_k))


def test_trtllm_sparse_mla_in_row_chunks_splits_above_max_rows():
    """Rows above SPARSE_MLA_MAX_ROWS_PER_LAUNCH are chunked with enable_pdl=False."""
    calls = []

    def _fake_trtllm(
        *,
        query,
        block_tables,
        seq_lens,
        sparse_mla_top_k_lens=None,
        out=None,
        **kwargs,
    ):
        calls.append(
            (
                query.shape[0],
                block_tables.shape[0],
                seq_lens.shape[0],
                None
                if sparse_mla_top_k_lens is None
                else sparse_mla_top_k_lens.shape[0],
                kwargs.get("enable_pdl"),
            )
        )
        result = query[..., : kwargs["kv_lora_rank"]].to(torch.bfloat16)
        if out is not None:
            out.copy_(result)
            return out
        return result

    decode_mod = types.ModuleType("flashinfer.decode")
    decode_mod.trtllm_batch_decode_with_kv_cache_mla = _fake_trtllm
    flashinfer_mod = types.ModuleType("flashinfer")
    flashinfer_mod.decode = decode_mod
    stubs = {"flashinfer": flashinfer_mod, "flashinfer.decode": decode_mod}

    with (
        mock.patch.dict(sys.modules, stubs),
        mock.patch(
            "sglang.srt.layers.attention.dsa.dsa_dcp.SPARSE_MLA_MAX_ROWS_PER_LAUNCH",
            4,
        ),
    ):
        # At or below the limit: single launch, original kwargs preserved.
        q_small = torch.arange(4 * 2 * 6, dtype=torch.float32).view(4, 1, 2, 6)
        bt_small = torch.zeros((4, 1, 8), dtype=torch.int32)
        sl_small = torch.ones((4,), dtype=torch.int32)
        out_small = _trtllm_sparse_mla_in_row_chunks(
            query=q_small,
            block_tables=bt_small,
            seq_lens=sl_small,
            attention_kwargs={"kv_lora_rank": 4, "enable_pdl": True},
        )
        assert calls == [(4, 4, 4, None, True)]
        assert torch.equal(out_small, q_small[..., :4].to(torch.bfloat16))

        # Above the limit: split into chunks of 4, enable_pdl=False, top_k_lens sliced.
        calls.clear()
        q_big = torch.arange(10 * 2 * 6, dtype=torch.float32).view(10, 1, 2, 6)
        bt_big = torch.zeros((10, 1, 8), dtype=torch.int32)
        sl_big = torch.arange(10, dtype=torch.int32)
        tk_big = torch.arange(10, dtype=torch.int32)
        out_big = _trtllm_sparse_mla_in_row_chunks(
            query=q_big,
            block_tables=bt_big,
            seq_lens=sl_big,
            attention_kwargs={
                "kv_lora_rank": 4,
                "enable_pdl": True,
                "sparse_mla_top_k_lens": tk_big,
            },
        )
        assert calls == [
            (4, 4, 4, 4, False),
            (4, 4, 4, 4, False),
            (2, 2, 2, 2, False),
        ]
        assert torch.equal(out_big, q_big[..., :4].to(torch.bfloat16))
        assert SPARSE_MLA_MAX_ROWS_PER_LAUNCH == 32768


def test_paged_chunk_units_enforces_int32_backend_and_memory_caps():
    # At 1M context, max_rows_for_int32 caps rows below signed int32 overflow.
    max_rows_1m = mqa_logits_max_rows_for_int32(1_048_576)
    assert max_rows_1m * 1_048_576 <= MQA_LOGITS_MAX_INT32_ELEMS
    assert (max_rows_1m + 1) * 1_048_576 > MQA_LOGITS_MAX_INT32_ELEMS

    chunk = mqa_logits_paged_chunk_units(
        num_units=4096,
        unit_rows=1,
        max_seq_len=1_048_576,
        get_budget_bytes=lambda: 1 << 40,
        rocm=False,
    )
    assert chunk == max_rows_1m

    # Backend unit cap (e.g. sm_count=132) wins when tighter than int32 and budget.
    assert (
        mqa_logits_paged_chunk_units(
            num_units=256,
            unit_rows=1,
            max_seq_len=4096,
            get_budget_bytes=lambda: 1 << 40,
            rocm=False,
            max_units_per_call=132,
        )
        == 132
    )

    # Request-grouped verify (unit_rows=4) converts row budget into unit counts.
    row_bytes = mqa_logits_row_bytes(131_072)
    assert (
        mqa_logits_paged_chunk_units(
            num_units=100,
            unit_rows=4,
            max_seq_len=131_072,
            get_budget_bytes=lambda: row_bytes * 10,
            rocm=False,
        )
        == 2
    )

    # Fits in a single call -> None.
    assert (
        mqa_logits_paged_chunk_units(
            num_units=8,
            unit_rows=1,
            max_seq_len=1024,
            get_budget_bytes=lambda: 1 << 30,
            rocm=False,
            max_units_per_call=132,
        )
        is None
    )


def test_aligned_chunk_sizing_fits_within_budget_for_fp32_and_bf16():
    budget = MQA_LOGITS_SCRATCH_MAX_BYTES
    for num_cols in (32_768, 524_288, 983_040, 1_048_576):
        for elem_bytes in (MQA_LOGITS_BYTES_PER_ELEM, MQA_LOGITS_BF16_BYTES_PER_ELEM):
            rows = mqa_logits_aligned_rows_per_chunk(
                num_rows=4096,
                num_cols=num_cols,
                budget_bytes=budget,
                elem_bytes=elem_bytes,
            )
            assert rows >= 1
            assert (
                mqa_logits_alloc_bytes(
                    num_rows=rows, num_cols=num_cols, elem_bytes=elem_bytes
                )
                <= budget
            )
            tail = max(1, rows - 3)
            assert (
                mqa_logits_alloc_bytes(
                    num_rows=tail, num_cols=num_cols, elem_bytes=elem_bytes
                )
                <= budget
            )
    rows_fp32 = mqa_logits_aligned_rows_per_chunk(
        num_rows=8192,
        num_cols=1_048_576,
        budget_bytes=budget,
        elem_bytes=MQA_LOGITS_BYTES_PER_ELEM,
    )
    rows_bf16 = mqa_logits_aligned_rows_per_chunk(
        num_rows=8192,
        num_cols=1_048_576,
        budget_bytes=budget,
        elem_bytes=MQA_LOGITS_BF16_BYTES_PER_ELEM,
    )
    assert rows_bf16 > rows_fp32
    rows_512k = mqa_logits_aligned_rows_per_chunk(
        num_rows=8192,
        num_cols=524_288,
        budget_bytes=budget,
        elem_bytes=MQA_LOGITS_BYTES_PER_ELEM,
    )
    assert 8192 % rows_512k >= rows_512k - 64


def test_scratch_pool_ctx_reuses_pool_and_respects_cap_and_capture():
    reset_mqa_logits_scratch_pools()
    created_pools = []
    used_pools = []

    class _FakePool:
        def __init__(self):
            created_pools.append(self)

    class _UsePool:
        def __init__(self, pool):
            self.pool = pool

        def __enter__(self):
            used_pools.append(self.pool)
            return self.pool

        def __exit__(self, *exc):
            return False

    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=False
        ),
        mock.patch.object(torch.cuda, "MemPool", _FakePool, create=True),
        mock.patch.object(torch.cuda, "use_mem_pool", _UsePool, create=True),
        mock.patch.object(torch, "empty", return_value=torch.empty(0)),
    ):
        cap = 512 * (1 << 20)
        with mqa_logits_scratch_pool_ctx(0, alloc_bytes=1 << 20, cap_bytes=cap):
            pass
        assert len(created_pools) == 0

        with mqa_logits_scratch_pool_ctx(0, alloc_bytes=300 * (1 << 20), cap_bytes=cap):
            pass
        with mqa_logits_scratch_pool_ctx(0, alloc_bytes=128 * (1 << 20), cap_bytes=cap):
            pass
        assert len(created_pools) == 1
        assert len(used_pools) == 3
        assert all(p is created_pools[0] for p in used_pools)

        with mqa_logits_scratch_pool_ctx(0, alloc_bytes=cap + 1, cap_bytes=cap):
            pass
        assert len(used_pools) == 3

        with mqa_logits_scratch_pool_ctx(
            0, alloc_bytes=300 * (1 << 20), cap_bytes=cap, is_capture_mode=True
        ):
            pass
        assert len(used_pools) == 3

        with mock.patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=True
        ):
            with mqa_logits_scratch_pool_ctx(
                0, alloc_bytes=300 * (1 << 20), cap_bytes=cap
            ):
                pass
        assert len(used_pools) == 3
    reset_mqa_logits_scratch_pools()


def test_topk_transform_row_slice_slices_page_tables_and_builds_chunk_plan():
    """Chunked paged top-k slices real_page_table and builds a per-chunk v2 plan."""
    recorded = {}

    def _fake_plan(lengths):
        recorded["plan_lengths"] = lengths.clone()
        return torch.zeros(lengths.shape[0] + 1, dtype=torch.int32)

    def _fake_topk_v2(logits, lengths, page_table, out, page_size, plan):
        recorded["page_table"] = page_table.clone()
        recorded["plan_len"] = plan.shape[0]
        out.copy_(page_table[:, : out.shape[1]])

    dsv4_topk_mod = types.ModuleType("sglang.kernels.ops.attention.dsv4.topk")
    dsv4_topk_mod.plan_topk_v2 = _fake_plan
    dsv4_topk_mod.topk_transform_paged_v2 = _fake_topk_v2

    real_page_table = torch.arange(6 * 4, dtype=torch.int32).view(6, 4)
    attn_meta = types.SimpleNamespace(
        real_page_table=real_page_table,
        page_table_1=None,
        page_size=64,
        topk_v2_plan=torch.zeros(7, dtype=torch.int32),
        cu_seqlens_q=None,
        topk_indices_offset=None,
        dsa_seqlens_expanded=torch.full((6,), 16, dtype=torch.int32),
        token_to_batch_idx=None,
    )
    meta = DSAIndexerMetadata(
        attn_metadata=attn_meta,
        topk_transform_method=TopkTransformMethod.PAGED,
        topk_backend=DSATopKBackend.SGL_KERNEL,
    )
    logits_chunk = torch.zeros((2, 16), dtype=torch.float32)
    lengths_chunk = torch.tensor([8, 12], dtype=torch.int32)

    with (
        mock.patch.dict(
            sys.modules, {"sglang.kernels.ops.attention.dsv4.topk": dsv4_topk_mod}
        ),
        mock.patch.object(DSATopKBackend, "should_use_topk_v2", return_value=True),
    ):
        out = meta.topk_transform(
            logits_chunk,
            topk=4,
            ke_offset=lengths_chunk,
            row_slice=slice(2, 4),
        )

    assert torch.equal(recorded["page_table"], real_page_table[2:4])
    assert torch.equal(recorded["plan_lengths"], lengths_chunk)
    assert recorded["plan_len"] == 3
    assert torch.equal(out, real_page_table[2:4])


def test_get_topk_paged_chunks_and_restores_dp_padding():
    """Indexer._get_topk_paged fuses per-chunk logits + topk_transform(row_slice=...)."""
    indexer = dsa_indexer.Indexer.__new__(dsa_indexer.Indexer)
    indexer.index_topk = 4
    indexer.sm_count = 2
    indexer.n_heads = 4
    indexer.num_init_tokens = 0
    indexer.num_local_tokens = 0
    indexer.paged_mqa_logits_backend = types.SimpleNamespace(
        is_cutedsl=lambda: False, is_aiter=lambda: False
    )

    q_offset = 5
    padded_rows = 7
    q_fp8 = (
        torch.arange(padded_rows, dtype=torch.float32)
        .view(padded_rows, 1, 1)
        .expand(-1, 4, 8)
        .contiguous()
    )
    weights = torch.ones((padded_rows, 4, 1), dtype=torch.float32)
    block_tables = torch.arange(q_offset * 2, dtype=torch.int32).view(q_offset, 2)
    seqlens = torch.tensor([10, 20, 30, 40, 50], dtype=torch.int32)
    kv_pool = types.SimpleNamespace(
        index_page_size=64,
        get_index_k_with_scale_buffer=lambda layer_id: torch.zeros(
            (4, 64 * 132), dtype=torch.uint8
        ),
    )

    chunk_slices = []

    class _FakeMeta:
        def get_page_table_64(self):
            return block_tables

        def get_seqlens_int32(self):
            return seqlens

        def get_dsa_extend_len_cpu(self):
            return [1] * q_offset

        def topk_transform(self, logits, topk, *, ke_offset=None, row_slice=None):
            chunk_slices.append((row_slice, logits.shape[0], ke_offset.tolist()))
            return logits[:, :topk].to(torch.int32)

    def _fake_paged_fn(q, kv, w, ctx_lens, bt, sched, max_len, clean_logits=False):
        rows = q.shape[0]
        return q[:, 0, 0, 0:1].expand(rows, max_len).contiguous()

    forward_batch = types.SimpleNamespace(
        forward_mode=types.SimpleNamespace(
            is_target_verify=lambda: False, is_draft_extend_v2=lambda: False
        )
    )

    with (
        mock.patch.object(dsa_indexer, "_is_cuda", True),
        mock.patch.object(dsa_indexer, "_is_hip", False),
        mock.patch.object(dsa_indexer, "_is_xpu", False),
        mock.patch.object(dsa_indexer, "get_token_to_kv_pool", return_value=kv_pool),
        mock.patch.object(
            dsa_indexer,
            "resolve_fp8_paged_mqa_logits_fn",
            return_value=_fake_paged_fn,
        ),
        mock.patch.object(
            dsa_indexer,
            "resolve_paged_mqa_logits_metadata_fn",
            return_value=lambda ctx, bs, sms: torch.zeros(1),
        ),
    ):
        out = indexer._get_topk_paged(forward_batch, 0, q_fp8, weights, _FakeMeta())

    assert chunk_slices == [
        (slice(0, 2), 2, [10, 20]),
        (slice(2, 4), 2, [30, 40]),
        (slice(4, 5), 1, [50]),
    ]
    assert out.shape == (padded_rows, 4)
    for row in range(q_offset):
        assert torch.equal(out[row], torch.full((4,), row, dtype=torch.int32))
    assert torch.equal(out[q_offset:], torch.full((2, 4), -1, dtype=torch.int32))


def test_decode_metadata_bounded_col_splits():
    from sglang.kernels.ops.attention.dsa.metadata import (
        _DECODE_METADATA_TILE_TARGET,
        _bounded_col_splits,
    )

    assert _DECODE_METADATA_TILE_TARGET == 4096
    # Small batch at 1M context (2048 col blocks of 512): stays within target.
    assert _bounded_col_splits(1, 2048) == 2048
    assert _bounded_col_splits(8, 2048) == 512
    assert 8 * _bounded_col_splits(8, 2048) <= _DECODE_METADATA_TILE_TARGET
    # High concurrency never drops below 1 split per row.
    assert _bounded_col_splits(8192, 2048) == 1


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
