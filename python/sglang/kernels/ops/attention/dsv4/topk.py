from __future__ import annotations

import logging
import os
from typing import Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    is_hip_runtime,
    load_jit,
    make_cpp_args,
)
from sglang.srt.environ import envs
from sglang.srt.utils import is_xpu

from .candidate_table import CANDIDATE_BLOCK_SIZE
from .utils import make_name


@cache_once
def _jit_topk_v1_module():
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        make_name("topk_v1"),
        *args,
        cuda_files=["deepseek_v4/topk_v1.cuh"],
        cuda_wrappers=[("topk_transform", f"TopKKernel<{args}>::transform")],
    )


logger = logging.getLogger(__name__)


def _topk_v2_tuned() -> bool:
    return is_hip_runtime() and envs.SGLANG_DSA_TOPK_V2_TUNED.get()


@cache_once
def _jit_topk_v2_module(tuned: Optional[bool] = None):
    from sglang.kernels.jit.utils.occupancy import (
        NoSchedulableClustersError,
        get_max_active_clusters,
    )

    args = make_cpp_args(is_arch_support_pdl())
    # Enable each cluster path only when its occupancy probe reports capacity.
    extra_cuda_cflags = []
    name = "topk_v2"
    if _topk_v2_tuned() if tuned is None else tuned:
        # ROCm split path tuned for target-verify batches; selects the same top-k
        # values per row (see SGL_TOPK_V2_TUNED in topk_v2.cuh).
        extra_cuda_cflags.append("-DSGL_TOPK_V2_TUNED=1")
        name = "topk_v2_tuned"
    if is_arch_support_pdl():  # set the persistent cluster size after hopper
        for cluster_size, occupancy in ((8, 2), (16, 1)):
            try:
                max_active_clusters = get_max_active_clusters(
                    cluster_size, occupancy=occupancy
                )
            except NoSchedulableClustersError:
                max_active_clusters = 0
            extra_cuda_cflags.append(
                f"-DSGL_TOPK_V2_MAX_C{cluster_size}_OCC{occupancy}={max_active_clusters}"
            )
    kernel = f"TopKKernel<{args}>"
    wrappers = [
        ("topk_transform_paged", f"{kernel}::transform_paged"),
        ("topk_transform_ragged", f"{kernel}::transform_ragged"),
        ("topk_plan", f"{kernel}::plan"),
        ("topk_transform_kpool", f"{kernel}::transform_kpool"),
        ("topk_transform_kpool_ragged", f"{kernel}::transform_kpool_ragged"),
    ]
    if is_hip_runtime():
        # transform_packed only exists under USE_ROCM, see topk_v2.cuh
        wrappers.append(("topk_transform_packed", f"{kernel}::transform_packed"))
    return load_jit(
        make_name(name),
        *args,
        extra_cuda_cflags=extra_cuda_cflags,
        cuda_files=["deepseek_v4/topk_v2.cuh"],
        cuda_wrappers=wrappers,
    )


@cache_once
def _jit_topk_bf16_small_module():
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        make_name("topk_bf16_small"),
        *args,
        cuda_files=["deepseek_v4/topk_bf16_small.cuh"],
        cuda_wrappers=[("topk_transform", f"TopKBF16Kernel<{args}>::transform")],
    )


def topk_transform_bf16_small(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
) -> None:
    """bf16 top-k for rows of at most 16384 scores (the DeepSeek-V4.1 sparse
    indexer's consumer rows), fused with a page-table transform.

    Row ``b`` selects the ``k = out_page_indices.shape[1]`` best of its first
    ``seq_lens[b]`` scores (``k`` at most 2048); a selected index ``i`` is
    written as ``page_table[b, i // page_size] * page_size + i % page_size``,
    in no particular order, and ``-1`` fills the slots past
    ``min(k, seq_lens[b])``. Selection is exact (two radix passes over the raw
    bf16 bytes locate the k-th largest value); which of the elements equal to
    it fill the last slots is arbitrary. NaN scores are not supported.
    """
    _jit_topk_bf16_small_module().topk_transform(
        scores, seq_lens, page_table, out_page_indices, page_size
    )


def topk_transform_paged(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor] = None,
) -> None:
    if is_hip_runtime():
        torch.ops.sgl_kernel.deepseek_v4_topk_transform_512(
            scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices
        )
    elif is_xpu():
        torch.ops.sgl_kernel.topk_transform(
            scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices
        )
    else:
        module = _jit_topk_v1_module()
        module.topk_transform(
            scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices
        )


def topk_transform_paged_torch(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor] = None,
) -> None:
    """The torch ``topk_transform_paged``: top-``k`` (``k = out_page_indices.shape[1]``)
    of each row within its first ``seq_lens[b]`` columns, ascending, as pool slots
    through ``page_tables`` and as positions when given; ``-1`` padded."""
    topk = out_page_indices.shape[1]
    columns = torch.arange(scores.shape[1], device=seq_lens.device)
    lens_c = seq_lens.unsqueeze(-1)
    # Columns past a row's length hold garbage.
    s = scores.masked_fill(columns[None, :] >= lens_c, -torch.inf)
    idx = s.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
    reach = idx < lens_c
    slots = page_tables.gather(-1, idx // page_size) * page_size + (idx % page_size)
    out_page_indices.copy_(torch.where(reach, slots, -1).to(torch.int32))
    if out_raw_indices is not None:
        out_raw_indices.copy_(torch.where(reach, idx, -1).to(torch.int32))


# metadata is (batch+1, 2) int32: row 0 = {cluster_threshold, num_cluster_items};
# rows 1..N = {batch_id, seq_len} of items routed to the persistent cluster pool.
_PLAN_METADATA_INTS_PER_BATCH = 2


def plan_topk_v2(
    seq_lens: torch.Tensor,
    static_threshold: int = -1,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Preprocess the per-batch routing plan for :func:`topk_transform_paged_v2`.
    NOTE: every entry of ``seq_lens`` must be NON-NEGATIVE.

    :param static_threshold: If a batch item has `seq_len` > `static_threshold`,
                             prefer the cluster implementation.
                             Negative number means internal heuristic.
    """
    module = _jit_topk_v2_module()
    bs = seq_lens.shape[0]
    metadata = (
        seq_lens.new_empty(bs + 1, _PLAN_METADATA_INTS_PER_BATCH)
        if out is None
        else out
    )
    module.topk_plan(seq_lens, metadata, static_threshold)
    return metadata


def topk_v2_plan_is_written(seq_lens: torch.Tensor) -> bool:
    """Whether :func:`plan_topk_v2` writes a plan for these lengths. Small
    batches and devices without clusters leave the plan buffer untouched."""
    probe = torch.full(
        (seq_lens.shape[0] + 1, _PLAN_METADATA_INTS_PER_BATCH),
        -1,
        dtype=torch.int32,
        device=seq_lens.device,
    )
    _jit_topk_v2_module().topk_plan(seq_lens, probe, -1)
    return probe[0, 1].item() != -1


# SGLANG_DSA_TOPK_V2_TUNED_CHECK=N (with SGLANG_DSA_TOPK_V2_TUNED=1): the first N eager paged / ragged / packed calls
# that the split path can take (2..128 rows) also run the untuned kernel twice on the same inputs. Rows whose selected
# sets differ are resolved to their selected-value multisets through the page table, which must match exactly.
_TUNED_CHECK = [int(os.environ.get("SGLANG_DSA_TOPK_V2_TUNED_CHECK", "0"))]
_tuned_check_stats = {
    "calls": 0, "rows": 0, "tuned_calls": 0, "tuned_rows": 0, "set_diff_rows": 0, "val_diff_rows": 0,
    "old_self_diff_rows": 0,
}


def _tuned_check_wanted(scores: torch.Tensor) -> bool:
    return (
        _TUNED_CHECK[0] > 0
        and _topk_v2_tuned()
        and 2 <= scores.shape[0] <= 128
        and not torch.cuda.is_current_stream_capturing()
    )


def _selected_values(scores, sel, lens, starts, page_tables, page_size):
    """Per row, the scores at the selected entries (slots through page_tables, else positions), sorted descending,
    -inf where an entry is -1 or maps to no valid column."""
    neg = torch.tensor(float("-inf"), device=scores.device)
    rows = []
    for a in range(0, sel.shape[0], 16):
        b = min(a + 16, sel.shape[0])
        s_l, l_l = sel[a:b].long(), lens[a:b].long()
        ks = starts[a:b].long() if starts is not None else torch.zeros_like(l_l)
        if page_tables is None:
            col = torch.where((s_l >= 0) & (s_l < l_l[:, None]), s_l, -1)
        else:
            width = max(int(l_l.max().item()), 1)
            cols = torch.arange(width, device=sel.device)
            valid = cols[None, :] < l_l[:, None]
            pages = page_tables[a:b, : (width + page_size - 1) // page_size].long()
            col_slot = (pages[:, cols // page_size] * page_size + cols % page_size).masked_fill(~valid, -1)
            sorted_slot, order = col_slot.sort(dim=1)
            pos = torch.searchsorted(sorted_slot, s_l.clamp(min=0).contiguous()).clamp(max=width - 1)
            found = (sorted_slot.gather(1, pos) == s_l) & (s_l >= 0)
            col = torch.where(found, order.gather(1, pos), -1)
        v = scores[a:b].gather(1, (col + ks[:, None]).clamp(min=0))
        rows.append(torch.where(col >= 0, v.float(), neg).sort(dim=1, descending=True).values)
    return torch.cat(rows)


def _check_tuned(kind, scores, lens, out, run_old, *, starts=None, page_tables=None, page_size=1, offsets=None):
    """``run_old(buf)`` runs the untuned kernel into ``buf``; ``out`` holds the tuned kernel's output."""
    _TUNED_CHECK[0] -= 1
    torch.cuda.synchronize()
    ref, ref2 = torch.empty_like(out), torch.empty_like(out)
    run_old(ref)
    run_old(ref2)
    a_s, r_s, r2_s = out.sort(dim=1).values, ref.sort(dim=1).values, ref2.sort(dim=1).values
    set_diff = (a_s != r_s).any(dim=1)
    st = _tuned_check_stats
    n_rows = out.shape[0]
    tuned = n_rows >= 33 and int(lens.max().item()) > 32768
    st["calls"] += 1
    st["rows"] += n_rows
    st["tuned_calls"] += int(tuned)
    st["tuned_rows"] += n_rows if tuned else 0
    st["old_self_diff_rows"] += int((r_s != r2_s).any(dim=1).sum())
    n_set = int(set_diff.sum())
    st["set_diff_rows"] += n_set
    n_val = 0
    if n_set:
        idx = set_diff.nonzero().flatten()
        pt = page_tables[idx] if page_tables is not None else None
        st_ = starts[idx] if starts is not None else None
        a_sel, r_sel = out[idx], ref[idx]
        if offsets is not None:
            a_sel = torch.where(a_sel >= 0, a_sel - offsets[idx, None], -1)
            r_sel = torch.where(r_sel >= 0, r_sel - offsets[idx, None], -1)
        av = _selected_values(scores[idx], a_sel, lens[idx], st_, pt, page_size)
        rv = _selected_values(scores[idx], r_sel, lens[idx], st_, pt, page_size)
        n_val = int((av.view(torch.int32) != rv.view(torch.int32)).any(dim=1).sum())
        st["val_diff_rows"] += n_val
    if n_val or n_set or st["calls"] % 2000 == 0 or _TUNED_CHECK[0] == 0:
        logger.info(
            f"TOPK_TUNED_CHECK {kind} rows {n_rows} set_diff {n_set} val_diff {n_val} | totals calls {st['calls']} "
            f"rows {st['rows']} tuned_calls {st['tuned_calls']} tuned_rows {st['tuned_rows']} "
            f"set_diff_rows {st['set_diff_rows']} val_diff_rows {st['val_diff_rows']} "
            f"old_self_diff_rows {st['old_self_diff_rows']}"
        )


def topk_transform_ragged_v2(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    out_offsets: torch.Tensor,
    out_indices: torch.Tensor,
    row_starts: Optional[torch.Tensor] = None,
) -> None:
    """Ragged (prefill) fused top-k for a contiguous-KV score matrix.

    Row ``i`` selects the top-k of ``scores[i, ks : ks + seq_lens[i]]`` (``ks =
    row_starts[i]``, 0 when ``row_starts`` is omitted) and writes
    ``selected_position + out_offsets[i]`` into ``out_indices``, ``-1`` padded.
    With the production convention ``out_offsets == row_starts`` that is the
    column index itself, i.e. the token's slot in the batch's flattened KV.

    Unlike :func:`topk_transform_paged_v2` this needs no page table and no plan
    (the cluster path only pays off for very few rows, and prefill has many).

    NOTE: ``scores`` is written in place -- the <= 3 columns ahead of each
    row's window that the 16-byte-aligned read base pulls in are masked out.
    They are invalid for that row and the buffer must have no other consumer.
    ``seq_lens`` entries must be NON-NEGATIVE, as for the paged entry point.
    """
    if is_xpu():
        torch.ops.sgl_kernel.topk_transform_ragged(
            scores,
            seq_lens,
            out_indices,
            out_offsets,
            row_starts,
        )
        return
    module = _jit_topk_v2_module()
    module.topk_transform_ragged(scores, seq_lens, row_starts, out_offsets, out_indices)
    if _tuned_check_wanted(scores):
        _check_tuned(
            "ragged", scores, seq_lens, out_indices,
            lambda buf: _jit_topk_v2_module(False).topk_transform_ragged(
                scores, seq_lens, row_starts, out_offsets, buf
            ),
            starts=row_starts, offsets=out_offsets,
        )


def topk_transform_paged_v2(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: Optional[torch.Tensor],
    out_page_indices: torch.Tensor,
    page_size: int,
    metadata: torch.Tensor,
    out_raw_indices: Optional[torch.Tensor] = None,
) -> None:
    """Fused top-k + optional page-table transform (DeepSeek-V4 top-k v2 kernel).

    Output mode is chosen from ``page_tables`` and ``out_raw_indices`` and
    resolved to a device-side template parameter, so an unused page-table gather
    is compiled out rather than skipped at runtime:

    * ``page_tables=None`` -- ``out_page_indices`` receives the raw selected
      indices and no page table is read.
    * ``page_tables`` given -- ``out_page_indices`` receives the page-table
      transform of them.
    * Both outputs given -- ``out_page_indices`` receives the page-table
      transform and ``out_raw_indices`` receives the selected raw indices.

    For the packed (DSA extend prefill) layout see
    :func:`topk_transform_packed_v2`.

    NOTE: every entry of `seq_lens` must be NON-NEGATIVE, and `metadata` must
    come from :func:`plan_topk_v2` over the same `seq_lens` values.
    A length of 0 is the valid way to express "no tokens": the row takes the
    trivial path and the output is guaranteed to be all -1.
    """
    if is_xpu():
        if out_raw_indices is not None:
            topk_transform_paged(
                scores,
                seq_lens,
                page_tables,
                out_page_indices,
                page_size,
                out_raw_indices,
            )
            return
        torch.ops.sgl_kernel.topk_transform_paged(
            scores,
            seq_lens,
            page_tables,
            out_page_indices,
            page_size,
            metadata,
        )
        return
    module = _jit_topk_v2_module()
    module.topk_transform_paged(
        scores,
        seq_lens,
        page_tables,
        out_page_indices,
        page_size,
        metadata,
        out_raw_indices,
    )
    if _tuned_check_wanted(scores):
        _check_tuned(
            "paged", scores, seq_lens, out_page_indices,
            lambda buf: _jit_topk_v2_module(False).topk_transform_paged(
                scores, seq_lens, page_tables, buf, page_size, metadata, None
            ),
            page_tables=page_tables, page_size=page_size,
        )


def topk_transform_kpool_v2(
    scores: torch.Tensor,
    pool_lens: torch.Tensor,
    out: torch.Tensor,
    pool_size: int,
    metadata: torch.Tensor,
    *,
    token_seq_lens: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    page_size: int = 1,
    out_offsets: Optional[torch.Tensor] = None,
) -> None:
    """GLM k-pool top-k over per-pool scores, fused with pool expansion, the
    ``token_seq_lens % pool_size`` tail and the page-table or offset transform.

    ``metadata`` is :func:`plan_topk_v2` over ``pool_lens``. The kernel reads it
    before its PDL wait, so plan before launching the kernel that writes ``scores``.
    """
    _jit_topk_v2_module().topk_transform_kpool(
        scores,
        pool_lens,
        token_seq_lens,
        page_table,
        out_offsets,
        out,
        page_size,
        pool_size,
        metadata,
    )


def topk_transform_kpool_ragged_v2(
    scores: torch.Tensor,
    pool_lens: torch.Tensor,
    out: torch.Tensor,
    pool_size: int,
    *,
    row_starts: Optional[torch.Tensor] = None,
    token_seq_lens: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    page_table_row_index: Optional[torch.Tensor] = None,
    page_size: int = 1,
    out_offsets: Optional[torch.Tensor] = None,
) -> None:
    """Ragged (prefill) :func:`topk_transform_kpool_v2`: row ``i`` selects among
    ``scores[i, ks : ks + pool_lens[i]]`` (``ks = row_starts[i]``, 0 when omitted);
    no plan is needed.

    NOTE: ``scores`` is written in place, as in :func:`topk_transform_ragged_v2`.
    """
    _jit_topk_v2_module().topk_transform_kpool_ragged(
        scores,
        pool_lens,
        row_starts,
        token_seq_lens,
        page_table,
        page_table_row_index,
        out_offsets,
        out,
        page_size,
        pool_size,
    )


def topk_transform_packed_v2(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    *,
    row_starts: torch.Tensor,
    row_to_batch: Optional[torch.Tensor] = None,
) -> None:
    """Packed (DSA extend prefill) fused top-k + page-table transform.

    Row ``i`` selects the top-k of ``scores[i, ks : ks + seq_lens[i]]``
    (``ks = row_starts[i]``) and writes the page-table transform of the selected
    row-local positions into ``out_page_indices``, ``-1`` padded. Prefill expands
    one request into many query-token rows, so ``row_to_batch[i]`` (optional,
    ``(rows,)`` int32) names the ``page_tables`` row of the request row ``i``
    belongs to; omitting it indexes the table by score row. ``row_to_batch`` is
    not range-checked.

    This is :func:`topk_transform_ragged_v2` with a page-table output instead of
    an additive offset. Like ragged, it dispatches the implementation per row at
    runtime, so it needs no plan and no :func:`plan_topk_v2` metadata.

    NOTE: ``scores`` is MODIFIED IN PLACE -- the <= 3 columns ahead of each row's
    window that the 16-byte-aligned read base pulls in are masked out. They are
    invalid for that row and the buffer must have no other consumer, so do not
    pass a view with overlapping rows.
    ``seq_lens`` entries must be NON-NEGATIVE, as for the paged entry point.

    ROCm only: the kernel is compiled under ``USE_ROCM`` so that CUDA and XPU
    builds are untouched. Nothing in it is AMD-specific -- no non-ROCm caller
    produces this layout today.
    """
    assert is_hip_runtime(), "topk_transform_packed_v2 is compiled under USE_ROCM only"
    module = _jit_topk_v2_module()
    module.topk_transform_packed(
        scores,
        seq_lens,
        row_starts,
        page_tables,
        out_page_indices,
        page_size,
        row_to_batch,
    )
    if _tuned_check_wanted(scores):
        _check_tuned(
            "packed", scores, seq_lens, out_page_indices,
            lambda buf: _jit_topk_v2_module(False).topk_transform_packed(
                scores, seq_lens, row_starts, page_tables, buf, page_size, row_to_batch
            ),
            starts=row_starts,
            page_tables=page_tables if row_to_batch is None else page_tables[row_to_batch.long()],
            page_size=page_size,
        )


def topk_transform_sparse(
    logits: torch.Tensor,
    valid_lens: torch.Tensor,
    blocks: torch.Tensor,
    out_indices: torch.Tensor,
) -> None:
    """Top-``k`` (``k = out_indices.shape[1]``) of each row of the bf16 sparse
    ``logits`` within its first ``valid_lens[b]`` columns, ``-1`` padded, unordered;
    column ``j`` is written as ``blocks[b, j // 8] * 8 + j % 8``: pool slots for the
    published blocks as pool slots / 8, compressed positions for logical ids."""
    topk_transform_bf16_small(
        logits, valid_lens, blocks, out_indices, CANDIDATE_BLOCK_SIZE
    )
