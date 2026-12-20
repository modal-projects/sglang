"""CPU-only metadata tests for explicit DP-attention LoRA routing."""

import sys
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.layers.dp_attention import DpPaddingMode
from sglang.srt.layers.layer_boundary import (
    NORM_QUANT_READOUT,
    PLAIN_ADD,
    Layout,
    StageKind,
    TokenAxis,
)
from sglang.srt.layers.layer_boundary.contracts import BatchVariant, EntryPath
from sglang.srt.layers.layer_boundary.prepare import _run_entry, _update_read
from sglang.srt.layers.layer_boundary.row_transport import (
    ComputeTransport,
    RowTransport,
    TransportRows,
)
from sglang.srt.lora.backend.base_backend import BaseLoRABackend
from sglang.srt.lora.backend.triton_backend import (
    TritonLoRABackend,
    gather_dp_attention_lora_batch_info,
)
from sglang.srt.lora.backend.triton_v2_backend import TritonV2LoRABackend
from sglang.srt.lora.lora_manager import LoRAManager
from sglang.srt.lora.lora_registry import LoRARef
from sglang.srt.lora.mem_pool import LoRAMemoryPool
from sglang.srt.lora.utils import LoRABatchInfo, Phase
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.runtime_context import (
    LoRABatchLayout,
    get_context,
    get_forward,
    get_parallel,
)
from sglang.test.boundary_fixtures import prepare_input, stub_plan, stub_stage
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.communicator_patch import COMMUNICATOR_MODULES
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def global_lm_head(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "sglang.srt.lora.backend.triton_backend.get_parallel",
        lambda: SimpleNamespace(enable_dp_lm_head=False),
    )
    # These tests route as DP rank 0.
    monkeypatch.setattr(
        "sglang.srt.lora.backend.triton_backend.dp_slot_in", lambda per_rank: 0
    )


def _batch_info(weight_indices: list[int], seg_lens: list[int]) -> LoRABatchInfo:
    seg_lens_tensor = torch.tensor(seg_lens, dtype=torch.int32)
    seg_indptr = torch.zeros(len(seg_lens) + 1, dtype=torch.int32)
    seg_indptr[1:] = torch.cumsum(seg_lens_tensor, dim=0)
    return LoRABatchInfo(
        bs=len(weight_indices),
        use_cuda_graph=False,
        num_segments=len(weight_indices),
        seg_lens=seg_lens_tensor,
        seg_indptr=seg_indptr,
        max_len=max(seg_lens, default=0),
        weight_indices=torch.tensor(weight_indices, dtype=torch.int32),
        lora_ranks=torch.tensor([0, 8, 4], dtype=torch.int32),
        scalings=torch.tensor([0.0, 2.0, 1.0]),
        permutation=None,
        expected_tokens=sum(seg_lens),
    )


def _routes(batch_info: LoRABatchInfo) -> list[int]:
    routes = torch.repeat_interleave(
        batch_info.weight_indices[: batch_info.num_segments],
        batch_info.seg_lens[: batch_info.num_segments],
    )
    if batch_info.permutation is None:
        return routes.tolist()
    unsorted_routes = torch.empty_like(routes)
    unsorted_routes[batch_info.permutation.long()] = routes
    return unsorted_routes.tolist()


class _LocalOnlyLoRABackend(BaseLoRABackend):
    supports_dp_attention = True

    def prepare_lora_batch(
        self,
        forward_batch,
        weight_indices,
        lora_ranks,
        scalings,
        use_cuda_graph,
        use_prefill_cuda_graph=False,
    ):
        self.batch_info = _batch_info(weight_indices, [1] * forward_batch.batch_size)
        self.batch_info.lora_ranks = torch.tensor(lora_ranks, dtype=torch.int32)
        self.batch_info.scalings = torch.tensor(scalings, dtype=torch.float32)


class TestDPAttentionBackendContract(CustomTestCase):
    def test_manager_requires_global_routing_only_for_dp_attention(self):
        """DPA must not proceed with local-only routing; non-DPA remains supported."""
        for attn_dp_enabled in (False, True):
            with self.subTest(attn_dp_enabled=attn_dp_enabled):
                backend = _LocalOnlyLoRABackend(
                    max_loras_per_batch=3, device=torch.device("cpu")
                )
                pool = LoRAMemoryPool.__new__(LoRAMemoryPool)
                pool.max_loras_per_batch = 3
                pool.uid_to_buffer_id = {None: 0, "adapter": 1}
                manager = LoRAManager.__new__(LoRAManager)
                manager.attn_dp_enabled = attn_dp_enabled
                manager.max_loras_per_batch = 3
                manager.num_pinned_loras = 1
                manager.lora_backend = backend
                manager.memory_pool = pool
                manager.loras = {
                    "adapter": SimpleNamespace(config=SimpleNamespace(r=8), scaling=2.0)
                }
                manager.lora_refs = {"adapter": LoRARef(lora_id="adapter", pinned=True)}
                manager.lora_modules = []
                manager.embed_tokens_module = None
                manager.lm_head_module = None
                tokens = torch.zeros(2, dtype=torch.int64)
                forward_batch = ForwardBatch(
                    forward_mode=ForwardMode.DECODE,
                    batch_size=2,
                    input_ids=tokens,
                    req_pool_indices=tokens,
                    seq_lens=tokens,
                    out_cache_loc=tokens,
                    seq_lens_sum=0,
                    lora_ids=[None, "adapter"],
                )
                tp_group = SimpleNamespace(
                    all_gather_object=lambda ids: [ids, ["adapter"]]
                )
                expectation = (
                    self.assertRaisesRegex(
                        NotImplementedError,
                        "_LocalOnlyLoRABackend.*prepare_global_lora_batch",
                    )
                    if attn_dp_enabled
                    else nullcontext()
                )
                with (
                    get_parallel().override(tp_group=tp_group),
                    patch.object(pool, "prepare_lora_batch"),
                    expectation,
                ):
                    manager.prepare_lora_batch(forward_batch)

                self.assertEqual(_routes(backend.batch_info), [0, 1])
                self.assertEqual(backend.batch_info.lora_ranks.tolist(), [0, 8, 0])
                self.assertEqual(backend.batch_info.scalings.tolist(), [0.0, 2.0, 0.0])
                self.assertTrue(backend.batch_info.has_active_lora)


def test_layout_selects_routing_without_shape_inference():
    backend = TritonLoRABackend(3, torch.device("cpu"))
    backend.batch_info = _batch_info([1, 0], [1, 1])
    backend.global_batch_info = _batch_info([2, 1], [1, 1])
    backend.sgemm_batch_info = backend._build_sgemm_routing(backend.batch_info)
    backend.global_sgemm_batch_info = backend._build_sgemm_routing(
        backend.global_batch_info
    )

    assert _routes(backend._sgemm_info()) == [1, 0]
    with get_forward().scoped(lora_batch_layout=LoRABatchLayout.TP_GLOBAL):
        assert _routes(backend._sgemm_info()) == [2, 1]
    assert _routes(backend._sgemm_info()) == [1, 0]


@pytest.mark.parametrize(
    "attention_widths",
    [
        {"attn_tp_size": 2, "attn_cp_size": 1},
        {"attn_tp_size": 1, "attn_cp_size": 2},
    ],
    ids=["attn-tp", "attn-cp"],
)
def test_manager_rejects_dp_attention_with_multi_rank_attention_groups(
    attention_widths,
):
    with (
        get_context().override_server_args(
            tp_size=4, attn_dp_size=2, enable_lora_overlap_loading=False
        ) as args,
        get_parallel().override(
            tp_size=4, attn_dp_size=2, moe_tp_size=4, **attention_widths
        ),
        pytest.raises(ValueError, match="requires --attn-dp-size equal to --tp-size"),
    ):
        LoRAManager(
            base_model=torch.nn.Linear(2, 2),
            base_hf_config=SimpleNamespace(),
            max_loras_per_batch=2,
            load_config=None,
            dtype=torch.float32,
            server_args=args,
            lora_backend="triton",
        )


@pytest.mark.parametrize("gathered_over_dp", [True, False])
@pytest.mark.parametrize("num_tokens", [0, 2])
@pytest.mark.parametrize("publish_lora_layout", [False, True])
def test_communicator_publishes_layout_at_each_transition(
    monkeypatch, gathered_over_dp, num_tokens, publish_lora_layout
):
    for module in COMMUNICATOR_MODULES:
        if hasattr(module, "get_parallel"):
            monkeypatch.setattr(
                module,
                "get_parallel",
                lambda: SimpleNamespace(attn_dp_enabled=publish_lora_layout),
            )
    # Start from TP_GLOBAL so an unpublished transition is distinguishable.
    initial = LoRABatchLayout.TP_GLOBAL
    expected_mlp = (
        LoRABatchLayout.TP_GLOBAL if gathered_over_dp else LoRABatchLayout.DP_LOCAL
    )
    expected_attn = LoRABatchLayout.DP_LOCAL
    if not publish_lora_layout:
        # Without LoRA under DP attention, the communicator leaves the flag alone.
        expected_mlp = expected_attn = initial
    communicator = stub_plan()
    communicator._publish_lora_layout = publish_lora_layout
    communicator.enters_stack = False
    communicator.paths[BatchVariant.SEQUENCE_PARALLEL] = None
    communicator.norm = lambda x: x
    communicator.qkv_latent_func = None
    gathered, local = Layout(frozenset()), Layout(frozenset({TokenAxis.ATTN_DP}))
    # The rows of the steps the batch runs decide, not the ordinary steps'.
    communicator.paths[BatchVariant.ORDINARY] = SimpleNamespace(
        entry=SimpleNamespace(input_rows=local if gathered_over_dp else gathered)
    )
    attention_entry = EntryPath(
        input_rows=local,
        prepare=partial(
            _run_entry,
            step=partial(
                _update_read,
                pre_move=None,
                enters_stack=False,
                read=NORM_QUANT_READOUT,
                update=PLAIN_ADD,
            ),
            carried_fusions=(),
            is_plain_add=True,
        ),
        input_move=lambda hidden_states, **kwargs: hidden_states,
        attn_input_adapter=lambda hidden_states, *args: hidden_states,
    )
    ffn_entry = EntryPath(
        prepare=lambda hidden_states, residual, *args, **kwargs: (
            hidden_states,
            residual,
        ),
        input_rows=gathered if gathered_over_dp else local,
        input_move=None,
        attn_input_adapter=None,
    )
    selected = SimpleNamespace(entry=ffn_entry)
    communicator.path_for = lambda forward_batch: selected
    hidden = torch.zeros(num_tokens, 4)
    with get_forward().scoped(lora_batch_layout=initial):
        for _ in range(2):
            selected.entry = ffn_entry
            prepare_input(stub_stage(communicator, StageKind.FFN), hidden, hidden, None)
            assert get_forward().lora_batch_layout is expected_mlp
            selected.entry = attention_entry
            prepare_input(
                stub_stage(communicator, StageKind.ATTENTION), hidden, None, None
            )
            assert get_forward().lora_batch_layout is expected_attn


@pytest.mark.parametrize("can_run_decode_cuda_graph", [False, True])
def test_manager_uses_current_dp_cuda_graph_eligibility(can_run_decode_cuda_graph):
    manager = LoRAManager.__new__(LoRAManager)
    manager.attn_dp_enabled = True
    manager.max_bs_in_decode_cuda_graph = 4
    tokens = torch.zeros(2, dtype=torch.int64)
    forward_batch = ForwardBatch(
        forward_mode=ForwardMode.DECODE,
        batch_size=2,
        input_ids=tokens,
        req_pool_indices=tokens,
        seq_lens=tokens,
        out_cache_loc=tokens,
        seq_lens_sum=0,
        can_run_decode_cuda_graph=can_run_decode_cuda_graph,
    )

    assert manager._use_cuda_graph_batch(forward_batch) is can_run_decode_cuda_graph


def test_dp_cuda_graph_global_routing_does_not_require_logprob_metadata(
    monkeypatch: pytest.MonkeyPatch,
):
    local_batch_info = _batch_info([1, 2], [1, 1])
    local_batch_info.use_cuda_graph = True
    graph_batch_info = _batch_info([0, 0, 0, 0], [1, 1, 1, 1])
    graph_batch_info.use_cuda_graph = True

    def gather(output, local, forward_batch):
        assert local.tolist() == [1, 2]
        output.copy_(torch.tensor([1, 2, 0, 0], dtype=torch.int32))

    monkeypatch.setattr(
        "sglang.srt.lora.backend.triton_backend.dp_gather_replicate", gather
    )
    _, global_batch_info, lm_head_batch_infos = gather_dp_attention_lora_batch_info(
        SimpleNamespace(global_num_tokens_cpu=[2, 2], is_extend_in_batch=False),
        local_batch_info,
        graph_batch_info,
        True,
        0,
        None,
    )

    assert global_batch_info is graph_batch_info
    assert _routes(global_batch_info) == [1, 2, 0, 0]
    assert lm_head_batch_infos is None


def test_local_lm_head_keeps_local_pruned_routing(
    monkeypatch: pytest.MonkeyPatch,
):
    backend = TritonLoRABackend(3, torch.device("cpu"))
    backend.batch_info = _batch_info([1, 2], [3, 1])
    local_lm_head = backend.lm_head_batch_info = _batch_info([1, 2], [1, 1])
    backend.has_global_active_lora = True
    monkeypatch.setattr(
        "sglang.srt.lora.backend.triton_backend.get_parallel",
        lambda: SimpleNamespace(enable_dp_lm_head=True),
    )

    gather_count = 0

    def gather(output, local, forward_batch):
        nonlocal gather_count
        assert local.tolist() == [1, 1, 1, 2]
        output.copy_(torch.tensor([1, 1, 1, 2, 0, 0, 0, 0], dtype=torch.int32))
        gather_count += 1

    monkeypatch.setattr(
        "sglang.srt.lora.backend.triton_backend.dp_gather_replicate", gather
    )
    forward_batch = SimpleNamespace(
        global_num_tokens_cpu=[4, 4],
        is_extend_in_batch=True,
        dp_padding_mode=DpPaddingMode.MAX_LEN,
        dp_local_start_pos=None,
        dp_local_num_tokens=None,
    )

    backend.prepare_global_lora_batch(forward_batch)
    assert gather_count == 1
    assert backend.lm_head_batch_info is local_lm_head
    assert _routes(backend.lm_head_batch_info) == [1, 2]


def test_prepare_global_routing_gathers_pruned_lm_head_routes(
    monkeypatch: pytest.MonkeyPatch,
):
    backend = TritonLoRABackend(3, torch.device("cpu"))
    backend.batch_info = _batch_info([1, 2], [1, 1])
    backend.lm_head_batch_info = _batch_info([1, 2], [1, 1])
    backend.has_global_active_lora = True

    gather_count = 0

    def gather(
        output: torch.Tensor,
        local: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> None:
        nonlocal gather_count
        if gather_count == 0:
            assert local.tolist() == [1, 2, 0]
            output.copy_(torch.tensor([1, 2, 0, 0], dtype=torch.int32))
        else:
            assert local.tolist() == [1, 2]
            assert forward_batch.dp_padding_mode is DpPaddingMode.SUM_LEN
            output.copy_(torch.tensor([1, 2, 0, 2, 2], dtype=torch.int32))
        gather_count += 1

    monkeypatch.setattr(
        "sglang.srt.lora.backend.triton_backend.dp_gather_replicate", gather
    )
    forward_batch = ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=2,
        input_ids=torch.zeros(3, dtype=torch.int64),
        req_pool_indices=torch.zeros(2, dtype=torch.int64),
        seq_lens=torch.zeros(2, dtype=torch.int64),
        out_cache_loc=torch.zeros(3, dtype=torch.int64),
        seq_lens_sum=0,
        global_num_tokens_cpu=[3, 1],
        global_num_tokens_gpu=torch.tensor([3, 1]),
        global_num_tokens_for_logprob_cpu=[2, 3],
        global_num_tokens_for_logprob_gpu=torch.tensor([2, 3]),
        is_extend_in_batch=True,
    )

    backend.prepare_global_lora_batch(forward_batch)

    assert gather_count == 2
    assert backend.batch_info.num_segments == 3
    assert _routes(backend.batch_info) == [1, 2, 0]
    assert backend.lm_head_batch_info is not None
    assert _routes(backend.lm_head_batch_info) == [1, 2, 0, 2, 2]


def test_prepare_global_routing_gathers_unpadded_decode_lm_head_routes(
    monkeypatch: pytest.MonkeyPatch,
):
    backend = TritonLoRABackend(3, torch.device("cpu"))
    backend.batch_info = _batch_info([1, 2, 0], [1, 1, 1])
    backend.has_global_active_lora = True

    gather_count = 0

    def gather(
        output: torch.Tensor,
        local: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> None:
        nonlocal gather_count
        if gather_count == 0:
            assert local.tolist() == [1, 2, 0]
            output.copy_(torch.tensor([1, 2, 0, 2, 0, 0], dtype=torch.int32))
        else:
            assert local.tolist() == [1, 2]
            assert forward_batch.dp_padding_mode is DpPaddingMode.SUM_LEN
            output.copy_(torch.tensor([1, 2, 2], dtype=torch.int32))
        gather_count += 1

    monkeypatch.setattr(
        "sglang.srt.lora.backend.triton_backend.dp_gather_replicate", gather
    )
    forward_batch = ForwardBatch(
        forward_mode=ForwardMode.DECODE,
        batch_size=3,
        input_ids=torch.zeros(3, dtype=torch.int64),
        req_pool_indices=torch.zeros(3, dtype=torch.int64),
        seq_lens=torch.zeros(3, dtype=torch.int64),
        out_cache_loc=torch.zeros(3, dtype=torch.int64),
        seq_lens_sum=0,
        global_num_tokens_cpu=[3, 3],
        global_num_tokens_gpu=torch.tensor([3, 3]),
        global_num_tokens_for_logprob_cpu=[2, 1],
        global_num_tokens_for_logprob_gpu=torch.tensor([2, 1]),
        is_extend_in_batch=False,
    )

    backend.prepare_global_lora_batch(forward_batch)

    assert gather_count == 2
    assert backend.global_batch_info is not None
    assert _routes(backend.global_batch_info) == [1, 2, 0, 2, 0, 0]
    assert backend.lm_head_batch_info is not None
    assert _routes(backend.lm_head_batch_info) == [1, 2, 2]


@pytest.mark.parametrize("is_overlapped", [False, True])
def test_stage_boundary_row_transport_publishes_compute_lora_layout(is_overlapped):
    local = Layout(frozenset({TokenAxis.ATTN_DP}))
    gathered = Layout(frozenset())
    rows = TransportRows(source=local, compute=gathered, returned=local)
    seen_inside_bind: list[LoRABatchLayout] = []

    class _FakeTransport(ComputeTransport):
        def __init__(self, hidden, transport_rows):
            self.rows = transport_rows
            self.input = hidden if is_overlapped else torch.cat([hidden, hidden], dim=0)
            self.is_overlapped = is_overlapped

    def _bind(hidden, forward_batch, context, ordinary, overlapped):
        # Local work inside bind (e.g. local shared experts before gather) sees source rows.
        seen_inside_bind.append(get_forward().lora_batch_layout)
        return _FakeTransport(hidden, ordinary)

    plan = stub_plan()
    plan._publish_lora_layout = True
    plan.enters_stack = False
    plan.paths[BatchVariant.SEQUENCE_PARALLEL] = None
    plan.variant_for = lambda forward_batch: BatchVariant.ORDINARY
    ffn_entry = EntryPath(
        prepare=lambda hidden_states, residual, *args, **kwargs: (
            hidden_states,
            residual,
        ),
        input_rows=local,
        input_move=None,
        attn_input_adapter=None,
    )
    plan.path_for = lambda forward_batch: SimpleNamespace(entry=ffn_entry)
    stage = stub_stage(plan, StageKind.FFN)
    stage.declaration = SimpleNamespace(
        kind=StageKind.FFN,
        row_transport=RowTransport(
            rows={BatchVariant.ORDINARY: rows},
            bind=_bind,
            overlapped_rows={BatchVariant.ORDINARY: rows} if is_overlapped else None,
        ),
    )

    hidden = torch.zeros(2, 4)
    with get_forward().scoped(lora_batch_layout=LoRABatchLayout.TP_GLOBAL):
        prepare_input(stage, hidden, hidden, None)
        assert seen_inside_bind == [LoRABatchLayout.DP_LOCAL]
        expected = LoRABatchLayout.DP_LOCAL if is_overlapped else LoRABatchLayout.TP_GLOBAL
        assert get_forward().lora_batch_layout is expected


@pytest.mark.parametrize("has_global_active_lora,expected", [(True, "lora"), (False, "nolora")])
@pytest.mark.parametrize("local_lora_ids", [[None], [], ["a0"]])
def test_dp_decode_graph_lora_variant_uses_global_activity(
    has_global_active_lora, expected, local_lora_ids
):
    runner = DecodeCudaGraphRunner.__new__(DecodeCudaGraphRunner)
    runner.record_nolora_graph = True
    runner.model_runner = SimpleNamespace(
        lora_manager=SimpleNamespace(
            attn_dp_enabled=True,
            lora_backend=SimpleNamespace(has_global_active_lora=has_global_active_lora),
        )
    )
    fb = SimpleNamespace(lora_ids=local_lora_ids)
    assert runner._resolve_lora_variant(fb) == expected


def test_manager_dp_cuda_graph_batch_uses_global_max_batch_size():
    manager = LoRAManager.__new__(LoRAManager)
    manager.attn_dp_enabled = True
    manager.max_bs_in_decode_cuda_graph = 32
    # Local rank has bs=10 (<= 32), but rank 0 has 40 (> 32): all ranks must agree False.
    fb = SimpleNamespace(
        batch_size=10,
        forward_mode=ForwardMode.DECODE,
        can_run_decode_cuda_graph=True,
        original_global_num_tokens_cpu=[40, 10, 0, 0],
    )
    assert manager._use_cuda_graph_batch(fb) is False


@pytest.mark.parametrize(
    "capture_mode,expected_phase,expected_decode",
    [
        (ForwardMode.DECODE, Phase.DECODE, True),
        (ForwardMode.TARGET_VERIFY, Phase.PREFILL, False),
    ],
)
def test_triton_v2_dp_decode_cuda_graph_replay_and_phase(
    monkeypatch: pytest.MonkeyPatch,
    capture_mode,
    expected_phase,
    expected_decode,
):
    monkeypatch.setattr(
        "sglang.srt.lora.backend.triton_v2_backend.get_parallel",
        lambda: SimpleNamespace(num_dp_ranks=2, enable_dp_lm_head=False),
    )
    monkeypatch.setattr(
        "sglang.srt.lora.backend.triton_v2_backend.dp_slot_in", lambda per_rank: 0
    )

    backend = TritonV2LoRABackend(3, torch.device("cpu"))
    sm100_calls: list[tuple[list[int], int | None]] = []
    backend._sm100 = SimpleNamespace(
        active=True,
        fill_decode_batch=lambda batch, wi, ranks, scales: (
            batch.lora_ranks.copy_(torch.tensor(ranks, dtype=torch.int32)),
            batch.scalings.copy_(torch.tensor(scales, dtype=torch.float32)),
            batch.weight_indices[: len(wi)].copy_(torch.tensor(wi, dtype=torch.int32))
            if wi
            else None,
        ),
        on_prepare_batch=lambda wi, ranks, *, use_prefill_cuda_graph, override_num_tokens=None, is_decode_or_verify=None, tokens_per_request=1: sm100_calls.append(
            (list(wi), override_num_tokens)
        ),
        reset_batch_state=lambda: None,
        forward_gate_up_swiglu=lambda *args: "sm100_swiglu",
        forward_attention_inputs=lambda *args: "sm100_attn",
        forward_with_base=lambda *args, **kwargs: "sm100_linear",
    )
    backend.init_decode_cuda_graph_batch_info(max_bs_in_cuda_graph=4, num_tokens_per_req=1)
    backend.init_dp_attention_cuda_graph_batch_info(max_num_tokens=4)

    def gather(output, local, forward_batch):
        output.copy_(torch.cat([local, torch.tensor([2, -1], dtype=torch.int32)]))

    monkeypatch.setattr(
        "sglang.srt.lora.backend.triton_v2_backend.dp_gather_replicate", gather
    )
    # Decode replay fb_view is a SimpleNamespace without is_extend_in_batch.
    fb_view = SimpleNamespace(
        forward_mode=capture_mode,
        batch_size=2,
        input_ids=torch.zeros(2, dtype=torch.int64),
        spec_info=SimpleNamespace(draft_token_num=1) if capture_mode.is_extend() else None,
        global_num_tokens_cpu=[2, 2],
    )
    backend.prepare_lora_batch(
        fb_view, [1, 0], [0, 8, 4], [0.0, 2.0, 1.0], use_decode_cuda_graph=True
    )
    backend.prepare_global_lora_batch(fb_view)

    assert sm100_calls[-1] == ([1, 0], 2)
    assert backend.global_batch_info is backend.decode_cuda_graph_global_batch_info
    assert backend.global_batch_info.token_slots.tolist() == [1, -1, 2, -1, -1, -1, -1, -1]
    assert backend.global_runner.phase is expected_phase
    assert backend.global_batch_info.is_prefill is False
    assert backend.is_decode_active_for(LoRABatchLayout.TP_GLOBAL) is expected_decode

    # DP_LOCAL hits SM100 hooks on DECODE; TP_GLOBAL always bypasses SM100 to global_runner.
    with get_forward().scoped(lora_batch_layout=LoRABatchLayout.DP_LOCAL):
        assert backend.get_batch_info() is backend.batch_info
        assert backend._runner_for(None) is backend.runner
        if expected_decode:
            assert backend.forward_with_base(
                None, torch.zeros(2, 2), None, None, None, 0, [2]
            ) == "sm100_linear"
        assert backend.forward_gate_up_swiglu(None, torch.zeros(2, 2)) == "sm100_swiglu"
        assert backend.forward_attention_inputs(None, torch.zeros(2, 2), None) == "sm100_attn"
    with get_forward().scoped(lora_batch_layout=LoRABatchLayout.TP_GLOBAL):
        assert backend.get_batch_info() is backend.global_batch_info
        assert backend._runner_for(None) is backend.global_runner
        assert backend.forward_gate_up_swiglu(None, torch.zeros(4, 2)) is None
        assert backend.forward_attention_inputs(None, torch.zeros(4, 2), None) is None

    # Padded capture-mode view for an IDLE rank has lora_ids padded to base slot [0, 0].
    idle_view = SimpleNamespace(
        forward_mode=capture_mode,
        actual_forward_mode=ForwardMode.IDLE,
        batch_size=2,
        input_ids=torch.zeros(2, dtype=torch.int64),
        spec_info=SimpleNamespace(draft_token_num=1) if capture_mode.is_extend() else None,
        global_num_tokens_cpu=[2, 2],
    )
    backend.prepare_lora_batch(
        idle_view, [0, 0], [0, 8, 4], [0.0, 2.0, 1.0], use_decode_cuda_graph=True
    )
    backend.prepare_global_lora_batch(idle_view)
    assert sm100_calls[-1] == ([0, 0], 2)
    assert backend.global_batch_info.token_slots[:4].tolist() == [-1, -1, 2, -1]


def test_triton_v2_dp_eager_max_len_extend_idle_and_lm_head(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        "sglang.srt.lora.backend.triton_v2_backend.get_parallel",
        lambda: SimpleNamespace(num_dp_ranks=2, enable_dp_lm_head=False),
    )
    monkeypatch.setattr(
        "sglang.srt.lora.backend.triton_v2_backend.dp_slot_in", lambda per_rank: 0
    )

    backend = TritonV2LoRABackend(3, torch.device("cpu"))
    backend.validate_lora_targets(None, {"lm_head"})

    # MAX_LEN-padded EXTEND: extend_num_tokens=5 > sum(extend_seq_lens_cpu=[2, 1])=3.
    extend_fb = ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=2,
        input_ids=torch.zeros(5, dtype=torch.int64),
        req_pool_indices=torch.zeros(2, dtype=torch.int64),
        seq_lens=torch.tensor([2, 1], dtype=torch.int64),
        out_cache_loc=torch.zeros(5, dtype=torch.int64),
        seq_lens_sum=3,
        extend_num_tokens=5,
        extend_seq_lens_cpu=[2, 1],
        global_num_tokens_cpu=[5, 5],
        global_num_tokens_gpu=torch.tensor([5, 5]),
        global_num_tokens_for_logprob_cpu=[2, 3],
        global_num_tokens_for_logprob_gpu=torch.tensor([2, 3]),
        is_extend_in_batch=True,
    )
    gathered_inputs: list[list[int]] = []

    def gather(output, local, fb):
        gathered_inputs.append(local.tolist())
        if len(gathered_inputs) == 1:
            output.copy_(
                torch.cat([local, torch.tensor([2, 2, -1, -1, -1], dtype=torch.int32)])
            )
        else:
            assert fb.dp_padding_mode is DpPaddingMode.SUM_LEN
            output.copy_(torch.tensor([1, 2, -1, 2, 1], dtype=torch.int32))

    monkeypatch.setattr(
        "sglang.srt.lora.backend.triton_v2_backend.dp_gather_replicate", gather
    )
    backend.prepare_lora_batch(
        extend_fb, [1, 2], [0, 8, 4], [0.0, 2.0, 1.0], use_decode_cuda_graph=False
    )
    backend.prepare_global_lora_batch(extend_fb)

    assert backend.batch_info.token_slots.tolist() == [1, 1, 2, -1, -1]
    assert gathered_inputs[0] == [1, 1, 2, -1, -1]
    assert backend.global_batch_info.is_prefill is True
    assert backend.global_runner.phase is Phase.PREFILL
    assert backend.is_decode_active_for(LoRABatchLayout.TP_GLOBAL) is False
    assert backend.lm_head_batch_info is not None
    assert backend.lm_head_batch_info.token_slots.tolist() == [1, 2, -1, 2, 1]
    assert backend.lm_head_pass_batch_infos is None
    with get_forward().scoped(lora_batch_layout=LoRABatchLayout.TP_GLOBAL):
        runner = backend._runner_for(backend.lm_head_batch_info)
        assert runner is backend.lm_head_runner
        assert runner.token_slots.tolist() == [1, 2, -1, 2, 1]
        assert runner.phase is Phase.PREFILL

    # Eager IDLE rank joining an extend batch keeps global_batch_info.is_prefill True.
    idle_fb = SimpleNamespace(
        forward_mode=ForwardMode.IDLE,
        batch_size=0,
        global_num_tokens_cpu=[1, 2],
        global_num_tokens_for_logprob_cpu=None,
        is_extend_in_batch=True,
    )
    monkeypatch.setattr(
        "sglang.srt.lora.backend.triton_v2_backend.dp_gather_replicate",
        lambda out, local, fb: out.copy_(
            torch.cat([local, torch.tensor([1, 2], dtype=torch.int32)])
        ),
    )
    backend.prepare_lora_batch(
        idle_fb, [], [0, 8, 4], [0.0, 2.0, 1.0], use_decode_cuda_graph=False
    )
    backend.prepare_global_lora_batch(idle_fb)
    backend.batch_info = None
    assert backend.get_batch_info(LoRABatchLayout.DP_LOCAL) is None
    assert backend.get_batch_info(LoRABatchLayout.TP_GLOBAL) is backend.global_batch_info
    assert backend.global_batch_info.token_slots.tolist() == [-1, 1, 2]
    assert backend.global_batch_info.is_prefill is True
    assert backend.is_decode_active_for(LoRABatchLayout.TP_GLOBAL) is False

    # Eager DECODE rank joining a peer's EXTEND step: DP_LOCAL decodes, TP_GLOBAL prefills.
    mixed_decode_fb = ForwardBatch(
        forward_mode=ForwardMode.DECODE,
        batch_size=2,
        input_ids=torch.zeros(2, dtype=torch.int64),
        req_pool_indices=torch.zeros(2, dtype=torch.int64),
        seq_lens=torch.zeros(2, dtype=torch.int64),
        out_cache_loc=torch.zeros(2, dtype=torch.int64),
        seq_lens_sum=0,
        global_num_tokens_cpu=[3, 2],
        global_num_tokens_gpu=torch.tensor([3, 2]),
        is_extend_in_batch=True,
    )
    backend.prepare_lora_batch(
        mixed_decode_fb, [1, 2], [0, 8, 4], [0.0, 2.0, 1.0], use_decode_cuda_graph=False
    )
    backend.prepare_global_lora_batch(mixed_decode_fb)
    assert backend.batch_info.num_tokens == 3
    assert backend.batch_info.token_slots.tolist() == [1, 2, -1]
    assert backend.global_batch_info.is_prefill is True
    assert backend.global_runner.phase is Phase.PREFILL
    assert backend.is_decode_active_for(LoRABatchLayout.DP_LOCAL) is True
    assert backend.is_decode_active_for(LoRABatchLayout.TP_GLOBAL) is False


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
