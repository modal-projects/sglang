from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe import topk as topk_module
from sglang.srt.lora.moe.base_gemm_provider import (
    cutedsl_blockscaled as provider_module,
)
from sglang.srt.lora.moe.base_gemm_provider.cutedsl_blockscaled import (
    CuteDslMxfp8MaskedProvider,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
DEVICE = "cuda"
EXPERTS, TOP_K, HIDDEN, INTER = 32, 8, 1536, 256


def _provider(token_width: int) -> CuteDslMxfp8MaskedProvider:
    from sglang.kernels.ops.lora.moe.cutedsl import schedule_builder
    from sglang.kernels.ops.lora.moe.quant_blockscaled import BlockScaledRows

    provider = object.__new__(CuteDslMxfp8MaskedProvider)
    provider.__dict__.update(
        quant_info=SimpleNamespace(
            num_local_experts=EXPERTS, hidden_size=HIDDEN, intermediate_size=INTER
        ),
        _gate_up_slices=2,
        _config_table=None,
        _xwide_by_heuristic=False,
        _compiled={token_width: {}},
        _max_token_clusters=schedule_builder.MAX_TOKEN_CLUSTERS,
        _build_schedules=schedule_builder.build_dual_stage_schedules_masked,
        _schedule_capacities=schedule_builder.dual_stage_schedule_capacities_masked,
        _w13=torch.empty(0, dtype=torch.float8_e4m3fn),
        _pack=1,
        _per_row=False,
        _row_denominator=0.0,
        _nvfp4_4over6=None,
        _act_scale={"gemm1": None, "gemm2": None},
        _rows_cls=BlockScaledRows,
        _scale_atom_bytes=lambda rows, k, vec, experts: (
            experts * -(-rows // 128) * (k // (4 * vec)) * 512
        ),
    )
    return provider


def _rows_in_pair_order(state, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    pairs = torch.nonzero(ids.view(-1) >= 0).view(-1)
    rows = state.pair_to_row[pairs].long()
    assert torch.equal(rows // state.m_max, ids.view(-1)[pairs].long())
    assert rows.unique().numel() == rows.numel()
    codes = state.hidden_permuted.view(-1, HIDDEN)[rows].view(torch.uint8)
    slab, row = rows // state.m_max, rows % state.m_max
    group = torch.arange(HIDDEN // 32, device=rows.device)
    block = slab * -(-state.m_max // 128) + row // 128
    byte = (row % 32) * 16 + row // 32 % 4 * 4
    atoms = (block * (HIDDEN // 128))[:, None] + group // 4
    return codes, state.sf_rows[atoms * 512 + byte[:, None] + group % 4]


@pytest.mark.parametrize(
    "tokens,live,token_width,one_launch",
    [
        (1, 1, 64, True),
        (16, 15, 64, True),
        (16, 0, 64, True),
        (32, 30, 128, True),
        pytest.param(16, 16, 8, False, id="two-token-tiles"),
        (33, 33, 64, False),
    ],
)
def test_one_launch_prepare_matches_the_separate_launches(
    tokens: int, live: int, token_width: int, one_launch: bool
) -> None:
    gen = torch.Generator().manual_seed(tokens + live)
    scale = torch.logspace(-20, 6, HIDDEN, base=2.0)
    hidden = (torch.randn((tokens, HIDDEN), generator=gen) * scale).bfloat16()
    ids = torch.stack(
        [torch.randperm(48, generator=gen)[:TOP_K] for _ in range(tokens)]
    ).int()
    ids[ids >= EXPERTS] = -1
    ids[live:] = -1
    hidden, ids = hidden.to(DEVICE), ids.to(DEVICE)
    provider = _provider(token_width)

    states = []
    for enabled in (False, True):
        with (
            envs.SGLANG_OPT_GLM_LOOP_BATCH_INVARIANT.override(enabled),
            patch.object(
                provider_module,
                "small_masked_mxfp8_prepare",
                wraps=provider_module.small_masked_mxfp8_prepare,
            ) as launch,
        ):
            states.append(provider.prepare(hidden, ids, TOP_K))
        assert launch.called is (enabled and one_launch)
    ref, got = states
    _check_rows(ref, got, ids)


def _check_rows(ref, got, ids: torch.Tensor) -> None:
    assert (ref.m_max, ref.token_width) == (got.m_max, got.token_width)
    assert torch.equal(ref.masked_m, got.masked_m)
    assert torch.equal(ref.pair_to_row < 0, got.pair_to_row < 0)
    for stage in ("gemm1", "gemm2"):
        want, have = (getattr(s, f"{stage}_tiles") for s in (ref, got))
        assert torch.equal(want, have)
        want, have = (getattr(s, f"{stage}_schedule")[: int(want)] for s in (ref, got))
        assert torch.equal(want, have)
    for want, have in zip(
        _rows_in_pair_order(ref, ids), _rows_in_pair_order(got, ids), strict=True
    ):
        assert torch.equal(want, have)


def test_router_masks_padded_rows_on_replay() -> None:
    generator = torch.Generator(device=DEVICE).manual_seed(420)
    logits = torch.randn((16, 256), generator=generator, device=DEVICE)
    config = topk_module.TopKConfig(
        top_k=TOP_K,
        use_grouped_topk=True,
        topk_group=1,
        num_expert_group=1,
        renormalize=True,
        correction_bias=torch.randn(256, generator=generator, device=DEVICE) * 0.1,
        aot_gate_numerics=True,
    )
    count = torch.zeros(1, device=DEVICE, dtype=torch.int32)
    hidden = torch.randn((16, HIDDEN), device=DEVICE, generator=generator).bfloat16()
    provider = _provider(64)

    def select():
        selection = topk_module.select_experts(
            hidden_states=hidden,
            router_logits=logits,
            topk_config=config,
            num_token_non_padded=count,
        )

        ids = selection.topk_ids.int()
        local_ids = torch.where(ids < EXPERTS, ids, -1)
        return selection, local_ids, provider.prepare(hidden, local_ids, TOP_K)

    torch.cuda.synchronize()
    with get_context().override_server_args(), torch.cuda.stream(torch.cuda.Stream()):
        with envs.SGLANG_OPT_GLM_LOOP_BATCH_INVARIANT.override(True):
            select()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                got, got_ids, got_rows = select()
        with envs.SGLANG_OPT_GLM_LOOP_BATCH_INVARIANT.override(False):
            for live in (16, 0, 15, 1, 16):
                count.fill_(live)
                logits.normal_(generator=generator)
                hidden.normal_(generator=generator)
                ref, ref_ids, ref_rows = select()
                graph.replay()
                assert torch.equal(ref.topk_ids, got.topk_ids)
                assert torch.equal(ref_ids, got_ids)
                _check_rows(ref_rows, got_rows, ref_ids)
                assert (got.topk_ids[live:] == -1).all()
                assert torch.equal(ref.topk_weights[:live], got.topk_weights[:live])
