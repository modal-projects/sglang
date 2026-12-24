"""The GLM LoopLM arithmetic contract at the CUDA operation boundaries."""

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.batch_invariant_ops import batch_invariant_ops
from sglang.srt.distributed.device_communicators import custom_all_reduce_v2 as ar
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
from sglang.srt.models import glm_loop
from sglang.srt.models.deepseek_v2 import MoEGate
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


_PUSH1, _PUSH2 = ar.AllReduceAlgo.ONE_SHOT_PUSH, ar.AllReduceAlgo.TWO_SHOT_PUSH
_PULL1, _PULL2 = ar.AllReduceAlgo.ONE_SHOT_PULL, ar.AllReduceAlgo.TWO_SHOT_PULL


@pytest.mark.parametrize(
    "is_hip,offset,rows,algos",
    [
        (False, 0, 0, []),
        (False, 0, 1, [_PUSH1]),
        (False, 1, 2, [_PUSH2]),
        (False, 0, 3, [_PULL1]),
        (False, 8, 4, [_PULL2]),
        (False, 1, 9, [_PULL2] * 3),
        (True, 0, 1, [_PULL1]),
    ],
)
def test_ordered_all_reduce_keeps_tail_and_rank_local_input(
    monkeypatch: pytest.MonkeyPatch,
    is_hip: bool,
    offset: int,
    rows: int,
    algos: list[ar.AllReduceAlgo],
) -> None:
    comm = SimpleNamespace(
        disabled=False,
        _has_pull=True,
        _max_pull_size=64,
        obj=object(),
        config=SimpleNamespace(
            eager=SimpleNamespace(
                one_shot_push_threshold=16,
                two_shot_push_threshold=32,
                one_shot_pull_threshold=48,
            )
        ),
    )
    calls = []

    def reduce(
        obj: object,
        x: torch.Tensor,
        algo: ar.AllReduceAlgo,
        *,
        use_multicast: bool = False,
        graph_params: torch.Tensor | None = None,
        signed_zero: bool = False,
    ) -> torch.Tensor:
        assert not use_multicast and graph_params is None
        assert signed_zero is not is_hip
        assert x.is_contiguous() and x.data_ptr() % 32 == 0
        assert 0 < x.nbytes <= comm._max_pull_size
        calls.append(algo)
        return x + 1

    monkeypatch.setattr(ar, "_is_hip", is_hip)
    monkeypatch.setattr(ar, "custom_all_reduce", reduce)
    x = torch.arange(rows * 8 + offset, dtype=torch.bfloat16)[offset:].view(rows, 8)
    original = x.clone()
    result = ar.CustomAllReduceV2.ordered_bf16_all_reduce(comm, x)
    assert torch.equal(result, original + 1)
    assert torch.equal(x, original)
    assert calls == algos


def test_ordered_all_reduce_fails_closed() -> None:
    comm = SimpleNamespace(disabled=False, _has_pull=True)
    with pytest.raises(ValueError, match="16-byte"):
        ar.CustomAllReduceV2.ordered_bf16_all_reduce(
            comm, torch.zeros(7, dtype=torch.bfloat16)
        )
    comm._has_pull = False
    with pytest.raises(RuntimeError, match="pull workspace"):
        ar.CustomAllReduceV2.ordered_bf16_all_reduce(
            comm, torch.zeros(8, dtype=torch.bfloat16)
        )


@pytest.mark.parametrize("rows", [0, 1, 17])
def test_router_and_indexer_keep_fp32_logits(
    monkeypatch: pytest.MonkeyPatch, rows: int
) -> None:
    def mm(
        x: torch.Tensor,
        w: torch.Tensor,
        out_dtype: torch.dtype,
        config: dict[str, int] | None,
    ) -> torch.Tensor:
        return (x.float() @ w.float()).to(out_dtype)

    monkeypatch.setattr(batch_invariant_ops, "_matmul_persistent_triton", mm)
    # The registered operator has a CUDA dispatch key only.
    logits = batch_invariant_ops.invariant_bf16_logits.__wrapped__
    monkeypatch.setattr("sglang.srt.models.deepseek_v2.invariant_bf16_logits", logits)
    monkeypatch.setattr(
        "sglang.srt.layers.attention.dsa.dsa_indexer.invariant_bf16_logits", logits
    )
    x = torch.tensor([[1.0, 2**-10]], dtype=torch.bfloat16).repeat(rows, 1)
    w = torch.ones(256, 2, dtype=torch.bfloat16)
    w[:128] *= -1
    gate = SimpleNamespace(weight=w, invariant_logits=True)
    indexer = SimpleNamespace(
        use_dsa_indexer_fusion=True,
        invariant_head_gates=True,
        wk_weights_proj=SimpleNamespace(weight=w[:160]),
        head_dim=128,
        n_heads=32,
    )
    router = MoEGate.forward(gate, x)
    key, heads = Indexer._fused_k_weights(indexer, x)
    assert key.dtype == torch.bfloat16 and key.shape == (rows, 128)
    assert torch.all(key == -1)
    assert router.shape == (rows, 256) and heads.shape == (rows, 32)
    assert router.dtype == heads.dtype == torch.float32
    assert torch.all(heads == 1 + 2**-10)
    assert torch.equal(router[:, 128:160], heads)


@pytest.mark.parametrize(
    "rows,columns,blackwell,programs,tile",
    [
        (1, 256, True, 16, 16),
        (17, 256, True, 32, 16),
        (128, 256, True, 128, 16),
        (144, 256, True, 144, 16),
        (145, 256, True, 4, 128),
        (16, 160, True, 10, 16),
        (224, 160, True, 140, 16),
        (225, 160, True, 4, 128),
        (4096, 256, True, 64, 128),
        (16, 256, False, 2, 128),
    ],
)
def test_projection_tiles_fit_one_wave(
    monkeypatch: pytest.MonkeyPatch,
    rows: int,
    columns: int,
    blackwell: bool,
    programs: int,
    tile: int,
) -> None:
    launches = []

    class Kernel:
        def __getitem__(self, grid):
            def launch(*args, **config):
                launches.append((grid(config)[0], config["BLOCK_SIZE_M"]))

            return launch

    monkeypatch.setattr(batch_invariant_ops, "matmul_kernel_persistent", Kernel())
    monkeypatch.setattr(batch_invariant_ops, "get_device_core_count", lambda: 148)
    monkeypatch.setattr(
        batch_invariant_ops, "is_blackwell_supported", lambda: blackwell
    )
    x = torch.zeros(rows, 128, dtype=torch.bfloat16)
    w = torch.zeros(columns, 128, dtype=torch.bfloat16)
    batch_invariant_ops.invariant_bf16_logits.__wrapped__(x, w)
    # Other models reach the same kernel here and keep the default tile.
    batch_invariant_ops._matmul_persistent_triton(x, w.t(), out_dtype=torch.float32)
    assert launches[0] == (programs, tile)
    assert launches[1][1] == 128


def test_compiled_projection_metadata() -> None:
    x = torch.empty(17, 6144, device="meta", dtype=torch.bfloat16)
    w = torch.empty(160, 6144, device="meta", dtype=torch.bfloat16)
    y = batch_invariant_ops.invariant_bf16_logits(x, w)
    assert y.shape == (17, 160) and y.dtype == torch.float32


@pytest.mark.parametrize(
    "fault", [None, "fusion", "ties", "topology", "disabled", "no_v2"]
)
def test_require_ordered_group(
    monkeypatch: pytest.MonkeyPatch, fault: str | None
) -> None:
    group = SimpleNamespace(
        world_size=8,
        ordered_bf16=False,
        ca_comm=SimpleNamespace(
            ordered_bf16_all_reduce=None
            if fault == "no_v2"
            else ar.CustomAllReduceV2.ordered_bf16_all_reduce,
            disabled=fault == "disabled",
        ),
    )
    parallel = SimpleNamespace(
        tp_group=group,
        attn_tp_group=group,
        moe_ep_group=group if fault != "topology" else object(),
    )
    execution = SimpleNamespace(
        comm=SimpleNamespace(
            enforce_disable_flashinfer_allreduce_fusion=fault != "fusion",
            enable_quant_communications=False,
        ),
        kernel=SimpleNamespace(dsa_topk_backend="flashinfer"),
    )
    monkeypatch.setattr(glm_loop, "get_parallel", lambda: parallel)
    monkeypatch.setattr(glm_loop, "get_exec", lambda: execution)
    with (
        envs.SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC.override(True),
        envs.SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK.override(
            "large" if fault == "ties" else "small"
        ),
        envs.SGLANG_DISABLE_DSA_INDEXER_FUSION.override(False),
    ):
        if fault is None:
            glm_loop._enable_ordered_bf16()
            assert group.ordered_bf16
        else:
            with pytest.raises(
                RuntimeError if fault in ("disabled", "no_v2") else ValueError
            ):
                glm_loop._enable_ordered_bf16()
            assert not group.ordered_bf16
