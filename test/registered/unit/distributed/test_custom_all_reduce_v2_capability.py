import os
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.arg_groups.attention_hook import handle_deterministic_inference
from sglang.srt.arg_groups.overrides import resolved_view
from sglang.srt.distributed.device_communicators import custom_all_reduce_v2
from sglang.srt.distributed.device_communicators.configs.custom_all_reduce_v2 import (
    _sm100_configs,
)
from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.environ import envs
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


def _patch_group(monkeypatch, *, world_size, same_node):
    group = object()
    device = object()
    monkeypatch.setattr(
        custom_all_reduce_v2.dist,
        "get_world_size",
        lambda group: world_size,
    )
    monkeypatch.setattr(
        custom_all_reduce_v2,
        "get_supported_world_sizes",
        lambda: (world_size,),
    )
    monkeypatch.setattr(
        custom_all_reduce_v2,
        "in_the_same_node_as",
        lambda group, source_rank: [same_node] * world_size,
    )
    return group, device


@pytest.mark.parametrize(
    ("same_node", "has_fabric_clique", "uses_vmm", "expected"),
    [
        (False, True, True, True),
        (False, False, True, False),
        (False, True, False, False),
        (True, None, None, True),
    ],
)
def test_topology_capability(
    monkeypatch, same_node, has_fabric_clique, uses_vmm, expected
):
    world_size = 8 if same_node else 16
    group, device = _patch_group(
        monkeypatch,
        world_size=world_size,
        same_node=same_node,
    )

    def is_one_clique(group, device):
        if same_node:
            pytest.fail("intra-node groups do not need a fabric clique")
        return has_fabric_clique

    def is_vmm_backed(device):
        if same_node:
            pytest.fail("intra-node groups do not need VMM")
        return uses_vmm

    intra_node_capability = Mock(return_value=True)

    monkeypatch.setattr(
        custom_all_reduce_v2,
        "is_one_nvlink_clique",
        is_one_clique,
    )
    monkeypatch.setattr(
        custom_all_reduce_v2,
        "_is_vmm_backed_allocator",
        is_vmm_backed,
    )
    monkeypatch.setattr(
        custom_all_reduce_v2,
        "can_use_custom_all_reduce_with_nvlink",
        intra_node_capability,
    )

    assert custom_all_reduce_v2.can_use_custom_all_reduce_v2(group, device) is expected
    if same_node:
        intra_node_capability.assert_called_once_with(
            group=group,
            device=device,
            supported_world_size=[world_size],
            cls_name="CustomAllReduceV2",
        )
    else:
        intra_node_capability.assert_not_called()


@pytest.mark.parametrize(
    ("disabled", "has_multicast", "nbytes", "num_blocks", "expected"),
    [
        (False, True, 1024, 4, True),
        (False, True, 1025, 4, False),
        (False, True, 1024, 5, False),
        (False, True, 0, 1, False),
        (False, False, 1024, 4, True),
        (True, None, 1024, 4, False),
    ],
)
def test_supports_push(disabled, has_multicast, nbytes, num_blocks, expected):
    """Push is offered within the plane's inclusive capacity, with or without multicast."""
    comm = object.__new__(custom_all_reduce_v2.CustomAllReduceV2)
    comm.disabled = disabled
    # A disabled communicator never builds its planes, so these stay unset.
    if not disabled:
        comm.has_multicast = has_multicast
        comm.max_push_size = 1024
        comm._push_counter = torch.zeros(4)
    assert comm.supports_push(nbytes=nbytes, num_blocks=num_blocks) is expected


@pytest.mark.parametrize(
    ("ordered", "disabled"), [(False, False), (True, False), (True, True)]
)
def test_deterministic_tp_custom_all_reduce(ordered: bool, disabled: bool) -> None:
    args = ServerArgs(
        model_path="dummy",
        enable_deterministic_inference=True,
        attention_backend="triton",
        tp_size=8,
        disable_custom_all_reduce=disabled,
    )
    with (
        patch.dict(os.environ),
        override_platform(is_cuda=True, is_hip=False),
        envs.SGLANG_CUSTOM_ALL_REDUCE_V2_ORDERED_BF16.override(ordered),
    ):
        if ordered and disabled:
            with pytest.raises(ValueError, match="--disable-custom-all-reduce"):
                handle_deterministic_inference(args)
            return
        handle_deterministic_inference(args)
        cfg = resolved_view(args)
        assert cfg.disable_custom_all_reduce is (not ordered)
        assert not cfg.enable_torch_symm_mem
        assert os.environ["NCCL_ALGO"] == "allreduce:tree"
        assert os.environ["NCCL_MIN_NCHANNELS"] == os.environ["NCCL_MAX_NCHANNELS"]


@pytest.mark.parametrize("graph", [False, True])
def test_ordered_bf16_avoids_multicast_and_respects_capacity(graph: bool) -> None:
    comm = object.__new__(custom_all_reduce_v2.CustomAllReduceV2)
    comm.disabled = False
    comm.ordered_bf16 = True
    comm.config = _sm100_configs(148)[8]
    comm.max_pull_size = 64 << 20
    plan = comm._pick_config(comm.max_pull_size, graph, torch.bfloat16)
    assert plan is not None and not plan.use_multicast and plan.use_graph == graph
    assert comm._pick_config(comm.max_pull_size + 16, graph, torch.bfloat16) is None
    fp16_plan = comm._pick_config(comm.max_pull_size, graph, torch.float16)
    assert fp16_plan is not None and fp16_plan.use_multicast


@pytest.mark.parametrize("available", [False, True])
def test_ordered_all_reduce_rejects_missing_or_unaligned_input(available: bool) -> None:
    group = object.__new__(GroupCoordinator)
    group.ca_comm = None
    if available:
        comm = object.__new__(custom_all_reduce_v2.CustomAllReduceV2)
        comm.disabled = False
        comm.ordered_bf16 = True
        group.ca_comm = comm
    unaligned = torch.empty(17, dtype=torch.bfloat16)[1:]
    with pytest.raises(RuntimeError, match="Ordered BF16 all-reduce"):
        group._all_reduce_out_place(unaligned, "ordered")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
