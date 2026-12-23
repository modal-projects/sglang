import pytest
import torch

from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.lora.moe.base_gemm_provider import select_provider_cls
from sglang.srt.lora.moe.quant_info import MoeLoraMxFp4QuantInfo
from sglang.srt.lora.workspace import LoraWorkspace
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=35, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


@pytest.mark.skipif(
    not deep_gemm_wrapper.DEEPGEMM_BLACKWELL, reason="Requires Blackwell DeepGEMM"
)
@pytest.mark.parametrize("layout", ["expert_major", "route_major"])
@torch.inference_mode()
def test_packed_expert_products(layout: str) -> None:
    device = torch.device("cuda")
    experts, hidden, inter = 4, 1024, 512

    def weight(n: int, k: int) -> torch.Tensor:
        packed = torch.tensor([0x22, 0x33, 0x44, 0x55], dtype=torch.int8, device=device)
        return packed[:, None, None].expand(experts, n, k // 2).contiguous()

    def scales(n: int, k: int) -> torch.Tensor:
        return torch.full(
            (experts, k // 128, n), 0x7F7F7F7F, dtype=torch.int32, device=device
        ).transpose(1, 2)

    info = MoeLoraMxFp4QuantInfo(
        num_local_experts=experts,
        hidden_size=hidden,
        intermediate_size=inter,
        w13_weight=weight(inter * 2, hidden),
        w13_scale=scales(inter * 2, hidden),
        w2_weight=weight(hidden, inter),
        w2_scale=scales(hidden, inter),
    )
    provider = select_provider_cls(layout, "mxfp4", "cutedsl")(info)
    ws = LoraWorkspace()
    values = torch.tensor([1, 1.5, 2, 3], device=device)
    for tokens in (129, 3):
        ids = torch.tensor(
            [[0, 3], [2, -1], [3, 2]], device=device, dtype=torch.int32
        ).repeat(tokens // 3, 1)
        x = torch.ones((tokens, hidden), device=device, dtype=torch.bfloat16)
        state = provider.prepare(x, ids, 2, ws)
        gate = x.new_empty(provider.gateup_out_shape(state))
        provider.gateup(state, gate)
        down = x.new_empty(provider.down_out_shape(state))
        provider.down(state, x.new_full(provider.act_out_shape(state), 0.5), down)
        live = ids.flatten() >= 0
        rows = state.pair_to_row[live]
        factors = values[ids.flatten()[live]][:, None]
        assert (gate.view(-1, 2 * inter)[rows] == factors * hidden).all()
        assert (down.view(-1, hidden)[rows] == factors * inter / 2).all()
