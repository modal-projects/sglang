"""Exercise GLM LoopLM arithmetic with torchrun on one eight-GPU node."""

import os
from types import SimpleNamespace

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from sglang.kernels.ops.attention.dsa.indexer_q import fused_q_indexer_rope_first_quant
from sglang.kernels.ops.layernorm.norm import fused_add_rmsnorm_mxfp8_g32
from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate
from sglang.srt.distributed import parallel_state as ps
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    CustomAllReduceV2,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
    DSATopKBackend,
    TopkTransformMethod,
)
from sglang.srt.models.deepseek_v2 import MoEGate
from sglang.srt.models.glm_loop import damp_beta


@triton.jit
def _reference_logits(x, w, out, rows, columns: tl.constexpr):
    i = tl.program_id(0) * 16 + tl.arange(0, 16)
    j = tl.program_id(1) * 32 + tl.arange(0, 32)
    acc = tl.zeros((16, 32), tl.float32)
    for base in range(0, 6144, 64):
        k = base + tl.arange(0, 64)
        a = tl.load(x + i[:, None] * 6144 + k[None, :], i[:, None] < rows, 0.0)
        b = tl.load(w + j[None, :] * 6144 + k[:, None])
        acc = tl.dot(a, b, acc)
    tl.store(out + i[:, None] * columns + j[None, :], acc, i[:, None] < rows)


def same(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    )


def check_reductions(group: ps.GroupCoordinator) -> None:
    assert isinstance(group.ca_comm, CustomAllReduceV2) and not group.ca_comm.disabled
    group.ordered_bf16 = True
    rng = torch.Generator().manual_seed(54)
    parts = torch.randn(8, 4, 6144, generator=rng).bfloat16()
    parts[:, 0] = torch.tensor([2**26, 1, -(2**26), 256, 1, -256, 0, 0])[:, None]
    parts[:, 1, ::2] = 0.0
    parts[:, 1, 1::2] = -0.0
    parts[:, 2] *= 2.0 ** torch.randint(-22, 22, (8, 6144), generator=rng)
    total = parts[0].float()
    for part in parts[1:]:
        total.add_(part.float())
    assert torch.all(total[0] == 1)
    local = parts[dist.get_rank()].cuda()
    expected = total.bfloat16().cuda()
    for rows in (1, 21, 22, 682, 683, 1365, 1366, 8192, 10923):
        tiles = (rows + 3) // 4
        x = local.repeat(tiles, 1)[:rows]
        target = expected.repeat(tiles, 1)[:rows]
        same(group.all_reduce(x), target)
        same(x, local.repeat(tiles, 1)[:rows])
        graph = torch.cuda.CUDAGraph()
        with (
            group.ca_comm.capture(),
            torch.cuda.graph(graph, capture_error_mode="thread_local"),
        ):
            out = group.all_reduce(x)
        for shift in (0, 3, 0):
            src = local.roll(shift, 1).repeat(tiles, 1)[:rows]
            x.copy_(src)
            graph.replay()
            same(out, target.roll(shift, 1))
            same(x, src)
        if dist.get_rank() == 0:
            print(
                f"ordered eager and graph passed {rows=} bytes={x.nbytes}", flush=True
            )


def check_projections() -> None:
    torch.cuda.manual_seed(54)
    w = torch.randn(256, 6144, device="cuda", dtype=torch.bfloat16)
    # A split at 3072 loses the final terms when adding them to the large negative partial.
    w[128].zero_()
    w[128, 0], w[128, 3072], w[128, 3136], w[128, 3200] = 2**26, -(2**26), 1, 2**-10
    gate = SimpleNamespace(weight=w, invariant_logits=True)
    indexer = SimpleNamespace(
        use_dsa_indexer_fusion=True,
        invariant_head_gates=True,
        head_dim=128,
        n_heads=32,
        wk_weights_proj=SimpleNamespace(weight=w[:160]),
    )
    anchor = torch.ones(6144, device="cuda", dtype=torch.bfloat16)
    for rows in (0, 1, 8, 16, 17, 128, 129, 256, 257, 2049, 8192):
        x = torch.randn(rows, 6144, device="cuda", dtype=torch.bfloat16)
        ref = torch.empty((rows, 256), device="cuda", dtype=torch.float32)
        if rows:
            x[-1] = anchor
            _reference_logits[(triton.cdiv(rows, 16), 8)](x, w, ref, rows, 256)
            assert ref[-1, 128].item() == 1 + 2**-10
        same(MoEGate.forward(gate, x), ref)
        key, heads = Indexer._fused_k_weights(indexer, x)
        same(key, ref[:, :128].bfloat16())
        same(heads, ref[:, 128:160])
        if not rows:
            continue
        q = torch.randn(rows, 32, 128, device="cuda", dtype=torch.bfloat16)
        cache = torch.zeros(1, 64, device="cuda", dtype=torch.float32)
        cache[:, :32] = 1
        pos = torch.zeros(rows, device="cuda", dtype=torch.long)
        q_ref, scale = fused_q_indexer_rope_first_quant(
            q,
            torch.ones_like(heads, dtype=torch.bfloat16),
            1.0,
            cache,
            pos,
            hadamard=True,
        )
        quantized, scaled = fused_q_indexer_rope_first_quant(
            q, heads, 1 / 64, cache, pos, hadamard=True
        )
        expected = (ref[:, 128:160, None] / 64) * scale
        same(quantized, q_ref)
        same(scaled, expected)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            logits = MoEGate.forward(gate, x)
            key, heads = Indexer._fused_k_weights(indexer, x)
            quantized, scaled = fused_q_indexer_rope_first_quant(
                q, heads, 1 / 64, cache, pos, hadamard=True
            )
        graph.replay()
        same(logits, ref)
        same(key, ref[:, :128].bfloat16())
        same(heads, ref[:, 128:160])
        same(quantized, q_ref)
        same(scaled, expected)
        print(f"router, merged indexer and fused Q passed {rows=}", flush=True)


def check_ties() -> None:
    assert envs.SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC.get()
    assert envs.SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK.get() == "small"
    order = {}
    for rows in (1, 17, 257):
        logits = torch.zeros(rows, 256, device="cuda", dtype=torch.float32)
        bias = torch.zeros(256, device="cuda", dtype=torch.float32)
        bias[255] = 1.0
        weights, ids = moe_fused_gate(logits, bias, 8, aot_gate_numerics=True)
        chosen = torch.tensor([255, *range(7)], device="cuda", dtype=torch.int32)
        same(ids, chosen.expand(rows, -1))
        same(weights, torch.full_like(weights, 1 / 8))
        lengths = torch.full((rows,), 4096, device="cuda", dtype=torch.int32)
        scores = logits.new_zeros((rows, 4096))
        scores[:, -1] = 1
        pages = (
            torch.arange(4096, device="cuda", dtype=torch.int32)
            .expand(rows, -1)
            .contiguous()
        )
        meta = SimpleNamespace(
            page_table_1=pages, real_page_table=None, token_to_batch_idx=None
        )
        winners = torch.cat((pages[:, :2047], pages[:, -1:]), dim=1)
        for method in (TopkTransformMethod.PAGED, TopkTransformMethod.RAGGED):

            def select() -> torch.Tensor:
                return DSATopKBackend.FLASHINFER.topk_transform(
                    scores,
                    lengths,
                    2048,
                    method,
                    meta,
                    topk_indices_offset=torch.zeros_like(lengths),
                )

            output = select()
            same(output.sort().values, winners)
            same(select(), output)
            first = order.setdefault(method, output[0].clone())
            print(
                f"{method.name} order matches first row across batches: {torch.equal(output, first.expand_as(output))}",
                flush=True,
            )
        print(f"router and sparse boundary ties passed {rows=}", flush=True)


def check_damp_gate() -> None:
    torch.manual_seed(541)
    gate = torch.nn.Linear(6144, 1, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(4113, 6144, device="cuda", dtype=gate.weight.dtype)
    reference = damp_beta(gate, x)
    for n in (1, 4, 16, 17, 128, 512, 2352, 3504, 4096):
        same(damp_beta(gate, x[:n]), reference[:n])
    same(damp_beta(gate, x.flip(0)).flip(0), reference)


def check_norm() -> None:
    torch.manual_seed(54)
    weight = torch.randn(6144, dtype=torch.bfloat16, device="cuda") * 0.4
    x = torch.randn(3504, 6144, dtype=weight.dtype, device="cuda")
    residual = torch.randn_like(x)

    def run(rows: int) -> tuple[torch.Tensor, ...]:
        out, skip = x[:rows].clone(), residual[:rows].clone()
        quantized, _ = fused_add_rmsnorm_mxfp8_g32(out, skip, weight, 1e-5)
        return out, skip, quantized.view(torch.uint8)

    reference = run(len(x))
    for rows in (1, 16, 17, 192, 448, 512, 513, 1024, 2352):
        for actual, expected in zip(run(rows), reference, strict=True):
            same(actual, expected[:rows])


@torch.inference_mode()
def main() -> None:
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == 8
    torch.cuda.set_device(rank)
    torch.cuda.set_stream(torch.cuda.Stream())
    ps.init_distributed_environment(world_size=8, rank=rank, local_rank=rank)
    group = ps.init_model_parallel_group(
        [list(range(8))], rank, "nccl", use_pynccl=False, use_custom_allreduce=True
    )
    try:
        check_reductions(group)
        torch.cuda.synchronize()
        dist.barrier(group=group.cpu_group)
    finally:
        group.destroy()
        ps.destroy_distributed_environment()
    if rank == 0:
        if envs.SGLANG_OPT_GLM_LOOP_BATCH_INVARIANT.get():
            check_norm()
            check_damp_gate()
        check_projections()
        check_ties()


if __name__ == "__main__":
    main()
