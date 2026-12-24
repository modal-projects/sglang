"""Check and time GLM LoopLM's cuDNN attention with torchrun on one eight-GPU node.

Needs nvidia-cudnn-frontend==1.35.1. The reference is one 64-head cuDNN call over
contiguous rows in token order, the layout a trainer uses. Checks compare raw bytes.
The stock timer measures two trtllm-gen calls and a merge. The server uses
split-K decode for small batches.
"""

import os
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist

from sglang.srt.distributed import parallel_state as ps
from sglang.srt.environ import envs
from sglang.srt.layers.attention import trtllm_mla_backend
from sglang.srt.layers.attention.dsa import dsa_loop, loop_cudnn
from sglang.srt.layers.attention.dsa.sparse_rows import SparseRowCache
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.layers.communication.shard_q_exchange import get_shard_q_exchange
from sglang.srt.mem_cache.memory_pool import allocate_grouped_mla_buffers
from sglang.srt.model_executor.forward_mode import ForwardMode

WORLD, HEADS, TOP_K, WINDOW, SCALE = 8, 8, 2048, 128, 0.0625


class Batch:
    """Packed requests with KV scattered over a full pool and a window pool, the
    same on every rank."""

    def __init__(self, lengths, new_tokens, *, decode=False):
        rng = torch.Generator("cuda").manual_seed(54)
        total = sum(lengths)
        self.order = torch.randperm(total, device="cuda", generator=rng).int() + 1
        window_slots = torch.randperm(total, device="cuda", generator=rng).int() + 1
        # As in the hybrid pool's table, the last entry keeps an empty slot (-1) empty.
        ends = window_slots.new_tensor([0, -1])
        self.to_window = torch.cat((ends[:1], window_slots, ends[1:]))
        self.pools = allocate_grouped_mla_buffers(
            {0: (total + 64) // 64 * 64, 1: (total + 4160) // 64 * 64},
            {1: 0},
            kv_cache_dim=576,
            dtype=torch.bfloat16,
            device="cuda",
            enable_memory_saver=False,
        )
        for pool in self.pools.values():
            pool.normal_(std=3.0, generator=rng)

        starts = [sum(lengths[:i]) for i in range(len(lengths))]
        self.req_to_token = torch.zeros(
            (len(lengths), max(lengths)), dtype=torch.int32, device="cuda"
        )
        for request, (start, length) in enumerate(zip(starts, lengths)):
            self.req_to_token[request, :length] = self.order[start : start + length]
        request = torch.repeat_interleave(torch.tensor(new_tokens)).cuda()
        self.position = torch.cat(
            [torch.arange(n - new, n) for n, new in zip(lengths, new_tokens)]
        ).cuda()
        self.start = torch.tensor(starts).cuda()[request]
        self.rows = request.numel()

        scores = torch.rand(self.rows, max(lengths), device="cuda", generator=rng)
        future = torch.arange(max(lengths), device="cuda") > self.position[:, None]
        top = scores.masked_fill_(future, -1).topk(min(TOP_K, max(lengths)))
        chosen = torch.where(top.values < 0, -1, top.indices)
        self.chosen = torch.nn.functional.pad(
            chosen, (0, TOP_K - chosen.shape[1]), value=-1
        )
        self.slots = torch.where(
            self.chosen < 0,
            -1,
            self.req_to_token[request[:, None], self.chosen.clamp(min=0)],
        )
        self.query = torch.empty(
            (self.rows, 64, 576), dtype=torch.bfloat16, device="cuda"
        ).normal_(std=2.0, generator=rng)
        self.forward_batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE if decode else ForwardMode.EXTEND,
            req_pool_indices=torch.arange(len(lengths), device="cuda"),
            positions=self.position,
            out_cache_loc=self.req_to_token[request, self.position],
            extend_seq_lens=torch.tensor(new_tokens, device="cuda"),
            extend_seq_lens_cpu=new_tokens,
            attn_cp_metadata=None,
        )

    def reference(self, query, *, dual):
        full = self.pools[0][self.order.long(), 0]
        keys = torch.where(self.chosen < 0, torch.iinfo(torch.int64).max, self.chosen)
        keys = keys.sort(dim=1).values
        keys = torch.where(
            keys == torch.iinfo(torch.int64).max, -1, keys + self.start[:, None]
        )
        rows = full
        if dual:
            window_rows = self.to_window[self.order.long()].long()
            rows = torch.cat((full, self.pools[1][window_rows, 0]))
            recent = self.position[:, None] + torch.arange(1 - WINDOW, 1, device="cuda")
            recent = torch.where(
                recent < 0, -1, recent + self.start[:, None] + full.shape[0]
            )
            keys = torch.cat((keys, recent), dim=1)
        sinks = torch.full((64,), -torch.inf, device="cuda")
        return loop_cudnn.sparse_attention(query, rows, keys.int(), sinks, SCALE)


class Route:
    def __init__(self, batch: Batch, group, exchange):
        self.batch, self.group = batch, group
        layers = [
            SimpleNamespace(key=lambda pool=pool: pool) for pool in batch.pools.values()
        ]
        self.backend = SimpleNamespace(
            device="cuda",
            device_sm_major=10,
            runner_ids=None,
            token_to_kv_pool=SimpleNamespace(
                full_to_swa_index_mapping=batch.to_window,
                translate_loc_from_full_to_swa=lambda slots: batch.to_window[slots],
            ),
            req_to_token_pool=SimpleNamespace(req_to_token=batch.req_to_token),
            kv_layers=SimpleNamespace(
                layer=layers.__getitem__,
                read=layers.__getitem__,
                plays=lambda layer_id, _role: layer_id == 1,
            ),
            sparse_rows=lambda kv: SparseRowCache(kv, page_size=64),
            loop_window_offsets=lambda window, leading_in_range: (
                dsa_loop.window_offsets(
                    window, torch.device("cuda"), leading_in_range=leading_in_range
                )
            ),
            _shard_q_scatter_nccl=DeepseekSparseAttnBackend._shard_q_scatter_nccl,
            _shard_q_gather_nccl=DeepseekSparseAttnBackend._shard_q_gather_nccl,
        )
        self.attention = loop_cudnn.LoopCudnnAttention(
            self.backend,
            layout=SimpleNamespace(alias_pairs=((1, 0),)),
            num_slots=batch.pools[0].shape[0],
            group=group,
        )
        self.attention._exchange = exchange
        self.attention._slot_position[batch.order.long()] = torch.cat(
            [torch.arange(n) for n in batch.req_to_token.ne(0).sum(1).tolist()]
        ).to("cuda", torch.int32)
        self.layers = [
            SimpleNamespace(
                layer_id=layer_id,
                loop_prefix_layer_id=0 if layer_id else None,
                loop_window=WINDOW,
                loop_current_bank=None,
            )
            for layer_id in (0, 1)
        ]
        mine = slice(group.rank_in_group * HEADS, (group.rank_in_group + 1) * HEADS)
        self.mine = mine
        self.query = batch.query[:, mine].clone(memory_format=torch.contiguous_format)

    def cudnn(self, layer_id: int, slots: torch.Tensor) -> torch.Tensor:
        return self.attention.forward(
            layer=self.layers[layer_id],
            forward_batch=self.batch.forward_batch,
            query=self.query,
            slots=slots,
            selection=slots,
            scale=SCALE,
        )

    def stock(self, slots: torch.Tensor) -> torch.Tensor:
        lengths = (self.batch.position + 1).int()
        workspace = getattr(self, "workspace", None)
        if workspace is None:
            size = envs.SGLANG_FLASHINFER_WORKSPACE_SIZE.get()
            workspace = torch.empty(size, dtype=torch.uint8, device="cuda")
            self.workspace = workspace
        counter = trtllm_mla_backend.grow_multi_ctas_kv_counter_buffer_if_needed(
            torch.empty(0, device="cuda"), torch.device("cuda"), HEADS, self.batch.rows
        )
        return dsa_loop.forward_dual_bank_trtllm(
            self.backend,
            layer=self.layers[1],
            forward_batch=self.batch.forward_batch,
            query=self.query.unsqueeze(1),
            prefix_slots=slots,
            prefix_lens=lengths,
            attention_kwargs=dict(
                workspace_buffer=workspace,
                qk_nope_head_dim=192,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                max_seq_len=int(lengths.max()),
                bmm1_scale=SCALE,
                backend="trtllm-gen",
                multi_ctas_kv_counter_buffer=counter,
            ),
        )


def differing(actual: torch.Tensor, expected: torch.Tensor) -> int:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.isfinite(expected).all()
    return int((actual.view(torch.int16) != expected.view(torch.int16)).sum())


def check(name: str, route: Route, outputs, query) -> None:
    for dual, out in enumerate(outputs):
        expected = route.batch.reference(query, dual=bool(dual))[:, route.mine]
        expected[route.batch.forward_batch.out_cache_loc == 0] = 0
        wrong = torch.tensor(differing(out.contiguous(), expected.contiguous())).cuda()
        dist.all_reduce(wrong)
        assert wrong.item() == 0, f"{name}, banks={dual + 1}: {wrong.item()} values"
    if dist.get_rank() == 0:
        print(f"bitwise equal: {name}, one and two banks", flush=True)


def shuffled(batch: Batch, seed: int) -> torch.Tensor:
    rng = torch.Generator("cuda").manual_seed(seed * WORLD + dist.get_rank())
    order = torch.randperm(TOP_K, device="cuda", generator=rng)
    return batch.slots[:, order].contiguous()


def check_prefill(group, exchanges) -> None:
    for title, lengths, new in (
        ("packed prefill", [5000, 130, 3000], [5000, 130, 3000]),
        ("cached prefixes", [7000, 900, 4096], [1000, 37, 2100]),
    ):
        batch = Batch(lengths, new)
        for transport, exchange in exchanges.items():
            route = Route(batch, group, exchange)
            slots = shuffled(batch, 1)
            outputs = [route.cudnn(i, slots).clone() for i in (0, 1)]
            check(
                f"{title}, {batch.rows} rows, {transport}", route, outputs, batch.query
            )

    # The control: 8 heads padded with zeros to 64 skip the others' rescales.
    alone = torch.zeros_like(batch.query)
    alone[:, route.mine] = route.query
    wrong = torch.tensor(
        differing(
            batch.reference(alone, dual=True)[:, route.mine].contiguous(),
            batch.reference(batch.query, dual=True)[:, route.mine].contiguous(),
        )
    ).cuda()
    dist.all_reduce(wrong)
    assert wrong.item(), "the inputs never make the shared rescale matter"
    if dist.get_rank() == 0:
        print(f"control differs as it must: {wrong.item()} values", flush=True)


def check_decode(group, exchange) -> None:
    contexts = (3000, 1, 63, 64, 65, 127, 128, 129, 2047, 2048, 2049, 9000)
    for rows in (1, 4, 8, 16, 17, 32, 64, 96, 128):
        lengths = [contexts[i % len(contexts)] for i in range(rows)]
        batch = Batch(lengths, [1] * rows, decode=True)
        route = Route(batch, group, exchange)
        slots = shuffled(batch, 1)
        outputs = [route.cudnn(i, slots).clone() for i in (0, 1)]
        check(f"eager decode, {rows} rows", route, outputs, batch.query)

        graph = torch.cuda.CUDAGraph()
        with (
            group.graph_capture() as capture,
            torch.cuda.graph(graph, stream=capture.stream),
        ):
            outputs = [route.cudnn(i, slots).clone() for i in (0, 1)]
        locations = batch.forward_batch.out_cache_loc.clone()
        sizes = (13, 14, 15, 16) if rows == 16 else (rows, rows)
        for step, live in enumerate(sizes, start=2):
            batch.forward_batch.out_cache_loc.copy_(locations)
            batch.forward_batch.out_cache_loc[live:] = 0
            query = batch.query.roll(step, 1)
            route.query.copy_(query[:, route.mine])
            slots.copy_(shuffled(batch, step))
            route.attention._slot_position[batch.forward_batch.out_cache_loc.long()] = 0
            graph.replay()
            check(
                f"replayed decode, {live}/{rows} rows, step {step}",
                route,
                outputs,
                query,
            )


def timed(call, repeats: int) -> float:
    """Milliseconds per call on the slowest rank."""
    call()
    torch.cuda.synchronize()
    dist.barrier()
    start = time.perf_counter()
    for _ in range(repeats):
        call()
    torch.cuda.synchronize()
    elapsed = torch.tensor((time.perf_counter() - start) * 1e3 / repeats).cuda()
    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
    return elapsed.item()


def time_routes(group, exchanges) -> None:
    if dist.get_rank() == 0:
        print("ms per attention call, slowest of eight GPUs", flush=True)
        print(
            f"{'rows':>6} {'transport':>10} {'one bank, new Top-K':>20} "
            f"{'two banks, reused':>18} {'stock two banks':>16} {'extra MiB':>10}"
        )
    for rows, decode in (
        (1, 1),
        (8, 1),
        (32, 1),
        (128, 1),
        (1024, 0),
        (4096, 0),
        (16384, 0),
    ):
        batch = Batch(
            [4096] * rows if decode else [rows // 4] * 4,
            [1] * rows if decode else [rows // 4] * 4,
            decode=bool(decode),
        )
        repeats = 50 if rows <= 1024 else 10
        for transport, exchange in exchanges.items():
            route = Route(batch, group, exchange)
            slots = batch.slots
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            single = timed(lambda: route.cudnn(0, slots), repeats)
            dual = timed(lambda: route.cudnn(1, slots), repeats)
            extra = (torch.cuda.max_memory_allocated() - before) / 2**20
            two_launch_dual_bank_ms = timed(lambda: route.stock(slots), repeats)
            if dist.get_rank() == 0:
                print(
                    f"{rows:6d} {transport:>10} {single:20.3f} {dual:18.3f} "
                    f"{two_launch_dual_bank_ms:16.3f} {extra:10.0f}",
                    flush=True,
                )


@torch.inference_mode()
def main() -> None:
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == WORLD
    torch.cuda.set_device(rank)
    ps.init_distributed_environment(world_size=WORLD, rank=rank, local_rank=rank)
    group = ps.init_model_parallel_group([list(range(WORLD))], rank, "nccl")
    try:
        exchanges = {"NCCL": None}
        if (push := get_shard_q_exchange(group.device_group)) is not None:
            exchanges = {"peer push": push, **exchanges}
        elif rank == 0:
            print("peer push unavailable: no symmetric memory", flush=True)
        check_prefill(group, exchanges)
        check_decode(group, next(iter(exchanges.values())))
        time_routes(group, exchanges)
    finally:
        group.destroy()
        ps.destroy_distributed_environment()


if __name__ == "__main__":
    main()
