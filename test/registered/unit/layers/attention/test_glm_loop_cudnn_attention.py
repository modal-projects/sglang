"""GLM LoopLM attention on cuDNN's kernel, against one 64-head call.

``reference_kernel`` follows the public cuDNN recurrence far enough to keep what
makes its bits depend on the caller: keys are folded in list order, and 32 heads
rescale together.
"""

import math
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.configs.glm_loop import GlmLoopTextConfig, expand_glm_loop_config
from sglang.srt.environ import envs
from sglang.srt.layers.attention import dsa_backend
from sglang.srt.layers.attention.dsa import dsa_loop, loop_cudnn
from sglang.srt.layers.attention.dsa.sparse_rows import SparseRowCache
from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
    KVWriteLoc,
    MLATokenToKVPool,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

WORLD, HEADS, TOP_K, WINDOW, SCALE = 8, 8, 192, 128, 0.0625
PAGE = 64
ALIAS_PAIRS = ((1, 0), (2, 0))


def server_kv_pool(full_tokens, window_tokens, *, hybrid=True):
    """The KV pool a server builds for one loop layer run three times and a coda:
    slot 0 keeps full rows, slots 1 and 2 reuse it, and slot 3 is the coda."""
    config = GlmLoopTextConfig(
        architectures=["GlmLoopForConditionalGeneration"],
        num_hidden_layers=2,
        loop_prelude_layers=0,
        loop_layers=1,
        loop_cycles=3,
        loop_coda_layers=1,
        index_topk=2048,
        index_head_dim=128,
        index_n_heads=32,
        layer_types=["indexed_attention"] * 2,
        mlp_layer_types=["sparse"] * 2,
    )
    expand_glm_loop_config(config)
    configurator = KVCacheConfigurator.__new__(KVCacheConfigurator)
    for name, value in dict(
        device="cpu",
        kv_cache_dtype=torch.bfloat16,
        model_dtype=torch.bfloat16,
        is_draft_worker=False,
        kv_shard_rank=None,
        post_capture_kv_active=False,
        is_hybrid_swa=hybrid,
        use_mla_backend=True,
        mambaish_config=None,
        model_config=SimpleNamespace(
            hf_config=config,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            swa_kv_lora_rank=512,
            swa_qk_rope_head_dim=64,
        ),
        layer_info=SimpleNamespace(
            full_attention_layer_ids=[0, 3],
            swa_attention_layer_ids=[1, 2],
            start_layer=0,
            end_layer=4,
            num_effective_layers=4,
        ),
    ).items():
        setattr(configurator, name, value)
    with get_context().override_server_args(page_size=PAGE):
        if not hybrid:
            return configurator._build_dsa_kv_pool(
                max_total_num_tokens=full_tokens,
                max_running_requests=4,
                dsa_pool_class=DSATokenToKVPool,
            )
        return configurator._build_hybrid_mla_swa_kv_pool(
            full_max_total_num_tokens=full_tokens,
            swa_max_total_num_tokens=window_tokens,
            max_running_requests=4,
            is_dsa_model=True,
            mla_pool_class=MLATokenToKVPool,
            dsa_pool_class=DSATokenToKVPool,
        )


def reference_kernel(q, kv, indices, sinks, scale):
    rows, heads, _ = q.shape
    assert heads == 64 and indices.shape[1] % 128 == 0 and torch.isinf(sinks).all()
    valid = indices >= 0
    keys = kv[indices.clamp(min=0).long()].double()
    scores = torch.einsum("rhd,rkd->rhk", q.double(), keys).float()
    scores = scores.masked_fill(~valid[:, None], -torch.inf) * (
        scale * math.log2(math.e)
    )
    peak = torch.full((rows, heads), -torch.inf)
    total = torch.zeros(rows, heads)
    out = torch.zeros(rows, heads, 512)
    for tile in range(0, indices.shape[1], 64):
        score = scores[..., tile : tile + 64]
        top = score.amax(-1)
        vote = (top - peak > 6).view(rows, 2, 32).any(-1, keepdim=True)
        vote = vote.expand(-1, -1, 32).reshape(rows, heads)
        new_peak = torch.where(vote, torch.maximum(top, peak), peak)
        shrink = torch.where(vote, torch.exp2(peak - new_peak), 1.0)
        weight = torch.exp2(score - new_peak[..., None])
        total = total * shrink + weight.sum(-1)
        out = out * shrink[..., None]
        for block in range(0, 64, 16):
            part = weight[..., block : block + 16].bfloat16().double()
            value = keys[:, tile + block : tile + block + 16, :512]
            out = out + torch.einsum("rhk,rkd->rhd", part, value).float()
        peak = new_peak
    empty = ~valid.any(1)[:, None, None]
    return (out / total[..., None]).masked_fill(empty, 0).bfloat16()


class Ranks:
    """The attention TP group, one thread per rank."""

    def __init__(self):
        self.barrier = threading.Barrier(WORLD)
        self.sent = [None] * WORLD

    def swap(self, rank, value):
        self.sent[rank] = value
        self.barrier.wait()
        received = list(self.sent)
        self.barrier.wait()
        return received


class Group:
    world_size = WORLD

    def __init__(self, ranks, rank):
        self.ranks, self.rank_in_group, self.device_group = ranks, rank, self
        self.previous_output = torch.empty(0)

    def all_gather(self, x, dim):
        return torch.cat(self.ranks.swap(self.rank_in_group, x), dim=dim)

    def exchange_q(self, q, bounds, *, max_count, count):
        lo, hi = bounds[self.rank_in_group : self.rank_in_group + 2].tolist()
        assert hi - lo == count <= max_count
        self.previous_output.fill_(torch.nan)
        return torch.cat(self.ranks.swap(self.rank_in_group, q), dim=1)[lo:hi]

    def exchange_out(self, out, *, row0, rows):
        blocks = self.ranks.swap(self.rank_in_group, (row0, out))
        result = out.new_full((rows, HEADS, 512), torch.nan)
        mine = slice(self.rank_in_group * HEADS, (self.rank_in_group + 1) * HEADS)
        for start, block in blocks:
            result[start : start + block.shape[0]] = block[:, mine]
        self.previous_output = result
        return result


def all_to_all_push(group, x, shape, *, rows, source, target):
    out = torch.full(shape, torch.nan, dtype=x.dtype)
    grid = out.view(WORLD * rows, -1)
    blocks = group.ranks.swap(group.rank_in_group, x.view(-1, grid.shape[1]))
    for peer in range(WORLD):
        for row in range(rows):
            start = group.rank_in_group * source[0] + row * source[1]
            grid[peer * target[0] + row * target[1]] = blocks[peer][start]
    return out


def all_to_all_single(output, source, group):
    blocks = group.ranks.swap(group.rank_in_group, source.chunk(WORLD))
    output.copy_(torch.cat([block[group.rank_in_group] for block in blocks]))


class Fixture:
    """Requests whose KV is scattered over a full pool and a window pool."""

    def __init__(self, prefix, extend, *, decode=False, top_k=TOP_K):
        generator = torch.Generator().manual_seed(7)
        self.lengths = [p + e for p, e in zip(prefix, extend)]
        slots = sum(self.lengths) + 1
        self.request_slots = torch.zeros(
            len(prefix), max(self.lengths), dtype=torch.int32
        )
        free = torch.randperm(slots - 1, generator=generator).int() + 1
        for row, length in enumerate(self.lengths):
            self.request_slots[row, :length], free = free[:length], free[length:]
        window_slot = torch.randperm(slots - 1, generator=generator).int() + 1
        self.to_window = torch.cat(
            (torch.zeros(1).int(), window_slot, torch.tensor([-1]))
        ).int()

        def noise(*shape, spread):
            return (torch.randn(shape, generator=generator) * spread).bfloat16()

        full_tokens = -(-slots // PAGE) * PAGE
        with envs.SGLANG_OPT_GLM_LOOP_CUDNN_ATTENTION.override(True):
            self.pool = server_kv_pool(full_tokens, full_tokens + PAGE)
        self.pool.register_mapping(self.to_window)
        self.keys = []
        for layer_id in range(3):
            loc = torch.arange(1, slots)
            keys = noise(slots, 576, spread=3.0)
            with get_parallel().override(attn_dcp_size=1, attn_dcp_rank=0):
                self.pool.layer_router.layer(layer_id).store_mla(
                    SimpleNamespace(layer_id=layer_id),
                    KVWriteLoc(loc, window_locs={self.pool.WINDOW_SUB_POOL: loc}),
                    keys[1:, :512],
                    keys[1:, 512:],
                )
            self.keys.append(keys)
        self.queries = [
            (row, position)
            for row, (p, e) in enumerate(zip(prefix, extend))
            for position in range(p, p + e)
        ]
        self.q = noise(len(self.queries), 64, 576, spread=2.0)
        chosen = [
            torch.randperm(position + 1, generator=generator)[:top_k].tolist()
            for _, position in self.queries
        ]
        self.selected = torch.full((len(chosen), top_k), -1, dtype=torch.int32)
        for row, (positions, (request, _)) in enumerate(zip(chosen, self.queries)):
            self.selected[row, : len(positions)] = self.request_slots[
                request, positions
            ]
        self.chosen = [sorted(positions) for positions in chosen]
        request, position = torch.tensor(self.queries).T
        self.batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE if decode else ForwardMode.EXTEND,
            req_pool_indices=torch.arange(len(prefix)),
            positions=position,
            out_cache_loc=self.request_slots[request, position],
            extend_seq_lens=torch.tensor(extend),
            extend_seq_lens_cpu=extend,
            attn_cp_metadata=None,
        )

    def expected(self, layer_id):
        """Every head at once, over keys copied out in training's order."""
        dim, out = 576, []
        for row, (request, position) in enumerate(self.queries):
            slots = self.request_slots[request]
            keys = [self.keys[0][slots[p]] for p in self.chosen[row]]
            keys += [None] * (-len(keys) % 128)
            if layer_id:
                for p in range(position - WINDOW + 1, position + 1):
                    keys.append(
                        self.keys[layer_id][self.to_window[slots[p]]]
                        if p >= 0
                        else None
                    )
            bank = torch.stack(
                [torch.zeros(dim).bfloat16() if k is None else k for k in keys]
            )
            index = torch.tensor([[-1 if k is None else i for i, k in enumerate(keys)]])
            out.append(
                reference_kernel(
                    self.q[row : row + 1],
                    bank,
                    index,
                    torch.tensor([-torch.inf]),
                    SCALE,
                )
            )
        return torch.cat(out)

    def attention(self, group, exchange, push_comm=None):
        backend = SimpleNamespace(
            device="cpu",
            runner_ids=None,
            token_to_kv_pool=self.pool,
            req_to_token_pool=SimpleNamespace(req_to_token=self.request_slots),
            kv_layers=self.pool.layer_router,
            sparse_rows=lambda cache: SparseRowCache(cache, page_size=PAGE),
            loop_window_offsets=lambda window, leading_in_range: (
                dsa_loop.window_offsets(
                    window, torch.device("cpu"), leading_in_range=leading_in_range
                )
            ),
            _shard_q_scatter_nccl=dsa_backend.DeepseekSparseAttnBackend._shard_q_scatter_nccl,
            _shard_q_gather_nccl=dsa_backend.DeepseekSparseAttnBackend._shard_q_gather_nccl,
        )
        attention = loop_cudnn.LoopCudnnAttention(
            backend,
            layout=SimpleNamespace(alias_pairs=ALIAS_PAIRS),
            num_slots=self.pool.size + PAGE,
            group=group,
        )
        attention._exchange = exchange
        attention._push_comm = push_comm
        for request, slots in enumerate(self.request_slots):
            length = self.lengths[request]
            attention._slot_position[slots[:length].long()] = torch.arange(length).int()
        unrecorded_position = -5
        attention._slot_position[self.batch.out_cache_loc.long()] = unrecorded_position
        return attention

    def run(self, route, batch=None, q=None, selected=None):
        ranks = Ranks()
        q = self.q if q is None else q
        selected = self.selected if selected is None else selected

        def rank_outputs(rank):
            group = Group(ranks, rank)
            attention = self.attention(
                group,
                None if route in ("gather", "nccl") else group,
                group if route == "all-to-all" else None,
            )
            # No sampler rank promises an order inside the Top-K.
            shuffled = selected[:, torch.randperm(selected.shape[1])]
            return [
                attention.forward(
                    layer=SimpleNamespace(
                        layer_id=layer_id,
                        loop_prefix_layer_id=0 if layer_id else None,
                        loop_window=WINDOW,
                        loop_current_bank=None,
                    ),
                    forward_batch=batch or self.batch,
                    query=q[:, rank * HEADS : (rank + 1) * HEADS],
                    slots=shuffled,
                    selection=shuffled,
                    scale=SCALE,
                ).clone()
                for layer_id in range(3)
            ]

        with ThreadPoolExecutor(WORLD) as pool:
            outputs = list(pool.map(rank_outputs, range(WORLD)))
        return [torch.cat(layer, dim=1) for layer in zip(*outputs)]


@pytest.fixture(autouse=True)
def cpu_kernels(monkeypatch):
    monkeypatch.setattr(loop_cudnn, "sparse_attention", reference_kernel)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.distributed, "all_to_all_single", all_to_all_single)
    monkeypatch.setattr(loop_cudnn, "all_to_all_push", all_to_all_push)
    monkeypatch.setattr(
        dsa_backend,
        "swap_leading_dims",
        lambda source, out: out.copy_(source.transpose(0, 1)),
    )


@pytest.fixture(scope="module")
def packed():
    fixture = Fixture(prefix=[0, 230, 40], extend=[37, 21, 43])
    return fixture, [fixture.expected(layer_id) for layer_id in range(3)]


@pytest.mark.parametrize("route", ["gather", "push", "nccl"])
@pytest.mark.parametrize("chunk", [4096, 60])
def test_packed_prefill_matches_one_64_head_call(monkeypatch, packed, route, chunk):
    fixture, expected = packed
    monkeypatch.setattr(loop_cudnn, "SPLIT_MAX_ROWS", chunk)
    monkeypatch.setattr(
        loop_cudnn, "REPLICATED_MAX_ROWS", 4096 if route == "gather" else 1
    )
    for got, want in zip(fixture.run(route), expected):
        assert torch.equal(got, want)


@pytest.mark.parametrize("route", ["gather", "all-to-all"])
@pytest.mark.parametrize("top_k", [TOP_K, 2048])
def test_decode_ignores_other_rows_and_zeroes_padding(route, top_k):
    fixture = Fixture(prefix=[250, 3, 129], extend=[1, 1, 1], decode=True, top_k=top_k)
    expected = [fixture.expected(layer_id) for layer_id in range(3)]
    batch = SimpleNamespace(**vars(fixture.batch))
    batch.req_pool_indices = torch.tensor([0, 1, 2, 0])
    batch.positions = torch.cat((fixture.batch.positions, torch.zeros(1).long()))
    batch.out_cache_loc = torch.cat((fixture.batch.out_cache_loc, torch.zeros(1).int()))
    q = torch.cat((fixture.q, fixture.q[:1]))
    selected = torch.cat((fixture.selected, fixture.selected[:1]))
    for got, want in zip(fixture.run(route, batch, q, selected), expected):
        assert torch.equal(got[:3], want)
        assert torch.count_nonzero(got[3]) == 0


@pytest.mark.parametrize("route", ["push", "all-to-all"])
def test_split_decode_reuses_the_workspace_during_capture(monkeypatch, route):
    batch = 2 * WORLD
    fixture = Fixture(prefix=[129] * batch, extend=[1] * batch, decode=True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    for layer, got in enumerate(fixture.run(route)):
        assert torch.equal(got, fixture.expected(layer))


def test_prefill_keeps_its_exchange(monkeypatch, packed):
    fixture, expected = packed
    monkeypatch.setattr(loop_cudnn, "all_to_all_push", None)
    for got, want in zip(fixture.run("all-to-all"), expected):
        assert torch.equal(got, want)


def test_a_rank_cannot_attend_its_own_heads_alone(packed):
    """Zero-padding 8 heads to 64 changes when the other 24 make them rescale."""
    fixture, (_, expected, _) = packed
    q = torch.zeros_like(fixture.q)
    q[:, :HEADS] = fixture.q[:, :HEADS]
    alone = Fixture.expected(SimpleNamespace(**{**vars(fixture), "q": q}), 1)
    assert not torch.equal(alone[:, :HEADS], expected[:, :HEADS])


def test_layers_share_key_lists_only_while_their_top_k_lives(packed):
    fixture, _ = packed
    attention = fixture.attention(Group(Ranks(), 0), None)
    attention._start_forward(fixture.batch, len(fixture.queries))
    selection, block = fixture.selected.clone(), slice(0, 8)
    attention._windows[500] = torch.full((len(fixture.queries), WINDOW), 500).int()
    for banks in (None, (0, 500)):
        keys = attention._keys(selection, fixture.selected, block, banks)
        assert attention._keys(selection, fixture.selected, block, banks) is keys
    del selection
    assert len(attention._ordered) == 0


@pytest.mark.parametrize("hybrid", [True, False])
def test_each_loop_slot_shares_its_cycle_0_allocation(hybrid):
    def layers(pool):
        return [pool.get_key_buffer(layer_id) for layer_id in range(4)]

    plain = layers(server_kv_pool(3 * PAGE, PAGE, hybrid=hybrid))
    with envs.SGLANG_OPT_GLM_LOOP_CUDNN_ATTENTION.override(True):
        pool = server_kv_pool(3 * PAGE, PAGE, hybrid=hybrid)
    buffers = layers(pool)

    assert [b.shape for b in buffers] == [b.shape for b in plain]
    storages = {b.untyped_storage()._cdata: b.untyped_storage() for b in buffers}
    assert sum(s.nbytes() for s in storages.values()) == sum(b.nbytes for b in plain)

    for layer_id, buffer in enumerate(buffers):
        buffer.fill_(layer_id + 1)
    for slot, cycle0_slot in ALIAS_PAIRS:
        banks = [buffers[i].squeeze(1) for i in (cycle0_slot, slot)]
        joined, starts = loop_cudnn.join_banks(banks)
        for bank, start in zip(banks, starts):
            rows = joined[start : start + bank.shape[0]]
            assert rows.data_ptr() == bank.data_ptr() and torch.equal(rows, bank)

    # The attention's view outlives the pool it was built from.
    del pool, buffers, buffer, banks, bank, rows, storages
    assert joined[starts[1] :].eq(ALIAS_PAIRS[-1][0] + 1).all()


@pytest.mark.parametrize("layer_id", [0, 1])
def test_decode_write_probes_reuse_storage_across_batch_sizes(layer_id):
    fixture = Fixture(prefix=[64] * 4, extend=[1] * 4, decode=True)
    backend = SimpleNamespace(
        kv_layers=fixture.pool.layer_router,
        token_to_kv_pool=fixture.pool,
        runner_ids=None,
    )
    layer = SimpleNamespace(layer_id=layer_id, is_cross_attention=False)
    loc = fixture.batch.out_cache_loc
    expected = fixture.to_window[loc.long()] if layer_id else loc
    buffer = fixture.pool.get_key_buffer(layer_id)
    before = buffer.clone()
    addresses = set()
    for rows in (4, 1, 3):
        batch = SimpleNamespace(
            out_cache_loc=loc[:rows], out_cache_loc_is_physical=False
        )
        with get_parallel().override(attn_dcp_size=1, attn_dcp_rank=0):
            write = dsa_loop._plain_row_write(
                backend,
                layer=layer,
                forward_batch=batch,
                rows=rows,
                nope_dim=512,
                rope_dim=64,
                device=buffer.device,
                dtype=buffer.dtype,
            )
        assert write.kv_buffer.data_ptr() == buffer.data_ptr()
        assert torch.equal(write.loc, expected[:rows])
        addresses.add((write.cache_k_nope.data_ptr(), write.cache_k_rope.data_ptr()))
    assert len(addresses) == 1
    assert torch.equal(buffer, before)


def test_banks_outside_one_row_grid_are_refused():
    pool = server_kv_pool(3 * PAGE, PAGE)
    separate = [pool.get_key_buffer(i).squeeze(1) for i in (0, 1)]
    flat = torch.zeros(576 * 4)
    shifted = [flat[:576].view(1, 576), flat[1000:1576].view(1, 576)]
    for banks in (separate, shifted):
        with pytest.raises(RuntimeError, match="in the same allocation"):
            loop_cudnn.join_banks(banks)


def test_a_pool_refuses_buffers_of_another_shape():
    with pytest.raises(ValueError, match="but the pool needs"):
        MLATokenToKVPool(
            size=PAGE,
            page_size=PAGE,
            dtype=torch.bfloat16,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
            kv_buffer=[torch.zeros((PAGE, 1, 576), dtype=torch.bfloat16)],
        )


@pytest.fixture
def supported(monkeypatch):
    """A server the route accepts, as the namespaces its checks read."""
    server = SimpleNamespace(
        parallel=SimpleNamespace(attn_tp_size=8, pp_size=1),
        exec=SimpleNamespace(
            kernel=SimpleNamespace(
                dsa_prefill_backend="trtllm", dsa_decode_backend="trtllm"
            )
        ),
        memory=SimpleNamespace(enable_hierarchical_cache=False, enable_hisparse=False),
        platform=SimpleNamespace(is_sm100=True),
        spec=SimpleNamespace(speculative_algorithm=None),
        disagg=SimpleNamespace(disaggregation_mode="null"),
        backend=SimpleNamespace(
            runner_ids=None,
            kv_cache_dim=576,
            kv_lora_rank=512,
            local_num_q_heads=8,
            attn_dcp_size=1,
            use_fused_topk=True,
        ),
        runner=SimpleNamespace(
            kv_cache_dtype=torch.bfloat16,
            token_to_kv_pool=SimpleNamespace(post_capture_active=False),
        ),
        versions={"nvidia-cudnn-frontend": loop_cudnn.CUDNN_FRONTEND_VERSION},
    )
    for name in ("parallel", "exec", "memory", "platform", "spec", "disagg"):
        monkeypatch.setattr(
            loop_cudnn, f"get_{name}", lambda name=name: getattr(server, name)
        )
    monkeypatch.setattr(loop_cudnn, "is_dsa_enable_prefill_cp", lambda: False)
    monkeypatch.setattr(loop_cudnn, "check_cuda_graph_backend", lambda *_: True)
    monkeypatch.setattr(
        loop_cudnn.importlib.metadata, "version", lambda name: server.versions[name]
    )
    monkeypatch.setenv("SGLANG_OPT_GLM_LOOP_BATCH_INVARIANT", "1")
    return server


def test_startup_names_everything_that_is_missing(supported):
    loop_cudnn._check_supported(supported.backend, supported.runner)

    supported.runner.kv_cache_dtype = torch.float8_e4m3fn
    supported.disagg.disaggregation_mode = "decode"
    with pytest.raises(ValueError, match="bfloat16 KV cache.*no PD disaggregation"):
        loop_cudnn._check_supported(supported.backend, supported.runner)


def test_startup_rejects_another_cudnn_frontend(supported):
    supported.versions["nvidia-cudnn-frontend"] = "1.34.0"
    with pytest.raises(RuntimeError, match="==1.35.1, found 1.34.0"):
        loop_cudnn._check_supported(supported.backend, supported.runner)
