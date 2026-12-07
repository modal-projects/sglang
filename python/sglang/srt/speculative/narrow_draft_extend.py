"""Narrow EAGLE draft-extend for a one-layer DSA NextN draft (SGLANG_NARROW_DRAFT_EXTEND=1).

After a verify, the decode draft-extend runs the draft over the whole tree width (num_draft_tokens rows per request),
but the worker keeps one row per request: ``select_index`` (the last accepted position). With a single draft layer,
the other rows only have to leave their caches written (MLA KV latent + rope-K, the indexer's index-K). In narrow mode
the draft-extend CUDA graph keeps every row up to and including those cache writes (and the q / indexer-q path, so the
selected rows' q bytes are today's), then continues on the selected rows only: indexer logits + top-k, sparse MLA,
v-absorb, o_proj, both all-reduce + RMSNorm calls, the MoE, the final norm and the lm_head (already selected).

The narrow forward runs only inside the decode draft-extend graph runner (static select_index buffer), for a NextN
draft with topk == 1 and no gathered (DP) buffers; everything else -- eager draft-extend, prefill draft-extend,
DP attention, topk > 1 trees -- keeps the wide path.

Check mode (SGLANG_NARROW_DRAFT_EXTEND_CHECK=N, graphs on): the runner also captures the wide graphs and, for the
first N draft-extends, replays wide then narrow on the same inputs and compares the KV-cache rows and index-K pages
the forward writes (bytes, every row) plus the selected rows' logits, hidden states and seeded top-k.
"""

import logging
from typing import Optional
from sglang.srt.environ import envs

import torch

logger = logging.getLogger(__name__)

NARROW_DRAFT_EXTEND = envs.SGLANG_NARROW_DRAFT_EXTEND.get()
NARROW_DRAFT_EXTEND_CHECK = envs.SGLANG_NARROW_DRAFT_EXTEND_CHECK.get()


def narrow_draft_extend_select(forward_batch) -> Optional[torch.Tensor]:
    """The selected rows (one per request, int64) when this forward is a narrow draft-extend, else None."""
    spec_info = getattr(forward_batch, "spec_info", None)
    if spec_info is None or not forward_batch.forward_mode.is_draft_extend_v2():
        return None
    return getattr(spec_info, "narrow_select_index", None)


def narrow_draft_extend_supported(runner) -> bool:
    """Whether a draft-extend graph runner may capture the narrow forward."""
    if not NARROW_DRAFT_EXTEND:
        return False
    from sglang.srt.models.deepseek_nextn import DeepseekV3ForCausalLMNextN
    from sglang.srt.utils import is_hip

    worker = runner.eagle_worker
    supported = (
        is_hip()
        and isinstance(runner.model_runner.model, DeepseekV3ForCausalLMNextN)
        and getattr(worker, "topk", None) == 1
        and not runner.require_gathered_buffer
        and not runner.require_mlp_sync
        and runner.attn_dp_size == 1
        and runner.pp_size == 1
        and runner.model_runner.hisparse_coordinator is None
        and worker.seed_dsa_topk_from_draft_extend
        and runner.captured_req_width > 1
    )
    logger.info(
        f"narrow draft-extend: {'on' if supported else 'off (unsupported configuration; wide path)'} "
        f"(width {runner.captured_req_width}, check {NARROW_DRAFT_EXTEND_CHECK})"
    )
    return supported


class NarrowDraftExtendCheck:
    """Graphs-on check of the narrow draft-extend (SGLANG_NARROW_DRAFT_EXTEND_CHECK=N): for the first N replays, start
    from the cache state before the step, replay the wide graph twice and the narrow graph once, each from that same
    state, and compare what each wrote (KV rows at every out_cache_loc, every index-K page they touch: bytes) and the
    selected rows' logits, hidden states and seeded top-k. The first wide replay is the run-to-run baseline. R012's
    draft GEMMs upstream of the cache writes and the head gate (eh_proj, qkv_a, the indexer's wk and weights_proj) are
    not reproducible run to run (split-K with atomics), so in this mode they run as fp32 matmuls, in both paths."""

    def __init__(self, runner, budget: int):
        self._logger = logger
        self._runner = runner
        self._left = budget
        self._stats = {}
        self._calls = 0
        self._mismatch_logs = 0
        attn = runner.model_runner.model.model.decoder.self_attn
        self._layer_id = attn.attn_mqa.layer_id
        nextn = runner.model_runner.model.model
        for module, name in (
            (nextn.eh_proj, "eh_proj"),
            (attn.fused_qkv_a_proj_with_mqa, "qkv_a"),
            (attn.indexer.wk, "indexer wk"),
            (attn.indexer.weights_proj, "indexer weights_proj"),
        ):
            self._deterministic(module, name, returns_tuple=not isinstance(module, torch.nn.Linear))

    @property
    def active(self) -> bool:
        return self._left > 0

    @staticmethod
    def wide_key(bs: int):
        from sglang.srt.model_executor.runner import ShapeKey

        return ShapeKey(size=bs, variant_label="narrow-check-wide")

    def _deterministic(self, module, name: str, *, returns_tuple: bool) -> None:
        weight = module.weight
        if weight.dtype != torch.bfloat16 or weight.dim() != 2:
            self._logger.info(f"narrow draft-extend check: draft {name} ({weight.dtype}) left as is")
            return

        def forward(x, _w=weight):
            y = (x.float() @ _w.float().t()).to(x.dtype)
            return (y, None) if returns_tuple else y

        module.forward = forward
        self._logger.info(
            f"narrow draft-extend check: draft {name} ({tuple(weight.shape)}, {weight.dtype}) as an fp32 matmul"
        )

    def replay(self, *, shape_key, forward_batch, bs: int, raw_bs: int, num_tokens: int):
        try:
            return self._replay(shape_key=shape_key, forward_batch=forward_batch, bs=bs, raw_bs=raw_bs,
                                num_tokens=num_tokens)
        except Exception:
            self._logger.exception("narrow draft-extend check failed; check disabled")
            self._left = 0
            return self._runner._replay_graph(shape_key, forward_batch)

    def _replay(self, *, shape_key, forward_batch, bs, raw_bs, num_tokens):
        self._left -= 1
        runner = self._runner
        buffers = runner.buffers
        pool = runner.model_runner.token_to_kv_pool
        loc = buffers.out_cache_loc[:num_tokens].clone()
        sel = buffers.select_index[:raw_bs].clone()
        kv = pool.get_key_buffer(self._layer_id)
        kv_u8 = kv.view(kv.shape[0], -1).view(torch.uint8)
        page = pool.index_page_size
        idx_u8 = pool.get_index_k_with_scale_buffer(layer_id=self._layer_id).view(torch.uint8).view(-1, page * 132)
        pages = torch.unique(loc // page)
        pages = pages[pages > 0]
        p0_kv, p0_idx = kv_u8[loc].clone(), idx_u8[pages].clone()
        seed_buf = buffers.dsa_seed_topk_capture
        runs = []
        for key, narrow in ((self.wide_key(bs), False), (self.wide_key(bs), False), (shape_key, True)):
            kv_u8[loc] = p0_kv
            idx_u8[pages] = p0_idx
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev0.record()
            out = runner._replay_graph(key, forward_batch)
            ev1.record()
            seed = seed_buf[:raw_bs] if narrow else seed_buf[sel]
            runs.append(dict(
                logits=out.next_token_logits[:raw_bs].float().clone(),
                hidden=out.hidden_states[:raw_bs].float().clone(),
                seed=seed.clone(),
                kv=kv_u8[loc].clone(),
                idx=idx_u8[pages].clone(),
                ev=(ev0, ev1),
            ))
        torch.cuda.synchronize()
        self._record(runs=runs, p0_kv=p0_kv, bs=bs, raw_bs=raw_bs, n_pages=int(pages.numel()))
        return out

    @staticmethod
    def _diff(a, b):
        da, db = a["logits"], b["logits"]
        seed_a, seed_b = a["seed"].sort(dim=1).values, b["seed"].sort(dim=1).values
        return dict(
            kv_bytes=int((a["kv"] != b["kv"]).sum()),
            idx_bytes=int((a["idx"] != b["idx"]).sum()),
            logits_max_abs=float((da - db).abs().max()) if da.numel() else 0.0,
            argmax_differ=int((da.argmax(-1) != db.argmax(-1)).sum()),
            hidden_max_abs=float((a["hidden"] - b["hidden"]).abs().max()) if da.numel() else 0.0,
            seed_rows_set_differ=int((seed_a != seed_b).any(dim=1).sum()),
            seed_rows_order_differ=int((a["seed"] != b["seed"]).any(dim=1).sum()),
        )

    def _record(self, *, runs, p0_kv, bs, raw_bs, n_pages):
        w1, w2, nr = runs
        base, cand = self._diff(w1, w2), self._diff(nr, w2)
        rows_rewritten = int((w2["kv"] != p0_kv).any(dim=1).sum())
        st = self._stats.setdefault(bs, dict(calls=0, rows=0, kv_rows=0, pages=0, rows_rewritten=0, wide_ms=0.0,
                                             narrow_ms=0.0, base={}, cand={}))
        st["calls"] += 1
        st["rows"] += raw_bs
        st["kv_rows"] += int(p0_kv.shape[0])
        st["pages"] += n_pages
        st["rows_rewritten"] += rows_rewritten
        st["wide_ms"] += w2["ev"][0].elapsed_time(w2["ev"][1])
        st["narrow_ms"] += nr["ev"][0].elapsed_time(nr["ev"][1])
        for name, d in (("base", base), ("cand", cand)):
            acc = st[name]
            for k, v in d.items():
                acc[k] = max(acc.get(k, 0), v) if k.endswith("max_abs") else acc.get(k, 0) + v
        self._calls += 1
        mismatch = cand["kv_bytes"] or cand["idx_bytes"]
        if mismatch and self._mismatch_logs < 20:
            self._mismatch_logs += 1
            self._logger.info(f"NARROW_DEXT_CHECK mismatch: bs {bs} raw_bs {raw_bs} {cand}")
        if self._calls % 200 == 0 or self._left == 0:
            self._log()

    def _log(self):
        tot = {}
        for bs in sorted(self._stats):
            st = self._stats[bs]
            n = st["calls"]
            self._logger.info(
                f"NARROW_DEXT_CHECK bs {bs}: calls {n} sel rows {st['rows']} kv rows {st['kv_rows']} index-K pages "
                f"{st['pages']} rows rewritten {st['rows_rewritten']}; replay ms wide {st['wide_ms'] / n:.3f} narrow "
                f"{st['narrow_ms'] / n:.3f}; narrow vs wide {st['cand']}; wide vs wide {st['base']}"
            )
            for k in ("kv_bytes", "idx_bytes", "argmax_differ", "seed_rows_set_differ"):
                tot[k] = tot.get(k, 0) + st["cand"].get(k, 0)
            tot["rows"] = tot.get("rows", 0) + st["rows"]
            tot["kv_rows"] = tot.get("kv_rows", 0) + st["kv_rows"]
        self._logger.info(f"NARROW_DEXT_CHECK totals: calls {self._calls} {tot}")


NARROW_DRAFT_EXTEND_PROBE = envs.SGLANG_NARROW_DRAFT_EXTEND_PROBE.get()
# decode_bench's context mix (tokens, weight) plus ~750 generated tokens: the probe's indexer row lengths.
_PROBE_BUCKETS = ((12000, 0.18), (24000, 0.22), (48000, 0.31), (96000, 0.24), (180000, 0.05))


def _graph_us(fn, reps: int = 10, replays: int = 7) -> float:
    """Median us per call of fn, captured reps times back to back in one HIP graph."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(reps):
            fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(replays):
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        graph.replay()
        ev1.record()
        torch.cuda.synchronize()
        times.append(ev0.elapsed_time(ev1) * 1e3 / reps)
    graph.reset()
    return sorted(times)[len(times) // 2]


def _replay_us(graph, replays: int = 7) -> float:
    """Median us per replay of an already captured graph."""
    times = []
    for _ in range(replays):
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        graph.replay()
        ev1.record()
        torch.cuda.synchronize()
        times.append(ev0.elapsed_time(ev1) * 1e3)
    return sorted(times)[len(times) // 2]


def run_narrow_probe(runner) -> None:
    try:
        _run_narrow_probe(runner)
    except Exception:
        logger.exception("narrow draft-extend probe failed")
    torch.cuda.synchronize()


def _run_narrow_probe(runner) -> None:
    """Startup component timing (SGLANG_NARROW_DRAFT_EXTEND_PROBE=1): the draft-extend pieces the narrow path shrinks,
    at M = 7 x bs (wide) and M = bs (narrow) rows, each in its own HIP graph on synthetic inputs, plus the captured
    narrow / wide draft-extend graphs replayed on their capture-time state (short contexts). Rank-local, logs only."""
    import random

    from sglang.kernels.ops.attention.dsa.triton_sparse_mla import triton_sparse_mla_fwd
    from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2, topk_transform_paged_v2
    from sglang.srt.layers.attention.dsa import dsa_indexer as idx_mod
    from sglang.srt.model_executor.runner import model_capture_mode
    from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm import (
        rocm_absorb_v_bmm,
    )

    model_runner = runner.model_runner
    decoder = model_runner.model.model.decoder
    attn, mlp, indexer = decoder.self_attn, decoder.mlp, decoder.self_attn.indexer
    pool = model_runner.token_to_kv_pool
    layer_id = attn.attn_mqa.layer_id
    dev = runner.device
    width = runner.captured_req_width
    world = torch.distributed.get_world_size(group=None) if torch.distributed.is_initialized() else 1
    kv = pool.get_key_buffer(layer_id)
    idx_kv = idx_mod.Indexer._get_index_k_read_buffer(pool, layer_id)
    idx_kv = idx_kv.view(idx_kv.shape[0], 64, 1, 132)
    n_idx_pages = idx_kv.shape[0]
    rng = random.Random(0)
    torch.manual_seed(0)
    hidden = runner.model_runner.model_config.hf_config.hidden_size

    def lens_for(n_req: int, rows_per_req: int) -> torch.Tensor:
        out = []
        for _ in range(n_req):
            r, acc, ctx = rng.random(), 0.0, _PROBE_BUCKETS[-1][0]
            for tok, w in _PROBE_BUCKETS:
                acc += w
                if r <= acc:
                    ctx = tok
                    break
            ctx += 750
            out += [ctx - rows_per_req + 1 + j for j in range(rows_per_req)]
        return torch.tensor(out, dtype=torch.int32, device=dev)

    def indexer_fn(lens: torch.Tensor):
        rows = lens.shape[0]
        c = -(-rows // world)
        own = lens[:c].contiguous()
        max_pages = int((int(lens.max()) + 63) // 64)
        bt = torch.randint(1, n_idx_pages, (c, max_pages), dtype=torch.int32, device=dev)
        q = torch.randn(c, indexer.n_heads, indexer.head_dim, device=dev).to(idx_mod.fp8_dtype)
        w = torch.rand(c, indexer.n_heads, device=dev, dtype=torch.float32)
        out = torch.full((c, indexer.index_topk), -1, dtype=torch.int32, device=dev)

        def fn():
            logits = idx_mod.aiter_paged_mqa_logits(
                q, idx_kv, w, own, bt, max_pages * 64,
                preshuffle=idx_mod._use_aiter_preshuffle, kv_block_size=64,
            )
            indexer._mask_init_and_local_tokens(logits, own)
            topk_transform_paged_v2(logits, own, bt, out, 64, plan_topk_v2(own))

        return fn

    def sparse_mla_fn(m: int):
        heads = attn.num_local_heads
        qn = torch.randn(m, heads, attn.kv_lora_rank, device=dev).to(kv.dtype)
        qr = torch.randn(m, heads, attn.qk_rope_head_dim, device=dev).to(kv.dtype)
        ind = torch.randint(64, kv.shape[0], (m, 1, indexer.index_topk), dtype=torch.int32, device=dev)
        return lambda: triton_sparse_mla_fwd(
            q_nope=qn, q_rope=qr, kv=kv, indices=ind, sm_scale=attn.attn_mqa.scaling,
            d_v=attn.kv_lora_rank, topk_length=None, max_topk_length=indexer.index_topk,
        )

    for bs in (8, 16, 24, 32):
        if bs not in runner.capture_bs:
            continue
        row = {}
        for tag, m in (("wide", bs * width), ("narrow", bs)):
            x = torch.randn(m, hidden, device=dev, dtype=torch.bfloat16)
            a = torch.randn(m, attn.num_local_heads, attn.kv_lora_rank, device=dev, dtype=torch.bfloat16)
            o = torch.randn(m, attn.num_local_heads * attn.v_head_dim, device=dev, dtype=torch.bfloat16)
            pieces = {
                "moe": lambda: mlp(x, None),
                "o_proj": lambda: attn.o_proj(o),
                "absorb_v": lambda: rocm_absorb_v_bmm(attn, a),
                "sparse_mla": sparse_mla_fn(m),
                "idx_logits_topk_per_rank": indexer_fn(lens_for(bs, width if tag == "wide" else 1)),
            }
            for name, fn in pieces.items():
                try:
                    with model_capture_mode():
                        row[f"{name}.{tag}"] = round(_graph_us(fn), 2)
                except Exception as e:  # probe only: log and continue
                    row[f"{name}.{tag}"] = f"err {type(e).__name__}: {str(e)[:120]}"
        for tag, key in (("graph_narrow", runner._make_graph_key(bs)),
                         ("graph_wide", NarrowDraftExtendCheck.wide_key(bs))):
            try:
                row[tag] = round(_replay_us(runner.backend._graphs[key]), 2)
            except Exception as e:
                row[tag] = f"err {type(e).__name__}: {str(e)[:120]}"
        logger.info(f"NARROW_DEXT_PROBE bs {bs} (us per call): {row}")
