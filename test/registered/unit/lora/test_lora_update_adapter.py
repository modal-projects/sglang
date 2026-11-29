"""Unit tests for /update_lora_adapter: read while serving, then switch at one step."""

import asyncio
import mmap
import os
import subprocess
import tempfile
import time
import unittest
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import msgspec
import torch
from safetensors.torch import save_file

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.lora import lora_prepare_process  # noqa: E402
from sglang.srt.lora.lora_manager import LoRAManager, _PreparedLoRA  # noqa: E402
from sglang.srt.lora.lora_prepare_process import (  # noqa: E402
    LoRAPrepareClient,
    list_file_tensors,
    node_address,
)
from sglang.srt.lora.lora_registry import LoRARef, LoRARegistry  # noqa: E402
from sglang.srt.managers.io_struct import (  # noqa: E402
    ApplyLoRAAdapterReqInput,
    ContinueGenerationReqInput,
    FlushCacheReqOutput,
    LoadLoRAAdapterReqInput,
    LoRAUpdateOutput,
    PauseGenerationReqInput,
    PrepareLoRAAdapterReqInput,
    PrepareLoRAAdapterReqOutput,
    UnloadLoRAAdapterReqInput,
    UnloadLoRAAdapterReqOutput,
    UpdateLoRAAdapterReqInput,
    msgpack_decode,
    msgpack_encode,
)
from sglang.srt.managers.scheduler import Scheduler  # noqa: E402
from sglang.srt.managers.tokenizer_manager import TokenizerManager  # noqa: E402
from sglang.srt.managers.tp_worker import BaseTpWorker  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _event(obj) -> str:
    if isinstance(obj, PauseGenerationReqInput):
        return f"pause:{obj.mode}"
    return {
        ContinueGenerationReqInput: "continue",
        PrepareLoRAAdapterReqInput: "prepare",
        ApplyLoRAAdapterReqInput: "apply",
        LoadLoRAAdapterReqInput: "load",
    }[type(obj)]


def _tokenizer(
    registry,
    *,
    prepared=True,
    unsupported=False,
    flush_ok=True,
    applied=True,
    during_prepare=None,
    during_apply=None,
):
    """A TokenizerManager recording its scheduler calls in `events`."""
    events, applies = [], []

    async def dispatch(obj):
        events.append(_event(obj))

    async def prepare(obj):
        events.append(_event(obj))
        if during_prepare is not None:
            await during_prepare()
        return [
            PrepareLoRAAdapterReqOutput(
                prepared=prepared, message="declined", unsupported=unsupported
            )
        ]

    async def update(obj):
        events.append(_event(obj))
        applies.append(obj)
        if during_apply is not None:
            await during_apply()
        return [LoRAUpdateOutput(success=applied, loaded_adapters={})]

    async def flush_cache():
        events.append("flush")
        return FlushCacheReqOutput(success=flush_ok)

    tm = object.__new__(TokenizerManager)
    tm.__dict__.update(
        auto_create_handle_loop=lambda: None,
        tokenizer_ipc_name=None,
        lora_update_lock=asyncio.Lock(),
        _lora_ops_in_flight={},
        is_pause_cond=asyncio.Condition(),
        _is_pause=False,
        _engine_state_changed_callback=None,
        pending_lora_unloads={},
        _pending_lora_publications={},
        lora_registry=registry,
        lora_ref_cache={},
        lora_weight_versions={},
        config_value=lambda key: {"weight_version": "v0"}[key],
        prepare_lora_adapter_communicator=prepare,
        update_lora_adapter_communicator=update,
        _async_dispatch_to_scheduler=dispatch,
        flush_cache=flush_cache,
        _weight_update_session_open=False,
        record_config_updates=Mock(),
        applies=applies,
        load_lora_adapter=AsyncMock(return_value=LoRAUpdateOutput(success=True)),
        _evict_lru_over_cap=AsyncMock(return_value=[]),
    )
    return tm, events


def _patched_tokenizer_context(tokenizer_workers=1):
    return patch.multiple(
        "sglang.srt.managers.tokenizer_control_mixin",
        get_lora=lambda: SimpleNamespace(
            enable_lora=True, max_loaded_loras=None, max_lora_rank=8
        ),
        get_parallel=lambda: SimpleNamespace(dp_size=1, pp_size=1),
        get_serving=lambda: SimpleNamespace(tokenizer_worker_num=tokenizer_workers),
    )


def _registry_with_a() -> LoRARegistry:
    registry = LoRARegistry()
    asyncio.run(registry.register(LoRARef(lora_name="a", lora_path="/v1")))
    return registry


def _update(pause_mode="in_place", weight_version=None) -> UpdateLoRAAdapterReqInput:
    return UpdateLoRAAdapterReqInput(
        lora_name="a",
        lora_path="/v2",
        pause_mode=pause_mode,
        weight_version=weight_version,
    )


class TestUpdateLoRAAdapterTokenizer(CustomTestCase):
    def test_in_place_prepares_then_applies_without_pausing(self):
        registry = _registry_with_a()
        tm, events = _tokenizer(registry)
        with _patched_tokenizer_context():
            result = asyncio.run(tm.update_lora_adapter(_update()))
        self.assertTrue(result.success, result.error_message)
        self.assertEqual(events, ["prepare", "apply"])
        self.assertEqual(registry.get_all_adapters()["a"].lora_path, "/v2")

    def test_retract_pauses_flushes_applies_and_resumes(self):
        tm, events = _tokenizer(_registry_with_a())
        with _patched_tokenizer_context():
            result = asyncio.run(tm.update_lora_adapter(_update("retract")))
        self.assertTrue(result.success, result.error_message)
        self.assertEqual(
            events, ["prepare", "pause:retract", "flush", "apply", "continue"]
        )
        self.assertFalse(tm.is_pause)

    def test_retract_on_a_paused_engine_leaves_the_pause_alone(self):
        tm, events = _tokenizer(_registry_with_a())
        tm.is_pause = True
        with _patched_tokenizer_context():
            result = asyncio.run(tm.update_lora_adapter(_update("retract")))
        self.assertTrue(result.success, result.error_message)
        self.assertEqual(events, ["prepare", "apply"])
        self.assertTrue(tm.is_pause)

    def test_retract_with_a_failed_flush_resumes_and_applies_nothing(self):
        registry = _registry_with_a()
        tm, events = _tokenizer(registry, flush_ok=False)
        with _patched_tokenizer_context():
            result = asyncio.run(tm.update_lora_adapter(_update("retract")))
        self.assertFalse(result.success)
        self.assertEqual(events, ["prepare", "pause:retract", "flush", "continue"])
        self.assertFalse(tm.is_pause)
        self.assertEqual(registry.get_all_adapters()["a"].lora_path, "/v1")

    def test_retract_of_a_new_pinned_name_does_not_pause(self):
        tm, events = _tokenizer(LoRARegistry())
        update = _update("retract")
        update.pinned = True
        with _patched_tokenizer_context():
            result = asyncio.run(tm.update_lora_adapter(update))
        self.assertTrue(result.success, result.error_message)
        self.assertEqual(events, ["prepare", "apply"])

    def test_not_prepared_fails_and_changes_nothing(self):
        for pause_mode in ("in_place", "retract"):
            with self.subTest(pause_mode=pause_mode):
                registry = _registry_with_a()
                tm, events = _tokenizer(registry, prepared=False)
                with _patched_tokenizer_context():
                    result = asyncio.run(tm.update_lora_adapter(_update(pause_mode)))
                self.assertFalse(result.success)
                self.assertIn("declined", result.error_message)
                self.assertEqual(events, ["prepare"])
                self.assertEqual(registry.get_all_adapters()["a"].lora_path, "/v1")

    def test_retract_prepares_while_requests_still_come_in(self):
        held = []

        async def during_prepare():
            held.append(tm.is_pause_cond.locked())

        tm, events = _tokenizer(_registry_with_a(), during_prepare=during_prepare)
        with _patched_tokenizer_context():
            result = asyncio.run(tm.update_lora_adapter(_update("retract")))
        self.assertTrue(result.success, result.error_message)
        self.assertEqual(held, [False])
        self.assertEqual(
            events, ["prepare", "pause:retract", "flush", "apply", "continue"]
        )

    def test_an_adapter_changed_while_prepared_is_not_switched(self):
        registry = _registry_with_a()

        async def during_prepare():
            await registry.unregister("a")

        tm, events = _tokenizer(registry, during_prepare=during_prepare)
        with _patched_tokenizer_context():
            result = asyncio.run(tm.update_lora_adapter(_update("retract")))
        self.assertFalse(result.success)
        self.assertIn("changed while it was being prepared", result.error_message)
        self.assertEqual(events, ["prepare"])

    def test_pause_asked_for_during_an_update_stays_in_effect(self):
        registry = _registry_with_a()

        async def scenario():
            applying, release = asyncio.Event(), asyncio.Event()

            async def during_apply():
                applying.set()
                await release.wait()

            tm, events = _tokenizer(registry, during_apply=during_apply)
            update = asyncio.create_task(tm.update_lora_adapter(_update("retract")))
            await applying.wait()
            pause = asyncio.create_task(
                tm.pause_generation(PauseGenerationReqInput(mode="in_place"))
            )
            await asyncio.sleep(0)
            self.assertFalse(pause.done())
            release.set()
            result = await update
            await pause
            return result, events, tm.is_pause

        with _patched_tokenizer_context():
            result, events, is_pause = asyncio.run(scenario())
        self.assertTrue(result.success, result.error_message)
        self.assertEqual(
            events,
            [
                "prepare",
                "pause:retract",
                "flush",
                "apply",
                "continue",
                "pause:in_place",
            ],
        )
        self.assertTrue(is_pause)

    def test_the_weight_version_switches_with_the_adapter(self):
        for pause_mode in ("in_place", "retract"):
            with self.subTest(pause_mode=pause_mode):
                tm, _ = _tokenizer(_registry_with_a())
                with _patched_tokenizer_context():
                    result = asyncio.run(
                        tm.update_lora_adapter(_update(pause_mode, weight_version="7"))
                    )
                self.assertTrue(result.success, result.error_message)
                self.assertEqual([a.load.weight_version for a in tm.applies], ["7"])
                self.assertEqual(
                    tm.weight_version_of(tm.lora_ref_cache["a"].lora_id), "7"
                )
                self.assertEqual(tm.weight_version_of(None), "v0")
                tm.record_config_updates.assert_not_called()

    def test_a_failed_update_keeps_the_weight_version(self):
        for kwargs in ({"prepared": False}, {"applied": False}):
            with self.subTest(**kwargs):
                tm, _ = _tokenizer(_registry_with_a(), **kwargs)
                with _patched_tokenizer_context():
                    result = asyncio.run(
                        tm.update_lora_adapter(_update(weight_version="7"))
                    )
                self.assertFalse(result.success)
                self.assertEqual(tm.lora_weight_versions, {})
                tm.record_config_updates.assert_not_called()


def _adapter_dir(root: str, name: str, rank: int = 8) -> str:
    path = os.path.join(root, name)
    os.makedirs(path)
    with open(os.path.join(path, "adapter_config.json"), "w") as f:
        f.write('{"r": %d, "lora_alpha": 16, "target_modules": ["q_proj"]}' % rank)
    return path


class TestUpdateFollowsResidency(CustomTestCase):
    def _update_x(self, tm, path, pinned=False, weight_version=None):
        with _patched_tokenizer_context():
            return asyncio.run(
                tm.update_lora_adapter(
                    UpdateLoRAAdapterReqInput(
                        lora_name="x",
                        lora_path=path,
                        pinned=pinned,
                        weight_version=weight_version,
                    )
                )
            )

    def test_an_evicted_adapter_only_learns_where_its_new_version_is(self):
        with tempfile.TemporaryDirectory() as root:
            tm, events = _tokenizer(LoRARegistry())
            tm.lora_ref_cache["x"] = LoRARef(
                lora_id="x-id", lora_name="x", lora_path=_adapter_dir(root, "v1")
            )
            new = _adapter_dir(root, "v2")

            result = self._update_x(tm, new)

        self.assertTrue(result.success, result.error_message)
        self.assertEqual(events, [])
        self.assertNotIn("x", tm.lora_registry.get_all_adapters())
        self.assertEqual(
            (tm.lora_ref_cache["x"].lora_id, tm.lora_ref_cache["x"].lora_path),
            ("x-id", new),
        )
        tm._evict_lru_over_cap.assert_not_called()

    def test_a_re_pointed_adapter_reports_its_new_version(self):
        with tempfile.TemporaryDirectory() as root:
            tm, _ = _tokenizer(LoRARegistry())
            tm.lora_ref_cache["x"] = LoRARef(
                lora_id="x-id", lora_name="x", lora_path=_adapter_dir(root, "v1")
            )
            tm.lora_weight_versions["x-id"] = "1"
            self._update_x(tm, _adapter_dir(root, "v2"), weight_version="2")

        self.assertEqual(tm.weight_version_of("x-id"), "2")
        self.assertEqual(tm.lora_weight_versions_by_name(), {"x": "2"})

    def test_a_name_never_defined_is_defined_without_loading(self):
        with tempfile.TemporaryDirectory() as root:
            tm, events = _tokenizer(LoRARegistry())
            result = self._update_x(tm, _adapter_dir(root, "v1"))

        self.assertTrue(result.success, result.error_message)
        self.assertEqual(events, [])
        self.assertIn("x", tm.lora_ref_cache)
        self.assertNotIn("x", tm.lora_registry.get_all_adapters())

    def test_a_pinned_update_loads_the_adapter(self):
        with tempfile.TemporaryDirectory() as root:
            tm, events = _tokenizer(LoRARegistry())
            result = self._update_x(tm, _adapter_dir(root, "v1"), pinned=True)

        self.assertTrue(result.success, result.error_message)
        self.assertEqual(events, ["prepare", "apply"])
        self.assertIn("x", tm.lora_registry.get_all_adapters())

    def test_a_version_without_a_readable_config_fails_at_the_update(self):
        with tempfile.TemporaryDirectory() as root:
            tm, _ = _tokenizer(LoRARegistry())
            result = self._update_x(tm, os.path.join(root, "missing"))
            too_wide = self._update_x(tm, _adapter_dir(root, "wide", rank=16))

        self.assertFalse(result.success)
        self.assertFalse(too_wide.success)
        self.assertIn("--max-lora-rank", too_wide.error_message)
        self.assertNotIn("x", tm.lora_ref_cache)

    def test_a_reload_keeps_the_adapters_lora_id_and_version(self):
        tm, events = _tokenizer(LoRARegistry())
        tm.lora_ref_cache["x"] = LoRARef(lora_id="x-id", lora_name="x", lora_path="/v2")
        tm.lora_weight_versions["x-id"] = "2"
        with _patched_tokenizer_context():
            result = asyncio.run(
                tm._load_lora_adapter_on_demand(tm.lora_ref_cache["x"])
            )

        self.assertTrue(result.success, result.error_message)
        self.assertEqual(events, ["prepare", "apply"])
        self.assertEqual(tm.applies[0].load.lora_id, "x-id")
        self.assertEqual(tm.applies[0].load.weight_version, "2")
        self.assertEqual(tm.lora_registry.get_all_adapters()["x"].lora_id, "x-id")

    def test_a_cold_repoint_does_not_wait_for_a_hot_prepare(self):
        with tempfile.TemporaryDirectory() as root:
            v1 = _adapter_dir(root, "v1")
            v2 = _adapter_dir(root, "v2")
            registry = _registry_with_a()

            async def scenario():
                preparing, release = asyncio.Event(), asyncio.Event()

                async def during_prepare():
                    preparing.set()
                    await release.wait()

                tm, events = _tokenizer(registry, during_prepare=during_prepare)
                tm.lora_ref_cache["x"] = LoRARef(
                    lora_id="x-id", lora_name="x", lora_path=v1
                )
                hot = asyncio.create_task(tm.update_lora_adapter(_update()))
                await preparing.wait()

                cold = await tm.update_lora_adapter(
                    UpdateLoRAAdapterReqInput(lora_name="x", lora_path=v2)
                )
                self.assertFalse(hot.done())
                self.assertTrue(cold.success, cold.error_message)
                self.assertEqual(
                    (tm.lora_ref_cache["x"].lora_id, tm.lora_ref_cache["x"].lora_path),
                    ("x-id", v2),
                )

                release.set()
                hot_result = await hot
                self.assertTrue(hot_result.success, hot_result.error_message)
                self.assertEqual(events, ["prepare", "apply"])
                self.assertEqual(tm._lora_ops_in_flight, {})

            with _patched_tokenizer_context():
                asyncio.run(scenario())

    def test_an_update_waits_for_a_queued_on_demand_load_of_the_same_name(self):
        with tempfile.TemporaryDirectory() as root:
            v1 = _adapter_dir(root, "v1")
            v2 = _adapter_dir(root, "v2")
            registry = _registry_with_a()

            async def scenario():
                preparing, release = asyncio.Event(), asyncio.Event()
                first_prepare = True

                async def during_prepare():
                    nonlocal first_prepare
                    if first_prepare:
                        first_prepare = False
                        preparing.set()
                        await release.wait()

                tm, _ = _tokenizer(registry, during_prepare=during_prepare)
                ref_v1 = LoRARef(lora_id="x-id", lora_name="x", lora_path=v1)
                tm.lora_ref_cache["x"] = ref_v1

                hot = asyncio.create_task(tm.update_lora_adapter(_update()))
                await preparing.wait()

                reload_x = asyncio.create_task(tm._load_lora_adapter_on_demand(ref_v1))
                await asyncio.sleep(0)
                update_x = asyncio.create_task(
                    tm.update_lora_adapter(
                        UpdateLoRAAdapterReqInput(lora_name="x", lora_path=v2)
                    )
                )
                await asyncio.sleep(0)
                self.assertFalse(reload_x.done())
                self.assertFalse(update_x.done())

                release.set()
                results = await asyncio.gather(hot, reload_x, update_x)
                for res in results:
                    self.assertTrue(res.success, res.error_message)

                self.assertEqual(registry.get_all_adapters()["x"].lora_path, v2)
                self.assertEqual(tm.lora_ref_cache["x"].lora_path, v2)
                self.assertEqual(tm._lora_ops_in_flight, {})

            with _patched_tokenizer_context():
                asyncio.run(scenario())

    def test_an_update_waits_for_a_pending_unload_of_the_same_name(self):
        with tempfile.TemporaryDirectory() as root:
            v2 = _adapter_dir(root, "v2")
            registry = _registry_with_a()

            async def scenario():
                preparing, release = asyncio.Event(), asyncio.Event()

                async def during_prepare():
                    preparing.set()
                    await release.wait()
                    tm.pending_lora_unloads.pop("x", None)

                tm, _ = _tokenizer(registry, during_prepare=during_prepare)
                tm.lora_ref_cache["x"] = LoRARef(
                    lora_id="x-id", lora_name="x", lora_path="/v1"
                )
                tm.pending_lora_unloads["x"] = "x-id"

                hot = asyncio.create_task(tm.update_lora_adapter(_update()))
                await preparing.wait()

                update_x = asyncio.create_task(
                    tm.update_lora_adapter(
                        UpdateLoRAAdapterReqInput(lora_name="x", lora_path=v2)
                    )
                )
                await asyncio.sleep(0)
                self.assertFalse(update_x.done())

                release.set()
                hot_res, x_res = await asyncio.gather(hot, update_x)
                self.assertTrue(hot_res.success, hot_res.error_message)
                self.assertTrue(x_res.success, x_res.error_message)
                self.assertEqual(tm.lora_ref_cache["x"].lora_path, v2)

            with _patched_tokenizer_context():
                asyncio.run(scenario())

    def test_a_reload_in_the_loop_carries_the_adapters_version(self):
        tm, _ = _tokenizer(LoRARegistry(), prepared=False, unsupported=True)
        tm.lora_ref_cache["x"] = LoRARef(lora_id="x-id", lora_name="x", lora_path="/v2")
        tm.lora_weight_versions["x-id"] = "2"
        with _patched_tokenizer_context():
            asyncio.run(tm._load_lora_adapter_on_demand(tm.lora_ref_cache["x"]))

        self.assertEqual(tm.load_lora_adapter.call_args.args[0].weight_version, "2")

    def test_a_load_records_the_version_it_carries(self):
        tm, _ = _tokenizer(LoRARegistry())
        with _patched_tokenizer_context():
            result = asyncio.run(
                TokenizerManager.load_lora_adapter(
                    tm,
                    LoadLoRAAdapterReqInput(
                        lora_name="x", lora_path="/v1", weight_version="1"
                    ),
                )
            )

        self.assertTrue(result.success, result.error_message)
        self.assertEqual(tm.lora_weight_versions_by_name(), {"x": "1"})

    def _delete_x(self, loaded: bool):
        x = LoRARef(lora_id="x-id", lora_name="x", lora_path="/v2")
        registry = LoRARegistry()
        if loaded:
            asyncio.run(registry.register(x))
        tm, events = _tokenizer(registry)
        tm.lora_ref_cache["x"] = x
        tm.lora_weight_versions["x-id"] = "2"
        if loaded:
            tm._unload_lora_adapter_locked = AsyncMock(
                return_value=UnloadLoRAAdapterReqOutput(success=True)
            )
        with _patched_tokenizer_context():
            result = asyncio.run(
                TokenizerManager.unload_lora_adapter(
                    tm, UnloadLoRAAdapterReqInput(lora_name="x")
                )
            )
        return result, tm, events

    def test_a_deleted_adapter_forgets_its_version(self):
        result, tm, _ = self._delete_x(loaded=True)

        self.assertTrue(result.success, result.error_message)
        tm._unload_lora_adapter_locked.assert_called_once()
        self.assertEqual((tm.lora_ref_cache, tm.lora_weight_versions), ({}, {}))

    def test_an_adapter_not_loaded_is_deleted_without_an_unload(self):
        result, tm, events = self._delete_x(loaded=False)

        self.assertTrue(result.success, result.error_message)
        self.assertEqual(events, [])
        self.assertEqual((tm.lora_ref_cache, tm.lora_weight_versions), ({}, {}))


class TestLoadOnDemand(CustomTestCase):
    def _load(self, registry, name="b", tokenizer_workers=1, **kwargs):
        tm, events = _tokenizer(registry, **kwargs)
        with _patched_tokenizer_context(tokenizer_workers):
            result = asyncio.run(
                tm._load_lora_adapter_on_demand(
                    LoRARef(lora_name=name, lora_path=f"/{name}", pinned=False)
                )
            )
        return result, tm, events

    def test_it_is_prepared_while_serving_and_switched_without_a_pause(self):
        registry = LoRARegistry()
        result, tm, events = self._load(registry)
        self.assertTrue(result.success, result.error_message)
        self.assertEqual(events, ["prepare", "apply"])
        self.assertEqual(registry.get_all_adapters()["b"].lora_path, "/b")
        tm.load_lora_adapter.assert_not_called()

    def test_a_name_loaded_meanwhile_is_left_as_it_is(self):
        registry = _registry_with_a()
        result, _, events = self._load(registry, name="a")
        self.assertTrue(result.success, result.error_message)
        self.assertEqual(events, [])
        self.assertEqual(registry.get_all_adapters()["a"].lora_path, "/v1")

    def test_a_server_that_cannot_prepare_loads_it_in_the_loop(self):
        result, tm, events = self._load(
            LoRARegistry(), prepared=False, unsupported=True
        )
        self.assertTrue(result.success, result.error_message)
        self.assertEqual(events, ["prepare"])
        tm.load_lora_adapter.assert_called_once()
        self.assertEqual(tm.load_lora_adapter.call_args.args[0].lora_path, "/b")

    def test_several_tokenizer_workers_load_it_in_the_loop(self):
        result, tm, events = self._load(LoRARegistry(), tokenizer_workers=2)
        self.assertTrue(result.success, result.error_message)
        self.assertEqual(events, [])
        tm.load_lora_adapter.assert_called_once()

    def test_a_failed_prepare_fails_with_the_reason(self):
        registry = LoRARegistry()
        result, tm, events = self._load(registry, prepared=False)
        self.assertFalse(result.success)
        self.assertIn("declined", result.error_message)
        self.assertEqual(events, ["prepare"])
        self.assertNotIn("b", registry.get_all_adapters())
        tm.load_lora_adapter.assert_not_called()

    def test_a_request_naming_it_with_its_path_has_it_loaded(self):
        registry = LoRARegistry()
        tm, events = _tokenizer(registry)
        obj = SimpleNamespace(lora_path="b", lora_backfill_paths={"b": "/b"})
        with (
            _patched_tokenizer_context(),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_lora",
                return_value=SimpleNamespace(max_loaded_loras=None),
            ),
        ):
            asyncio.run(TokenizerManager._resolve_lora_path(tm, obj))
        self.assertEqual(events, ["prepare", "apply"])
        self.assertEqual(obj.lora_id, registry.get_all_adapters()["b"].lora_id)

    def test_an_update_without_a_pause_switches_before_the_next_prepares(self):
        async def scenario():
            tm, events = _tokenizer(
                LoRARegistry(), during_prepare=lambda: asyncio.sleep(0)
            )
            await asyncio.gather(
                tm._load_lora_adapter_on_demand(LoRARef(lora_name="b", lora_path="/b")),
                tm._load_lora_adapter_on_demand(LoRARef(lora_name="c", lora_path="/c")),
            )
            return events

        with _patched_tokenizer_context():
            events = asyncio.run(scenario())
        self.assertEqual(events, ["prepare", "apply", "prepare", "apply"])


def _worker(manager):
    worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            lora_manager=manager,
            load_lora_adapter=Mock(return_value=LoRAUpdateOutput(success=True)),
        )
    )
    worker.load_lora_adapter = lambda req: BaseTpWorker.load_lora_adapter(worker, req)
    return worker


def _apply(upsert=False) -> ApplyLoRAAdapterReqInput:
    return ApplyLoRAAdapterReqInput(
        load=LoadLoRAAdapterReqInput(
            lora_name="a", lora_path="/v2", lora_id="id-a", upsert=upsert
        ),
        prepare_id="p1",
    )


class TestApplyOnRanks(CustomTestCase):
    def _run(self, own_prepared, gathered=None):
        manager = Mock()
        manager.prepared_outcome.return_value = PrepareLoRAAdapterReqOutput(
            prepared=own_prepared
        )
        manager.apply_prepared_lora_adapter.return_value = LoRAUpdateOutput(
            success=True
        )
        manager.create_lora_update_result.side_effect = (
            lambda success, error_message=None: LoRAUpdateOutput(
                success=success, error_message=error_message
            )
        )
        worker = _worker(manager)
        group = MagicMock(world_size=1 if gathered is None else len(gathered))
        group.all_gather_object.return_value = gathered
        with patch(
            "sglang.srt.managers.tp_worker.get_parallel",
            return_value=SimpleNamespace(tp_group=group),
        ):
            result = BaseTpWorker.apply_lora_adapter(worker, _apply())
        return result, manager, worker

    def test_every_rank_prepared_applies_what_was_prepared(self):
        result, manager, worker = self._run(True, gathered=[(True, ""), (True, "")])
        self.assertTrue(result.success)
        manager.apply_prepared_lora_adapter.assert_called_once()
        worker.model_runner.load_lora_adapter.assert_not_called()

    def test_a_rank_not_prepared_changes_nothing_on_every_rank(self):
        result, manager, worker = self._run(
            True, gathered=[(True, ""), (False, "read failed")]
        )
        self.assertFalse(result.success)
        self.assertIn("read failed", result.error_message)
        manager.apply_prepared_lora_adapter.assert_not_called()
        manager.discard_prepared_lora_adapter.assert_called_once_with("p1")
        worker.model_runner.load_lora_adapter.assert_not_called()

    def test_single_rank_not_prepared_changes_nothing(self):
        result, manager, worker = self._run(False)
        self.assertFalse(result.success)
        manager.apply_prepared_lora_adapter.assert_not_called()
        worker.model_runner.load_lora_adapter.assert_not_called()

    def test_prepare_reply_waits_for_the_rank_to_finish(self):
        manager = Mock()
        worker = _worker(manager)
        request = PrepareLoRAAdapterReqInput(load=_apply().load, prepare_id="p1")
        with patch(
            "sglang.srt.managers.tp_worker.get_parallel",
            return_value=SimpleNamespace(tp_group=MagicMock(world_size=1)),
        ):
            manager.poll_prepare.return_value = None
            self.assertIsNone(BaseTpWorker.poll_lora_prepare(worker, request))
            manager.poll_prepare.return_value = PrepareLoRAAdapterReqOutput(
                prepared=True
            )
            reply = BaseTpWorker.poll_lora_prepare(worker, request)
        self.assertTrue(reply.prepared)

    def test_prepare_reply_says_when_the_server_cannot_prepare(self):
        manager = Mock()
        manager.poll_prepare.return_value = PrepareLoRAAdapterReqOutput(
            prepared=False, message="no CPU copy", unsupported=True
        )
        request = PrepareLoRAAdapterReqInput(load=_apply().load, prepare_id="p1")
        with patch(
            "sglang.srt.managers.tp_worker.get_parallel",
            return_value=SimpleNamespace(tp_group=MagicMock(world_size=1)),
        ):
            reply = BaseTpWorker.poll_lora_prepare(_worker(manager), request)
        self.assertFalse(reply.prepared)
        self.assertTrue(reply.unsupported)


def _scheduler(*, pp_size=1, per_dp_group=False):
    scheduler = object.__new__(Scheduler)
    scheduler.pending_lora_prepare = None
    scheduler.lora_prepare_address = "/tmp/node.sock"
    scheduler.tp_worker = Mock()
    scheduler.tp_worker.load_lora_adapter.return_value = LoRAUpdateOutput(success=True)
    scheduler.kv_event_lora_names = Mock()
    scheduler.weight_updater = Mock()
    scheduler.record_weight_version_change = Mock()
    scheduler.send_control_output = Mock()
    scheduler.request_receiver = SimpleNamespace(
        broadcasts_control_per_dp_group=lambda: per_dp_group
    )
    context = patch(
        "sglang.srt.managers.scheduler.get_parallel",
        return_value=SimpleNamespace(pp_size=pp_size),
    )
    return scheduler, context


def _prepare(prepare_id="p1") -> PrepareLoRAAdapterReqInput:
    return PrepareLoRAAdapterReqInput(load=_apply().load, prepare_id=prepare_id)


class TestSchedulerPrepare(CustomTestCase):
    def test_one_prepare_at_a_time_and_reply_when_done(self):
        scheduler, context = _scheduler()
        first, second = _prepare("p1"), _prepare("p2")
        with context:
            self.assertIsNone(scheduler.prepare_lora_adapter(first))
            busy = scheduler.prepare_lora_adapter(second)
            scheduler.tp_worker.poll_lora_prepare.return_value = None
            scheduler.check_pending_lora_prepare()
            scheduler.send_control_output.assert_not_called()
            done = PrepareLoRAAdapterReqOutput(prepared=True)
            scheduler.tp_worker.poll_lora_prepare.return_value = done
            scheduler.check_pending_lora_prepare()
        self.assertFalse(busy.prepared)
        scheduler.tp_worker.prepare_lora_adapter.assert_called_once_with(
            recv_req=first, node_address="/tmp/node.sock"
        )
        scheduler.send_control_output.assert_called_once_with(done, first)
        self.assertIsNone(scheduler.pending_lora_prepare)

    def test_ranks_receiving_control_apart_do_not_prepare(self):
        for kwargs in ({"pp_size": 2}, {"per_dp_group": True}):
            with self.subTest(**kwargs):
                scheduler, context = _scheduler(**kwargs)
                with context:
                    reply = scheduler.prepare_lora_adapter(_prepare())
                self.assertFalse(reply.prepared)
                self.assertTrue(reply.unsupported)
                self.assertIn("/load_lora_adapter", reply.message)
                self.assertIsNone(scheduler.pending_lora_prepare)
                scheduler.tp_worker.prepare_lora_adapter.assert_not_called()

    def test_the_weight_version_is_recorded_at_a_successful_switch(self):
        for success in (True, False):
            with self.subTest(success=success):
                scheduler, _ = _scheduler()
                scheduler.tp_worker.apply_lora_adapter.return_value = LoRAUpdateOutput(
                    success=success
                )
                apply = _apply()
                apply.load.weight_version = "7"
                scheduler.apply_lora_adapter(apply)
                record = scheduler.record_weight_version_change
                if success:
                    record.assert_called_once_with(new_version="7", lora_id="id-a")
                else:
                    record.assert_not_called()

    def test_a_load_records_its_adapters_version(self):
        scheduler, _ = _scheduler()
        load = _apply().load
        load.weight_version = "7"

        scheduler.load_lora_adapter(load)

        scheduler.record_weight_version_change.assert_called_once_with(
            new_version="7", lora_id="id-a"
        )


class TestPreparedRecord(CustomTestCase):
    def _manager(self, *, cpu_backup=True, device="cuda"):
        manager = object.__new__(LoRAManager)
        manager._prepared = None
        manager.lora_no_cpu_backup = not cpu_backup
        manager.device = torch.device(device)
        return manager

    def test_not_prepared_without_cpu_copies_or_cuda(self):
        ref = LoRARef(lora_name="a", lora_path="/v2")
        for manager in (self._manager(cpu_backup=False), self._manager(device="cpu")):
            manager.prepare_lora_adapter(ref, "p1", "/tmp/node.sock")
            reply = manager.poll_prepare("p1")
            self.assertFalse(reply.prepared)
            self.assertTrue(reply.unsupported)
            self.assertTrue(reply.message)

    def test_not_prepared_without_mmap_marks_unsupported(self):
        manager = self._manager()
        manager.base_hf_config = SimpleNamespace(vocab_size=32000)
        manager.loras = {}
        manager.lora_refs = {}
        manager.load_config = SimpleNamespace(load_format="auto")
        ref = LoRARef(lora_name="a", lora_path="/v2")
        with (
            patch("sglang.srt.lora.lora_manager.LoRAConfig", return_value=SimpleNamespace()),
            patch.object(LoRAManager, "validate_new_adapter"),
            patch("sglang.srt.lora.lora_manager.adapter_files", return_value=None),
        ):
            manager.prepare_lora_adapter(ref, "p1", "/tmp/node.sock")
        reply = manager.poll_prepare("p1")
        self.assertFalse(reply.prepared)
        self.assertTrue(reply.unsupported)
        self.assertIn("not memory-mapped", reply.message)

    def test_another_prepare_is_not_held(self):
        manager = self._manager()
        manager._prepared = _PreparedLoRA(
            "p1", reply=PrepareLoRAAdapterReqOutput(prepared=True)
        )
        reply = manager.poll_prepare("p2")
        self.assertFalse(reply.prepared)
        self.assertIn("not held", reply.message)

    def test_a_running_prepare_is_never_dropped(self):
        manager = self._manager()
        running = _PreparedLoRA("p1")
        manager._prepared = running
        manager.discard_prepared_lora_adapter("p1")
        self.assertIs(manager._prepared, running)
        with self.assertRaises(AssertionError):
            manager.prepare_lora_adapter(
                LoRARef(lora_name="a", lora_path="/v2"), "p2", "/tmp/node.sock"
            )
        running.reply = PrepareLoRAAdapterReqOutput(prepared=True)
        manager.discard_prepared_lora_adapter("p2")
        self.assertIs(manager._prepared, running)
        manager.discard_prepared_lora_adapter("p1")
        self.assertIsNone(manager._prepared)

    def _tracing(self, steps):
        """A manager whose prepare gets the tensor list of a new signature."""
        manager = self._manager()
        manager._slot_placements = {}
        manager._prepared = _PreparedLoRA(
            "p1", config=SimpleNamespace(r=8), placement_key=("key",)
        )
        manager._prepare_client = Mock()
        manager._prepare_client.poll.return_value = {"tensors": [["a", "f", [2, 2]]]}
        manager._trace_slot_placement = lambda config, tensors: steps
        manager._read_prepared = Mock()
        return manager

    def test_a_new_signature_is_traced_one_layer_per_poll(self):
        placement = SimpleNamespace(
            copies=(), regions=(), numel=0, dtype=torch.bfloat16
        )
        manager = self._tracing(iter([None, None, placement]))
        for _ in range(2):
            self.assertIsNone(manager.poll_prepare("p1"))
            manager._read_prepared.assert_not_called()
        manager.poll_prepare("p1")
        manager._read_prepared.assert_called_once_with(manager._prepared, placement)
        self.assertIs(manager._slot_placements[("key",)], placement)
        # The tensor list came once; the later polls only traced.
        manager._prepare_client.poll.assert_called_once()

    def test_an_install_that_does_not_fit_has_no_placement(self):
        def steps():
            yield None
            raise ValueError("LoRA install writes overlap")

        manager = self._tracing(steps())
        manager.poll_prepare("p1")
        manager.poll_prepare("p1")
        manager._read_prepared.assert_called_once_with(manager._prepared, None)
        self.assertIsNone(manager._slot_placements[("key",)])


class _Done:
    @staticmethod
    def query():
        return True


def _without_cuda(cls):
    """Pinning and GPU fences are CUDA calls: the CPU tests stand them in."""
    for name, value in (
        ("_host_register", lambda data: None),
        ("_host_unregister", lambda data: None),
        ("_reads_fence", lambda: _Done),
    ):
        cls = patch(f"sglang.srt.lora.lora_prepare_process.{name}", value)(cls)
    return cls


def _replies(*clients: LoRAPrepareClient) -> list:
    replies = [None] * len(clients)
    deadline = time.monotonic() + 120
    while any(reply is None for reply in replies):
        if time.monotonic() > deadline:
            raise TimeoutError("no reply from the LoRA prepare process")
        for i, client in enumerate(clients):
            if replies[i] is None:
                replies[i] = client.poll()
        time.sleep(0.05)
    return replies


def _regions(gpu, reply, layout, dtype):
    views = gpu.region_views(reply, [numel * dtype.itemsize for _, numel in layout[0]])
    return [view.view(dtype) for view in views]


@_without_cuda
class TestNodePrepareProcess(CustomTestCase):
    def test_gpus_share_alike_regions_and_hold_them_until_released(self):
        bf16 = torch.bfloat16
        a = torch.randn(3, 4, dtype=torch.float32)
        b = torch.randn(2, 3).to(bf16)
        c = torch.randn(4).to(bf16)
        # Both GPUs hold `a` alike (as stored); GPU 0 also holds `b` transposed and
        # scaled, with two unwritten positions, GPU 1 holds `c`.
        layouts = [
            (
                [(0, 12), (12, 8)],
                [
                    (0, 0, (4, 1), 0, (4, 1), (3, 4), False),
                    (1, 0, (1, 3), 12, (2, 1), (3, 2), True),
                ],
            ),
            (
                [(0, 12), (12, 4)],
                [
                    (0, 0, (4, 1), 0, (4, 1), (3, 4), False),
                    (2, 0, (1,), 12, (1,), (4,), False),
                ],
            ),
        ]
        expected = [torch.zeros(20, dtype=bf16), torch.zeros(16, dtype=bf16)]
        for slot in expected:
            slot[:12] = a.reshape(-1).to(bf16)
        expected[0][12:18] = (b.t() * 0.3).reshape(-1)
        expected[1][12:16] = c
        address = node_address(uuid.uuid4().hex[:12])
        with tempfile.TemporaryDirectory() as directory:
            file = os.path.join(directory, "adapter_model.safetensors")
            # A zero-element tensor, as PEFT writes for some modules, is listed too.
            save_file(
                {"a": a, "b": b, "c": c, "z": torch.empty(0, 4, dtype=bf16)}, file
            )
            gpus = [LoRAPrepareClient(address), LoRAPrepareClient(address)]
            try:
                self.assertIsNotNone(gpus[0]._listener)
                self.assertIsNone(gpus[1]._listener)

                def update(prepare_id, trace=False):
                    for gpu in gpus:
                        gpu.list_tensors(prepare_id, [file])
                    listed = _replies(*gpus)
                    tensors = None
                    if trace:
                        for gpu in gpus:
                            gpu.request_tensors(prepare_id)
                        tensors = [reply["tensors"] for reply in _replies(*gpus)]
                    for gpu, layout in zip(gpus, layouts):
                        gpu.read(prepare_id, "layout", layout, bf16, 0.3)
                    read = _replies(*gpus)
                    for gpu, reply, layout, slot in zip(gpus, read, layouts, expected):
                        self.assertNotIn("error", reply)
                        views = _regions(gpu, reply, layout, bf16)
                        self.assertTrue(torch.equal(torch.cat(views), slot))
                    return listed, tensors, read

                listed, tensors, p1 = update("p1", trace=True)
                self.assertEqual(listed[0]["digest"], listed[1]["digest"])
                self.assertEqual(
                    tensors[0],
                    [
                        ["a", file, [3, 4]],
                        ["b", file, [2, 3]],
                        ["c", file, [4]],
                        ["z", file, [0, 4]],
                    ],
                )
                # `a` was built once, at one place in the node buffer.
                self.assertEqual(p1[0]["regions"][0], p1[1]["regions"][0])
                self.assertEqual(p1[0]["segments"], [[0, p1[0]["segments"][0][1]]])

                # A held version keeps its space; the layouts went once.
                _, _, p2 = update("p2")
                self.assertTrue(all("layout" in gpu._layouts_sent for gpu in gpus))
                self.assertNotEqual(p2[0]["regions"], p1[0]["regions"])
                self.assertEqual(p2[0]["segments"], [])

                # Released by both GPUs, p1's space takes the next version.
                for gpu in gpus:
                    gpu.release("p1")
                _, _, p3 = update("p3")

                def places(read):
                    return {tuple(r) for reply in read for r in reply["regions"]}

                self.assertEqual(places(p3), places(p1))

                # The process exits: the owner starts a new one with a new buffer, and
                # the GPUs keep the old segments while they hold versions in them.
                old = p3[0]["buffer"]
                gpus[0]._process.kill()
                gpus[0]._process.wait()
                _, _, p4 = update("p4")
                self.assertNotEqual(p4[0]["buffer"], old)
                for gpu in gpus:
                    self.assertTrue(any(key[0] == old for key in gpu._segments))
                    gpu.release("p2")
                    gpu.release("p3")
                update("p5")
                for gpu in gpus:
                    self.assertFalse(any(key[0] == old for key in gpu._segments))
            finally:
                for gpu in gpus:
                    gpu._disconnect()
                gpus[0]._process.kill()
                gpus[0]._process.wait()
                os.unlink(address)

    def test_a_version_maps_its_files_only_while_a_request_reads_them(self):
        bf16 = torch.bfloat16
        a = torch.randn(3, 4).to(bf16)
        b = torch.randn(4).to(bf16)
        # GPU 0 holds `a`, GPU 1 holds `b`: each builds its own region.
        layouts = [
            ([(0, 12)], [(0, 0, (4, 1), 0, (4, 1), (3, 4), False)]),
            ([(0, 4)], [(1, 0, (1,), 0, (1,), (4,), False)]),
        ]
        address = node_address(uuid.uuid4().hex[:12])
        with tempfile.TemporaryDirectory() as directory:
            file = os.path.realpath(
                os.path.join(directory, "adapter_model.safetensors")
            )
            save_file({"a": a, "b": b}, file)

            def maps_file(pid: int) -> bool:
                with open(f"/proc/{pid}/maps") as maps:
                    return file in maps.read()

            with open(file, "rb") as f:
                own = mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ)
            self.assertTrue(maps_file(os.getpid()))
            own.close()

            gpus = [LoRAPrepareClient(address), LoRAPrepareClient(address)]
            try:
                for gpu in gpus:
                    gpu.list_tensors("p1", [file])
                _replies(*gpus)
                process = gpus[0]._process.pid
                self.assertFalse(maps_file(process))

                # GPU 1 reads once GPU 0's read is done: the files are mapped again.
                for gpu, layout, expected in zip(gpus, layouts, (a.reshape(-1), b)):
                    gpu.read("p1", "layout", layout, bf16, 1.0)
                    (reply,) = _replies(gpu)
                    self.assertNotIn("error", reply)
                    self.assertFalse(maps_file(process))
                    (region,) = _regions(gpu, reply, layout, bf16)
                    self.assertTrue(torch.equal(region, expected))
            finally:
                for gpu in gpus:
                    gpu._disconnect()
                gpus[0]._process.kill()
                gpus[0]._process.wait()
                os.unlink(address)


class TestNodeBuffer(CustomTestCase):
    def test_space_is_first_fit_and_merged_when_freed(self):
        page = mmap.PAGESIZE
        buffer = lora_prepare_process._Buffer()
        with patch.object(lora_prepare_process, "_SEGMENT_MIN", 8 * page):
            first = [buffer.allocate(page) for _ in range(3)]
            self.assertEqual(first, [(0, 0), (0, page), (0, 2 * page)])
            buffer.free(0, 0, page)
            buffer.free(0, page, page)
            self.assertEqual(buffer.allocate(2 * page), (0, 0))
            # Nothing fits: a new segment.
            self.assertEqual(buffer.allocate(6 * page), (1, 0))

    @patch.object(lora_prepare_process, "_SEGMENT_MIN", mmap.PAGESIZE)
    def test_a_client_gone_without_releasing_loses_its_holds(self):
        node = lora_prepare_process._Node()
        gone = subprocess.Popen(["true"])
        gone.wait()
        node.connect("gone", gone.pid)
        version, _ = node.use("p1", create=True)
        version.claim("region", 64)
        node.done(version, holder="gone")
        node.disconnect("gone")
        node.use("p2", create=True)
        self.assertNotIn("p1", node.versions)


@_without_cuda
class TestPrepareTimeout(CustomTestCase):
    def test_a_timed_out_read_gives_up_its_hold(self):
        address = node_address(uuid.uuid4().hex[:12])
        gpu = LoRAPrepareClient(address)
        try:
            with tempfile.TemporaryDirectory() as directory:
                file = os.path.join(directory, "adapter_model.safetensors")
                save_file({"a": torch.ones(4, dtype=torch.bfloat16)}, file)
                gpu.list_tensors("p1", [file])
                _replies(gpu)
                with patch(
                    "sglang.srt.lora.lora_prepare_process._PREPARE_TIMEOUT_S", -1
                ):
                    gpu.read("p1", "l", ([(0, 4)], []), torch.bfloat16, 1.0)
                    result = gpu.poll()
            self.assertIn("TimeoutError", result["error"])
            self.assertIsNone(gpu._connection)
            # The reply, and the hold it may give, are never read here.
            self.assertEqual(gpu._releases, [("p1", None)])
        finally:
            gpu._disconnect()
            gpu._process.kill()
            gpu._process.wait()
            os.unlink(address)

    def test_prepin_serves_reads_without_growing_segments(self):
        address = node_address(uuid.uuid4().hex[:12])
        gpu = LoRAPrepareClient(address)
        try:
            gpu.prepin(64 * 1024)
            initial_segments = dict(gpu._segments)
            self.assertEqual(len(initial_segments), 1)
            with tempfile.TemporaryDirectory() as directory:
                file = os.path.join(directory, "adapter_model.safetensors")
                save_file({"a": torch.ones(4, dtype=torch.bfloat16)}, file)
                gpu.list_tensors("p1", [file])
                _replies(gpu)
                gpu.read(
                    "p1",
                    "l",
                    ([(0, 4)], [(0, 0, (1,), 0, (1,), (4,), False)]),
                    torch.bfloat16,
                    1.0,
                )
                (reply,) = _replies(gpu)
                self.assertEqual(reply["segments"], [])
                self.assertEqual(set(gpu._segments), set(initial_segments))
                views = gpu.region_views(reply, [8])
                self.assertTrue(
                    torch.equal(views[0].view(torch.bfloat16), torch.ones(4, dtype=torch.bfloat16))
                )
        finally:
            gpu._disconnect()
            gpu._process.kill()
            gpu._process.wait()
            os.unlink(address)


class TestListFileTensors(CustomTestCase):
    def test_an_incomplete_file_is_named_as_such(self):
        with tempfile.TemporaryDirectory() as directory:
            file = os.path.join(directory, "adapter_model.safetensors")
            save_file({"a": torch.ones(64, dtype=torch.bfloat16)}, file)
            tensors, _ = list_file_tensors([file])
            self.assertEqual(tensors, [("a", file, (64,))])
            for size in (os.path.getsize(file) - 2, 20, 4):
                with self.subTest(size=size):
                    os.truncate(file, size)
                    with self.assertRaisesRegex(ValueError, "incomplete file"):
                        list_file_tensors([file])

    def test_a_non_float_tensor_is_not_carried(self):
        with tempfile.TemporaryDirectory() as directory:
            file = os.path.join(directory, "adapter_model.safetensors")
            save_file({"a": torch.ones(4, dtype=torch.int32)}, file)
            self.assertIsNone(list_file_tensors([file]))


class TestUpdateRequestsOverIpc(CustomTestCase):
    def test_round_trip(self):
        load = _apply(upsert=True).load
        for obj in (
            _update("retract", weight_version="7"),
            PrepareLoRAAdapterReqInput(load=load, prepare_id="p1"),
            ApplyLoRAAdapterReqInput(load=load, prepare_id="p1"),
            PrepareLoRAAdapterReqOutput(prepared=False, message="m", unsupported=True),
        ):
            with self.subTest(type=type(obj).__name__):
                self.assertEqual(msgpack_decode(msgpack_encode(obj)), obj)

    def test_abort_is_not_a_pause_mode(self):
        with self.assertRaises(msgspec.ValidationError):
            msgpack_decode(msgpack_encode(_update("abort")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
