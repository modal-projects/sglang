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
from sglang.srt.managers.communicator import KeyedFanOutCommunicator  # noqa: E402
from sglang.srt.managers.io_struct import (  # noqa: E402
    ApplyLoRAAdapterReqInput,
    ContinueGenerationReqInput,
    DiscardPreparedLoRAAdapterReqInput,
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
                applying, release = asyncio.Event(), asyncio.Event()

                async def during_apply():
                    applying.set()
                    await release.wait()
                    tm.pending_lora_unloads.pop("x", None)

                tm, _ = _tokenizer(registry, during_apply=during_apply)
                tm.lora_ref_cache["x"] = LoRARef(
                    lora_id="x-id", lora_name="x", lora_path="/v1"
                )
                tm.pending_lora_unloads["x"] = "x-id"

                hot = asyncio.create_task(tm.update_lora_adapter(_update()))
                await applying.wait()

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

    def test_distinct_adapters_prepare_concurrently_while_same_name_serializes(self):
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
        self.assertEqual(events, ["prepare", "prepare", "apply", "apply"])

        registry = _registry_with_a()

        async def same_name_scenario():
            tm, events = _tokenizer(
                registry, during_prepare=lambda: asyncio.sleep(0)
            )
            await asyncio.gather(
                tm.update_lora_adapter(
                    UpdateLoRAAdapterReqInput(lora_name="a", lora_path="/v2")
                ),
                tm.update_lora_adapter(
                    UpdateLoRAAdapterReqInput(lora_name="a", lora_path="/v3")
                ),
            )
            return events

        with _patched_tokenizer_context():
            same_events = asyncio.run(same_name_scenario())
        self.assertEqual(same_events, ["prepare", "apply", "prepare", "apply"])

    def test_concurrent_prepares_are_bounded_by_semaphore(self):
        async def scenario():
            active = 0
            peak = 0
            gate = asyncio.Event()

            async def during_prepare():
                nonlocal active, peak
                active += 1
                peak = max(peak, active)
                if active >= 4:
                    gate.set()
                await gate.wait()
                await asyncio.sleep(0)
                active -= 1

            tm, _ = _tokenizer(LoRARegistry(), during_prepare=during_prepare)
            await asyncio.gather(
                *[
                    tm._load_lora_adapter_on_demand(
                        LoRARef(lora_name=f"a{i}", lora_path=f"/a{i}")
                    )
                    for i in range(6)
                ]
            )
            return peak

        with _patched_tokenizer_context():
            peak = asyncio.run(scenario())
        self.assertEqual(peak, 4)

    def test_validation_and_flush_failure_after_prepare_discards_weights(self):
        registry = _registry_with_a()
        dispatched = []

        async def during_prepare():
            await registry.unregister("a")

        tm, _ = _tokenizer(registry, during_prepare=during_prepare)
        tm._dispatch_to_scheduler = dispatched.append
        with _patched_tokenizer_context():
            result = asyncio.run(tm.update_lora_adapter(_update("in_place")))
        self.assertFalse(result.success)
        self.assertIn("changed while it was being prepared", result.error_message)
        self.assertEqual(len(dispatched), 1)
        self.assertIsInstance(dispatched[0], DiscardPreparedLoRAAdapterReqInput)

        dispatched.clear()
        tm2, _ = _tokenizer(_registry_with_a(), flush_ok=False)
        tm2._dispatch_to_scheduler = dispatched.append
        with _patched_tokenizer_context():
            result2 = asyncio.run(tm2.update_lora_adapter(_update("retract")))
        self.assertFalse(result2.success)
        self.assertEqual(len(dispatched), 1)
        self.assertIsInstance(dispatched[0], DiscardPreparedLoRAAdapterReqInput)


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


def _scheduler(*, pp_size=1, per_dp_group=False, enable_overlap=False):
    scheduler = object.__new__(Scheduler)
    scheduler.pending_lora_prepares = {}
    scheduler.lora_prepare_address = "/tmp/node.sock"
    scheduler.enable_overlap = enable_overlap
    scheduler.schedule_stream = Mock()
    scheduler.forward_stream = Mock()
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
    def test_concurrent_prepares_and_duplicate_rejection(self):
        scheduler, context = _scheduler()
        first, second, dup = _prepare("p1"), _prepare("p2"), _prepare("p1")
        with context:
            self.assertIsNone(scheduler.prepare_lora_adapter(first))
            self.assertIsNone(scheduler.prepare_lora_adapter(second))
            busy = scheduler.prepare_lora_adapter(dup)
            scheduler.tp_worker.poll_lora_prepare.side_effect = [None, None]
            scheduler.check_pending_lora_prepare()
            scheduler.send_control_output.assert_not_called()
            done2 = PrepareLoRAAdapterReqOutput(prepared=True, prepare_id="p2")
            scheduler.tp_worker.poll_lora_prepare.side_effect = [None, done2]
            scheduler.check_pending_lora_prepare()
            self.assertEqual(list(scheduler.pending_lora_prepares), ["p1"])
            done1 = PrepareLoRAAdapterReqOutput(prepared=True, prepare_id="p1")
            scheduler.tp_worker.poll_lora_prepare.side_effect = [done1]
            scheduler.check_pending_lora_prepare()
        self.assertFalse(busy.prepared)
        self.assertEqual(busy.prepare_id, "p1")
        self.assertEqual(scheduler.tp_worker.prepare_lora_adapter.call_count, 2)
        self.assertEqual(
            scheduler.send_control_output.call_args_list,
            [((done2, second), {}), ((done1, first), {})],
        )
        self.assertEqual(scheduler.pending_lora_prepares, {})

    def test_ranks_receiving_control_apart_do_not_prepare(self):
        for kwargs in ({"pp_size": 2}, {"per_dp_group": True}):
            with self.subTest(**kwargs):
                scheduler, context = _scheduler(**kwargs)
                with context:
                    reply = scheduler.prepare_lora_adapter(_prepare())
                self.assertFalse(reply.prepared)
                self.assertTrue(reply.unsupported)
                self.assertIn("/load_lora_adapter", reply.message)
                self.assertEqual(scheduler.pending_lora_prepares, {})
                scheduler.tp_worker.prepare_lora_adapter.assert_not_called()

    def test_the_weight_version_is_recorded_at_a_successful_switch(self):
        for success in (True, False):
            with self.subTest(success=success):
                scheduler, context = _scheduler()
                scheduler.tp_worker.apply_lora_adapter.return_value = LoRAUpdateOutput(
                    success=success
                )
                apply = _apply()
                apply.load.weight_version = "7"
                with context:
                    scheduler.apply_lora_adapter(apply)
                record = scheduler.record_weight_version_change
                if success:
                    record.assert_called_once_with(new_version="7", lora_id="id-a")
                else:
                    record.assert_not_called()

    def test_apply_fences_schedule_stream_on_forward_stream_under_overlap(self):
        scheduler, context = _scheduler(enable_overlap=True)
        scheduler.tp_worker.apply_lora_adapter.return_value = LoRAUpdateOutput(
            success=True
        )
        apply = _apply()
        with context:
            scheduler.apply_lora_adapter(apply)
        scheduler.schedule_stream.wait_stream.assert_called_once_with(
            scheduler.forward_stream
        )
        scheduler.tp_worker.apply_lora_adapter.assert_called_once_with(
            apply, stream_fenced=True
        )

    def test_discard_prepared_forwards_to_tp_worker(self):
        scheduler, _ = _scheduler()
        self.assertIsNone(
            scheduler.discard_prepared_lora_adapter(
                DiscardPreparedLoRAAdapterReqInput(prepare_id="p9")
            )
        )
        scheduler.tp_worker.discard_prepared_lora_adapter.assert_called_once_with("p9")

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
        manager._prepared = {}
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
        manager._prepared = {
            "p1": _PreparedLoRA(
                "p1", reply=PrepareLoRAAdapterReqOutput(prepared=True)
            )
        }
        reply = manager.poll_prepare("p2")
        self.assertFalse(reply.prepared)
        self.assertIn("not held", reply.message)

    def test_a_running_prepare_is_never_dropped_and_distinct_ids_coexist(self):
        manager = self._manager()
        running = _PreparedLoRA("p1")
        manager._prepared = {"p1": running}
        manager.discard_prepared_lora_adapter("p1")
        self.assertIs(manager._prepared["p1"], running)
        with self.assertRaises(AssertionError):
            manager.prepare_lora_adapter(
                LoRARef(lora_name="a", lora_path="/v2"), "p1", "/tmp/node.sock"
            )
        # Distinct prepare_id can be tracked concurrently alongside running p1.
        manager.lora_no_cpu_backup = True
        manager.prepare_lora_adapter(
            LoRARef(lora_name="b", lora_path="/v3"), "p2", "/tmp/node.sock"
        )
        self.assertIn("p2", manager._prepared)
        manager.discard_prepared_lora_adapter("p2")
        self.assertNotIn("p2", manager._prepared)
        running.reply = PrepareLoRAAdapterReqOutput(prepared=True)
        manager.discard_prepared_lora_adapter("p1")
        self.assertEqual(manager._prepared, {})

    def _tracing(self, steps):
        """A manager whose prepare gets the tensor list of a new signature."""
        manager = self._manager()
        manager._slot_placements = {}
        manager._prepared = {
            "p1": _PreparedLoRA(
                "p1", config=SimpleNamespace(r=8), placement_key=("key",)
            )
        }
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
        manager._read_prepared.assert_called_once_with(
            manager._prepared["p1"], placement
        )
        self.assertIs(manager._slot_placements[("key",)], placement)
        # The tensor list came once; the later polls only traced.
        manager._prepare_client.poll.assert_called_once_with("p1")

    def test_an_install_that_does_not_fit_has_no_placement(self):
        def steps():
            yield None
            raise ValueError("LoRA install writes overlap")

        manager = self._tracing(steps())
        manager.poll_prepare("p1")
        manager.poll_prepare("p1")
        manager._read_prepared.assert_called_once_with(manager._prepared["p1"], None)
        self.assertIsNone(manager._slot_placements[("key",)])

    def test_concurrent_cold_prepares_serialize_tracing_and_reuse_same_signature(self):
        placement = SimpleNamespace(
            copies=(), regions=(), numel=0, dtype=torch.bfloat16
        )
        trace_calls = []

        def fake_trace(config, tensors):
            trace_calls.append(config.tag)
            return iter([None, placement])

        manager = self._manager()
        manager._slot_placements = {}
        manager._prepared = {
            "p1": _PreparedLoRA(
                "p1", config=SimpleNamespace(r=8, tag="p1"), placement_key=("shared",)
            ),
            "p2": _PreparedLoRA(
                "p2", config=SimpleNamespace(r=8, tag="p2"), placement_key=("shared",)
            ),
            "p3": _PreparedLoRA(
                "p3", config=SimpleNamespace(r=16, tag="p3"), placement_key=("other",)
            ),
        }
        replies = {
            "p1": {"tensors": [["a", "f", [2, 2]]]},
            "p2": {"tensors": [["a", "f", [2, 2]]]},
            "p3": {"tensors": [["b", "f", [4, 4]]]},
        }
        manager._prepare_client = Mock()
        manager._prepare_client.poll.side_effect = lambda pid: replies.pop(pid, None)
        manager._trace_slot_placement = fake_trace
        manager._read_prepared = Mock()

        # Poll 1: p1 starts tracing; p2 and p3 buffer pending_tensors without tracing.
        self.assertIsNone(manager.poll_prepare("p1"))
        self.assertIsNone(manager.poll_prepare("p2"))
        self.assertIsNone(manager.poll_prepare("p3"))
        self.assertEqual(trace_calls, ["p1"])
        self.assertIsNotNone(manager._prepared["p1"].tracing)
        self.assertIsNone(manager._prepared["p2"].tracing)
        self.assertIsNone(manager._prepared["p3"].tracing)

        # Poll 2: p1 finishes tracing; p2 reuses cached placement without tracing; p3 starts tracing.
        manager.poll_prepare("p1")
        manager.poll_prepare("p2")
        manager.poll_prepare("p3")
        self.assertEqual(trace_calls, ["p1", "p3"])
        self.assertEqual(manager._read_prepared.call_count, 2)

        # Poll 3: p3 finishes tracing.
        manager.poll_prepare("p3")
        self.assertEqual(manager._read_prepared.call_count, 3)

    def test_rewrite_resident_slot_respects_stream_fenced(self):
        manager = self._manager(device="cuda")
        manager.memory_pool = Mock()
        manager.memory_pool.uid_to_buffer_id = {"u1": 0}
        manager.lora_modules = []
        manager.embed_tokens_module = None
        manager.lm_head_module = None
        manager._notify_lora_slots_updated = Mock()
        ref = LoRARef(lora_id="u1", lora_name="a", lora_path="/v2")

        # stream_fenced=True skips torch.cuda.synchronize and waits on pending overlap event.
        pending_event = Mock()
        manager.pending_lora_load_events = {"u1": pending_event}
        fake_stream = Mock()
        with (
            patch("torch.cuda.synchronize") as sync_mock,
            patch("torch.cuda.current_stream", return_value=fake_stream),
        ):
            failure = manager._rewrite_resident_slot(
                ref, Mock(), Mock(), Mock(), stream_fenced=True
            )
        self.assertIsNone(failure)
        sync_mock.assert_not_called()
        fake_stream.wait_event.assert_called_once_with(pending_event)
        self.assertNotIn("u1", manager.pending_lora_load_events)

        # stream_fenced=False preserves torch.cuda.synchronize(self.device).
        with patch("torch.cuda.synchronize") as sync_mock:
            failure = manager._rewrite_resident_slot(
                ref, Mock(), Mock(), Mock(), stream_fenced=False
            )
        self.assertIsNone(failure)
        sync_mock.assert_called_once_with(manager.device)

    def test_prepin_sizes_for_concurrent_versions(self):
        manager = self._manager(device="cuda")
        manager.max_loras_per_batch = 8
        manager.memory_pool = Mock()
        manager.memory_pool.slot_nbytes.return_value = 64 << 20
        client = Mock()
        manager._prepare_client = client
        with patch(
            "sglang.srt.lora.lora_manager._available_host_ram_bytes",
            return_value=100 << 30,
        ):
            manager.prepin_prepare_buffer("/tmp/node.sock", local_ranks=2)
        # (8 resident + 4 concurrent prepares) == 12 versions * 64 MiB * 2 local_ranks = 1536 MiB
        client.prepin.assert_called_once_with(12 * (64 << 20) * 2)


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
                    # Verify zero open FDs to the safetensors file remain in the prepare process.
                    open_targets = []
                    for fd_name in os.listdir(f"/proc/{process}/fd"):
                        try:
                            open_targets.append(
                                os.path.realpath(f"/proc/{process}/fd/{fd_name}")
                            )
                        except OSError:
                            pass
                    self.assertNotIn(file, open_targets)
                    (region,) = _regions(gpu, reply, layout, bf16)
                    self.assertTrue(torch.equal(region, expected))
            finally:
                for gpu in gpus:
                    gpu._disconnect()
                gpus[0]._process.kill()
                gpus[0]._process.wait()
                os.unlink(address)

    def test_concurrent_prepare_ids_pipeline_on_one_client_and_multi_shard_pread(self):
        bf16 = torch.bfloat16
        # > 2 MiB tensor so chunked os.pread exercises multiple chunks across shards.
        big_a = torch.randn(1024, 1200, dtype=bf16)
        small_b = torch.randn(8, 16, dtype=bf16)
        big_c = torch.randn(1024, 1200, dtype=bf16)
        small_d = torch.randn(8, 16, dtype=bf16)
        layout = (
            [(0, big_a.numel()), (big_a.numel(), small_b.numel())],
            [
                (0, 0, (1200, 1), 0, (1200, 1), (1024, 1200), False),
                (1, 0, (16, 1), big_a.numel(), (16, 1), (8, 16), True),
            ],
        )
        address = node_address(uuid.uuid4().hex[:12])
        with tempfile.TemporaryDirectory() as directory:
            s1_a = os.path.join(directory, "adapter1-00001.safetensors")
            s1_b = os.path.join(directory, "adapter1-00002.safetensors")
            s2_a = os.path.join(directory, "adapter2-00001.safetensors")
            s2_b = os.path.join(directory, "adapter2-00002.safetensors")
            save_file({"a": big_a}, s1_a)
            save_file({"b": small_b}, s1_b)
            save_file({"a": big_c}, s2_a)
            save_file({"b": small_d}, s2_b)

            gpu = LoRAPrepareClient(address)
            try:
                # Pipeline list for p1 and p2 concurrently on the same client.
                gpu.list_tensors("p1", [s1_a, s1_b])
                gpu.list_tensors("p2", [s2_a, s2_b])
                deadline = time.monotonic() + 60
                listed = {}
                while len(listed) < 2:
                    self.assertLess(time.monotonic(), deadline)
                    for pid in ("p1", "p2"):
                        if pid not in listed:
                            res = gpu.poll(pid)
                            if res is not None:
                                listed[pid] = res
                    time.sleep(0.01)
                self.assertEqual(listed["p1"]["digest"], listed["p2"]["digest"])

                # Pipeline read for p1 and p2 concurrently (sharing layout_id="shared").
                gpu.read("p1", "shared", layout, bf16, 0.5)
                gpu.read("p2", "shared", layout, bf16, 0.25)
                reads = {}
                while len(reads) < 2:
                    self.assertLess(time.monotonic(), deadline)
                    for pid in ("p2", "p1"):
                        if pid not in reads:
                            res = gpu.poll(pid)
                            if res is not None:
                                reads[pid] = res
                    time.sleep(0.01)

                for pid, t0, t1, scale in (
                    ("p1", big_a, small_b, 0.5),
                    ("p2", big_c, small_d, 0.25),
                ):
                    self.assertNotIn("error", reads[pid])
                    v0, v1 = _regions(gpu, reads[pid], layout, bf16)
                    self.assertTrue(torch.equal(v0, t0.reshape(-1)))
                    self.assertTrue(torch.equal(v1, (t1 * scale).reshape(-1)))

                # Verify zero open FDs to any safetensors shard remain.
                proc_pid = gpu._process.pid
                open_targets = set()
                for fd_name in os.listdir(f"/proc/{proc_pid}/fd"):
                    try:
                        open_targets.add(
                            os.path.realpath(f"/proc/{proc_pid}/fd/{fd_name}")
                        )
                    except OSError:
                        pass
                for shard in (s1_a, s1_b, s2_a, s2_b):
                    self.assertNotIn(os.path.realpath(shard), open_targets)
            finally:
                gpu._disconnect()
                gpu._process.kill()
                gpu._process.wait()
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

    def test_concurrent_prepares_wait_for_shared_segment_pinning(self):
        """A second prepare referencing a newly allocated segment must wait until its pin finishes."""
        import threading

        bf16 = torch.bfloat16
        layout = ([(0, 8)], [(0, 0, (1,), 0, (1,), (8,), False)])
        t1 = torch.arange(8, dtype=bf16)
        t2 = torch.arange(8, 16, dtype=bf16)
        pin_started = threading.Event()
        allow_pin = threading.Event()

        def slow_host_register(_data):
            pin_started.set()
            allow_pin.wait(timeout=10)

        address = node_address(uuid.uuid4().hex[:12])
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "sglang.srt.lora.lora_prepare_process._host_register",
                slow_host_register,
            ),
        ):
            f1 = os.path.join(directory, "v1.safetensors")
            f2 = os.path.join(directory, "v2.safetensors")
            save_file({"a": t1}, f1)
            save_file({"a": t2}, f2)
            gpu = LoRAPrepareClient(address)
            try:
                gpu.list_tensors("p1", [f1])
                gpu.list_tensors("p2", [f2])
                deadline = time.monotonic() + 30
                r1 = r2 = None
                while r1 is None or r2 is None:
                    self.assertLess(time.monotonic(), deadline)
                    if r1 is None:
                        r1 = gpu.poll("p1")
                    if r2 is None:
                        r2 = gpu.poll("p2")
                    time.sleep(0.01)
                gpu.read("p1", "l0", layout, bf16, 1.0)
                gpu.read("p2", "l0", layout, bf16, 1.0)
                # Poll until segment 0 arrives and blocks in slow_host_register.
                deadline = time.monotonic() + 30
                while not pin_started.is_set():
                    self.assertLess(time.monotonic(), deadline)
                    self.assertIsNone(gpu.poll("p1"))
                    self.assertIsNone(gpu.poll("p2"))
                    time.sleep(0.01)
                # Give p2's reply time to arrive while segment 0 is still pinning:
                # neither prepare may become ready until pinning completes.
                for _ in range(10):
                    self.assertIsNone(gpu.poll("p1"))
                    self.assertIsNone(gpu.poll("p2"))
                    time.sleep(0.01)
                allow_pin.set()
                deadline = time.monotonic() + 30
                rp1 = rp2 = None
                while rp1 is None or rp2 is None:
                    self.assertLess(time.monotonic(), deadline)
                    if rp1 is None:
                        rp1 = gpu.poll("p1")
                    if rp2 is None:
                        rp2 = gpu.poll("p2")
                    time.sleep(0.01)
                self.assertTrue(torch.equal(_regions(gpu, rp1, layout, bf16)[0], t1))
                self.assertTrue(torch.equal(_regions(gpu, rp2, layout, bf16)[0], t2))
            finally:
                gpu._disconnect()
                if gpu._process is not None:
                    gpu._process.kill()
                    gpu._process.wait()
                if os.path.exists(address):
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
            DiscardPreparedLoRAAdapterReqInput(prepare_id="p1"),
            ApplyLoRAAdapterReqInput(load=load, prepare_id="p1"),
            PrepareLoRAAdapterReqOutput(
                prepared=False, message="m", unsupported=True, prepare_id="p1"
            ),
        ):
            with self.subTest(type=type(obj).__name__):
                self.assertEqual(msgpack_decode(msgpack_encode(obj)), obj)

    def test_keyed_fanout_communicator_multiplexes_out_of_order(self):
        async def scenario():
            sent = []
            comm = KeyedFanOutCommunicator(
                send=sent.append, fan_out=2, key_fn=lambda o: o.prepare_id
            )
            t1 = asyncio.create_task(comm(_prepare("p1")))
            t2 = asyncio.create_task(comm(_prepare("p2")))
            await asyncio.sleep(0)
            self.assertEqual([o.prepare_id for o in sent], ["p1", "p2"])
            # Deliver p2 replies before p1 finishes.
            comm.handle_recv(PrepareLoRAAdapterReqOutput(prepared=True, prepare_id="p2"))
            comm.handle_recv(PrepareLoRAAdapterReqOutput(prepared=True, prepare_id="p1"))
            comm.handle_recv(PrepareLoRAAdapterReqOutput(prepared=True, prepare_id="p2"))
            r2 = await t2
            self.assertFalse(t1.done())
            comm.handle_recv(PrepareLoRAAdapterReqOutput(prepared=True, prepare_id="p1"))
            r1 = await t1
            return r1, r2

        r1, r2 = asyncio.run(scenario())
        self.assertEqual([r.prepare_id for r in r1], ["p1", "p1"])
        self.assertEqual([r.prepare_id for r in r2], ["p2", "p2"])

    def test_abort_is_not_a_pause_mode(self):
        with self.assertRaises(msgspec.ValidationError):
            msgpack_decode(msgpack_encode(_update("abort")))

    def test_prepare_client_disconnect_fails_decoding_and_pinning_ids(self):
        import json

        from sglang.srt.lora.lora_prepare_process import LoRAPrepareClient

        client = LoRAPrepareClient("unused-addr")
        seg = SimpleNamespace(pinned=SimpleNamespace(is_set=lambda: False))
        client._pinning["p-pin"] = ({"prepare_id": "p-pin"}, [seg], 0.0)
        client._inflight["p-cur"] = ({"op": "read"}, 0.0)
        client._inflight["p-other"] = ({"op": "read"}, 0.0)

        class _BoomConn:
            def poll(self, timeout):
                return True

            def recv_bytes(self):
                return json.dumps(
                    {"prepare_id": "p-cur", "regions": [], "segments": []}
                ).encode()

            def close(self):
                pass

        client._connection = _BoomConn()
        client._socket = SimpleNamespace(close=lambda: None)
        client._receive_segments = lambda reply: (_ for _ in ()).throw(
            EOFError("worker died")
        )

        err_cur = client.poll("p-cur")
        err_pin = client.poll("p-pin")
        err_other = client.poll("p-other")
        self.assertIn("error", err_cur)
        self.assertIn("error", err_pin)
        self.assertIn("error", err_other)

    def test_cancelled_prepare_discards_when_shielded_task_completes(self):
        async def scenario():
            tm, _ = _tokenizer(LoRARegistry())
            gate = asyncio.Event()
            discarded = []
            tm._discard_prepared_lora_adapter = discarded.append

            async def slow_prepare(req):
                await gate.wait()
                return [
                    PrepareLoRAAdapterReqOutput(
                        prepared=True, prepare_id=req.prepare_id
                    )
                ]

            tm.prepare_lora_adapter_communicator = slow_prepare
            with _patched_tokenizer_context():
                task = asyncio.create_task(
                    TokenizerManager._update_lora_adapter(
                        tm,
                        UpdateLoRAAdapterReqInput(
                            lora_name="m1",
                            lora_path="/adapters/m1/v1",
                            pause_mode="in_place",
                            pinned=True,
                        ),
                    )
                )
                await asyncio.sleep(0.02)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                self.assertEqual(discarded, [])
                gate.set()
                await asyncio.sleep(0.02)
                self.assertEqual(len(discarded), 1)

        asyncio.run(scenario())

    def test_explicit_unload_waits_for_concurrent_prepare_and_cannot_be_resurrected(
        self,
    ):
        from sglang.srt.managers.io_struct import LoadLoRAAdapterReqOutput

        async def scenario():
            tm, _ = _tokenizer(LoRARegistry())
            ref = LoRARef(lora_id="m1-id", lora_name="m1", lora_path="/adapters/m1/v1")
            tm.lora_ref_cache["m1"] = ref
            entered_prepare = asyncio.Event()
            release_prepare = asyncio.Event()

            async def slow_prepare(req):
                entered_prepare.set()
                await release_prepare.wait()
                return [
                    PrepareLoRAAdapterReqOutput(
                        prepared=True, prepare_id=req.prepare_id
                    )
                ]

            tm.prepare_lora_adapter_communicator = slow_prepare
            tm._switch_lora_adapter_on_ranks = AsyncMock(
                return_value=[
                    LoadLoRAAdapterReqOutput(
                        success=True, loaded_adapters={"m1": "/adapters/m1/v1"}
                    )
                ]
            )
            tm._unload_lora_adapter_locked = AsyncMock(
                return_value=UnloadLoRAAdapterReqOutput(success=True)
            )
            with _patched_tokenizer_context():
                load_task = asyncio.create_task(
                    TokenizerManager._update_lora_adapter(
                        tm,
                        UpdateLoRAAdapterReqInput(
                            lora_name="m1",
                            lora_path="/adapters/m1/v1",
                            pause_mode="in_place",
                            pinned=True,
                        ),
                    )
                )
                await entered_prepare.wait()
                unload_task = asyncio.create_task(
                    TokenizerManager.unload_lora_adapter(
                        tm, UnloadLoRAAdapterReqInput(lora_name="m1")
                    )
                )
                await asyncio.sleep(0.02)
                # Explicit unload MUST block on per-name lock until prepare+switch completes.
                self.assertFalse(unload_task.done())
                release_prepare.set()
                await load_task
                res = await unload_task
                self.assertTrue(res.success, res.error_message)
                self.assertNotIn("m1", tm.lora_ref_cache)

        asyncio.run(scenario())


if __name__ == "__main__":
    unittest.main(verbosity=2)
