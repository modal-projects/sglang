import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.managers.io_struct import (
    BeginWeightUpdateReqInput,
    EndWeightUpdateReqInput,
    ReleaseMemoryOccupationReqInput,
    ResumeMemoryOccupationReqInput,
    UpdateWeightVersionReqInput,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
    _WeightUpdateSession,
)
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    LocalSerializedTensor,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _ServingStub:
    def __init__(self, weight_version: str):
        self.weight_version = weight_version


class _ContextStub:
    def __init__(self, serving: _ServingStub):
        self.serving = serving

    def override(self, source, **fields):
        self.serving.weight_version = fields["weight_version"]


class TestSchedulerRecordWeightVersionChange(CustomTestCase):
    def _serving(self, version: str) -> _ServingStub:
        serving = _ServingStub(version)
        for name, value in (
            ("get_serving", serving),
            ("get_context", _ContextStub(serving)),
        ):
            patcher = patch(f"sglang.srt.managers.scheduler.{name}", return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        return serving

    def _scheduler(
        self, *, inflight=(), waiting=(), chunked=None, staging=()
    ) -> SimpleNamespace:
        return SimpleNamespace(
            collect_inflight_reqs=lambda: set(inflight),
            waiting_queue=list(waiting),
            chunked_req=chunked,
            hisparse_coordinator=(
                SimpleNamespace(
                    ack_staging_queue=[SimpleNamespace(req=req) for req in staging]
                )
                if staging
                else None
            ),
        )

    def test_every_source_of_live_requests_is_stamped(self):
        """A request missed here keeps attributing its next tokens to the superseded version."""
        self._serving("v1")
        inflight, queued, chunked, staged = (object() for _ in range(4))
        scheduler = self._scheduler(
            inflight=[inflight], waiting=[queued], chunked=chunked, staging=[staged]
        )

        with patch(
            "sglang.srt.managers.scheduler.record_weight_version_events",
            return_value=0,
        ) as recorder:
            Scheduler.record_weight_version_change(scheduler, new_version="v2")

        self.assertEqual(
            set(recorder.call_args.args[0]), {inflight, queued, chunked, staged}
        )

    def test_metadata_only_version_update_is_rejected_during_staging(self):
        serving = self._serving("0")
        scheduler = self._scheduler()
        scheduler.weight_updater = SimpleNamespace(weight_update_staging="cpu")
        scheduler.record_weight_version_change = lambda new_version: (
            Scheduler.record_weight_version_change(scheduler, new_version)
        )

        result = Scheduler.handle_update_weight_version(
            scheduler,
            UpdateWeightVersionReqInput(new_version="1"),
        )

        self.assertFalse(result.success)
        self.assertEqual(serving.weight_version, "0")

    def test_metadata_only_version_update_is_unchanged_without_staging(self):
        serving = self._serving("v1")
        scheduler = self._scheduler()
        scheduler.weight_updater = SimpleNamespace(weight_update_staging=None)
        scheduler.record_weight_version_change = lambda new_version: (
            Scheduler.record_weight_version_change(scheduler, new_version)
        )

        result = Scheduler.handle_update_weight_version(
            scheduler,
            UpdateWeightVersionReqInput(new_version="v2"),
        )

        self.assertTrue(result.success)
        self.assertEqual(serving.weight_version, "v2")


def _runner(result=(True, "ok")):
    runner = Mock()
    for method in (
        "update_weights_from_disk",
        "update_weights_from_tensor",
        "update_weights_from_ipc",
        "load_weights_from_distributed",
    ):
        getattr(runner.weight_updater, method).return_value = result
    runner.weight_updater.end_weight_update.return_value = None
    runner.device = "cpu"
    return runner


def _request(**fields):
    return SimpleNamespace(
        **{
            "weight_version": "v2",
            "flush_cache": True,
            "torch_empty_cache": False,
            "model_path": "m",
            "recapture_cuda_graph": False,
            "load_format": None,
            "selector": "all",
            "names": ["model.layers.0.weight"],
            "dtypes": ["float32"],
            "shapes": [[1]],
            "group_name": "g",
            "serialized_named_tensors": [b""],
            **fields,
        }
    )


class _WeightUpdaterManagerTestBase(CustomTestCase):
    def setUp(self):
        patcher = patch("torch.distributed.barrier")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.recorded = []

    def _build_manager(self, target, draft):
        return SchedulerWeightUpdaterManager(
            tp_cpu_group=None,
            tp_worker=SimpleNamespace(
                model_runner=target,
                weight_update_runners=lambda: [("target", target)],
                deserialize_own_rank=lambda payloads: [],
            ),
            draft_worker=(
                None
                if draft is None
                else SimpleNamespace(weight_update_runners=lambda: [("draft", draft)])
            ),
            memory_saver_adapter=None,
            flush_cache=lambda **kwargs: True,
            is_fully_idle=lambda **kwargs: True,
            scheduler=SimpleNamespace(
                record_weight_version_change=lambda new_version: self.recorded.append(
                    new_version
                )
            ),
        )

    def _manager(self, target, draft=None, *, session=True):
        with get_parallel().override(tp_group=SimpleNamespace(cpu_group=None)):
            manager = self._build_manager(target, draft)
        if session:
            # update_weights_from_* require an open session
            manager._session = _WeightUpdateSession(selector="all")
        return manager


class TestRecordWeightVersionAfterUpdate(_WeightUpdaterManagerTestBase):
    def test_successful_update_records_the_version(self):
        """A refit that reports success advances the scheduler-side version."""
        output = self._manager(_runner()).update_weights_from_disk(_request())

        self.assertTrue(output.success)
        self.assertEqual(self.recorded, ["v2"])

    def test_failed_update_does_not_record_the_version(self):
        """A refit that fails must leave the version alone, or later tokens are mislabelled."""
        output = self._manager(_runner((False, "boom"))).update_weights_from_disk(
            _request()
        )

        self.assertFalse(output.success)
        self.assertEqual(self.recorded, [])

    def test_draft_failure_does_not_record_the_version(self):
        """The target succeeding is not enough: a failed draft refit leaves the engine mixed."""
        manager = self._manager(_runner(), draft=_runner((False, "draft boom")))

        output = manager.update_weights_from_disk(_request())

        self.assertFalse(output.success)
        self.assertEqual(self.recorded, [])

    def test_successful_distributed_update_records_the_version(self):
        """The distributed refit is the path an RL trainer actually drives, so it must record too."""
        output = self._manager(_runner()).update_weights_from_distributed(_request())

        self.assertTrue(output.success)
        self.assertEqual(self.recorded, ["v2"])

    def test_failed_distributed_update_does_not_record_the_version(self):
        """A failed distributed refit leaves the version alone, exactly like the disk path."""
        output = self._manager(
            _runner((False, "boom"))
        ).update_weights_from_distributed(_request())

        self.assertFalse(output.success)
        self.assertEqual(self.recorded, [])

    def test_successful_tensor_update_records_the_version(self):
        """The tensor refit records the version once the load reports success."""
        output = self._manager(_runner()).update_weights_from_tensor(_request())

        self.assertTrue(output.success)
        self.assertEqual(self.recorded, ["v2"])

    def test_successful_ipc_update_records_the_version(self):
        """The checkpoint-engine IPC refit records the version like every other path."""
        output = self._manager(_runner()).update_weights_from_ipc(_request())

        self.assertTrue(output.success)
        self.assertEqual(self.recorded, ["v2"])

    def test_failed_ipc_update_does_not_record_the_version(self):
        """The IPC path branches on success separately from the cache flush, so failure must record nothing."""
        output = self._manager(_runner((False, "boom"))).update_weights_from_ipc(
            _request()
        )

        self.assertFalse(output.success)
        self.assertEqual(self.recorded, [])


class TestWeightUpdateSession(_WeightUpdaterManagerTestBase):
    def test_distributed_update_receives_once_on_target_loads_into_each(self):
        """A draft runner that received its own broadcast would deadlock the update group."""
        target, draft = _runner(), _runner()
        weights = target.weight_updater.receive_weights_from_distributed.return_value
        req = _request()

        output = self._manager(target, draft).update_weights_from_distributed(req)

        self.assertTrue(output.success)
        target.weight_updater.receive_weights_from_distributed.assert_called_once_with(
            names=req.names,
            dtypes=req.dtypes,
            shapes=req.shapes,
            group_name=req.group_name,
            load_format=req.load_format,
        )
        target.weight_updater.load_weights_from_distributed.assert_called_once_with(
            weights
        )
        draft.weight_updater.load_weights_from_distributed.assert_called_once_with(
            weights
        )
        draft.weight_updater.receive_weights_from_distributed.assert_not_called()

    def test_distributed_update_target_only_selector_skips_draft(self):
        """selector="target" must not load into the draft."""
        target, draft = _runner(), _runner()

        output = self._manager(target, draft).update_weights_from_distributed(
            _request(selector="target")
        )

        self.assertTrue(output.success)
        target.weight_updater.load_weights_from_distributed.assert_called_once()
        draft.weight_updater.load_weights_from_distributed.assert_not_called()

    def test_end_runs_post_load_on_both_when_load_was_bypassed(self):
        """A P2P/RDMA session never calls load_weights, so end must run post_load_weights."""
        target, draft = _runner(), _runner()
        manager = self._manager(target, draft)

        output = manager.end_weight_update(EndWeightUpdateReqInput())

        self.assertTrue(output.success)
        for runner in (target, draft):
            runner.weight_updater.end_weight_update.assert_called_once_with(
                run_post_load=True
            )
        self.assertIsNone(manager._session)

    def test_end_skips_post_load_on_both_when_weights_loaded(self):
        """load_weights already ran post_load_weights; running it twice would double-apply."""
        target, draft = _runner(), _runner()
        manager = self._manager(target, draft)
        manager._session = _WeightUpdateSession(selector="all", loaded_weights=True)

        manager.end_weight_update(EndWeightUpdateReqInput())

        for runner in (target, draft):
            runner.weight_updater.end_weight_update.assert_called_once_with(
                run_post_load=False
            )

    def test_session_selector_confines_begin_and_end_to_selected_runners(self):
        """end finalizing a runner begin never restored would repack unrestored weights."""
        target, draft = _runner(), _runner()
        manager = self._manager(target, draft, session=False)

        manager.begin_weight_update(BeginWeightUpdateReqInput(selector="draft"))
        manager.end_weight_update(EndWeightUpdateReqInput())

        target.weight_updater.begin_weight_update.assert_not_called()
        target.weight_updater.end_weight_update.assert_not_called()
        draft.weight_updater.begin_weight_update.assert_called_once_with()
        draft.weight_updater.end_weight_update.assert_called_once()

    def test_begin_rejects_reentry(self):
        """A second begin would leave the first session's runners unfinalized."""
        target = _runner()

        output = self._manager(target).begin_weight_update(BeginWeightUpdateReqInput())

        self.assertFalse(output.success)
        self.assertIn("already open", output.message)
        target.weight_updater.begin_weight_update.assert_not_called()

    def test_end_without_session_is_rejected(self):
        """Finalizing runners begin never restored would repack weights twice."""
        target = _runner()

        output = self._manager(target, session=False).end_weight_update(
            EndWeightUpdateReqInput()
        )

        self.assertFalse(output.success)
        self.assertIn("begin_weight_update", output.message)
        target.weight_updater.end_weight_update.assert_not_called()

    def test_update_without_session_is_rejected_without_loading(self):
        """A caller that skips begin gets an error back instead of crashing the scheduler."""
        target = _runner()

        output = self._manager(target, session=False).update_weights_from_distributed(
            _request()
        )

        self.assertFalse(output.success)
        self.assertIn("begin_weight_update", output.message)
        target.weight_updater.receive_weights_from_distributed.assert_not_called()

    def test_end_reports_an_incomplete_update_and_closes_the_session(self):
        """A fused param whose other half never arrived keeps old values; the caller must hear it."""
        target, draft = _runner(), _runner()
        draft.weight_updater.end_weight_update.return_value = "only one half"
        manager = self._manager(target, draft)

        output = manager.end_weight_update(EndWeightUpdateReqInput())

        self.assertFalse(output.success)
        self.assertEqual(output.message, "draft: only one half")
        target.weight_updater.end_weight_update.assert_called_once()
        self.assertIsNone(manager._session)

    def test_end_reports_other_ranks_incomplete_update_once(self):
        """Only rank 0 replies: halves left unpaired on ranks 1 and 2 fail its reply, named once."""
        manager = self._manager(_runner())

        with patch.object(
            SchedulerWeightUpdaterManager,
            "_all_gather",
            return_value=[None, "target: only one half", "target: only one half"],
        ):
            output = manager.end_weight_update(EndWeightUpdateReqInput())

        self.assertFalse(output.success)
        self.assertEqual(output.message, "target: only one half")
        self.assertIsNone(manager._session)


class TestRepeatedMemoryOccupationRequests(_WeightUpdaterManagerTestBase):
    def test_a_failed_release_retries_only_unreleased_tags(self):
        """A tag released before a later tag failed is not released again on retry."""
        manager = self._manager(Mock(), session=False)
        manager.scheduler = None
        manager.memory_saver_adapter = Mock()
        manager.memory_saver_adapter.pause.side_effect = [None, RuntimeError, None]
        manager.flush_cache = Mock()
        request = ReleaseMemoryOccupationReqInput(tags=["kv_cache", "cuda_graph"])

        with patch("torch.get_device_module"):
            with self.assertRaises(RuntimeError):
                manager.release_memory_occupation(request)
            manager.release_memory_occupation(request)
            # A third call with all tags already released is a no-op.
            manager.release_memory_occupation(request)

        self.assertEqual(
            [c.args[0] for c in manager.memory_saver_adapter.pause.call_args_list],
            ["kv_cache", "cuda_graph", "cuda_graph"],
        )
        self.assertEqual(manager.offload_tags, {"kv_cache", "cuda_graph"})

    def test_a_failed_resume_retries_only_released_tags(self):
        """A tag resumed before a later tag failed is not resumed again on retry."""
        manager = self._manager(Mock(), session=False)
        manager.scheduler = None
        manager.memory_saver_adapter = Mock()
        manager.memory_saver_adapter.resume.side_effect = [None, RuntimeError, None]
        manager.offload_tags.update({"kv_cache", "cuda_graph"})
        request = ResumeMemoryOccupationReqInput(tags=["kv_cache", "cuda_graph"])

        with self.assertRaises(RuntimeError):
            manager.resume_memory_occupation(request)
        manager.resume_memory_occupation(request)
        # Repeating resume once tags are already resumed does not raise KeyError.
        manager.resume_memory_occupation(request)

        self.assertEqual(
            [c.args[0] for c in manager.memory_saver_adapter.resume.call_args_list],
            ["cuda_graph", "kv_cache", "kv_cache"],
        )
        self.assertEqual(manager.offload_tags, set())


class TestUnwrapLocalSerializedTensorsOnce(_WeightUpdaterManagerTestBase):
    def test_unwraps_serialized_tensor_once_across_target_and_draft(self):
        """CUDA-IPC handles must be rebuilt once, not once per runner."""
        target, draft = _runner(), _runner()
        tensor = torch.tensor([1.0, 2.0])
        serialized = LocalSerializedTensor(values=[b"rank0"])
        manager = self._manager(target, draft)
        manager.tp_worker.deserialize_own_rank = lambda payloads: [("w", serialized)]

        with (
            patch.object(LocalSerializedTensor, "get", return_value=tensor) as get_mock,
            patch(
                "sglang.srt.model_executor.model_runner_components.weight_updater."
                "monkey_patch_torch_reductions"
            ),
            patch(
                "torch.get_device_module",
                return_value=SimpleNamespace(
                    current_device=lambda: torch.device("cpu")
                ),
            ),
            get_parallel().override(tp_rank=0, tp_size=1),
        ):
            output = manager.update_weights_from_tensor(_request())

        self.assertTrue(output.success)
        get_mock.assert_called_once_with(0)
        for runner in (target, draft):
            named = runner.weight_updater.update_weights_from_tensor.call_args.kwargs[
                "named_tensors"
            ]
            self.assertEqual(len(named), 1)
            self.assertEqual(named[0][0], "w")
            self.assertIsInstance(named[0][1], torch.Tensor)

    def test_gemma_load_weights_does_not_mutate_shared_norm_tensor(self):
        """Sharing an unwrapped tensor across target and draft runners requires out-of-place norm + 1."""
        from sglang.srt.models.gemma import GemmaForCausalLM

        model = GemmaForCausalLM.__new__(GemmaForCausalLM)
        param = torch.nn.Parameter(torch.zeros(4), requires_grad=False)
        model.named_parameters = lambda: iter([("model.norm.weight", param)])
        shared = torch.tensor([1.0, 2.0, 3.0, 4.0])

        model.load_weights([("model.norm.weight", shared)])

        torch.testing.assert_close(shared, torch.tensor([1.0, 2.0, 3.0, 4.0]))
        torch.testing.assert_close(param.data, torch.tensor([2.0, 3.0, 4.0, 5.0]))


if __name__ == "__main__":
    unittest.main()
