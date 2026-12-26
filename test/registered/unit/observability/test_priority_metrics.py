"""Pure-CPU unit tests for priority metrics decoupling and gauge eviction."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import argparse
import os
import random
import tempfile
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, Summary

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import decode_retraction_order
from sglang.srt.managers.schedule_policies.planner import SchedulePlanner
from sglang.srt.managers.scheduler_components.metrics_reporter import (
    PrefillStats,
    SchedulerMetricsReporter,
)
from sglang.srt.managers.scheduler_components.request_list import ListKind
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.observability.metrics_collector import (
    QueueCount,
    SchedulerMetricsCollector,
    SchedulerStats,
    TokenizerMetricsCollector,
    priority_metrics_enabled,
    tokenizer_metric_labels,
)
from sglang.srt.runtime_context import (
    get_context,
    get_parallel,
    publish,
    reset_context,
)
from sglang.srt.rust_server.config import _build_metrics_config
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.test.test_utils import CustomTestCase


def _make_isolated_collector_classes(registry: CollectorRegistry):
    """Bind prometheus_client metric constructors to a private registry."""

    def _wrap(cls):
        def _factory(*args, **kwargs):
            kwargs["registry"] = registry
            return cls(*args, **kwargs)

        return _factory

    return _wrap(Counter), _wrap(Gauge), _wrap(Histogram), _wrap(Summary)


def _make_scheduler_collector(
    server_args: ServerArgs,
    registry: CollectorRegistry,
    *,
    enable_priority_scheduling: bool = True,
) -> SchedulerMetricsCollector:
    c_cls, g_cls, h_cls, s_cls = _make_isolated_collector_classes(registry)

    class _IsolatedSchedulerCollector(SchedulerMetricsCollector):
        _counter_cls = staticmethod(c_cls)
        _gauge_cls = staticmethod(g_cls)
        _histogram_cls = staticmethod(h_cls)
        _summary_cls = staticmethod(s_cls)

    with (
        get_parallel().override(
            tp_rank=0,
            pp_rank=0,
            moe_ep_rank=0,
            attn_tp_rank=0,
            attn_cp_rank=0,
            dp_rank=None,
        ),
        patch("prometheus_client.Gauge", g_cls),
    ):
        ctx = _IsolatedSchedulerCollector.init_new(
            server_args=server_args,
            enable_priority_scheduling=enable_priority_scheduling,
            enable_lora=False,
            enable_hierarchical_cache=False,
        )
    assert ctx.collector is not None
    return ctx.collector


def _make_tokenizer_collector(
    server_args: ServerArgs,
    registry: CollectorRegistry,
) -> TokenizerMetricsCollector:
    c_cls, g_cls, h_cls, _ = _make_isolated_collector_classes(registry)

    class _IsolatedTokenizerCollector(TokenizerMetricsCollector):
        _counter_cls = staticmethod(c_cls)
        _gauge_cls = staticmethod(g_cls)
        _histogram_cls = staticmethod(h_cls)

    return _IsolatedTokenizerCollector(
        server_args=server_args,
        labels=tokenizer_metric_labels(),
    )


class _BoundRecordingMetric:
    def __init__(self, metric, labels):
        self.metric = metric
        self.labels = labels

    def inc(self, value=1):
        self.metric.increments.append((dict(self.labels), value))

    def observe(self, value):
        self.metric.observations.append((dict(self.labels), value))

    def set(self, value):
        self.metric.sets.append((dict(self.labels), value))


class _RecordingMetric:
    def __init__(self, *args, name=None, labelnames=(), **kwargs):
        self.name = name if name is not None else args[0]
        self.labelnames = tuple(labelnames)
        self.increments = []
        self.observations = []
        self.sets = []

    def labels(self, *values, **labels):
        if values:
            labels = dict(zip(self.labelnames, values, strict=True))
        return _BoundRecordingMetric(self, labels)


class _RecordingSchedulerCollector(SchedulerMetricsCollector):
    _counter_cls = _RecordingMetric
    _gauge_cls = _RecordingMetric
    _histogram_cls = _RecordingMetric
    _summary_cls = _RecordingMetric


class TestDisablePriorityMetricsWiring(CustomTestCase):
    """CLI parsing and wiring across scheduler, tokenizer, and Rust config."""

    def tearDown(self):
        reset_context()

    def test_cli_flag_default_and_enabled(self):
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)

        default_args = ServerArgs.from_cli_args(
            parser.parse_args(["--model-path", "dummy", "--enable-priority-scheduling"])
        )
        self.assertTrue(default_args.enable_priority_scheduling)
        self.assertFalse(default_args.disable_priority_metrics)

        disabled_args = ServerArgs.from_cli_args(
            parser.parse_args(
                [
                    "--model-path",
                    "dummy",
                    "--enable-priority-scheduling",
                    "--disable-priority-metrics",
                ]
            )
        )
        self.assertTrue(disabled_args.enable_priority_scheduling)
        self.assertTrue(disabled_args.disable_priority_metrics)

    def test_labels_and_rust_metrics_config(self):
        ext = SimpleNamespace(MetricsConfig=lambda **kwargs: SimpleNamespace(**kwargs))

        with tempfile.TemporaryDirectory() as mp_dir:
            with patch.dict(os.environ, {"PROMETHEUS_MULTIPROC_DIR": mp_dir}):
                # Priority metrics enabled by default with priority scheduling
                args_enabled = ServerArgs(
                    model_path="dummy",
                    enable_metrics=True,
                    enable_priority_scheduling=True,
                    disable_priority_metrics=False,
                )
                publish(args_enabled, role="test")
                self.assertTrue(priority_metrics_enabled())
                self.assertIn("priority", tokenizer_metric_labels())
                rust_cfg_enabled = _build_metrics_config(ext)
                self.assertTrue(rust_cfg_enabled.priority_label)
                self.assertIn("priority", rust_cfg_enabled.labels)

                collector_enabled = _make_scheduler_collector(
                    args_enabled, CollectorRegistry()
                )
                self.assertIn("priority", collector_enabled.labels)
                reset_context()

                # Priority metrics disabled via --disable-priority-metrics
                args_disabled = ServerArgs(
                    model_path="dummy",
                    enable_metrics=True,
                    enable_priority_scheduling=True,
                    disable_priority_metrics=True,
                )
                publish(args_disabled, role="test")
                self.assertFalse(priority_metrics_enabled())
                self.assertNotIn("priority", tokenizer_metric_labels())
                rust_cfg_disabled = _build_metrics_config(ext)
                self.assertFalse(rust_cfg_disabled.priority_label)
                self.assertNotIn("priority", rust_cfg_disabled.labels)

                collector_disabled = _make_scheduler_collector(
                    args_disabled, CollectorRegistry()
                )
                self.assertNotIn("priority", collector_disabled.labels)


class TestHighCardinalityPriorityMetricsDisabled(CustomTestCase):
    """Verify zero priority label explosion across 0 .. -5000 priorities."""

    def tearDown(self):
        reset_context()

    def test_scheduler_and_reporter_zero_priority_cardinality(self):
        args = ServerArgs(
            model_path="dummy",
            enable_metrics=True,
            enable_priority_scheduling=True,
            disable_priority_metrics=True,
        )
        publish(args, role="test")

        registry = CollectorRegistry()
        collector = _make_scheduler_collector(args, registry)
        self.assertNotIn("priority", collector.labels)

        # Build a lightweight mock scheduler wired like Scheduler.__init__
        scheduler = SimpleNamespace(
            enable_priority_scheduling=True,
            enable_priority_metrics=False,
            disaggregation_mode=DisaggregationMode.NULL,
            waiting_queue=[],
            grammar_queue=[],
            running_batch=SimpleNamespace(reqs=[]),
        )
        scheduler.request_lists = lambda: {
            kind: (
                scheduler.waiting_queue
                if kind == ListKind.WAITING
                else scheduler.grammar_queue if kind == ListKind.GRAMMAR else []
            )
            for kind in ListKind
        }
        reporter = SchedulerMetricsReporter.__new__(SchedulerMetricsReporter)
        reporter.scheduler = scheduler
        reporter.stats = SchedulerStats()
        self.assertFalse(reporter._priority_metrics_enabled)

        # Stream 5,001 unique priorities (0 .. -5000) in batches through
        # PrefillStats, reporter queue stats, and collector gauge logging.
        batch_size = 50
        priorities = list(range(0, -5001, -1))
        for start in range(0, len(priorities), batch_size):
            chunk = priorities[start : start + batch_size]
            running_reqs = [SimpleNamespace(priority=p) for p in chunk[:20]]
            waiting_reqs = [SimpleNamespace(priority=p) for p in chunk[20:]]

            adder = SimpleNamespace(
                log_input_tokens=10,
                log_replay_tokens=0,
                log_hit_tokens=0,
                reprocessed_log_input_tokens=0,
                reprocessed_log_hit_tokens=0,
                log_device_hit_tokens=0,
                log_host_hit_tokens=0,
                log_storage_hit_tokens=0,
                new_token_ratio=0.0,
                can_run_list=running_reqs,
            )
            prefill_stats = PrefillStats.from_adder(
                adder,
                running_reqs,
                scheduler.enable_priority_metrics,
            )
            self.assertIsNone(prefill_stats.num_running_reqs.by_priority)
            self.assertEqual(prefill_stats.num_running_reqs.total, len(running_reqs))

            scheduler.waiting_queue = waiting_reqs
            reporter._update_queue_stats(reporter._priority_metrics_enabled)
            self.assertIsNone(reporter.stats.num_queue_reqs.by_priority)
            self.assertEqual(reporter.stats.num_queue_reqs.total, len(waiting_reqs))

            collector._log_gauge_queue_count(
                collector.num_running_reqs, prefill_stats.num_running_reqs
            )
            collector._log_gauge_queue_count(
                collector.num_queue_reqs, reporter.stats.num_queue_reqs
            )

        # Defensive check: even if a caller passes by_priority explicitly,
        # no priority series are created when priority labels are disabled.
        collector._log_gauge_queue_count(
            collector.num_running_reqs,
            QueueCount(total=3, by_priority={-1: 1, -2: 2}),
        )
        self.assertEqual(collector._active_priorities, {})

        # Verify each queue gauge has exactly 1 series (the total) and no priority label.
        for metric_name, expected_val in (
            ("sglang:num_running_reqs", 3.0),
            ("sglang:num_queue_reqs", 0.0),
        ):
            samples = [
                s
                for family in registry.collect()
                if family.name == metric_name
                for s in family.samples
            ]
            self.assertEqual(len(samples), 1)
            self.assertNotIn("priority", samples[0].labels)
            self.assertEqual(samples[0].value, expected_val)

    def test_tokenizer_manager_collect_metrics_zero_priority_cardinality(self):
        args = ServerArgs(
            model_path="dummy",
            enable_metrics=True,
            enable_priority_scheduling=True,
            disable_priority_metrics=True,
        )
        publish(args, role="test")

        registry = CollectorRegistry()
        collector = _make_tokenizer_collector(args, registry)
        self.assertNotIn("priority", collector.labels)

        tm = TokenizerManager.__new__(TokenizerManager)
        tm.enable_priority_scheduling = True
        tm.enable_priority_metrics = False
        tm.disaggregation_mode = DisaggregationMode.NULL
        tm.metrics_collector = collector
        tm.enable_metrics = True

        # Observe 5,001 requests with distinct priorities 0 .. -5000 (first token -> TTFT,
        # then completion -> ITL + E2E + token counters).
        num_reqs = 5001
        for p in range(0, -num_reqs, -1):
            time_stats = SimpleNamespace(
                since_prefill_received=0.001,
                get_first_token_latency=lambda: 0.01,
                get_interval=lambda: 0.005,
                set_last_time=lambda: None,
                get_time_per_output_token=lambda n: 0.005,
                get_e2e_latency=lambda: 0.02,
            )
            state = SimpleNamespace(
                obj=SimpleNamespace(
                    priority=p,
                    stream=False,
                    custom_labels=None,
                    sampling_params={},
                ),
                ttft_observed=False,
                last_completion_tokens=0,
                time_stats=time_stats,
                created_time=0.0,
                finished=False,
            )
            first_recv = SimpleNamespace(
                completion_tokens=[1],
                finished_reasons=[None],
                spec_verify_ct=[0],
            )
            request_stats = SimpleNamespace(
                prompt_tokens=16,
                cached_tokens=0,
                cached_tokens_details=None,
            )
            tm.collect_metrics(state, first_recv, 0, request_stats)

            state.finished = True
            final_recv = SimpleNamespace(
                completion_tokens=[2],
                finished_reasons=[{"type": "stop"}],
                spec_verify_ct=[0],
            )
            tm.collect_metrics(state, final_recv, 0, request_stats)

        # Verify TTFT, ITL, and E2E histograms have exactly 1 labelset, no "priority" label,
        # and count == 5001.
        for metric_base in (
            "sglang:time_to_first_token_seconds",
            "sglang:inter_token_latency_seconds",
            "sglang:e2e_request_latency_seconds",
        ):
            count_samples = [
                s
                for family in registry.collect()
                if family.name == metric_base
                for s in family.samples
                if s.name == f"{metric_base}_count"
            ]
            self.assertEqual(len(count_samples), 1)
            self.assertNotIn("priority", count_samples[0].labels)
            self.assertEqual(count_samples[0].value, float(num_reqs))


class TestPriorityGaugeEviction(CustomTestCase):
    """Verify _log_gauge_queue_count evicts zeroed priorities when enabled."""

    def tearDown(self):
        reset_context()

    def test_zeroed_priorities_reset_once_and_evicted(self):
        args = ServerArgs(
            model_path="dummy",
            enable_metrics=True,
            enable_priority_scheduling=True,
            disable_priority_metrics=False,
        )
        publish(args, role="test")

        with (
            get_parallel().override(
                tp_rank=0,
                pp_rank=0,
                moe_ep_rank=0,
                attn_tp_rank=0,
                attn_cp_rank=0,
                dp_rank=None,
            ),
            patch("prometheus_client.Gauge", _RecordingMetric),
        ):
            ctx = _RecordingSchedulerCollector.init_new(
                server_args=args,
                enable_priority_scheduling=True,
                enable_lora=False,
                enable_hierarchical_cache=False,
            )
        collector = ctx.collector
        assert collector is not None
        self.assertIn("priority", collector.labels)

        running_gauge = collector.num_running_reqs
        queue_gauge = collector.num_queue_reqs

        # Stream 5,001 unique priorities in non-overlapping windows of 10.
        window = 10
        for start in range(0, 5000, window):
            by_prio = {-p: 1 for p in range(start, start + window)}
            collector._log_gauge_queue_count(
                running_gauge, QueueCount(total=window, by_priority=by_prio)
            )
            self.assertEqual(len(collector._active_priorities[running_gauge]), window)

        # Per-gauge isolation: queue_gauge never saw those priorities.
        self.assertNotIn(queue_gauge, collector._active_priorities)

        # Drain running_gauge to empty: previous window is zeroed ONCE and evicted.
        running_gauge.sets.clear()
        collector._log_gauge_queue_count(
            running_gauge, QueueCount(total=0, by_priority={})
        )
        # 1 total set + 10 zero resets for the just-drained window (NOT 5,000!).
        self.assertEqual(len(running_gauge.sets), 1 + window)
        zeroed = {
            labels["priority"]: val
            for labels, val in running_gauge.sets
            if labels["priority"] != ""
        }
        self.assertEqual(
            zeroed, {str(-p): 0 for p in range(5000 - window, 5000)}
        )
        self.assertNotIn(running_gauge, collector._active_priorities)

        # Subsequent idle tick writes ONLY the total (O(1), not O(5000)).
        running_gauge.sets.clear()
        collector._log_gauge_queue_count(
            running_gauge, QueueCount(total=0, by_priority={})
        )
        self.assertEqual(len(running_gauge.sets), 1)
        self.assertEqual(running_gauge.sets[0][0]["priority"], "")
        self.assertEqual(running_gauge.sets[0][1], 0)


class TestPrioritySchedulingAndRetractionWithMetricsDisabled(CustomTestCase):
    """Priority scheduling and retraction work normally with --disable-priority-metrics."""

    def tearDown(self):
        reset_context()

    def test_schedule_planner_orders_high_cardinality_priorities(self):
        rng = random.Random(42)
        priorities = list(range(0, -5001, -25))  # 201 distinct priorities spanning 0 .. -5000
        rng.shuffle(priorities)

        for low_first in (False, True):
            with self.subTest(low_first=low_first):
                args = ServerArgs(
                    model_path="dummy",
                    enable_metrics=True,
                    enable_priority_scheduling=True,
                    disable_priority_metrics=True,
                    schedule_low_priority_values_first=low_first,
                )
                publish(args, role="test")
                try:
                    planner = SchedulePlanner(
                        policy="fcfs",
                        tree_cache=RadixCache.create_simulated(),
                        enable_hierarchical_cache=False,
                        enable_priority_scheduling=args.enable_priority_scheduling,
                        schedule_low_priority_values_first=args.schedule_low_priority_values_first,
                    )
                    queue = []
                    for idx, prio in enumerate(priorities):
                        req = Req(
                            f"req-{idx}",
                            "",
                            array("q", [1, 2, 3]),
                            SamplingParams(max_new_tokens=8),
                            priority=prio,
                        )
                        req.time_stats.wait_queue_entry_time = float(idx)
                        queue.append(req)

                    ordered = planner.calc_priority(list(queue))
                    ordered_priorities = [r.priority for r in ordered]
                    self.assertEqual(
                        ordered_priorities,
                        sorted(priorities, reverse=not low_first),
                    )
                finally:
                    reset_context()

    def test_priority_retraction_order_unchanged_when_metrics_disabled(self):
        reqs = [
            SimpleNamespace(output_ids=[0] * 4, origin_input_ids=[0] * 8, priority=-5000),
            SimpleNamespace(output_ids=[0] * 4, origin_input_ids=[0] * 8, priority=0),
            SimpleNamespace(output_ids=[0] * 4, origin_input_ids=[0] * 8, priority=-2500),
            SimpleNamespace(output_ids=[0] * 4, origin_input_ids=[0] * 8, priority=-1),
        ]

        # High priority value = more important (default): lowest priority (-5000) is last (retracted first).
        args_high_first = ServerArgs(
            model_path="dummy",
            enable_metrics=True,
            enable_priority_scheduling=True,
            disable_priority_metrics=True,
            retraction_policy="priority",
            schedule_low_priority_values_first=False,
        )
        publish(args_high_first, role="test")
        try:
            # Expected most->least important: 0 (idx 1), -1 (idx 3), -2500 (idx 2), -5000 (idx 0)
            self.assertEqual(decode_retraction_order(reqs), [1, 3, 2, 0])
        finally:
            reset_context()

        # Low priority value = more important: highest value (0) is last (retracted first).
        args_low_first = ServerArgs(
            model_path="dummy",
            enable_metrics=True,
            enable_priority_scheduling=True,
            disable_priority_metrics=True,
            retraction_policy="priority",
            schedule_low_priority_values_first=True,
        )
        publish(args_low_first, role="test")
        try:
            # Expected most->least important: -5000 (idx 0), -2500 (idx 2), -1 (idx 3), 0 (idx 1)
            self.assertEqual(decode_retraction_order(reqs), [0, 2, 3, 1])
        finally:
            reset_context()


if __name__ == "__main__":
    unittest.main()
