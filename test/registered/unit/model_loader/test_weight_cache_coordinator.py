# SPDX-License-Identifier: Apache-2.0
"""CPU tests for load-time rank agreement, including a pipeline stage subgroup."""

import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, call, patch

import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.environ import envs, validate_env_values
from sglang.srt.runtime_context import get_context
from sglang.srt.weight_cache import coordinator
from sglang.srt.weight_cache.coordinator import RankMessage, sync_ranks
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


class _GlooGroup:
    """CPU-only subset of GroupCoordinator used by sync_ranks."""

    def __init__(self, cpu_group):
        self.cpu_group = cpu_group
        self.ranks = dist.get_process_group_ranks(cpu_group)
        self.world_size = len(self.ranks)

    def all_gather_object(self, obj):
        objects = [None] * self.world_size
        dist.all_gather_object(objects, obj, group=self.cpu_group)
        return objects


def _check_failure(group, message, *expected):
    try:
        sync_ranks(group=group, message=message)
    except RuntimeError as exc:
        report = str(exc)
    else:
        report = None

    reports = group.all_gather_object(report)
    assert report is not None and all(peer == report for peer in reports), reports
    for fragment in expected:
        assert fragment in report, report
    return report


def _run_rank(rank, init_method):
    timeout = timedelta(seconds=30)
    dist.init_process_group(
        "gloo", init_method=init_method, rank=rank, world_size=3, timeout=timeout
    )
    try:
        # A draft loaded on one PP stage must never wait for global rank zero.
        ranks = [1, 2]
        cpu_group = dist.new_group(ranks=ranks, backend="gloo", timeout=timeout)
        if rank not in ranks:
            return
        group = _GlooGroup(cpu_group)

        messages = [
            RankMessage(agree=b"v1", payload=f"shard-{r}".encode()) for r in ranks
        ]
        assert sync_ranks(group=group, message=messages[ranks.index(rank)]) == messages
        _check_failure(
            group,
            RankMessage(agree=b"v1" if rank == 1 else b"v2"),
            "[rank 1]",
            "v1",
            "[rank 2]",
            "v2",
        )
        report = _check_failure(
            group,
            RankMessage(error="checksum mismatch") if rank == 2 else messages[0],
            "[rank 2] checksum mismatch",
        )
        # An error before agreement does not make the healthy rank inconsistent.
        assert "[rank 1]" not in report, report
        _check_failure(
            group,
            RankMessage(error="disk full" if rank == 1 else "write timeout"),
            "[rank 1] disk full",
            "[rank 2] write timeout",
        )
    finally:
        dist.destroy_process_group()


class TestWeightCacheCoordinator(CustomTestCase):
    def setUp(self):
        timeout_override = envs.SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S.override("")
        timeout_override.__enter__()
        self.addCleanup(timeout_override.__exit__, None, None, None)

    def _run_barrier_sync(self, *, dist_timeout=None, timeout=None, side_effect=None):
        group = Mock(world_size=2, ranks=[0, 1])
        message = RankMessage()
        group.all_gather_object.return_value = [message, message]
        with (
            get_context().override_server_args(dist_timeout=dist_timeout),
            patch.object(dist, "get_backend", return_value="gloo"),
            patch.object(
                dist, "monitored_barrier", side_effect=side_effect
            ) as mock_barrier,
        ):
            sync_ranks(group=group, message=message, timeout=timeout)
            return mock_barrier, group

    def test_subgroup_agrees_or_reports_the_same_global_ranks(self):
        with TemporaryDirectory() as directory:
            init_method = (Path(directory) / "gloo-init").as_uri()
            mp.spawn(_run_rank, args=(init_method,), nprocs=3, join=True)

    def test_local_errors_need_no_collective(self):
        for group, rank in ((None, 0), (Mock(world_size=1, ranks=[7]), 7)):
            with (
                self.subTest(rank=rank),
                self.assertRaisesRegex(
                    RuntimeError, rf"\[rank {rank}\] invalid manifest"
                ),
            ):
                sync_ranks(group=group, message=RankMessage(error="invalid manifest"))

    def test_missing_rank_preserves_gloo_diagnostic_and_skips_gather(self):
        group = Mock(world_size=4)
        error = RuntimeError("Rank 3 failed to pass monitoredBarrier")
        with (
            patch.object(dist, "get_backend", return_value="gloo"),
            patch.object(dist, "monitored_barrier", side_effect=error) as barrier,
            self.assertRaises(RuntimeError) as raised,
        ):
            sync_ranks(group=group, message=RankMessage())

        self.assertIs(raised.exception, error)
        barrier.assert_called_once_with(
            group=group.cpu_group, timeout=timedelta(seconds=480), wait_all_ranks=True
        )
        group.all_gather_object.assert_not_called()

    def test_mooncake_uses_plain_cpu_barrier_before_gather(self):
        group = Mock(world_size=2, ranks=[0, 1])
        message = RankMessage()
        group.all_gather_object.return_value = [message, message]
        with patch.object(dist, "get_backend", return_value="mooncake-cpu"):
            sync_ranks(group=group, message=message)

        self.assertEqual(
            group.method_calls, [call.barrier(), call.all_gather_object(message)]
        )

    def test_default_load_timeout(self):
        self.assertIsNone(envs.SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S.get())
        mock_barrier, group = self._run_barrier_sync()
        mock_barrier.assert_called_once_with(
            group=group.cpu_group,
            timeout=timedelta(seconds=coordinator._LOAD_TIMEOUT_S),
            wait_all_ranks=True,
        )

    def test_env_var_overrides_default_and_dist_timeout(self):
        with envs.SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S.override(3600):
            mock_barrier, _ = self._run_barrier_sync(dist_timeout=1800)
        self.assertEqual(
            mock_barrier.call_args.kwargs["timeout"], timedelta(seconds=3600)
        )

        with envs.SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S.override(120):
            mock_barrier, _ = self._run_barrier_sync(dist_timeout=3600)
        self.assertEqual(
            mock_barrier.call_args.kwargs["timeout"], timedelta(seconds=120)
        )

    def test_dist_timeout_extends_default_when_env_unset(self):
        mock_barrier, _ = self._run_barrier_sync(dist_timeout=3600)
        self.assertEqual(
            mock_barrier.call_args.kwargs["timeout"], timedelta(seconds=3600)
        )

        mock_barrier, _ = self._run_barrier_sync(dist_timeout=120)
        self.assertEqual(
            mock_barrier.call_args.kwargs["timeout"],
            timedelta(seconds=coordinator._LOAD_TIMEOUT_S),
        )

    def test_explicit_timeout_takes_precedence(self):
        with envs.SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S.override(3600):
            mock_barrier, _ = self._run_barrier_sync(
                dist_timeout=1800, timeout=timedelta(seconds=90)
            )
        self.assertEqual(
            mock_barrier.call_args.kwargs["timeout"], timedelta(seconds=90)
        )

    def test_invalid_timeout_env_var_rejected_before_and_during_sync(self):
        for bad_value in (0, -10):
            with (
                self.subTest(value=bad_value),
                envs.SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S.override(bad_value),
            ):
                with self.assertRaisesRegex(
                    ValueError,
                    r"Invalid value for SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S: .*positive integer",
                ):
                    validate_env_values()
                with self.assertRaisesRegex(
                    ValueError,
                    r"Invalid value for SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S: .*positive integer",
                ):
                    self._run_barrier_sync()

    def test_immediate_barrier_failure_omits_timeout_tuning_hint(self):
        error = RuntimeError("Connection closed by peer")
        with (
            envs.SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S.override(2400),
            patch.object(coordinator.time, "monotonic", side_effect=[100.0, 100.2]),
            self.assertLogs(coordinator.logger, level="ERROR") as logs,
            self.assertRaises(RuntimeError) as raised,
        ):
            self._run_barrier_sync(side_effect=error)

        self.assertIs(raised.exception, error)
        output = "\n".join(logs.output)
        self.assertRegex(
            output,
            r"Post-load barrier failed after 0\.2s \(configured timeout: 2400s\)",
        )
        self.assertNotIn("timed out", output.lower())
        self.assertNotIn("SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S", output)

    def test_timeout_error_logs_tuning_hint_and_preserves_error(self):
        cases = (
            (
                "elapsed_deadline",
                RuntimeError("Rank 1 failed to pass monitoredBarrier"),
                [100.0, 2500.1],
            ),
            (
                "timeout_message",
                RuntimeError("Timed out waiting for rank 0"),
                [100.0, 100.1],
            ),
        )
        for name, error, ticks in cases:
            with (
                self.subTest(case=name),
                envs.SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S.override(2400),
                patch.object(coordinator.time, "monotonic", side_effect=ticks),
                self.assertLogs(coordinator.logger, level="ERROR") as logs,
                self.assertRaises(RuntimeError) as raised,
            ):
                self._run_barrier_sync(side_effect=error)

            self.assertIs(raised.exception, error)
            self.assertRegex(
                "\n".join(logs.output),
                r"Post-load barrier failed.*configured timeout: 2400s.*"
                r"SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S.*if the environment variable is unset",
            )


if __name__ == "__main__":
    unittest.main()
