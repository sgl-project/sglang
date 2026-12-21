# SPDX-License-Identifier: Apache-2.0
"""CPU tests for load-time rank agreement, including a pipeline stage subgroup."""

import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, call, patch

import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.weight_cache.coordinator import RankMessage, sync_ranks
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=13, suite="base-a-test-cpu")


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


if __name__ == "__main__":
    unittest.main()
