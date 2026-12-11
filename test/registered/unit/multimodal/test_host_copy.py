"""Unit tests for staged device-to-host copies of multimodal features."""

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")

import os
import shutil
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import torch

from sglang.srt.multimodal.transport import host_copy
from sglang.srt.multimodal.transport.host_copy import copy_to_host
from sglang.test.test_utils import CustomTestCase


class _ThreadStartFails:
    """Queues the job, then fails to start its worker, as ThreadPoolExecutor.submit can."""

    def __init__(self):
        self.queued = []

    def submit(self, fn, *args):
        self.queued.append((fn, args))
        raise RuntimeError("can't start new thread")

    def shutdown(self, wait=True, *, cancel_futures=False):
        pass


_nvidia_only = unittest.skipUnless(
    torch.version.cuda is not None, "staging runs on NVIDIA builds only"
)


@unittest.skipUnless(torch.cuda.is_available(), "requires a GPU")
class TestCopyToHost(CustomTestCase):
    def setUp(self):
        # Three copy threads split a 1 KiB chunk at offsets that are not aligned.
        for patcher in (
            patch.object(host_copy, "_STAGING_BYTES", 1024),
            patch.object(host_copy, "_available_cpus", return_value=3),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self._reset()
        self.addCleanup(self._reset)

    @staticmethod
    def _reset():
        host_copy._staging.buffer = None
        host_copy._staging.retry_at = 0.0
        host_copy._reset_copy_workers()

    @staticmethod
    def _pageable_staging():
        # The staging path, even on hosts where pinned memory is unavailable.
        staging = torch.empty(host_copy._STAGING_BYTES, dtype=torch.uint8)
        return patch.object(host_copy, "_pinned_staging", return_value=staging)

    def _assert_same_bytes(self, out: torch.Tensor, expected: torch.Tensor):
        self.assertEqual(out.device.type, "cpu")
        self.assertEqual((out.shape, out.dtype), (expected.shape, expected.dtype))
        self.assertTrue(
            torch.equal(
                out.contiguous().view(torch.uint8),
                expected.contiguous().view(torch.uint8),
            )
        )

    @_nvidia_only
    def test_matches_cpu_across_staging_chunks(self):
        """Every byte must land once, at its offset, for any chunk and slice alignment."""
        cases = {
            "one byte past a chunk": torch.arange(1025, dtype=torch.uint8),
            "partial last chunk": torch.randn(5, 256).to(torch.bfloat16),
            "non-contiguous": torch.randn(64, 16).t(),
        }
        for name, value in cases.items():
            with self.subTest(name):
                gpu = value.cuda()
                self._assert_same_bytes(copy_to_host(gpu), gpu.cpu())

    @_nvidia_only
    def test_chunks_land_at_their_rows_of_one_host_buffer(self):
        """A video's chunks are copied into consecutive row slices of one host
        buffer, at offsets that do not align with the staging chunk."""
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                rows = torch.randn(37, 24).to(dtype).cuda()
                out = torch.empty(rows.shape, dtype=dtype)
                for start, end in ((0, 5), (5, 18), (18, 37)):
                    copy_to_host(rows[start:end], out=out[start:end])
                self._assert_same_bytes(out, rows.cpu())

    def test_out_must_be_a_contiguous_host_tensor_shaped_like_the_source(self):
        source = torch.zeros(4, 6, device="cuda")
        for name, out in {
            "on the GPU": torch.zeros(4, 6, device="cuda"),
            "non-contiguous": torch.zeros(6, 4).t(),
            "another shape": torch.zeros(4, 5),
            "another dtype": torch.zeros(4, 6, dtype=torch.float16),
        }.items():
            with self.subTest(name), self.assertRaises(ValueError):
                copy_to_host(source, out=out)

    @_nvidia_only
    def test_worker_start_failure_copies_inline_and_never_writes_later(self):
        """A worker that cannot start must not fail the copy or leave a job that writes later."""
        pool = _ThreadStartFails()
        first = (torch.arange(3000) % 251).to(torch.uint8).cuda()
        second = first.flip(0)
        with (
            patch.object(host_copy, "ThreadPoolExecutor", return_value=pool),
            self._pageable_staging(),
        ):
            first_out = copy_to_host(first)
            # The next copy refills the staging buffer the stranded jobs point at.
            second_out = copy_to_host(second)
        self.assertGreater(len(pool.queued), 0)
        for fn, args in pool.queued:
            fn(*args)
        self._assert_same_bytes(first_out, first.cpu())
        self._assert_same_bytes(second_out, second.cpu())

    @_nvidia_only
    def test_workers_that_never_start_leave_no_queued_jobs(self):
        """submit queues each job before its thread fails to start; with no worker
        to drain the queue, repeated copies must not keep adding to it."""
        pool = ThreadPoolExecutor(max_workers=2)
        self.addCleanup(pool.shutdown, wait=False, cancel_futures=True)
        gpu = (torch.arange(3000) % 251).to(torch.uint8).cuda()
        with (
            patch.object(host_copy, "ThreadPoolExecutor", return_value=pool),
            self._pageable_staging(),
            patch.object(
                threading.Thread,
                "start",
                side_effect=RuntimeError("can't start new thread"),
            ),
        ):
            for _ in range(3):
                self._assert_same_bytes(copy_to_host(gpu), gpu.cpu())
        queued = []
        while not pool._work_queue.empty():
            queued.append(pool._work_queue.get_nowait())
        self.assertEqual([item for item in queued if item is not None], [])

    def test_plain_copy_where_staging_was_not_measured_faster(self):
        """With one copy thread, or off NVIDIA, a copy must be tensor.cpu() itself."""
        gpu = torch.randn(1024).cuda()
        cases = {
            "one copy thread": patch.object(
                host_copy, "_available_cpus", return_value=1
            ),
            "not an NVIDIA build": patch.object(torch.version, "cuda", None),
        }
        for name, condition in cases.items():
            self._reset()
            with (
                self.subTest(name),
                condition,
                patch.object(host_copy, "_pinned_staging") as staging,
            ):
                self._assert_same_bytes(copy_to_host(gpu), gpu.cpu())
                staging.assert_not_called()

    @_nvidia_only
    def test_falls_back_to_pageable_copy_without_pinned_memory(self):
        """No pinned staging buffer must mean a plain copy, not a failed request."""
        empty = torch.empty
        pin_attempts = []

        def pinned_allocation_fails(*args, **kwargs):
            if kwargs.get("pin_memory"):
                pin_attempts.append(args)
                raise RuntimeError("CUDA error: out of memory")
            return empty(*args, **kwargs)

        gpu = torch.randn(1024).cuda()
        with patch.object(torch, "empty", side_effect=pinned_allocation_fails):
            with (
                self.subTest("pinned allocation fails"),
                patch.object(host_copy, "is_pin_memory_available", return_value=True),
            ):
                self._assert_same_bytes(copy_to_host(gpu), gpu.cpu())
                self.assertIsNone(host_copy._staging.buffer)
                # A failed pin is not paid again by the next copies.
                self._assert_same_bytes(copy_to_host(gpu), gpu.cpu())
                self.assertEqual(len(pin_attempts), 1)
            # Without this the failed pin's cooldown alone would skip pinning below.
            self._reset()
            pin_attempts.clear()
            with (
                self.subTest("pinning disabled"),
                patch.object(host_copy, "is_pin_memory_available", return_value=False),
            ):
                self._assert_same_bytes(copy_to_host(gpu), gpu.cpu())
                self.assertEqual(pin_attempts, [])


class TestCopyWorkerRecovery(CustomTestCase):
    def test_cooldown_replaces_only_the_failed_pool(self):
        workers = host_copy._CopyWorkers()
        failed, recovered = _ThreadStartFails(), _ThreadStartFails()
        with (
            patch.object(host_copy, "_available_cpus", return_value=3),
            patch.object(
                host_copy, "ThreadPoolExecutor", side_effect=[failed, recovered]
            ) as create,
            patch.object(host_copy.time, "monotonic", return_value=100.0) as now,
        ):
            self.assertEqual(workers.get(), (failed, 3))
            workers.retire(failed)
            self.assertEqual(workers.get(), (None, 1))
            now.return_value += workers.retry_delay_s
            self.assertEqual(workers.get(), (recovered, 3))
            # Another caller still holding the first pool can fail late.
            workers.retire(failed)
            self.assertEqual(workers.get(), (recovered, 3))
            self.assertEqual(create.call_count, 2)


class TestAvailableCpus(CustomTestCase):
    def _cgroup(
        self,
        proc_cgroup: str,
        mounts: list[tuple[str, str, str]],
        files: dict[str, str],
    ):
        """A fake cgroup tree; each mount is (root, directory under fs, mountinfo tail)."""
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root)
        for relative, text in files.items():
            path = os.path.join(root, "fs", relative)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(text)
        with open(os.path.join(root, "cgroup"), "w") as f:
            f.write(proc_cgroup)
        with open(os.path.join(root, "mountinfo"), "w") as f:
            for i, (mount_root, directory, kind) in enumerate(mounts):
                mount_point = os.path.join(root, "fs", directory)
                f.write(
                    f"{30 + i} 1 0:{30 + i} {mount_root} {mount_point} rw - {kind}\n"
                )
        return patch.multiple(
            host_copy,
            _PROC_CGROUP=os.path.join(root, "cgroup"),
            _PROC_MOUNTINFO=os.path.join(root, "mountinfo"),
        )

    def test_cgroup_quota_in_whole_cpus(self):
        """A quota on the process's own cgroup rounds up, and v1 and v2 both count.

        Stacked mounts showing the path may resolve into another cgroup, so they
        give no quota rather than a sibling's.
        """
        v2 = [("/", "", "cgroup2 cgroup2 rw,nsdelegate")]
        v1_cpu = "cgroup cgroup rw,cpu,cpuacct"
        cases = {
            "v2, quota on its own cgroup": (
                "0::/outer/inner\n",
                v2,
                {"cpu.max": "max 100000", "outer/inner/cpu.max": "250000 100000"},
                3,
            ),
            "v2, a subtree mounted over the whole hierarchy": (
                "0::/jobs/tenant/server\n",
                [*v2, ("/jobs/tenant", "", "cgroup2 cgroup2 rw,nsdelegate")],
                {"server/cpu.max": "max 100000", "jobs/cpu.max": "100000 100000"},
                None,
            ),
            "v2, no quota": ("0::/\n", v2, {"cpu.max": "max 100000"}, None),
            "v1, host path inside a container": (
                "5:memory:/docker/abc\n4:cpu,cpuacct:/docker/abc\n",
                [
                    ("/docker/abc", "memory", "cgroup cgroup rw,memory"),
                    ("/docker/abc", "cpu,cpuacct", v1_cpu),
                ],
                {
                    "cpu,cpuacct/cpu.cfs_quota_us": "50000",
                    "cpu,cpuacct/cpu.cfs_period_us": "100000",
                },
                1,
            ),
            "v1, combined controllers mounted under another name": (
                "4:cpu,cpuacct:/\n",
                [("/", "cpu", v1_cpu)],
                {
                    "cpu/cpu.cfs_quota_us": "100000",
                    "cpu/cpu.cfs_period_us": "100000",
                },
                1,
            ),
            "v1, no quota": (
                "4:cpu,cpuacct:/\n",
                [("/", "cpu,cpuacct", v1_cpu)],
                {
                    "cpu,cpuacct/cpu.cfs_quota_us": "-1",
                    "cpu,cpuacct/cpu.cfs_period_us": "100000",
                },
                None,
            ),
        }
        for name, (proc_cgroup, mounts, files, expected) in cases.items():
            with self.subTest(name), self._cgroup(proc_cgroup, mounts, files):
                self.assertEqual(host_copy._cgroup_cpu_quota(), expected)

    @unittest.skipUnless(sys.platform == "linux", "needs sched_getaffinity")
    def test_affinity_and_quota_take_the_smaller(self):
        """Copy threads follow whichever of affinity and quota allows fewer CPUs."""
        quota_of_three = self._cgroup(
            "0::/\n",
            [("/", "", "cgroup2 cgroup2 rw")],
            {"cpu.max": "300000 100000"},
        )
        for affinity, expected in ((set(range(8)), 3), ({0, 1}, 2)):
            with (
                self.subTest(affinity=len(affinity)),
                quota_of_three,
                patch.object(host_copy.os, "sched_getaffinity", return_value=affinity),
            ):
                self.assertEqual(host_copy._available_cpus(), expected)


if __name__ == "__main__":
    unittest.main()
