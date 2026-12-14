"""Unit tests for staged copies of multimodal features between host and GPU."""

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")

import contextlib
import gc
import mmap
import os
import pickle
import shutil
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import shared_memory
from unittest.mock import patch

import torch

from sglang.srt.managers.mm_utils import ShmPointerMMData
from sglang.srt.multimodal.mm_utils import materialize_multimodal_features
from sglang.srt.multimodal.transport import host_copy
from sglang.srt.multimodal.transport.host_copy import copy_to_device, copy_to_host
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


def _shm_mapping(value: torch.Tensor):
    """A tensor over a fresh private mapping of a tmpfs segment holding ``value``."""
    shm = shared_memory.SharedMemory(create=True, size=value.nbytes)
    try:
        torch.frombuffer(shm.buf, dtype=torch.uint8).copy_(
            value.contiguous().view(-1).view(torch.uint8)
        )
        mapping = mmap.mmap(shm._fd, value.nbytes, access=mmap.ACCESS_COPY)
    finally:
        shm.close()
        shm.unlink()
    return torch.frombuffer(mapping, dtype=value.dtype).reshape(value.shape), mapping


@unittest.skipUnless(
    torch.cuda.is_available() and sys.platform == "linux",
    "requires a GPU and POSIX shared memory",
)
class TestCopyToDevice(CustomTestCase):
    def setUp(self):
        # 1 KiB chunks over three copy threads, staged at any size.
        for patcher in (
            patch.object(host_copy, "_H2D_STAGING_BYTES", 1024),
            patch.object(host_copy, "MIN_STAGED_H2D_BYTES", 0),
            patch.object(host_copy, "_available_cpus", return_value=3),
            patch.object(host_copy, "_STAGES_H2D_ON_HOST", True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self._reset()
        self.addCleanup(self._reset)

    @staticmethod
    def _reset():
        host_copy._device_staging.buffers = None
        host_copy._device_staging.copied = [None, None]
        host_copy._device_staging.next_slot = 0
        host_copy._device_staging.retry_at = 0.0
        host_copy._reset_copy_workers()

    def _tracked(self, value: torch.Tensor) -> torch.Tensor:
        tensor, mapping = _shm_mapping(value)
        host_copy.track_shm_mapping(tensor=tensor, mapping=mapping)
        return tensor

    def _assert_same_as_copy(self, src: torch.Tensor, dtype: torch.dtype):
        expected = torch.empty(src.shape, dtype=dtype, device="cuda")
        expected.copy_(src, non_blocking=True)
        out = torch.full(src.shape, 7, dtype=dtype, device="cuda")
        copy_to_device(dst=out, src=src)
        torch.cuda.synchronize()
        self.assertTrue(
            torch.equal(
                out.view(-1).view(torch.uint8), expected.view(-1).view(torch.uint8)
            )
        )

    @_nvidia_only
    def test_slices_stage_only_bytes_no_earlier_copy_read(self):
        """Slices of one mapping, as a long video encoded in frame groups, stage while
        cold; bytes an earlier copy read are resident, where copy_ is faster."""
        src = self._tracked(torch.randn(1024))
        cases = [
            ("cold first quarter", src[:256], True),
            ("first quarter again", src[:256], False),
            ("across into the second quarter", src[128:384], False),
            ("second quarter, partly read by that plain copy", src[256:512], False),
            ("cold last quarter", src[768:], True),
            ("cold third quarter", src[512:768], True),
            ("whole mapping, fully read", src, False),
        ]
        for name, view, staged in cases:
            with (
                self.subTest(name),
                patch.object(
                    host_copy, "_copy_bytes", wraps=host_copy._copy_bytes
                ) as copies,
            ):
                self._assert_same_as_copy(view, src.dtype)
                self.assertEqual(copies.call_count > 0, staged)
        self.assertNotIn(src.data_ptr(), host_copy._shm_mappings)

    @_nvidia_only
    def test_matches_copy_across_staging_chunks(self):
        """Every byte must land once, at its offset, converted as copy_ converts it."""
        cases = {
            "one byte past a chunk": (
                torch.arange(1025) % 251,
                torch.uint8,
                torch.uint8,
            ),
            "partial last chunk": (torch.randn(5, 256), torch.bfloat16, torch.bfloat16),
            "float32 to bfloat16": (
                torch.randn(9, 128) * 1e3,
                torch.float32,
                torch.bfloat16,
            ),
        }
        for name, (value, src_dtype, dst_dtype) in cases.items():
            with (
                self.subTest(name),
                patch.object(
                    host_copy, "_copy_bytes", wraps=host_copy._copy_bytes
                ) as copies,
            ):
                self._assert_same_as_copy(self._tracked(value.to(src_dtype)), dst_dtype)
                self.assertGreater(copies.call_count, 1)

    @_nvidia_only
    def test_conversion_scratch_is_no_larger_than_a_single_chunk_source(self):
        """copy_ converts through a source-sized temporary; staging must not need more."""
        src = self._tracked(torch.randn(64))
        with patch.object(torch, "empty", wraps=torch.empty) as empties:
            self._assert_same_as_copy(src, torch.bfloat16)
        scratch = [
            call.args[0]
            for call in empties.call_args_list
            if call.kwargs.get("dtype") == torch.uint8
            and torch.device(call.kwargs.get("device", "cpu")).type == "cuda"
        ]
        self.assertEqual(scratch, [src.nbytes])

    @_nvidia_only
    def test_single_chunk_features_alternate_buffers(self):
        """Consecutive one-chunk features must not wait on a queued copy out of one
        buffer while the other is free, and a reused buffer must still wait."""
        sources = [
            self._tracked(((torch.arange(1024) + i) % 251).to(torch.uint8))
            for i in range(3)
        ]
        expected = [src.cuda() for src in sources]
        outs = [torch.zeros_like(value) for value in expected]
        synchronize = torch.cuda.Event.synchronize
        with patch.object(
            torch.cuda.Event, "synchronize", autospec=True, side_effect=synchronize
        ) as waits:
            torch.cuda._sleep(200_000_000)  # keeps every queued copy waiting
            for out, src in zip(outs, sources):
                copy_to_device(dst=out, src=src)
        torch.cuda.synchronize()
        self.assertEqual(waits.call_count, 1)
        for out, value in zip(outs, expected):
            self.assertTrue(torch.equal(out, value))

    @_nvidia_only
    def test_refill_waits_for_the_previous_copy_out_of_its_buffer(self):
        """A buffer refilled while the GPU has not yet read it would corrupt dst."""
        src = self._tracked((torch.arange(8 * 1024) % 251).to(torch.uint8))
        expected = src.cuda()
        out = torch.zeros_like(expected)
        torch.cuda._sleep(200_000_000)  # keeps every queued copy waiting
        copy_to_device(dst=out, src=src)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out, expected))

    def test_plain_copy_for_sources_staging_was_not_measured_faster_on(self):
        """Resident, small, strided or non-NVIDIA copies must be copy_ itself."""

        def tracked():
            # A fresh mapping per case: a plain copy also marks its bytes as read.
            return self._tracked(torch.randn(64, 32))

        cases = {
            "untracked memory": (lambda: torch.randn(64, 32), None),
            "non-contiguous view": (lambda: tracked().t(), None),
            "view under the size floor": (
                lambda: tracked()[:1],
                patch.object(host_copy, "MIN_STAGED_H2D_BYTES", 2 * 32 * 4),
            ),
            "one copy thread": (
                tracked,
                patch.object(host_copy, "_available_cpus", return_value=1),
            ),
            "not an NVIDIA build": (
                tracked,
                patch.object(torch.version, "cuda", None),
            ),
        }
        for name, (make_source, condition) in cases.items():
            self._reset()
            with (
                self.subTest(name),
                condition or contextlib.nullcontext(),
                patch.object(host_copy, "_pinned_buffers") as buffers,
            ):
                self._assert_same_as_copy(make_source(), torch.float32)
                buffers.assert_not_called()

    def test_untracked_on_hosts_where_staging_was_not_measured(self):
        """Off x86_64, a shared-memory source must stay untracked and be copy_ itself."""
        with (
            patch.object(host_copy, "_STAGES_H2D_ON_HOST", False),
            patch.object(host_copy, "_shm_mappings", {}),
            patch.object(host_copy, "_stages_to_device") as stages,
            patch.object(host_copy, "_mark_read") as mark_read,
            patch.object(host_copy, "_pinned_buffers") as buffers,
        ):
            src = self._tracked(torch.randn(64, 32))
            self.assertNotIn(src.data_ptr(), host_copy._shm_mappings)
            self._assert_same_as_copy(src, src.dtype)
            stages.assert_not_called()
            mark_read.assert_not_called()
            buffers.assert_not_called()

    @_nvidia_only
    def test_tracking_ends_with_the_mapping(self):
        """A freed mapping's address may be reused by memory that is resident."""
        tensor = self._tracked(torch.randn(64))
        address = tensor.data_ptr()
        self.assertIn(address, host_copy._shm_mappings)
        del tensor
        gc.collect()
        self.assertNotIn(address, host_copy._shm_mappings)

    @_nvidia_only
    def test_falls_back_to_copy_without_pinned_memory(self):
        empty = torch.empty
        pin_attempts = []

        def pinned_allocation_fails(*args, **kwargs):
            if kwargs.get("pin_memory"):
                pin_attempts.append(args)
                raise RuntimeError("CUDA error: out of memory")
            return empty(*args, **kwargs)

        sources = [self._tracked(torch.randn(1024)) for _ in range(2)]
        with (
            patch.object(torch, "empty", side_effect=pinned_allocation_fails),
            patch.object(host_copy, "is_pin_memory_available", return_value=True),
        ):
            for src in sources:
                self._assert_same_as_copy(src, src.dtype)
        self.assertIsNone(host_copy._device_staging.buffers)
        self.assertEqual(len(pin_attempts), 1)

    @_nvidia_only
    def test_received_shm_features_pack_as_main_packs_them(self):
        """A received feature is staged when first packed; packing it again, as for
        each chunk of a long prompt, finds it resident and must be copy_ itself."""
        values = [torch.randn(8 * 1024, 8).to(torch.bfloat16), torch.randn(3, 8)]
        expected = torch.empty(8 * 1024 + 3, 8, dtype=torch.bfloat16, device="cuda")
        expected[: 8 * 1024].copy_(values[0], non_blocking=True)
        expected[8 * 1024 :].copy_(values[1], non_blocking=True)
        with (
            patch.object(host_copy, "MIN_STAGED_H2D_BYTES", 1),
            patch("sglang.srt.managers.mm_utils.MIN_STAGED_H2D_BYTES", 1),
            patch("sglang.srt.multimodal.mm_utils.MIN_STAGED_H2D_BYTES", 1),
            patch.object(
                host_copy, "_copy_bytes", wraps=host_copy._copy_bytes
            ) as copies,
        ):
            features = [
                pickle.loads(pickle.dumps(ShmPointerMMData(value))).materialize()
                for value in values
            ]
            first = materialize_multimodal_features(
                features, device=torch.device("cuda"), dtype=torch.bfloat16
            )
            torch.cuda.synchronize()
            staged_copies = copies.call_count
            again = materialize_multimodal_features(
                features, device=torch.device("cuda"), dtype=torch.bfloat16
            )
            torch.cuda.synchronize()
        self.assertTrue(torch.equal(first, expected))
        self.assertTrue(torch.equal(again, expected))
        self.assertGreater(staged_copies, 1)
        self.assertEqual(copies.call_count, staged_copies)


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
