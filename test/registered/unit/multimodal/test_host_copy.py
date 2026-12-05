"""Unit tests for staged device-to-host copies of multimodal features."""

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")

import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from sglang.srt.multimodal.transport import host_copy
from sglang.srt.multimodal.transport.host_copy import copy_to_host
from sglang.test.test_utils import CustomTestCase


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestCopyToHost(CustomTestCase):
    def test_matches_cpu_across_staging_chunks(self):
        """Every byte must land once, at its offset, for any chunk and slice alignment."""
        cases = {
            "one byte past a chunk": torch.arange(1025, dtype=torch.uint8),
            "partial last chunk": torch.randn(5, 256).to(torch.bfloat16),
            "non-contiguous": torch.randn(64, 16).t(),
        }
        # Three copy threads split a 1 KiB chunk at offsets that are not aligned.
        with (
            patch.object(host_copy, "_STAGING_BYTES", 1024),
            patch.object(host_copy, "_available_cpus", return_value=3),
        ):
            host_copy._staging.buffer = None
            host_copy._copy_pool.cache_clear()
            for name, value in cases.items():
                with self.subTest(name):
                    gpu = value.cuda()
                    out = copy_to_host(gpu)
                    self.assertEqual(out.device.type, "cpu")
                    self.assertEqual((out.shape, out.dtype), (value.shape, value.dtype))
                    self.assertTrue(
                        torch.equal(
                            out.contiguous().view(torch.uint8),
                            gpu.cpu().contiguous().view(torch.uint8),
                        )
                    )
        host_copy._staging.buffer = None
        host_copy._copy_pool.cache_clear()


class TestAvailableCpus(CustomTestCase):
    def _cgroup(self, proc_cgroup: str, files: dict[str, str]):
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root)
        for relative, text in files.items():
            path = os.path.join(root, "fs", relative)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(text)
        with open(os.path.join(root, "cgroup"), "w") as f:
            f.write(proc_cgroup)
        return patch.multiple(
            host_copy,
            _PROC_CGROUP=os.path.join(root, "cgroup"),
            _CGROUP_ROOT=os.path.join(root, "fs"),
        )

    def test_cgroup_quota_in_whole_cpus(self):
        """A quota rounds up, the tightest ancestor wins, and v1 and v2 both count."""
        cases = {
            "v2, quota on an ancestor": (
                "0::/outer/inner\n",
                {
                    "cpu.max": "max 100000",
                    "outer/cpu.max": "250000 100000",
                    "outer/inner/cpu.max": "max 100000",
                },
                3,
            ),
            "v2, no quota": ("0::/\n", {"cpu.max": "max 100000"}, None),
            "v1, host path inside a container": (
                "5:memory:/docker/abc\n4:cpu,cpuacct:/docker/abc\n",
                {
                    "cpu,cpuacct/cpu.cfs_quota_us": "50000",
                    "cpu,cpuacct/cpu.cfs_period_us": "100000",
                },
                1,
            ),
            "v1, no quota": (
                "4:cpu,cpuacct:/\n",
                {
                    "cpu,cpuacct/cpu.cfs_quota_us": "-1",
                    "cpu,cpuacct/cpu.cfs_period_us": "100000",
                },
                None,
            ),
        }
        for name, (proc_cgroup, files, expected) in cases.items():
            with self.subTest(name), self._cgroup(proc_cgroup, files):
                self.assertEqual(host_copy._cgroup_cpu_quota(), expected)

    @unittest.skipUnless(sys.platform == "linux", "needs sched_getaffinity")
    def test_affinity_and_quota_take_the_smaller(self):
        """Copy threads follow whichever of affinity and quota allows fewer CPUs."""
        quota_of_three = self._cgroup("0::/\n", {"cpu.max": "300000 100000"})
        for affinity, expected in ((set(range(8)), 3), ({0, 1}, 2)):
            with (
                self.subTest(affinity=len(affinity)),
                quota_of_three,
                patch.object(host_copy.os, "sched_getaffinity", return_value=affinity),
            ):
                self.assertEqual(host_copy._available_cpus(), expected)


if __name__ == "__main__":
    unittest.main()
