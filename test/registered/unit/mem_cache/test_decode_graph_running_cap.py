"""Default admission limit stays within the decode CUDA graph range on the 20 to 35 GiB tier (#33483).

CPU-only.
"""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.mem_cache import kv_cache_configurator as kvc
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

GIB = 1024  # MiB


def _cap(
    n,
    *,
    graph_cap=128,
    gpu_gib=24,
    pp=1,
    is_generation=True,
    device="cuda",
):
    gpu_mem = None if gpu_gib is None else int(gpu_gib * GIB)
    with patch.object(kvc, "get_parallel", return_value=SimpleNamespace(pp_size=pp)):
        return kvc.default_decode_admission_limit(
            n,
            graph_cap=graph_cap,
            is_generation=is_generation,
            gpu_mem_mib=gpu_mem,
            device=device,
        )


class TestDecodeGraphAdmissionLimit(CustomTestCase):
    def test_limit_above_the_captured_range_is_capped(self):
        self.assertEqual(_cap(4096, graph_cap=128), 128)
        self.assertEqual(_cap(4096, graph_cap=48), 48)

    def test_uses_the_captured_size_as_given(self):
        # The scheduler passes the largest captured bucket, so alignment filters and
        # pool-size clamps are already applied: 64 rows, alignment 2, buckets [32, 65]
        # capture 64 and the limit is 64.
        self.assertEqual(_cap(4096, graph_cap=64), 64)

    def test_limit_within_the_range_is_unchanged(self):
        self.assertEqual(_cap(100, graph_cap=128), 100)
        self.assertEqual(_cap(128, graph_cap=128), 128)

    def test_no_decode_graph_leaves_the_limit_unchanged(self):
        self.assertEqual(_cap(4096, graph_cap=None), 4096)
        self.assertEqual(_cap(4096, graph_cap=0), 4096)

    def test_models_that_never_decode_with_a_graph_are_unchanged(self):
        self.assertEqual(_cap(4096, is_generation=False), 4096)

    def test_pipeline_parallel_keeps_the_limit(self):
        # Stages can differ in memory, buckets and micro-batch size.
        self.assertEqual(_cap(4096, pp=2), 4096)
        self.assertEqual(_cap(4096, pp=4), 4096)


class TestOnlyThe20To35GiBTierIsCapped(CustomTestCase):
    def test_tier_bounds(self):
        # 20 GiB is the first MiB value of the tier, 35 GiB the first outside it.
        self.assertEqual(_cap(4096, gpu_gib=20), 128)
        self.assertEqual(_cap(4096, gpu_gib=24), 128)
        self.assertEqual(_cap(4096, gpu_gib=35 - 1 / GIB), 128)
        self.assertEqual(_cap(4096, gpu_gib=35), 4096)
        self.assertEqual(_cap(4096, gpu_gib=20 - 1 / GIB), 4096)

    def test_large_gpus_keep_the_limit(self):
        for gib in (40, 48, 80, 96, 192):
            with self.subTest(gib=gib):
                self.assertEqual(_cap(4096, graph_cap=256, gpu_gib=gib), 4096)

    def test_unknown_device_memory_keeps_the_limit(self):
        self.assertEqual(_cap(4096, gpu_gib=None), 4096)

    def test_other_devices_keep_the_limit(self):
        for device in ("cpu", "npu", "xpu", "hpu", "mps", "musa", "mlu"):
            with self.subTest(device=device):
                self.assertEqual(_cap(4096, gpu_gib=24, device=device), 4096)


class TestAssignedGpuMemory(CustomTestCase):
    def _mem(self, *, device="cuda", hip=False, available=True, gpu_id=0, total=None):
        props = {0: 80 * GIB, 1: 24 * GIB}
        with ExitStack() as stack:
            stack.enter_context(patch.object(kvc, "is_hip", return_value=hip))
            stack.enter_context(
                patch.object(kvc.torch.cuda, "is_available", return_value=available)
            )
            stack.enter_context(
                patch.object(
                    kvc.torch.cuda,
                    "get_device_properties",
                    side_effect=lambda i: SimpleNamespace(
                        total_memory=props[i] * (1 << 20)
                    ),
                )
            )
            return kvc.assigned_gpu_memory_mib(device, gpu_id)

    def test_reads_the_assigned_gpu_not_the_smallest_on_the_host(self):
        # An H100 chosen with --base-gpu-id next to a 24 GiB card stays out of the tier.
        self.assertEqual(self._mem(gpu_id=0), 80 * GIB)
        self.assertEqual(self._mem(gpu_id=1), 24 * GIB)

    def test_rocm_reports_no_memory_so_the_nvidia_tier_never_applies(self):
        self.assertIsNone(self._mem(hip=True))

    def test_other_devices_and_missing_cuda_report_no_memory(self):
        self.assertIsNone(self._mem(device="cpu"))
        self.assertIsNone(self._mem(available=False))


if __name__ == "__main__":
    unittest.main()
