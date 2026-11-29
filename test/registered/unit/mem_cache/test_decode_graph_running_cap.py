"""Default admission limit stays within the decode CUDA graph range on the 20 to 35 GiB tier (#33483).

CPU-only.
"""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.mem_cache import kv_cache_configurator as kvc
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

GIB = 1024  # MiB


def _cap(
    n,
    *,
    max_bs=None,
    bs=None,
    backend=Backend.FULL,
    disagg="null",
    gpu_gib=24,
    pp=1,
    alignment=1,
    is_generation=True,
    device="cuda",
):
    decode = SimpleNamespace(max_bs=max_bs, bs=bs, backend=backend)
    exec_cfg = SimpleNamespace(
        graph=SimpleNamespace(cuda_graph_config=SimpleNamespace(decode=decode))
    )
    with ExitStack() as stack:
        stack.enter_context(patch.object(kvc, "get_exec", return_value=exec_cfg))
        stack.enter_context(
            patch.object(
                kvc,
                "get_disagg",
                return_value=SimpleNamespace(disaggregation_mode=disagg),
            )
        )
        stack.enter_context(
            patch.object(kvc, "get_parallel", return_value=SimpleNamespace(pp_size=pp))
        )
        stack.enter_context(
            patch.object(
                kvc, "get_cuda_graph_batch_size_alignment", return_value=alignment
            )
        )
        gpu_mem = None if gpu_gib is None else int(gpu_gib * GIB)
        return kvc.default_decode_admission_limit(
            n, is_generation=is_generation, gpu_mem_mib=gpu_mem, device=device
        )


class TestDecodeGraphRunningCap(CustomTestCase):
    def test_kv_derived_limit_above_graph_range_is_capped(self):
        self.assertEqual(_cap(4096, max_bs=128), 128)
        self.assertEqual(_cap(4096, max_bs=48), 48)

    def test_explicit_bs_list_uses_its_largest_size(self):
        self.assertEqual(_cap(4096, bs=[1, 8, 160, 64]), 160)

    def test_limit_within_graph_range_is_unchanged(self):
        self.assertEqual(_cap(100, max_bs=128), 100)
        self.assertEqual(_cap(128, max_bs=128), 128)

    def test_disabled_decode_graphs_leave_limit_unchanged(self):
        self.assertEqual(_cap(4096, max_bs=128, backend=Backend.DISABLED), 4096)

    def test_prefill_disaggregation_worker_is_unchanged(self):
        self.assertEqual(_cap(4096, max_bs=128, disagg="prefill"), 4096)


class TestOnlyThe20To35GiBTierIsCapped(CustomTestCase):
    def test_tier_bounds(self):
        # 20 GiB is the first MiB value of the tier, 35 GiB the first outside it.
        self.assertEqual(_cap(4096, max_bs=128, gpu_gib=20), 128)
        self.assertEqual(_cap(4096, max_bs=128, gpu_gib=24), 128)
        self.assertEqual(_cap(4096, max_bs=128, gpu_gib=35 - 1 / GIB), 128)
        self.assertEqual(_cap(4096, max_bs=128, gpu_gib=35), 4096)
        self.assertEqual(_cap(4096, max_bs=128, gpu_gib=20 - 1 / GIB), 4096)

    def test_large_gpus_keep_the_kv_derived_limit(self):
        for gib in (40, 48, 80, 96, 192):
            with self.subTest(gib=gib):
                self.assertEqual(_cap(4096, max_bs=256, gpu_gib=gib), 4096)

    def test_unknown_device_memory_keeps_the_kv_derived_limit(self):
        self.assertEqual(_cap(4096, max_bs=128, gpu_gib=None), 4096)

    def test_other_devices_keep_the_kv_derived_limit(self):
        # get_device_memory_capacity reports host RAM for "cpu" (an Intel AMX server
        # can sit in the 20 to 35 GiB range) and each backend's own memory otherwise.
        for device in ("cpu", "npu", "xpu", "hpu", "mps", "musa", "mlu"):
            with self.subTest(device=device):
                self.assertEqual(
                    _cap(4096, max_bs=128, gpu_gib=24, device=device), 4096
                )


class TestCapMatchesWhatTheRunnerReplays(CustomTestCase):
    def test_range_is_rounded_down_to_the_capture_alignment(self):
        # Two-batch overlap doubles the alignment: --cuda-graph-max-bs-decode 65
        # captures up to 64 only.
        self.assertEqual(_cap(4096, max_bs=65, alignment=2), 64)
        self.assertEqual(_cap(4096, max_bs=64, alignment=2), 64)
        self.assertEqual(_cap(4096, max_bs=130, alignment=8), 128)

    def test_range_smaller_than_the_alignment_leaves_limit_unchanged(self):
        self.assertEqual(_cap(4096, max_bs=3, alignment=8), 4096)

    def test_bucket_list_uses_the_largest_surviving_bucket(self):
        # Capture drops buckets that are not a multiple of the alignment, so [32, 65]
        # at alignment 2 replays up to 32, not 64.
        self.assertEqual(_cap(4096, bs=[32, 65], alignment=2), 32)
        self.assertEqual(_cap(4096, bs=[3, 5], alignment=2), 4096)

    def test_pipeline_parallel_keeps_the_kv_derived_limit(self):
        # Stages can differ in memory, buckets and micro-batch size, so no single
        # per-stage limit exists to agree on.
        self.assertEqual(_cap(4096, max_bs=128, pp=2), 4096)
        self.assertEqual(_cap(4096, max_bs=128, pp=4), 4096)

    def test_models_that_never_decode_with_a_graph_are_unchanged(self):
        self.assertEqual(_cap(4096, max_bs=128, is_generation=False), 4096)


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
