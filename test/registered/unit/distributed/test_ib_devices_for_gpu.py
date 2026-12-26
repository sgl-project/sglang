"""Unit tests for the per-GPU IB device map in mooncake_transfer_engine.py"""

import json
import os
import unittest
from unittest.mock import patch

from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import (
    get_ib_devices_for_gpu,
)
from sglang.srt.environ import envs
from sglang.srt.platforms.cuda import CudaDeviceMixin
from sglang.srt.utils.common import temp_set_env
from sglang.srt.utils.device import maybe_reindex_device_id
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

IB_MAP = json.dumps({str(i): f"mlx5_{i}" for i in range(4)})


class TestIbDevicesForGpu(CustomTestCase):
    def _pinned_lookup(self, launcher_cvd: str, gpu_id: int) -> str:
        """Pin a scheduler the way the launchers do, then look up its IB device."""
        with (
            envs.SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS.override(True),
            temp_set_env(
                CUDA_VISIBLE_DEVICES=launcher_cvd, CUDA_DEVICE_ORDER="PCI_BUS_ID"
            ),
            patch("sglang.srt.utils.device.current_platform", CudaDeviceMixin()),
            maybe_reindex_device_id(gpu_id) as child_gpu_id,
        ):
            self.assertEqual(child_gpu_id, 0)
            self.assertEqual(
                os.environ["CUDA_VISIBLE_DEVICES"], launcher_cvd.split(",")[gpu_id]
            )
            return get_ib_devices_for_gpu(IB_MAP, child_gpu_id)

    def test_unpinned_key_is_gpu_id(self):
        with envs.SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS.override(False):
            self.assertEqual(get_ib_devices_for_gpu(IB_MAP, 2), "mlx5_2")

    def test_pinned_key_is_launcher_gpu_id(self):
        self.assertEqual(self._pinned_lookup("0,1,2,3", 2), "mlx5_2")

    def test_pinned_key_ignores_physical_offset(self):
        # Decode half of a single-node 1P1D: launcher on GPUs 4-7, map keyed 0-3.
        self.assertEqual(self._pinned_lookup("4,5,6,7", 1), "mlx5_1")

    def test_pinned_key_with_uuid_devices(self):
        self.assertEqual(self._pinned_lookup("GPU-a,GPU-b,GPU-c,GPU-d", 3), "mlx5_3")

    def test_assigned_gpu_id_cleared_after_spawn(self):
        self._pinned_lookup("4,5,6,7", 1)
        self.assertFalse(envs.SGLANG_ASSIGNED_GPU_ID.is_set())

    def test_shared_device_string_ignores_gpu(self):
        with (
            envs.SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS.override(True),
            envs.SGLANG_ASSIGNED_GPU_ID.override(3),
        ):
            self.assertEqual(
                get_ib_devices_for_gpu("mlx5_0,mlx5_1", 0), "mlx5_0,mlx5_1"
            )


if __name__ == "__main__":
    unittest.main()
