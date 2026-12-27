import unittest
from types import SimpleNamespace
from unittest.mock import call, patch

import torch

from sglang.srt.model_executor.model_runner_components import load_model_utils
from sglang.srt.model_executor.model_runner_components.load_model_utils import (
    WeightLoadMemory,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

WSL = "6.6.87.2-microsoft-standard-WSL2"


class TestWeightLoadMemory(CustomTestCase):
    def test_wsl_integrated_tracks_live_allocations_on_the_selected_device(self):
        # Host page cache can be reclaimed during loading, even as weights grow.
        with (
            patch.object(load_model_utils.platform, "release", return_value=WSL),
            patch.object(load_model_utils, "is_cuda", return_value=True),
            patch.object(
                load_model_utils, "get_available_gpu_memory", side_effect=[11.0, 12.0]
            ),
            patch.object(torch, "cuda") as gpu,
        ):
            gpu.get_device_properties.return_value = SimpleNamespace(is_integrated=True)
            gpu.memory_allocated.side_effect = [2 << 30, (36 << 30) + (256 << 20)]
            before = WeightLoadMemory.capture("cuda", 1)
            after = WeightLoadMemory.capture("cuda", 1)

        self.assertEqual(after.usage_since(before), 34.25)
        self.assertEqual((before.available_gib, after.available_gib), (11.0, 12.0))
        self.assertEqual(gpu.memory_allocated.call_args_list, [call(1), call(1)])
        gpu.get_device_properties.assert_called_with(1)

    def test_other_devices_keep_available_memory_delta(self):
        for device, release, cuda, integrated in (
            ("cuda", "6.14.0-1015-nvidia", True, True),
            ("cuda", WSL, True, False),
            ("cuda", WSL, False, True),  # ROCm uses the same device spelling.
            ("cpu", WSL, True, True),
        ):
            with (
                self.subTest(
                    device=device, release=release, cuda=cuda, igpu=integrated
                ),
                patch.object(
                    load_model_utils.platform, "release", return_value=release
                ),
                patch.object(load_model_utils, "is_cuda", return_value=cuda),
                patch.object(
                    load_model_utils,
                    "get_available_gpu_memory",
                    side_effect=[16.0, 12.5],
                ),
                patch.object(torch, "cuda") as gpu,
            ):
                gpu.get_device_properties.return_value = SimpleNamespace(
                    is_integrated=integrated
                )
                before = WeightLoadMemory.capture(device, 0)
                after = WeightLoadMemory.capture(device, 0)
                self.assertEqual(after.usage_since(before), 3.5)
                gpu.memory_allocated.assert_not_called()


if __name__ == "__main__":
    unittest.main()
