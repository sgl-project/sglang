"""SGLANG_OPTIN_DEVICE_MEMORY_RESERVE_GB: the torch allocator cap set when serving starts."""

import unittest
from unittest import mock

from sglang.srt.environ import envs
from sglang.srt.utils import torch_memory_reserve as reserve
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

GIB = 1 << 30


class TestTorchMemoryReserve(CustomTestCase):
    def _apply(self, gb, *, free, reserved, total=288 * GIB):
        cuda = mock.MagicMock()
        cuda.is_available.return_value = True
        cuda.current_device.return_value = 0
        cuda.mem_get_info.return_value = (free, total)
        cuda.memory_reserved.return_value = reserved
        with (
            envs.SGLANG_OPTIN_DEVICE_MEMORY_RESERVE_GB.override(gb),
            mock.patch.object(reserve.torch, "cuda", cuda),
            mock.patch.object(reserve.torch.version, "hip", "7.0"),
        ):
            reserve.apply_torch_memory_reserve()
        return cuda.set_per_process_memory_fraction

    def test_cap_keeps_the_reserve_free(self):
        setter = self._apply(4, free=10 * GIB, reserved=240 * GIB)
        setter.assert_called_once_with((240 + 10 - 4) / 288, 0)

    def test_cap_never_drops_below_what_torch_holds(self):
        setter = self._apply(4, free=1 * GIB, reserved=240 * GIB)
        setter.assert_called_once_with(240 / 288, 0)

    def test_off_by_default(self):
        setter = self._apply(0, free=10 * GIB, reserved=240 * GIB)
        setter.assert_not_called()

    def test_negative_reserve_is_rejected(self):
        with self.assertRaises(ValueError):
            self._apply(-1, free=10 * GIB, reserved=240 * GIB)


if __name__ == "__main__":
    unittest.main()
