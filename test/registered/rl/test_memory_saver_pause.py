import unittest

import torch

from sglang.srt.utils import torch_memory_saver_adapter as saver
from sglang.srt.utils.device import get_device_module
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=120, suite="extra-b-test-1-npu-a3")
register_npu_ci(est_time=120, suite="nightly-test-1-npu-a3", nightly=True)


@unittest.skipIf(saver.import_error is not None, "requires torch_memory_saver")
class TestMemorySaverPause(CustomTestCase):
    def test_pause_drains_device(self):
        adapter = saver.TorchMemorySaverAdapter.create(enable=True)
        if not adapter.enabled:
            self.skipTest("memory saver inactive")
        device = get_device_module()
        current = device.current_stream()
        # Keep all matmul storage outside the region being paused.
        x = torch.randn(4096, 4096, device=current.device, dtype=torch.float16)
        out = torch.empty_like(x)
        for stream in (current, device.Stream()):
            with self.subTest(stream=stream):
                device.synchronize()
                with device.stream(stream):
                    for _ in range(256):
                        torch.mm(x, x, out=out)
                with adapter.region("pause_idle"):
                    if stream is not current:
                        self.assertTrue(current.query())
                    self.assertFalse(stream.query(), "work drained before pause")
                    adapter.pause("pause_idle")
                    try:
                        self.assertTrue(stream.query(), "work pending after pause")
                    finally:
                        adapter.resume("pause_idle")


if __name__ == "__main__":
    unittest.main()
