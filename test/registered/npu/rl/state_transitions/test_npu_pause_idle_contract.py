"""NPU: ``pause()`` must return with the device idle, not just the current stream."""

import time
import unittest

import torch

from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=120, suite="extra-b-test-1-npu-a3")
register_npu_ci(est_time=120, suite="nightly-test-1-npu-a3", nightly=True)

TAG = "pause_idle"
MATMUL = 4096
# ~110 ms of work, far more than the few ms an unmap needs.
ITERATIONS = 256


def _saver_available():
    # create(enable=True) raises when the package is missing, so check first.
    try:
        import torch_memory_saver  # noqa: F401
    except ImportError:
        return False
    return True


_SAVER_OK = _saver_available()


@unittest.skipUnless(_SAVER_OK, "requires torch_memory_saver")
class TestPauseLeavesIdleDevice(CustomTestCase):
    def _queue(self, device_module, stream, count=ITERATIONS):
        """Queue matmuls on ``stream`` with nothing allocated inside the region."""
        left = torch.randn(MATMUL, MATMUL, dtype=torch.float16, device="npu")
        right = torch.randn(MATMUL, MATMUL, dtype=torch.float16, device="npu")
        out = torch.empty(MATMUL, MATMUL, dtype=torch.float16, device="npu")
        device_module.synchronize()
        with torch.npu.stream(stream):
            for _ in range(count):
                torch.matmul(left, right, out=out)

    def _adapter_or_skip(self):
        adapter = TorchMemorySaverAdapter.create(enable=True)
        if not adapter.enabled:
            self.skipTest("torch_memory_saver is enabled but not active")
        return adapter

    def _assert_pause_drains(self, anchor, label):
        """pause() must leave every stream of the device idle, not just ``anchor``."""
        adapter = self._adapter_or_skip()
        try:
            with adapter.region(TAG, enable_cpu_backup=False):
                self.assertFalse(
                    anchor.query(),
                    f"the {label} work drained before pause(); raise ITERATIONS",
                )
                start = time.time()
                adapter.pause(TAG)
                elapsed_ms = (time.time() - start) * 1000
                idle = anchor.query()
                print(
                    f"\n[pause_idle] {label}: pause() {elapsed_ms:.1f} ms, idle={idle}",
                    flush=True,
                )
                self.assertTrue(
                    idle,
                    f"pause() returned after {elapsed_ms:.1f} ms with {label} work "
                    "still queued -- it did not drain the device before handing the "
                    "region to the memory saver",
                )
                adapter.resume(TAG)
        finally:
            # A hardware error here must not replace the assertion above.
            try:
                torch.get_device_module().synchronize()
            except RuntimeError:
                pass

    def test_pause_waits_for_queued_work(self):
        device_module = torch.get_device_module()
        stream = device_module.current_stream()
        self._queue(device_module, stream)
        self._assert_pause_drains(stream, "current stream")

    def test_pause_waits_for_side_stream_work(self):
        # HCCL runs on its own streams, which the current stream cannot see.
        device_module = torch.get_device_module()
        stream = torch.npu.Stream()
        self._queue(device_module, stream)
        current = device_module.current_stream()
        self.assertTrue(current.query(), "the current stream should be idle here")
        self._assert_pause_drains(stream, "side stream")


if __name__ == "__main__":
    unittest.main()
