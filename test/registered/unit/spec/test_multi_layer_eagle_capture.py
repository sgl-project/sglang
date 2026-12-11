import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
maybe_stub_sgl_kernel()

from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.speculative.multi_layer_eagle_worker_v2 import (
    MultiLayerEagleDraftWorker,
)


def _worker(*, chain: bool, steps: int) -> MultiLayerEagleDraftWorker:
    worker = object.__new__(MultiLayerEagleDraftWorker)
    worker.chain_mtp_hidden_states = chain
    worker.speculative_num_steps = steps
    return worker


class TestMultiLayerEagleCaptureMode(CustomTestCase):
    def test_last_chain_depth_captures_nothing(self):
        worker = _worker(chain=True, steps=3)
        modes = [
            worker._draft_step_capture_mode(step, CaptureHiddenMode.FULL)
            for step in range(3)
        ]
        self.assertEqual(
            modes,
            [CaptureHiddenMode.FULL, CaptureHiddenMode.FULL, CaptureHiddenMode.NULL],
        )

    def test_non_chain_depths_keep_their_mode(self):
        worker = _worker(chain=False, steps=3)
        self.assertEqual(
            worker._draft_step_capture_mode(2, CaptureHiddenMode.LAST),
            CaptureHiddenMode.LAST,
        )


if __name__ == "__main__":
    unittest.main()
