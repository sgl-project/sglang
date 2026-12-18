import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
maybe_stub_sgl_kernel()

from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.speculative.multi_layer_eagle_worker_v2 import (
    draft_step_capture_mode,
)


class TestMultiLayerEagleCaptureMode(CustomTestCase):
    def test_last_chain_depth_captures_nothing(self):
        modes = [
            draft_step_capture_mode(
                chain_mtp_hidden_states=True,
                step=step,
                num_steps=3,
                mode=CaptureHiddenMode.FULL,
            )
            for step in range(3)
        ]
        self.assertEqual(
            modes,
            [CaptureHiddenMode.FULL, CaptureHiddenMode.FULL, CaptureHiddenMode.NULL],
        )

    def test_non_chain_depths_keep_their_mode(self):
        self.assertEqual(
            draft_step_capture_mode(
                chain_mtp_hidden_states=False,
                step=2,
                num_steps=3,
                mode=CaptureHiddenMode.LAST,
            ),
            CaptureHiddenMode.LAST,
        )


if __name__ == "__main__":
    unittest.main()
