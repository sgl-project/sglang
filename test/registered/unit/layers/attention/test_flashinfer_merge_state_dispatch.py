"""FlashInfer MergeState only supports head_dim in {64, 128, 256}.

Other sizes (96 for Phi-3.5-mini, 80 for StableLM-3B) must fall back to the
Triton merge_state instead of crashing in the CUDA kernel.
"""

import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.attention.flashinfer_backend import (  # noqa: E402
    _use_flashinfer_merge_state,
)

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestFlashInferMergeStateDispatch(CustomTestCase):
    def test_unsupported_head_dims_fall_back(self):
        for head_dim in (32, 80, 96, 192):
            self.assertFalse(_use_flashinfer_merge_state(head_dim, 8, 2), head_dim)

    def test_supported_head_dims_use_flashinfer(self):
        for head_dim in (64, 128, 256):
            self.assertTrue(_use_flashinfer_merge_state(head_dim, 8, 2), head_dim)

    def test_too_many_heads_still_falls_back(self):
        self.assertFalse(_use_flashinfer_merge_state(128, 10_000, 2))


if __name__ == "__main__":
    unittest.main()
