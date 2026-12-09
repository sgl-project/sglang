"""CUDA parity of indexed convolution, including short contexts and strided input."""

import unittest

import torch

from sglang.kernels.ops.pplx_isolated_conv import isolated_conv, reference
from sglang.srt.layers.attention.pplx_isolated import build_layout
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="extra-a", runner_config="1-gpu-small")


@unittest.skipUnless(
    torch.cuda.is_available(), "requires CUDA; CPU is not a GPU parity check"
)
class IsolatedConvTests(unittest.TestCase):
    def test_dtypes_strides_and_segment_boundaries(self):
        torch.manual_seed(123)
        ids = [1, 9, 2, 8, 8, 3, 4, 8, 9, 8]
        with torch.inference_mode():
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                for channels in (1, 7, 65):
                    for taps in (1, 2, 4):
                        layout = build_layout(ids, [8, 2], 9, 8, taps, "cuda")
                        x = torch.randn(
                            len(ids), channels, device="cuda", dtype=dtype
                        ).T.unsqueeze(0)
                        weight = torch.randn(channels, taps, device="cuda", dtype=dtype)
                        for value in (x, x.contiguous()):
                            for activation in (None, "silu"):
                                with self.subTest(
                                    dtype=dtype,
                                    channels=channels,
                                    taps=taps,
                                    activation=activation,
                                ):
                                    actual = isolated_conv(
                                        value, weight, layout.prev, activation
                                    )
                                    expected = reference(
                                        value, weight, layout.prev, activation
                                    )
                                    torch.testing.assert_close(
                                        actual,
                                        expected,
                                        atol=2e-6 if dtype == torch.float32 else 0.02,
                                        rtol=2e-6 if dtype == torch.float32 else 0.01,
                                    )


if __name__ == "__main__":
    unittest.main()
