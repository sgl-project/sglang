import unittest

import torch
import torch.nn.functional as F

from sglang.kernels.ops.gemm.hc_mix import (
    _balanced_persistent_grid,
    fused_hc_mix,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _reference(x, down, up):
    x = x.double()
    gates = torch.sigmoid(F.linear(F.silu(F.linear(x, down.double()) / 4), up.double()))
    return (gates.reshape(-1, 4, 2560) * x.reshape(-1, 4, 2560)).mean(1)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 12,
    "SM120 launch configuration",
)
class TestHcMixSm120(CustomTestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.down = torch.randn(320, 10240, device="cuda", dtype=torch.bfloat16) * 0.02
        self.up = torch.randn(10240, 320, device="cuda", dtype=torch.bfloat16) * 0.02

    def test_decode_and_verify_rows(self):
        for rows in (1, 4, 7, 16):
            with self.subTest(rows=rows):
                x = torch.randn(rows, 10240, device="cuda", dtype=torch.bfloat16)
                out = fused_hc_mix(x, self.down, self.up, 4, 2560)
                torch.testing.assert_close(
                    out.double(),
                    _reference(x, self.down, self.up),
                    rtol=1e-2,
                    atol=5e-3,
                )

    def test_graph_replay_with_changing_inputs(self):
        """Each replay must clear its partial sums and reset all barrier counters."""
        x = torch.randn(4, 10240, device="cuda", dtype=torch.bfloat16)
        for _ in range(3):
            fused_hc_mix(x, self.down, self.up, 4, 2560)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = fused_hc_mix(x, self.down, self.up, 4, 2560)
        for step in range(8):
            x.copy_(torch.randn_like(x) * (0.5 + step / 8))
            graph.replay()
            torch.testing.assert_close(
                out.double(),
                _reference(x, self.down, self.up),
                rtol=1e-2,
                atol=5e-3,
            )

    def test_grid_preserves_iteration_bounds(self):
        # Reducing the grid any further must add an iteration to at least
        # one phase. Staying within the SM count preserves barrier residency.
        for sms in (28, 56, 84, 128, 148, 170, 188):
            for down, up in ((40, 80), (400, 80), (800, 160), (1280, 256)):
                with self.subTest(sms=sms, down=down, up=up):
                    grid = _balanced_persistent_grid(sms, down, up)
                    self.assertLessEqual(grid, sms)
                    self.assertGreaterEqual(grid, 1)
                    bounds = tuple((t + sms - 1) // sms for t in (down, up))
                    self.assertEqual(
                        tuple((t + grid - 1) // grid for t in (down, up)), bounds
                    )
                    if grid > 1:
                        self.assertTrue(
                            any(
                                (t + grid - 2) // (grid - 1) > bound
                                for t, bound in zip((down, up), bounds)
                            )
                        )


if __name__ == "__main__":
    unittest.main()
