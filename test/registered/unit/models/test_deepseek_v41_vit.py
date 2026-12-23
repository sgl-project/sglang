import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from sglang.srt.models.deepseek_v41_vit import MLP, Aligner
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestVisionMLP(CustomTestCase):
    def _check_mlp(self, device, dtype):
        torch.manual_seed(42)
        mlp = MLP(SimpleNamespace(vision_dim=32, vision_inter_dim=64)).to(device, dtype)
        self.assertEqual(set(mlp.state_dict()), {"w1.weight", "w2.weight"})
        for n in (0, 1, 37):
            x = torch.randn(n, 32, device=device, dtype=dtype)
            gate, up = mlp.w1(x).chunk(2, dim=-1)
            expected = mlp.w2(F.silu(gate) * up)
            tol = torch.finfo(dtype).eps if device == "cuda" else 0
            torch.testing.assert_close(mlp(x), expected, rtol=tol, atol=tol)

    def test_native_mlp(self):
        self._check_mlp("cpu", torch.float32)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_fused_mlp(self):
        for dtype in (torch.bfloat16, torch.float16):
            self._check_mlp("cuda", dtype)


class TestVisionAligner(CustomTestCase):
    def test_patch_order_matches_unfold(self):
        for h, w, r in (
            (4, 6, 2),
            (3, 6, 2),
            (6, 5, 2),
            (1, 1, 3),
            (3, 5, 1),
            (7, 8, 3),
        ):
            with self.subTest(h=h, w=w, r=r):
                args = SimpleNamespace(vision_dim=4, vision_downsample_ratio=r, dim=8)
                aligner = Aligner(args)
                x = torch.arange(h * w * 4, dtype=torch.float32).view(h * w, 4)
                chw = x.view(h, w, 4).permute(2, 0, 1)
                padded = F.pad(chw, (0, -w % r, 0, -h % r))
                expected = F.unfold(padded, r, stride=r).t()
                inputs = []
                aligner.w1.register_forward_pre_hook(
                    lambda _, args: inputs.append(args[0])
                )
                aligner(x, h, w)
                torch.testing.assert_close(inputs[0], expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
