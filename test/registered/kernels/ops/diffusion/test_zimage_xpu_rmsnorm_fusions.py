"""Z-Image XPU BF16-native RMSNorm fusions (scale, tanh-gate residual and their chain).

The fusions need a sgl-kernel-xpu wheel that ships them; against an older wheel the block keeps the
eager chain and these cases skip.
"""

import unittest
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=30, suite="extra-test-1-gpu-xpu")

_MODULE = "sglang.multimodal_gen.runtime.models.dits.zimage"


def _has_ops() -> bool:
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        return False
    import sgl_kernel  # noqa: F401  (registers the sgl_kernel ops)

    return all(
        hasattr(torch.ops.sgl_kernel, name)
        for name in (
            "rmsnorm_scale",
            "rmsnorm_tanh_gate_residual",
            "rmsnorm_tanh_gate_residual_rmsnorm_scale",
        )
    )


@unittest.skipUnless(
    _has_ops(), "needs an Intel XPU and the sgl-kernel-xpu RMSNorm fusions"
)
class TestZImageXPURMSNormFusions(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)
        import sglang.multimodal_gen.runtime.models.dits.zimage as module

        self.module = module

    def _norm(self, hidden):
        norm = self.module.ZImageRMSNorm(hidden, eps=1e-5).to("xpu", torch.bfloat16)
        with torch.no_grad():
            norm.weight.copy_(torch.randn(hidden) * 0.5 + 1)
        return norm

    def _inputs(self, batch, seq_len, hidden):
        x = torch.randn(batch, seq_len, hidden, device="xpu", dtype=torch.bfloat16)
        residual = torch.randn_like(x)
        # chunks of one adaLN projection, as the block passes them: strided views
        packed = torch.randn(batch, 1, 4 * hidden, device="xpu", dtype=torch.bfloat16)
        gate, scale = packed.chunk(4, dim=2)[1], 1.0 + packed.chunk(4, dim=2)[0]
        return x, residual, gate, scale

    def test_scale_matches_eager_and_uses_kernel(self):
        module = self.module
        for batch, seq_len in ((1, 77), (2, 33)):
            norm = self._norm(3840)
            x, _, _, scale = self._inputs(batch, seq_len, 3840)
            expected = norm(x) * scale
            with patch(
                f"{_MODULE}.xpu_rmsnorm_scale", wraps=module.xpu_rmsnorm_scale
            ) as op:
                out = module.zimage_rmsnorm_scale(x, scale, norm, True)
            with self.subTest(batch=batch):
                op.assert_called_once()
                torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)

    def test_gate_residual_matches_eager_and_uses_kernel(self):
        module = self.module
        for batch, seq_len in ((1, 77), (2, 33)):
            norm = self._norm(3840)
            x, residual, gate, _ = self._inputs(batch, seq_len, 3840)
            expected = residual + torch.tanh(gate) * norm(x)
            with patch(
                f"{_MODULE}.xpu_rmsnorm_tanh_gate_residual",
                wraps=module.xpu_rmsnorm_tanh_gate_residual,
            ) as op:
                out = module.zimage_rmsnorm_tanh_mul_add(x, gate, residual, norm, True)
            with self.subTest(batch=batch):
                op.assert_called_once()
                torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)

    def test_chain_matches_eager_and_uses_kernel(self):
        module = self.module
        for batch, seq_len in ((1, 77), (2, 33)):
            norm, next_norm = self._norm(3840), self._norm(3840)
            x, residual, gate, scale = self._inputs(batch, seq_len, 3840)
            y_ref = residual + torch.tanh(gate) * norm(x)
            z_ref = next_norm(y_ref) * scale
            with patch(
                f"{_MODULE}.xpu_rmsnorm_tanh_gate_residual_rmsnorm_scale",
                wraps=module.xpu_rmsnorm_tanh_gate_residual_rmsnorm_scale,
            ) as op:
                y, z = module.zimage_rmsnorm_tanh_mul_add(
                    x, gate, residual, norm, True, scale, next_norm
                )
            with self.subTest(batch=batch):
                op.assert_called_once()
                torch.testing.assert_close(y, y_ref, rtol=1e-2, atol=1e-2)
                torch.testing.assert_close(z, z_ref, rtol=1e-2, atol=1e-2)

    def test_stands_down(self):
        module = self.module

        def chain(x, gate, residual, norm, scale, next_norm, enable_fused):
            return module.zimage_rmsnorm_tanh_mul_add(
                x, gate, residual, norm, enable_fused, scale, next_norm
            )

        norm, next_norm = self._norm(256), self._norm(256)
        x, residual, gate, scale = self._inputs(2, 8, 256)
        names = (
            "rmsnorm_scale",
            "rmsnorm_tanh_gate_residual",
            "rmsnorm_tanh_gate_residual_rmsnorm_scale",
        )
        patches = [patch(f"{_MODULE}.xpu_{name}") for name in names]
        ops = [p.start() for p in patches]
        self.addCleanup(lambda: [p.stop() for p in patches])
        cases = {
            "fusion_disabled": dict(
                args=(x, gate, residual, norm, scale, next_norm, False)
            ),
            "float32": dict(
                args=(
                    x.float(),
                    gate.float(),
                    residual.float(),
                    norm,
                    scale.float(),
                    next_norm,
                    True,
                )
            ),
            "non_contiguous_x": dict(
                args=(
                    torch.randn(2, 8, 512, device="xpu", dtype=torch.bfloat16)[
                        ..., :256
                    ],
                    gate,
                    residual,
                    norm,
                    scale,
                    next_norm,
                    True,
                )
            ),
        }
        # A strided x skips the first two fusions; the eager gate residual is a fresh contiguous
        # tensor, so the scale that follows may still take its own kernel.
        may_run = {"non_contiguous_x": {0}}
        for name, case in cases.items():
            with self.subTest(name):
                for op in ops:
                    op.reset_mock()
                chain(*case["args"])
                for index, op in enumerate(ops):
                    if index not in may_run.get(name, set()):
                        op.assert_not_called()


if __name__ == "__main__":
    unittest.main()
