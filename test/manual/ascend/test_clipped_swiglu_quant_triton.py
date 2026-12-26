"""Live Ascend NPU parity checks for fused Triton MoE activation kernels.

Verifies numerical agreement against the CPU eager reference across 3D
low-latency decode buffers (including NaN-poisoned inactive capacity slots),
non-contiguous 2D views constructed on NPU, wide H > 2048 multi-tile shapes,
edge cases, and NPUSwigluStepAndMul._swiglustep_and_mul.
"""

import unittest

import torch

from sglang.srt.hardware_backend.npu.moe.activation import (
    NPUSwigluStepAndMul,
    _clipped_swiglu_quant,
)
from sglang.srt.utils.device import is_npu


@unittest.skipUnless(is_npu(), "Ascend NPU is required")
class TestClippedSwigluQuantTritonNPU(unittest.TestCase):
    def _assert_clipped_parity(
        self,
        hidden_npu: torch.Tensor,
        limit: float,
        group_list_npu: torch.Tensor | None = None,
        group_list_type: int = 1,
    ) -> None:
        gl_cpu = None if group_list_npu is None else group_list_npu.cpu()
        q_ref, s_ref = _clipped_swiglu_quant(
            hidden_npu.cpu(), limit, gl_cpu, group_list_type
        )
        q_npu, s_npu = _clipped_swiglu_quant(
            hidden_npu, limit, group_list_npu, group_list_type
        )

        self.assertEqual(q_npu.shape, q_ref.shape)
        self.assertEqual(q_npu.dtype, torch.int8)
        self.assertEqual(s_npu.shape, s_ref.shape)
        self.assertEqual(s_npu.dtype, torch.float32)

        q_out = q_npu.cpu()
        s_out = s_npu.cpu()
        self.assertTrue(torch.isfinite(s_out).all())
        if q_out.numel() > 0:
            max_q_diff = int(
                (q_out.to(torch.int16) - q_ref.to(torch.int16)).abs().max()
            )
            self.assertLessEqual(max_q_diff, 1)
        torch.testing.assert_close(s_out, s_ref, rtol=1e-4, atol=1e-30)

    def test_3d_low_latency_poisoned_inactive_rows(self):
        torch.manual_seed(0)
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            for group_list_type in (1, 0):
                for shape, counts_list in (
                    ((8, 16, 4096), [0, 3, 16, 1, 0, 7, 12, 4]),
                    ((4, 1, 256), [1, 0, 1, 0]),
                ):
                    with self.subTest(
                        dtype=dtype, group_list_type=group_list_type, shape=shape
                    ):
                        e_dim, c_dim, _ = shape
                        x = (torch.randn(shape, dtype=dtype) * 2.5).to("npu")
                        counts = torch.tensor(counts_list, dtype=torch.int32)
                        for e in range(e_dim):
                            vc = int(counts[e].item())
                            if vc < c_dim:
                                x[e, vc:] = float("nan")
                        gl = (counts.cumsum(0) if group_list_type == 0 else counts).to(
                            "npu"
                        )
                        self._assert_clipped_parity(x, 7.0, gl, group_list_type)

    def test_2d_strided_ungrouped_1d_and_wide_multitile(self):
        torch.manual_seed(1)
        # Row-strided 2D (zero-copy) and non-contiguous group_list on NPU
        base_npu = (torch.randn(64, 5120, dtype=torch.bfloat16) * 2.5).to("npu")
        row_strided = base_npu[:, :4096]
        row_strided[44:] = float("nan")
        self.assertFalse(row_strided.is_contiguous())
        self.assertEqual(row_strided.stride(-1), 1)
        gl_raw = torch.tensor(
            [10, 99, 0, 99, 14, 99, 12, 99, 8, 99], dtype=torch.int32, device="npu"
        )
        counts = gl_raw[::2]
        self.assertFalse(counts.is_contiguous())
        self._assert_clipped_parity(row_strided, 7.0, counts, 1)
        self._assert_clipped_parity(row_strided, 7.0, counts.cumsum(0), 0)

        # Inner-strided 2D (DMA contiguous normalization) on NPU
        inner_strided = (
            (torch.randn(4096, 64, dtype=torch.bfloat16) * 2.5)
            .to("npu")
            .transpose(0, 1)
        )
        inner_strided[44:] = float("nan")
        self.assertNotEqual(inner_strided.stride(-1), 1)
        self._assert_clipped_parity(inner_strided, 7.0, counts, 1)

        # Ungrouped 2D, M == 1, 1D, and wide H > 2048 multi-tile
        for shape in ((128, 4096), (1, 4096), (256,), (16, 14336)):
            with self.subTest(shape=shape):
                x = (torch.randn(shape, dtype=torch.bfloat16) * 2.5).to("npu")
                self._assert_clipped_parity(x, 7.0, None, 1)

        # Empty group_list and negative limit fallback
        x_small = torch.randn(4, 128, dtype=torch.bfloat16).to("npu")
        self._assert_clipped_parity(
            x_small, 7.0, torch.empty((0,), dtype=torch.int32, device="npu"), 1
        )
        self._assert_clipped_parity(x_small, -1.0, None, 1)

    def test_swiglustep_and_mul_parity(self):
        torch.manual_seed(2)
        for shape in ((64, 4096), (8, 16, 4096), (16, 14336)):
            with self.subTest(shape=shape):
                x_cpu = torch.randn(shape, dtype=torch.bfloat16) * 3.0
                ref = NPUSwigluStepAndMul._swiglustep_and_mul(x_cpu, limit=7.0)
                out = NPUSwigluStepAndMul._swiglustep_and_mul(
                    x_cpu.to("npu"), limit=7.0
                ).cpu()
                self.assertEqual(out.shape, ref.shape)
                self.assertEqual(out.dtype, ref.dtype)
                torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    unittest.main()
