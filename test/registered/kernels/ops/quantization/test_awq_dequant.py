# Adapted from https://github.com/vllm-project/vllm/blob/main/tests/kernels/quantization/test_awq_triton.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
unittest version of the AWQ Triton kernel tests.

Run with:
    python -m unittest test_awq_dequant.py
"""

import unittest

import torch

from sglang.kernels.ops.quantization.awq_triton import (
    AWQ_TRITON_SUPPORTED_GROUP_SIZES,
    awq_dequantize_triton,
)
from sglang.srt.utils import get_device
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=2, suite="base-a-test-1-gpu-small-amd")

device = get_device()


def reverse_awq_order(t: torch.Tensor) -> torch.Tensor:
    bits = 4
    AWQ_REVERSE_ORDER = [0, 4, 1, 5, 2, 6, 3, 7]
    idx = torch.arange(t.shape[-1], dtype=torch.int32, device=t.device)
    idx = idx.view(-1, 32 // bits)[:, AWQ_REVERSE_ORDER].view(-1)
    return (t[:, idx] & 0xF).contiguous()


def awq_dequantize_torch(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    if group_size == -1:
        group_size = qweight.shape[0]

    bits = 4
    shifts = torch.arange(0, 32, bits, device=qzeros.device)

    iweights = torch.bitwise_right_shift(qweight[:, :, None], shifts[None, None, :]).to(
        torch.int8
    )
    iweights = reverse_awq_order(iweights.view(iweights.shape[0], -1))

    zeros = torch.bitwise_right_shift(qzeros[:, :, None], shifts[None, None, :]).to(
        torch.int8
    )
    zeros = reverse_awq_order(zeros.view(qzeros.shape[0], -1))

    iweights = torch.bitwise_and(iweights, (2**bits) - 1)
    zeros = torch.bitwise_and(zeros, (2**bits) - 1)

    scales = scales.repeat_interleave(group_size, dim=0)
    zeros = zeros.repeat_interleave(group_size, dim=0)
    return (iweights - zeros) * scales


class TestAWQTriton(CustomTestCase):
    def test_dequantize_group_boundaries_and_strides(self):
        """Each row must use its own group's parameters, including on column slices."""
        qweight = torch.zeros((64, 64), dtype=torch.int32, device=device)[:, 16:48]
        zeros = torch.zeros((2, 64), dtype=torch.int32, device=device)[:, 16:48]
        scales = torch.zeros((2, 512), dtype=torch.float16, device=device)[:, 128:384]
        qweight.fill_(0x55555555)
        zeros[0].fill_(0x11111111)
        zeros[1].fill_(0x22222222)
        scales[0].fill_(1)
        scales[1].fill_(2)

        inputs = (qweight, scales, zeros)
        contiguous = tuple(t.contiguous() for t in inputs)
        expected = awq_dequantize_torch(*contiguous, group_size=32)
        for layout, block_size_y in (
            ("contiguous", 32),
            ("contiguous", 64),
            ("qweight", 32),
            ("scales", 32),
            ("zeros", 32),
        ):
            with self.subTest(layout=layout, block_size_y=block_size_y):
                actual = awq_dequantize_triton(
                    qweight if layout == "qweight" else contiguous[0],
                    scales if layout == "scales" else contiguous[1],
                    zeros if layout == "zeros" else contiguous[2],
                    block_size_y=block_size_y,
                )
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        # Interleave logical columns with padding to exercise non-unit inner strides.
        interleaved = tuple(
            torch.stack((t, torch.zeros_like(t)), dim=-1).flatten(1)[:, ::2]
            for t in inputs
        )
        actual = awq_dequantize_triton(*interleaved, block_size_y=64)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_dequantize(self):
        rows_list = [3584, 18944, 128, 256, 512, 1024]
        cols_list = [448, 576, 4736, 16, 32, 64, 128]

        for qweight_rows in rows_list:
            for qweight_cols in cols_list:
                for group_size in AWQ_TRITON_SUPPORTED_GROUP_SIZES:
                    with self.subTest(
                        rows=qweight_rows, cols=qweight_cols, g=group_size
                    ):
                        self._run_dequant_case(
                            qweight_rows=qweight_rows,
                            qweight_cols=qweight_cols,
                            group_size=group_size,
                        )

    def _run_dequant_case(self, qweight_rows, qweight_cols, group_size):
        if group_size == -1:
            group_size = qweight_rows

        torch.manual_seed(0)

        qweight = torch.randint(
            0,
            torch.iinfo(torch.int32).max,
            (qweight_rows, qweight_cols),
            dtype=torch.int32,
            device=device,
        )
        scales = torch.rand(
            qweight_rows // group_size,
            qweight_cols * 8,
            dtype=torch.float16,
            device=device,
        )
        zeros = torch.randint(
            0,
            torch.iinfo(torch.int32).max,
            (qweight_rows // group_size, qweight_cols),
            dtype=torch.int32,
            device=device,
        )

        ref = awq_dequantize_torch(qweight, scales, zeros, group_size)
        tri = awq_dequantize_triton(qweight, scales, zeros)

        # sanity
        self.assertFalse(torch.any(torch.isinf(tri)) or torch.any(torch.isnan(tri)))
        torch.testing.assert_close(ref, tri)


if __name__ == "__main__":
    unittest.main(verbosity=2)
