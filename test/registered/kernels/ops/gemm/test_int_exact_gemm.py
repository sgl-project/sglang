"""Exactness of the int_exact int8 GEMM and row quantization: bit-equal to an exact
integer reference, and to themselves for every split-K path."""

import itertools
import unittest

import torch

from sglang.kernels.ops.gemm.int_exact_gemm import (
    atomic_split_k_workspace_shape,
    int_exact_gemm,
    split_k_workspace_numel,
)
from sglang.kernels.ops.quantization.int_exact_quant import int_exact_quant8
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")


def _div(a, c):
    # torch divides by a Python scalar as a multiply by its reciprocal (not correctly
    # rounded); the kernels divide correctly rounded, so the reference divides by a tensor.
    return torch.div(a, torch.full_like(a, float(c)))


def _quant8_reference(x):
    x = x.float()
    x = torch.where(x.abs() < torch.finfo(torch.float32).tiny, torch.zeros_like(x), x)
    amax = x.abs().amax(-1)
    s = torch.where(amax > 0, _div(amax, 127.0), torch.ones_like(amax))
    s = s.clamp(min=torch.finfo(torch.float32).tiny)
    q = torch.clamp(torch.round(x / s.unsqueeze(-1)), -127, 127).to(torch.int8)
    return q, s


def _gemm_reference(a8, sa, w8, sw, out_dtype, bias):
    # Integer products summed in fp64 stay below 2^53: exact in any order.
    acc = a8.double() @ w8.double().t()
    out = (acc.float() * sa[:, None]) * sw[None, :]
    if bias is not None:
        out = out + bias.float()[None, :]
    return out.to(out_dtype)


def _bits(t):
    return t.view(torch.int16) if t.element_size() == 2 else t.view(torch.int32)


class TestIntExactGemm(CustomTestCase):
    def test_quant8_matches_reference(self):
        torch.manual_seed(0)
        for rows, width in ((1, 4096), (7, 2880), (64, 12288)):
            x = torch.randn(rows, width, device="cuda").bfloat16()
            x[0, :5] = 0.0
            q, s = int_exact_quant8(x)
            q_ref, s_ref = _quant8_reference(x)
            self.assertTrue(torch.equal(q, q_ref))
            self.assertTrue(torch.equal(_bits(s), _bits(s_ref)))

    def test_gemm_matches_integer_reference_on_every_path(self):
        torch.manual_seed(0)
        shapes = itertools.product(
            (1, 4, 16, 33, 64, 300), ((4096, 4096), (12288, 4096))
        )
        for M, (K, N) in shapes:
            a8 = torch.randint(-127, 128, (M, K), dtype=torch.int8, device="cuda")
            w8 = torch.randint(-127, 128, (N, K), dtype=torch.int8, device="cuda")
            sa = torch.rand(M, device="cuda") + 0.01
            sw = torch.rand(N, device="cuda") + 0.01
            bias = torch.randn(N, device="cuda").bfloat16()
            for out_dtype, b in ((torch.bfloat16, None), (torch.float32, bias)):
                ref = _gemm_reference(a8, sa, w8, sw, out_dtype, b)
                split = torch.empty(
                    split_k_workspace_numel(N), dtype=torch.int32, device="cuda"
                )
                atomic = torch.zeros(
                    atomic_split_k_workspace_shape(N), dtype=torch.int32, device="cuda"
                )
                for workspaces in ((None, None), (split, None), (split, atomic)):
                    out = int_exact_gemm(
                        a8,
                        sa,
                        w8,
                        sw,
                        out_dtype=out_dtype,
                        bias=b,
                        split_workspace=workspaces[0],
                        atomic_workspace=workspaces[1],
                    )
                    self.assertTrue(
                        torch.equal(_bits(out), _bits(ref)), f"M={M} K={K} N={N}"
                    )
                self.assertEqual(int(atomic.abs().sum()), 0)  # left zero

    def test_row_does_not_depend_on_batch(self):
        torch.manual_seed(0)
        K, N = 4096, 6144
        w8 = torch.randint(-127, 128, (N, K), dtype=torch.int8, device="cuda")
        sw = torch.rand(N, device="cuda") + 0.01
        x = torch.randn(256, K, device="cuda").bfloat16()
        split = torch.empty(
            split_k_workspace_numel(N), dtype=torch.int32, device="cuda"
        )
        atomic = torch.zeros(
            atomic_split_k_workspace_shape(N), dtype=torch.int32, device="cuda"
        )

        def gemm(rows):
            a8, sa = int_exact_quant8(rows)
            return int_exact_gemm(
                a8,
                sa,
                w8,
                sw,
                out_dtype=torch.bfloat16,
                split_workspace=split,
                atomic_workspace=atomic,
            )

        alone = gemm(x[:1])
        for batch in (2, 16, 64, 256):
            self.assertTrue(torch.equal(_bits(gemm(x[:batch])[:1]), _bits(alone)))


if __name__ == "__main__":
    unittest.main()
