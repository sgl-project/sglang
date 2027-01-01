import unittest

import torch

from sglang.kernels.ops.layernorm.iquest_rmsnorm import (
    can_use_iquest_rmsnorm,
    iquest_rmsnorm,
)
from sglang.srt.models.iquest_q1 import IQuestQ1RMSNorm
from sglang.srt.utils import is_cuda
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=20, stage="base-a-jit-kernel-unit", runner_config="amd")


def _torch_reference(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    input_dtype = x.dtype
    x_fp32 = x.to(torch.float32)
    variance = x_fp32.pow(2).mean(-1, keepdim=True)
    x_norm = x_fp32 * torch.rsqrt(variance + eps)
    return (weight * x_norm).to(input_dtype)


class TestIQuestQ1RMSNorm(CustomTestCase):
    def _assert_matches(self, actual: torch.Tensor, expected: torch.Tensor):
        if is_cuda():
            # On CUDA, the reduction tree matches PyTorch's Reduce.cuh bit for bit.
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        else:
            rtol = (
                1e-5 if actual.dtype == torch.float32 else torch.finfo(actual.dtype).eps
            )
            torch.testing.assert_close(actual, expected, rtol=rtol, atol=1e-6)

    def test_contiguous_shapes_and_mixed_dtypes(self):
        torch.manual_seed(17)
        eps = 1e-6
        cases = [
            ((0, 3072), torch.bfloat16, torch.bfloat16),
            ((1, 128), torch.bfloat16, torch.bfloat16),
            ((1, 3072), torch.bfloat16, torch.bfloat16),
            ((3, 3072), torch.bfloat16, torch.bfloat16),
            ((7, 3072), torch.bfloat16, torch.bfloat16),
            ((15, 3072), torch.bfloat16, torch.bfloat16),
            ((16, 3072), torch.bfloat16, torch.bfloat16),
            ((256, 3072), torch.bfloat16, torch.bfloat16),
            ((64, 4096), torch.bfloat16, torch.bfloat16),
            ((33, 384), torch.float16, torch.float16),
            # MTP draft passes FP32 residual tensors with BF16 weights.
            ((1, 3072), torch.float32, torch.bfloat16),
            ((37, 3072), torch.float32, torch.bfloat16),
            ((19, 128), torch.float32, torch.float32),
        ]
        for shape, x_dtype, w_dtype in cases:
            with self.subTest(shape=shape, x_dtype=x_dtype, w_dtype=w_dtype):
                x = torch.randn(shape, device="cuda", dtype=x_dtype)
                weight = torch.randn(shape[-1], device="cuda", dtype=w_dtype)
                expected = _torch_reference(x, weight, eps)
                actual = iquest_rmsnorm(x, weight, eps)
                self.assertEqual(actual.shape, x.shape)
                self.assertEqual(actual.dtype, x.dtype)
                self.assertTrue(actual.is_contiguous())
                self._assert_matches(actual, expected)

    def test_strided_qkv_head_slices_and_2d_views(self):
        torch.manual_seed(29)
        eps = 1e-6
        num_q_heads, num_kv_heads, head_dim = 6, 1, 128
        q_size = num_q_heads * head_dim
        kv_size = num_kv_heads * head_dim
        q_w = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16)
        k_w = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16)
        w2d = torch.randn(q_size, device="cuda", dtype=torch.bfloat16)

        for num_tokens in (0, 1, 7, 64, 512):
            with self.subTest(num_tokens=num_tokens):
                qkv = torch.randn(
                    num_tokens,
                    q_size + 2 * kv_size,
                    device="cuda",
                    dtype=torch.bfloat16,
                )
                q, k, _ = qkv.split([q_size, kv_size, kv_size], dim=-1)
                q3 = q.view(num_tokens, num_q_heads, head_dim)
                k3 = k.view(num_tokens, num_kv_heads, head_dim)
                if num_tokens > 1:
                    self.assertFalse(q3.is_contiguous())
                    self.assertFalse(k3.is_contiguous())
                    self.assertFalse(q.is_contiguous())

                self._assert_matches(
                    iquest_rmsnorm(q3, q_w, eps), _torch_reference(q3, q_w, eps)
                )
                self._assert_matches(
                    iquest_rmsnorm(k3, k_w, eps), _torch_reference(k3, k_w, eps)
                )
                self._assert_matches(
                    iquest_rmsnorm(q, w2d, eps), _torch_reference(q, w2d, eps)
                )

    def test_module_and_fallback_paths(self):
        torch.manual_seed(41)
        eps = 1e-6
        # Supported CUDA path through IQuestQ1RMSNorm.
        norm = IQuestQ1RMSNorm(3072, eps=eps).to(device="cuda", dtype=torch.bfloat16)
        norm.weight.data.normal_()
        x = torch.randn(17, 3072, device="cuda", dtype=torch.float32)
        self._assert_matches(norm(x), _torch_reference(x, norm.weight, eps))

        # Non-multiple-of-128 width falls back cleanly to eager PyTorch.
        norm_small = IQuestQ1RMSNorm(80, eps=eps).to(
            device="cuda", dtype=torch.bfloat16
        )
        norm_small.weight.data.normal_()
        x_small = torch.randn(5, 80, device="cuda", dtype=torch.bfloat16)
        self.assertFalse(can_use_iquest_rmsnorm(x_small, norm_small.weight))
        torch.testing.assert_close(
            norm_small(x_small),
            _torch_reference(x_small, norm_small.weight, eps),
            rtol=0,
            atol=0,
        )

        # Column-strided input falls back cleanly to eager PyTorch.
        x_col = torch.randn(5, 256, device="cuda", dtype=torch.bfloat16)[:, ::2]
        w_128 = torch.randn(128, device="cuda", dtype=torch.bfloat16)
        self.assertFalse(can_use_iquest_rmsnorm(x_col, w_128))


if __name__ == "__main__":
    unittest.main()
