"""Unit tests for fused DeepSeek-V4.1 vision FP32 RMSNorm and 2D rotary operators."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.models import deepseek_v41_vit as vit_mod
from sglang.srt.models.deepseek_v41_vit import (
    _get_vision_cos_sin_on_device,
    _rms_norm,
    apply_rotary,
    apply_vision_rotary,
    get_vision_cos_sin,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _reference_fp32_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    orig_dtype = x.dtype
    xf = x.to(torch.float32)
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    out = xf * torch.rsqrt(var + eps) * weight
    return out.to(orig_dtype)


class TestDeepseekV41VitOps(CustomTestCase):
    def test_rms_norm_preserves_fp32_state_dict_and_matches_reference(self) -> None:
        torch.manual_seed(0)
        dim = 1024
        norm = _rms_norm(dim)
        state = norm.state_dict()
        self.assertEqual(list(state.keys()), ["weight"])
        self.assertEqual(state["weight"].shape, (dim,))
        self.assertEqual(state["weight"].dtype, torch.float32)

        with torch.no_grad():
            norm.weight.copy_(torch.randn(dim, dtype=torch.float32) * 0.5 + 1.0)

        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for dev in devices:
            mod = norm.to(dev)
            for dtype, atol in ((torch.bfloat16, 1.6e-2), (torch.float32, 1e-6)):
                x = torch.randn(197, dim, device=dev, dtype=dtype)
                got = mod(x)
                ref = _reference_fp32_rmsnorm(x, mod.weight)
                self.assertEqual(got.dtype, dtype)
                torch.testing.assert_close(got, ref, atol=atol, rtol=1e-2)

    def test_apply_vision_rotary_matches_fp32_reference_and_caches_cos_sin(
        self,
    ) -> None:
        torch.manual_seed(42)
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for dev in devices:
            target_dev = torch.device(dev)
            c1, s1 = _get_vision_cos_sin_on_device(14, 14, 32, 10000.0, target_dev)
            c2, s2 = _get_vision_cos_sin_on_device(14, 14, 32, 10000.0, target_dev)
            self.assertEqual(c1.data_ptr(), c2.data_ptr())
            self.assertEqual(s1.data_ptr(), s2.data_ptr())

            for n_h, n_w, n_heads, rope_dim in ((14, 14, 16, 32), (7, 9, 8, 24)):
                num_tokens = n_h * n_w
                head_dim = rope_dim * 2
                cos, sin = get_vision_cos_sin(n_h, n_w, rope_dim, 10000.0)
                cos_d = cos.to(dev)
                sin_d = sin.to(dev)

                q = torch.randn(
                    num_tokens, n_heads, head_dim, device=dev, dtype=torch.bfloat16
                )
                k = torch.randn(
                    num_tokens, n_heads, head_dim, device=dev, dtype=torch.bfloat16
                )
                got_q, got_k = apply_vision_rotary(
                    q, k, (cos_d, sin_d), (1, num_tokens, n_heads * head_dim)
                )
                ref_q = apply_rotary(q, cos_d, sin_d)
                ref_k = apply_rotary(k, cos_d, sin_d)
                torch.testing.assert_close(got_q, ref_q, atol=1.6e-2, rtol=1e-2)
                torch.testing.assert_close(got_k, ref_k, atol=1.6e-2, rtol=1e-2)

                # Non-contiguous views must also match.
                q_nc = q.transpose(0, 1).contiguous().transpose(0, 1)
                k_nc = k.transpose(0, 1).contiguous().transpose(0, 1)
                got_q_nc, got_k_nc = apply_vision_rotary(
                    q_nc, k_nc, (cos_d, sin_d), (1, num_tokens, n_heads * head_dim)
                )
                torch.testing.assert_close(got_q_nc, ref_q, atol=1.6e-2, rtol=1e-2)
                torch.testing.assert_close(got_k_nc, ref_k, atol=1.6e-2, rtol=1e-2)

    def test_triton_dispatch_launcher_and_zero_row_guard(self) -> None:
        launched = {}

        class _FakeKernel:
            def __getitem__(self, grid):
                def _call(
                    q_c, k_c, cos_c, sin_c, q_out, k_out, total_rows, n_heads, **kw
                ):
                    launched["grid"] = grid
                    launched["total_rows"] = total_rows
                    launched["n_heads"] = n_heads
                    launched["kw"] = kw
                    q_out.copy_(apply_rotary(q_c, cos_c, sin_c))
                    k_out.copy_(apply_rotary(k_c, cos_c, sin_c))

                return _call

        class _CudaLikeTensor(torch.Tensor):
            @property
            def is_cuda(self):  # type: ignore[override]
                return True

        fake_triton = SimpleNamespace(
            next_power_of_2=lambda n: 1 << (n - 1).bit_length(),
            cdiv=lambda a, b: (a + b - 1) // b,
        )
        cos, sin = get_vision_cos_sin(4, 4, 16, 10000.0)
        q = torch.randn(16, 8, 32, dtype=torch.bfloat16).as_subclass(_CudaLikeTensor)
        k = torch.randn(16, 8, 32, dtype=torch.bfloat16).as_subclass(_CudaLikeTensor)
        with (
            patch.object(vit_mod, "_HAS_TRITON", True),
            patch.object(vit_mod, "triton", fake_triton, create=True),
            patch.object(
                vit_mod, "_vision_qk_rotary_kernel", _FakeKernel(), create=True
            ),
        ):
            q_out, k_out = apply_vision_rotary(q, k, (cos, sin), (1, 16, 256))
            self.assertEqual(launched["grid"], (32,))
            self.assertEqual(launched["total_rows"], 128)
            self.assertEqual(launched["kw"]["half_dim"], 16)
            torch.testing.assert_close(q_out, apply_rotary(q, cos, sin))
            torch.testing.assert_close(k_out, apply_rotary(k, cos, sin))

            # Zero-token guard returns cloned empty tensors without launching kernel.
            launched.clear()
            q_empty = torch.empty((0, 8, 32), dtype=torch.bfloat16).as_subclass(
                _CudaLikeTensor
            )
            k_empty = torch.empty((0, 8, 32), dtype=torch.bfloat16).as_subclass(
                _CudaLikeTensor
            )
            qe_out, ke_out = apply_vision_rotary(
                q_empty, k_empty, (cos[:0], sin[:0]), (1, 0, 256)
            )
            self.assertEqual(qe_out.shape, (0, 8, 32))
            self.assertEqual(ke_out.shape, (0, 8, 32))
            self.assertEqual(launched, {})


if __name__ == "__main__":
    unittest.main()
