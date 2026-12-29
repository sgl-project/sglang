"""Packed QKV normalization and Gemma4 fused RMSNorm parity and int64 offset tests."""

import unittest

import torch

from sglang.kernels.ops.attention.gemma_qkv_norm_rope import gemma_qkv_norm_rope
from sglang.kernels.ops.layernorm.gemma4_fused_ops import (
    gemma_dual_rmsnorm_residual_scalar,
    gemma_qkv_rmsnorm,
    gemma_rmsnorm_residual_scalar,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")


def _rmsnorm_ref(x: torch.Tensor, weight: torch.Tensor | float, eps: float = 1e-6):
    x_f32 = x.float()
    normed = x_f32 * torch.rsqrt(x_f32.square().mean(dim=-1, keepdim=True) + eps)
    if isinstance(weight, torch.Tensor):
        normed = normed * weight.float()
    return normed


def _partial_neox_rope_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    cache: torch.Tensor,
    positions: torch.Tensor,
    num_heads: int,
    head_dim: int,
    rotary_dim: int,
    eps: float,
) -> torch.Tensor:
    out_dtype = x.dtype
    x_3d = x.reshape(-1, num_heads, head_dim)
    normed = _rmsnorm_ref(x_3d, weight, eps).to(out_dtype).float()
    half = rotary_dim // 2
    cs = cache[positions].float()
    cos = cs[:, :half].unsqueeze(1)
    sin = cs[:, half:rotary_dim].unsqueeze(1)
    x1 = normed[:, :, :half]
    x2 = normed[:, :, half:rotary_dim]
    rot1 = x1 * cos - x2 * sin
    rot2 = x2 * cos + x1 * sin
    if rotary_dim < head_dim:
        out = torch.cat([rot1, rot2, normed[:, :, rotary_dim:]], dim=-1)
    else:
        out = torch.cat([rot1, rot2], dim=-1)
    return out.to(out_dtype).flatten(1)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class TestGemma4QKVNorm(CustomTestCase):
    def _require_free_memory(self, needed_bytes: int):
        torch.cuda.empty_cache()
        free_bytes = torch.cuda.mem_get_info()[0]
        if free_bytes < needed_bytes + (1 << 30):
            self.skipTest(
                f"insufficient GPU memory: need {(needed_bytes + (1 << 30)) / (1 << 30):.1f} GiB, "
                f"free {free_bytes / (1 << 30):.1f} GiB"
            )

    def test_qkv_norm_with_full_and_sliding_head_dimensions(self):
        for num_q, num_kv, head_dim in ((8, 4, 256), (8, 1, 512)):
            with self.subTest(head_dim=head_dim):
                packed = torch.randn(
                    16,
                    (num_q + 2 * num_kv) * head_dim,
                    device="cuda",
                    dtype=torch.bfloat16,
                )
                q, k, v = packed.split(
                    [num_q * head_dim, num_kv * head_dim, num_kv * head_dim], dim=-1
                )
                qw = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16)
                kw = torch.randn_like(qw)
                expected = []
                for x, heads, weight in (
                    (q, num_q, qw),
                    (k, num_kv, kw),
                    (v, num_kv, 1.0),
                ):
                    x = x.reshape(16, heads, head_dim).float()
                    normalized = x * torch.rsqrt(
                        x.square().mean(dim=-1, keepdim=True) + 1e-6
                    )
                    expected.append((normalized * weight).to(packed.dtype).flatten(1))
                gemma_qkv_rmsnorm(
                    q,
                    k,
                    v,
                    qw,
                    kw,
                    num_q_heads=num_q,
                    num_kv_heads=num_kv,
                    head_dim=head_dim,
                    eps=1e-6,
                )
                for got, want in zip((q, k, v), expected):
                    torch.testing.assert_close(got, want, rtol=8e-3, atol=8e-3)

    def test_rmsnorm_residual_and_dual_rmsnorm_parity(self):
        torch.manual_seed(0)
        m, n, eps = 32, 2048, 1e-6
        x1 = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
        x2 = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
        residual = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
        w1 = torch.randn(n, device="cuda", dtype=torch.bfloat16)
        w2 = torch.randn(n, device="cuda", dtype=torch.bfloat16)
        w3 = torch.randn(n, device="cuda", dtype=torch.bfloat16)
        scalar = torch.tensor(0.75, device="cuda", dtype=torch.bfloat16)

        actual = gemma_rmsnorm_residual_scalar(x1, w1, residual, scalar, eps=eps)
        expected = ((_rmsnorm_ref(x1, w1, eps) + residual.float()) * scalar.float()).to(
            x1.dtype
        )
        torch.testing.assert_close(actual, expected, rtol=8e-3, atol=8e-3)

        actual_dual = gemma_dual_rmsnorm_residual_scalar(
            x1, w1, x2, w2, w3, residual, scalar, eps1=eps, eps2=eps, eps3=eps
        )
        combined = _rmsnorm_ref(x1, w1, eps) + _rmsnorm_ref(x2, w2, eps)
        expected_dual = (
            (_rmsnorm_ref(combined, w3, eps) + residual.float()) * scalar.float()
        ).to(x1.dtype)
        torch.testing.assert_close(actual_dual, expected_dual, rtol=8e-3, atol=8e-3)

    @unittest.skipIf(
        torch.version.hip is not None,
        "gemma_qkv_norm_rope uses CUDA libdevice.mul_rn",
    )
    def test_qkv_norm_rope_parity(self):
        torch.manual_seed(1)
        m, num_q, num_kv, head_dim, rotary_dim, eps = 16, 8, 4, 256, 128, 1e-6
        packed = torch.randn(
            m, (num_q + 2 * num_kv) * head_dim, device="cuda", dtype=torch.bfloat16
        )
        q, k, v = packed.split(
            [num_q * head_dim, num_kv * head_dim, num_kv * head_dim], dim=-1
        )
        qw = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16)
        kw = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16)
        angles = torch.randn(64, rotary_dim // 2, device="cuda", dtype=torch.float32)
        cache = torch.cat([angles.cos(), angles.sin()], dim=-1).contiguous()
        positions = torch.arange(m, device="cuda", dtype=torch.int64)

        expected_q = _partial_neox_rope_ref(
            q.clone(), qw, cache, positions, num_q, head_dim, rotary_dim, eps
        )
        expected_k = _partial_neox_rope_ref(
            k.clone(), kw, cache, positions, num_kv, head_dim, rotary_dim, eps
        )
        expected_v = (
            _rmsnorm_ref(v.clone().reshape(m, num_kv, head_dim), 1.0, eps)
            .to(v.dtype)
            .flatten(1)
        )

        gemma_qkv_norm_rope(
            q, k, v, qw, kw, cache, positions, num_q, num_kv, head_dim, rotary_dim, eps
        )
        torch.testing.assert_close(q, expected_q, rtol=8e-3, atol=8e-3)
        torch.testing.assert_close(k, expected_k, rtol=8e-3, atol=8e-3)
        torch.testing.assert_close(v, expected_v, rtol=8e-3, atol=8e-3)

    def test_rmsnorm_residual_scalar_int32_offset_overflow(self):
        int32_max = torch.iinfo(torch.int32).max
        n, eps = 2048, 1e-6
        m = int32_max // n + 2
        # Share one 4 GiB backing buffer for x and shifted residual, plus 4 GiB out.
        self._require_free_memory(2 * (m + 1) * n * 2)

        buf = out = None
        try:
            torch.manual_seed(2)
            buf = torch.randn(m + 1, n, device="cuda", dtype=torch.bfloat16)
            x = buf[:m]
            residual = buf[1 : m + 1]
            weight = torch.randn(n, device="cuda", dtype=torch.bfloat16)
            scalar = torch.tensor(0.5, device="cuda", dtype=torch.bfloat16)
            self.assertGreater((m - 1) * x.stride(0), int32_max)

            out = gemma_rmsnorm_residual_scalar(x, weight, residual, scalar, eps=eps)
            torch.cuda.synchronize()

            rows = torch.cat(
                (
                    torch.arange(16, device="cuda"),
                    torch.arange(m - 16, m, device="cuda"),
                )
            )
            self.assertTrue(torch.isfinite(out[rows]).all())
            expected = (
                (_rmsnorm_ref(x[rows], weight, eps) + residual[rows].float())
                * scalar.float()
            ).to(x.dtype)
            torch.testing.assert_close(out[rows], expected, rtol=8e-3, atol=8e-3)
        finally:
            del buf, out
            torch.cuda.empty_cache()

    def test_dual_rmsnorm_residual_scalar_int32_offset_overflow(self):
        int32_max = torch.iinfo(torch.int32).max
        n, eps = 2048, 1e-6
        m = int32_max // n + 2
        # Share one 4 GiB backing buffer for x1, x2, residual, plus 4 GiB out.
        self._require_free_memory(2 * (m + 2) * n * 2)

        buf = out = None
        try:
            torch.manual_seed(3)
            buf = torch.randn(m + 2, n, device="cuda", dtype=torch.bfloat16)
            x1 = buf[:m]
            x2 = buf[1 : m + 1]
            residual = buf[2 : m + 2]
            w1 = torch.randn(n, device="cuda", dtype=torch.bfloat16)
            w2 = torch.randn(n, device="cuda", dtype=torch.bfloat16)
            w3 = torch.randn(n, device="cuda", dtype=torch.bfloat16)
            scalar = torch.tensor(0.5, device="cuda", dtype=torch.bfloat16)
            self.assertGreater((m - 1) * x1.stride(0), int32_max)

            out = gemma_dual_rmsnorm_residual_scalar(
                x1, w1, x2, w2, w3, residual, scalar, eps1=eps, eps2=eps, eps3=eps
            )
            torch.cuda.synchronize()

            rows = torch.cat(
                (
                    torch.arange(16, device="cuda"),
                    torch.arange(m - 16, m, device="cuda"),
                )
            )
            self.assertTrue(torch.isfinite(out[rows]).all())
            combined = _rmsnorm_ref(x1[rows], w1, eps) + _rmsnorm_ref(x2[rows], w2, eps)
            expected = (
                (_rmsnorm_ref(combined, w3, eps) + residual[rows].float())
                * scalar.float()
            ).to(x1.dtype)
            torch.testing.assert_close(out[rows], expected, rtol=8e-3, atol=8e-3)
        finally:
            del buf, out
            torch.cuda.empty_cache()

    def test_qkv_rmsnorm_int32_offset_overflow(self):
        int32_max = torch.iinfo(torch.int32).max
        num_q, num_kv, head_dim, eps = 8, 4, 256, 1e-6
        width = (num_q + 2 * num_kv) * head_dim
        m = int32_max // width + 2
        self._require_free_memory(m * width * 2)

        packed = None
        try:
            torch.manual_seed(4)
            packed = torch.randn(m, width, device="cuda", dtype=torch.bfloat16)
            q, k, v = packed.split(
                [num_q * head_dim, num_kv * head_dim, num_kv * head_dim], dim=-1
            )
            qw = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16)
            kw = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16)
            self.assertGreater((m - 1) * q.stride(0), int32_max)

            # BY_HEAD=False path (large M > 512).
            rows = torch.cat(
                (
                    torch.arange(16, device="cuda"),
                    torch.arange(m - 16, m, device="cuda"),
                )
            )
            expected = [
                _rmsnorm_ref(x[rows].reshape(-1, heads, head_dim), w, eps)
                .to(packed.dtype)
                .flatten(1)
                for x, heads, w in ((q, num_q, qw), (k, num_kv, kw), (v, num_kv, 1.0))
            ]
            gemma_qkv_rmsnorm(
                q,
                k,
                v,
                qw,
                kw,
                num_q_heads=num_q,
                num_kv_heads=num_kv,
                head_dim=head_dim,
                eps=eps,
            )
            torch.cuda.synchronize()
            for actual, want in zip((q, k, v), expected):
                self.assertTrue(torch.isfinite(actual[rows]).all())
                torch.testing.assert_close(actual[rows], want, rtol=8e-3, atol=8e-3)

            # BY_HEAD=True path (M <= 256) with strided view crossing INT32_MAX.
            sub = packed[::32768]
            self.assertLessEqual(sub.shape[0], 256)
            self.assertLessEqual(sub.stride(0), int32_max)
            self.assertGreater((sub.shape[0] - 1) * sub.stride(0), int32_max)
            sub.copy_(torch.randn_like(sub))
            qs, ks, vs = sub.split(
                [num_q * head_dim, num_kv * head_dim, num_kv * head_dim], dim=-1
            )
            expected_sub = [
                _rmsnorm_ref(x.clone().reshape(-1, heads, head_dim), w, eps)
                .to(packed.dtype)
                .flatten(1)
                for x, heads, w in (
                    (qs, num_q, qw),
                    (ks, num_kv, kw),
                    (vs, num_kv, 1.0),
                )
            ]
            gemma_qkv_rmsnorm(
                qs,
                ks,
                vs,
                qw,
                kw,
                num_q_heads=num_q,
                num_kv_heads=num_kv,
                head_dim=head_dim,
                eps=eps,
            )
            torch.cuda.synchronize()
            for actual, want in zip((qs, ks, vs), expected_sub):
                self.assertTrue(torch.isfinite(actual).all())
                torch.testing.assert_close(actual, want, rtol=8e-3, atol=8e-3)
        finally:
            del packed
            torch.cuda.empty_cache()

    @unittest.skipIf(
        torch.version.hip is not None,
        "gemma_qkv_norm_rope uses CUDA libdevice.mul_rn",
    )
    def test_qkv_norm_rope_int32_offset_overflow(self):
        int32_max = torch.iinfo(torch.int32).max
        num_q, num_kv, head_dim, rotary_dim, eps = 8, 4, 256, 128, 1e-6
        width = (num_q + 2 * num_kv) * head_dim
        m = int32_max // width + 2
        self._require_free_memory(m * width * 2)

        packed = None
        try:
            torch.manual_seed(5)
            packed = torch.randn(m, width, device="cuda", dtype=torch.bfloat16)
            q, k, v = packed.split(
                [num_q * head_dim, num_kv * head_dim, num_kv * head_dim], dim=-1
            )
            qw = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16)
            kw = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16)
            max_pos = 1024
            angles = torch.randn(
                max_pos, rotary_dim // 2, device="cuda", dtype=torch.float32
            )
            cache = torch.cat([angles.cos(), angles.sin()], dim=-1).contiguous()
            positions = torch.arange(m, device="cuda", dtype=torch.int64) % max_pos
            self.assertGreater((m - 1) * v.stride(0), int32_max)

            rows = torch.cat(
                (
                    torch.arange(16, device="cuda"),
                    torch.arange(m - 16, m, device="cuda"),
                )
            )
            expected_q = _partial_neox_rope_ref(
                q[rows].clone(),
                qw,
                cache,
                positions[rows],
                num_q,
                head_dim,
                rotary_dim,
                eps,
            )
            expected_k = _partial_neox_rope_ref(
                k[rows].clone(),
                kw,
                cache,
                positions[rows],
                num_kv,
                head_dim,
                rotary_dim,
                eps,
            )
            expected_v = (
                _rmsnorm_ref(v[rows].clone().reshape(-1, num_kv, head_dim), 1.0, eps)
                .to(v.dtype)
                .flatten(1)
            )

            gemma_qkv_norm_rope(
                q,
                k,
                v,
                qw,
                kw,
                cache,
                positions,
                num_q,
                num_kv,
                head_dim,
                rotary_dim,
                eps,
            )
            torch.cuda.synchronize()

            for actual, want in zip((q, k, v), (expected_q, expected_k, expected_v)):
                self.assertTrue(torch.isfinite(actual[rows]).all())
                torch.testing.assert_close(actual[rows], want, rtol=8e-3, atol=8e-3)
        finally:
            del packed
            torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
