import sys

import pytest
import sgl_kernel  # noqa: F401
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import precision

register_cpu_ci(est_time=5, suite="extra-test-cpu-intel")

torch.manual_seed(1234)

DTYPES = [torch.float16, torch.bfloat16]
DTYPE_IDS = ["float16", "bfloat16"]
SINKHORN_ITERS = 20
RMS_EPS = 1e-6
EPS = 1e-6


class TestMHC:
    def _hc_split_sinkhorn_native(
        self,
        mixes: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        hc_mult: int,
        sinkhorn_iters: int = SINKHORN_ITERS,
        eps: float = EPS,
    ):
        lead_shape = mixes.shape[:-1]
        k = hc_mult
        flat = mixes.reshape(-1, (2 + k) * k).float()
        scale = hc_scale.float()
        base = hc_base.float()

        pre = torch.sigmoid(flat[:, :k] * scale[0] + base[:k]) + eps
        post = 2.0 * torch.sigmoid(flat[:, k : 2 * k] * scale[1] + base[k : 2 * k])

        comb = (flat[:, 2 * k :] * scale[2] + base[2 * k :]).reshape(-1, k, k)
        row_max = comb.amax(dim=2, keepdim=True)
        comb = torch.exp(comb - row_max)
        comb = comb / comb.sum(dim=2, keepdim=True) + eps
        comb = comb / (comb.sum(dim=1, keepdim=True) + eps)

        for _ in range(sinkhorn_iters - 1):
            comb = comb / (comb.sum(dim=2, keepdim=True) + eps)
            comb = comb / (comb.sum(dim=1, keepdim=True) + eps)

        return (
            pre.reshape(*lead_shape, k),
            post.reshape(*lead_shape, k),
            comb.reshape(*lead_shape, k, k),
        )

    def _hc_mix_stats_sinkhorn_native(
        self,
        x_flat: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        hc_mult: int,
        sinkhorn_iters: int = SINKHORN_ITERS,
        rms_eps: float = RMS_EPS,
        eps: float = EPS,
    ):
        x_f = x_flat.float()
        rsqrt = torch.rsqrt(x_f.square().mean(-1, keepdim=True) + rms_eps)
        mixes = (x_f @ hc_fn.float().t()) * rsqrt
        return self._hc_split_sinkhorn_native(
            mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, eps
        )

    def _hc_combine_native(
        self,
        x_flat: torch.Tensor,
        pre: torch.Tensor,
        hc: int,
    ) -> torch.Tensor:
        m = x_flat.shape[0]
        h = x_flat.shape[1] // hc
        out = (x_flat.float().view(m, hc, h) * pre.float().view(m, hc, 1)).sum(dim=1)
        return out.to(x_flat.dtype)

    def _mhc_post_native(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post_mix: torch.Tensor,
        comb: torch.Tensor,
    ) -> torch.Tensor:
        m, h = x.shape
        if m == 0:
            return torch.empty_like(residual)
        k = post_mix.shape[-1]
        res_f = residual.float().view(m, k, h)
        out = torch.bmm(comb.float().transpose(1, 2), res_f) + (
            post_mix.float().view(m, k, 1) * x.float().unsqueeze(1)
        )
        return out.to(x.dtype).reshape(residual.shape)

    @pytest.mark.parametrize(
        "dtype",
        [torch.float32, torch.float16, torch.bfloat16],
        ids=["float32", "float16", "bfloat16"],
    )
    @pytest.mark.parametrize("hc_mult", [2, 4])
    @pytest.mark.parametrize("batch_size", [0, 1, 17])
    @pytest.mark.parametrize("seq_len", [None, 2], ids=["2d", "3d"])
    def test_hc_split_sinkhorn(self, batch_size, seq_len, hc_mult, dtype):
        mix_dim = 2 * hc_mult + hc_mult * hc_mult
        shape = (
            (batch_size, mix_dim) if seq_len is None else (batch_size, seq_len, mix_dim)
        )
        mixes = torch.randn(shape, dtype=dtype)
        hc_scale = torch.tensor([0.3, 0.7, 0.9], dtype=torch.float32)
        hc_base = torch.randn(mix_dim, dtype=torch.float32) * 0.1

        pre, post, comb = torch.ops.sgl_kernel.hc_split_sinkhorn_cpu(
            mixes, hc_scale, hc_base, hc_mult, SINKHORN_ITERS, EPS
        )
        ref_pre, ref_post, ref_comb = self._hc_split_sinkhorn_native(
            mixes, hc_scale, hc_base, hc_mult, SINKHORN_ITERS, EPS
        )

        torch.testing.assert_close(pre, ref_pre, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(post, ref_post, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(comb, ref_comb, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
    @pytest.mark.parametrize("hc_mult", [2, 4])
    @pytest.mark.parametrize("hidden_size", [64, 70])
    @pytest.mark.parametrize("batch_size", [0, 1, 3, 8, 17])
    def test_hc_mix_stats_sinkhorn(self, batch_size, hidden_size, hc_mult, dtype):
        dim = hc_mult * hidden_size
        mix_dim = 2 * hc_mult + hc_mult * hc_mult
        x_flat = torch.randn(batch_size, dim, dtype=dtype)
        hc_fn = torch.randn(mix_dim, dim, dtype=torch.float32) * 0.05
        hc_scale = torch.tensor([0.3, 0.7, 0.9], dtype=torch.float32)
        hc_base = torch.randn(mix_dim, dtype=torch.float32) * 0.1

        pre, post, comb = torch.ops.sgl_kernel.hc_mix_stats_sinkhorn_cpu(
            x_flat, hc_fn, hc_scale, hc_base, hc_mult, SINKHORN_ITERS, RMS_EPS, EPS
        )
        ref_pre, ref_post, ref_comb = self._hc_mix_stats_sinkhorn_native(
            x_flat, hc_fn, hc_scale, hc_base, hc_mult, SINKHORN_ITERS, RMS_EPS, EPS
        )

        torch.testing.assert_close(pre, ref_pre, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(post, ref_post, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(comb, ref_comb, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
    @pytest.mark.parametrize("hc_mult", [2, 4])
    @pytest.mark.parametrize("hidden_size", [64, 70])
    @pytest.mark.parametrize("batch_size", [0, 1, 17])
    def test_hc_combine(self, batch_size, hidden_size, hc_mult, dtype):
        x_flat = torch.randn(batch_size, hc_mult * hidden_size, dtype=dtype)
        pre = torch.randn(batch_size, hc_mult, dtype=torch.float32)

        out = torch.ops.sgl_kernel.hc_combine_cpu(x_flat, pre, hc_mult)
        ref_out = self._hc_combine_native(x_flat, pre, hc_mult)

        atol = rtol = precision[dtype]
        torch.testing.assert_close(out, ref_out, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
    @pytest.mark.parametrize("hc_mult", [2, 4])
    @pytest.mark.parametrize("hidden_size", [64, 70])
    @pytest.mark.parametrize("batch_size", [0, 1, 17])
    def test_mhc_post(self, batch_size, hidden_size, hc_mult, dtype):
        x = torch.randn(batch_size, hidden_size, dtype=dtype)
        residual = torch.randn(batch_size, hc_mult, hidden_size, dtype=dtype)
        post_mix = torch.randn(batch_size, hc_mult, dtype=torch.float32)
        comb = torch.randn(batch_size, hc_mult, hc_mult, dtype=torch.float32)

        out = torch.ops.sgl_kernel.mhc_post_cpu(x, residual, post_mix, comb)
        ref_out = self._mhc_post_native(x, residual, post_mix, comb)

        atol = rtol = precision[dtype]
        torch.testing.assert_close(out, ref_out, atol=atol, rtol=rtol)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
