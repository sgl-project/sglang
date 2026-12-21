import sys

import pytest
import sgl_kernel  # noqa: F401
import torch
import torch.nn.functional as F

from sglang.kernels.ops.layernorm.mhc import (
    _mhc_post_torch,
    _mhc_pre_torch,
    hc_post,
    hc_pre,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import precision

register_cpu_ci(est_time=5, suite="extra-test-cpu-intel")
register_cpu_ci(est_time=10, suite="extra-test-cpu-arm64")

kernel = torch.ops.sgl_kernel

DTYPES = [torch.bfloat16, torch.float16, torch.float32]
DTYPE_IDS = ["bfloat16", "float16", "float32"]


def _rmsnorm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (xf * rsqrt * weight.float()).to(x.dtype)


def _mhc_pre_ref(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    eps_outside_sqrt: bool = False,
):
    if not eps_outside_sqrt:
        post_mix, comb_mix, layer_input = _mhc_pre_torch(
            residual=residual,
            fn=fn,
            hc_scale=hc_scale,
            hc_base=hc_base,
            rms_eps=rms_eps,
            hc_pre_eps=hc_pre_eps,
            hc_sinkhorn_eps=hc_sinkhorn_eps,
            hc_post_mult_value=hc_post_mult_value,
            sinkhorn_repeat=sinkhorn_repeat,
        )
    else:
        s, n, h = residual.shape
        dtype = residual.dtype
        x_flat = residual.reshape(s, n * h).float()
        rsqrt = 1.0 / (torch.sqrt(x_flat.square().mean(-1, keepdim=True)) + rms_eps)
        mixes = F.linear(x_flat, fn) * rsqrt

        pre = torch.sigmoid(mixes[:, :n] * hc_scale[0] + hc_base[:n]) + hc_pre_eps
        post_mix = (
            hc_post_mult_value
            * torch.sigmoid(mixes[:, n : 2 * n] * hc_scale[1] + hc_base[n : 2 * n])
        ).unsqueeze(-1)
        comb = (mixes[:, 2 * n :] * hc_scale[2] + hc_base[2 * n :]).view(s, n, n)
        comb = comb.softmax(-1) + hc_sinkhorn_eps
        comb = comb / (comb.sum(-2, keepdim=True) + hc_sinkhorn_eps)
        for _ in range(sinkhorn_repeat - 1):
            comb = comb / (comb.sum(-1, keepdim=True) + hc_sinkhorn_eps)
            comb = comb / (comb.sum(-2, keepdim=True) + hc_sinkhorn_eps)
        comb_mix = comb
        layer_input = (pre.unsqueeze(-1) * residual.float()).sum(dim=1).to(dtype)

    if norm_weight is not None:
        layer_input = _rmsnorm_ref(layer_input, norm_weight, norm_eps)

    return post_mix, comb_mix, layer_input


class TestMHC:
    @pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
    @pytest.mark.parametrize("num_tokens", [0, 1, 7, 64])
    @pytest.mark.parametrize("hc_mult,hidden_size", [(4, 4096), (4, 131)])
    @pytest.mark.parametrize("use_norm", [False, True], ids=["no_norm", "with_norm"])
    @pytest.mark.parametrize(
        "eps_outside_sqrt", [False, True], ids=["eps_in", "eps_out"]
    )
    def test_mhc_pre_cpu(
        self, dtype, num_tokens, hc_mult, hidden_size, use_norm, eps_outside_sqrt
    ):
        torch.manual_seed(42)
        hc_mult3 = hc_mult * (2 + hc_mult)
        hc_dim = hc_mult * hidden_size
        rms_eps = 1e-6
        hc_eps = 1e-6
        norm_eps = 1e-6
        post_mult = 2.0
        sinkhorn_iters = 20

        residual = torch.randn(num_tokens, hc_mult, hidden_size, dtype=dtype) * 0.5
        fn = torch.randn(hc_mult3, hc_dim, dtype=torch.float32) * 0.02
        hc_scale = torch.tensor([0.5, 0.25, 0.25], dtype=torch.float32)
        hc_base = torch.randn(hc_mult3, dtype=torch.float32) * 0.1
        norm_weight = (
            torch.randn(hidden_size, dtype=dtype) * 0.5 + 1.0 if use_norm else None
        )

        post_out, comb_out, layer_out = kernel.mhc_pre_cpu(
            residual,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_eps,
            hc_eps,
            post_mult,
            sinkhorn_iters,
            norm_weight,
            norm_eps,
            eps_outside_sqrt,
        )

        assert post_out.shape == (num_tokens, hc_mult, 1)
        assert comb_out.shape == (num_tokens, hc_mult, hc_mult)
        assert layer_out.shape == (num_tokens, hidden_size)
        assert post_out.dtype == torch.float32
        assert comb_out.dtype == torch.float32
        assert layer_out.dtype == dtype

        if num_tokens == 0:
            return

        post_ref, comb_ref, layer_ref = _mhc_pre_ref(
            residual=residual,
            fn=fn,
            hc_scale=hc_scale,
            hc_base=hc_base,
            rms_eps=rms_eps,
            hc_pre_eps=hc_eps,
            hc_sinkhorn_eps=hc_eps,
            hc_post_mult_value=post_mult,
            sinkhorn_repeat=sinkhorn_iters,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            eps_outside_sqrt=eps_outside_sqrt,
        )

        torch.testing.assert_close(post_out, post_ref, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(comb_out, comb_ref, atol=1e-4, rtol=1e-4)
        tol = precision[dtype]
        if use_norm and dtype == torch.bfloat16:
            tol = 2e-2
        torch.testing.assert_close(layer_out, layer_ref, atol=tol, rtol=tol)

    @pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
    @pytest.mark.parametrize("num_tokens", [0, 1, 7, 64])
    @pytest.mark.parametrize("hc_mult,hidden_size", [(4, 4096), (4, 131)])
    def test_mhc_post_cpu(self, dtype, num_tokens, hc_mult, hidden_size):
        torch.manual_seed(123)
        x = torch.randn(num_tokens, hidden_size, dtype=dtype) * 0.5
        residual = torch.randn(num_tokens, hc_mult, hidden_size, dtype=dtype) * 0.5
        post_mix = torch.rand(num_tokens, hc_mult, 1, dtype=torch.float32) * 2.0
        comb_mix = torch.rand(num_tokens, hc_mult, hc_mult, dtype=torch.float32) * 0.25

        out = kernel.mhc_post_cpu(x, residual, post_mix, comb_mix)

        assert out.shape == residual.shape
        assert out.dtype == dtype
        if num_tokens == 0:
            return

        ref = _mhc_post_torch(x, residual, post_mix, comb_mix)
        tol = precision[dtype]
        torch.testing.assert_close(out, ref, atol=tol, rtol=tol)

    def test_mhc_hc_dispatch_and_checks(self):
        torch.manual_seed(7)
        num_tokens, hc_mult, hidden_size = 13, 4, 256
        hc_mult3 = hc_mult * (2 + hc_mult)
        hc_dim = hc_mult * hidden_size
        dtype = torch.bfloat16

        x_res = torch.randn(num_tokens, hc_mult * hidden_size, dtype=dtype) * 0.5
        fn = torch.randn(hc_mult3, hc_dim, dtype=torch.float32) * 0.02
        hc_scale = torch.tensor([0.5, 0.25, 0.25], dtype=torch.float32)
        hc_base = torch.randn(hc_mult3, dtype=torch.float32) * 0.1
        out_norm_w = torch.randn(hidden_size, dtype=dtype) * 0.5 + 1.0

        layer_input, h_res, h_post, norm_fused = hc_pre(
            x=x_res,
            hc_fn=fn,
            hc_scale=hc_scale,
            hc_base=hc_base,
            hc_mult=hc_mult,
            rms_eps=1e-6,
            hc_eps=1e-6,
            sinkhorn_iters=20,
            out_norm_weight=out_norm_w,
            out_norm_eps=1e-6,
        )
        assert norm_fused is True

        post_ref, comb_ref, layer_ref = _mhc_pre_ref(
            residual=x_res.view(num_tokens, hc_mult, hidden_size),
            fn=fn,
            hc_scale=hc_scale,
            hc_base=hc_base,
            rms_eps=1e-6,
            hc_pre_eps=1e-6,
            hc_sinkhorn_eps=1e-6,
            hc_post_mult_value=2.0,
            sinkhorn_repeat=20,
            norm_weight=out_norm_w,
            norm_eps=1e-6,
        )
        torch.testing.assert_close(
            h_post, post_ref.reshape(num_tokens, hc_mult), atol=1e-4, rtol=1e-4
        )
        torch.testing.assert_close(
            h_res, comb_ref.reshape(num_tokens, hc_mult * hc_mult), atol=1e-4, rtol=1e-4
        )
        torch.testing.assert_close(layer_input, layer_ref, atol=2e-2, rtol=2e-2)

        x_layer = torch.randn(num_tokens, hidden_size, dtype=dtype) * 0.5
        post_out = hc_post(
            x=x_layer,
            residual=x_res,
            h_post=h_post,
            h_res=h_res,
            hc_mult=hc_mult,
        )
        post_out_ref = _mhc_post_torch(
            x_layer,
            x_res.view(num_tokens, hc_mult, hidden_size),
            h_post.view(num_tokens, hc_mult, 1),
            h_res.view(num_tokens, hc_mult, hc_mult),
        ).view(num_tokens, -1)
        torch.testing.assert_close(
            post_out, post_out_ref, atol=precision[dtype], rtol=precision[dtype]
        )

        non_contig = torch.randn(num_tokens, hc_mult, hidden_size * 2, dtype=dtype)[
            :, :, ::2
        ]
        with pytest.raises(RuntimeError):
            kernel.mhc_pre_cpu(
                non_contig,
                fn,
                hc_scale,
                hc_base,
                1e-6,
                1e-6,
                1e-6,
                2.0,
                20,
            )

    @pytest.mark.parametrize("num_tokens", [64, 128])
    @pytest.mark.parametrize("use_norm", [False, True], ids=["no_norm", "with_norm"])
    def test_mhc_pre_cpu_amx_bf16(self, num_tokens, use_norm):
        torch.manual_seed(99)
        hc_mult, hidden_size = 4, 4096
        hc_mult3 = hc_mult * (2 + hc_mult)
        hc_dim = hc_mult * hidden_size
        dtype = torch.bfloat16

        residual = torch.randn(num_tokens, hc_mult, hidden_size, dtype=dtype) * 0.5
        fn = torch.randn(hc_mult3, hc_dim, dtype=torch.float32) * 0.02
        hc_scale = torch.tensor([0.5, 0.25, 0.25], dtype=torch.float32)
        hc_base = torch.randn(hc_mult3, dtype=torch.float32) * 0.1
        norm_weight = (
            torch.randn(hidden_size, dtype=dtype) * 0.5 + 1.0 if use_norm else None
        )

        # Warmup with 1 token (triggers C++ PackedWeightCache on first BF16 call)
        kernel.mhc_pre_cpu(
            residual[:1],
            fn,
            hc_scale,
            hc_base,
            1e-6,
            1e-6,
            1e-6,
            2.0,
            20,
            norm_weight,
            1e-6,
            False,
        )

        post_out, comb_out, layer_out = kernel.mhc_pre_cpu(
            residual,
            fn,
            hc_scale,
            hc_base,
            1e-6,
            1e-6,
            1e-6,
            2.0,
            20,
            norm_weight,
            1e-6,
            False,
        )
        post_ref, comb_ref, layer_ref = _mhc_pre_ref(
            residual=residual,
            fn=fn,
            hc_scale=hc_scale,
            hc_base=hc_base,
            rms_eps=1e-6,
            hc_pre_eps=1e-6,
            hc_sinkhorn_eps=1e-6,
            hc_post_mult_value=2.0,
            sinkhorn_repeat=20,
            norm_weight=norm_weight,
            norm_eps=1e-6,
        )

        torch.testing.assert_close(post_out, post_ref, atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(comb_out, comb_ref, atol=2e-4, rtol=2e-4)
        tol = 2e-2 if use_norm else precision[dtype]
        torch.testing.assert_close(layer_out, layer_ref, atol=tol, rtol=tol)

        # Verify in-place mutation of fn invalidates PackedWeightCache via version counter
        fn.mul_(2.0)
        post_out2, comb_out2, layer_out2 = kernel.mhc_pre_cpu(
            residual,
            fn,
            hc_scale,
            hc_base,
            1e-6,
            1e-6,
            1e-6,
            2.0,
            20,
            norm_weight,
            1e-6,
            False,
        )
        post_ref2, comb_ref2, layer_ref2 = _mhc_pre_ref(
            residual=residual,
            fn=fn,
            hc_scale=hc_scale,
            hc_base=hc_base,
            rms_eps=1e-6,
            hc_pre_eps=1e-6,
            hc_sinkhorn_eps=1e-6,
            hc_post_mult_value=2.0,
            sinkhorn_repeat=20,
            norm_weight=norm_weight,
            norm_eps=1e-6,
        )
        torch.testing.assert_close(post_out2, post_ref2, atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(comb_out2, comb_ref2, atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(layer_out2, layer_ref2, atol=tol, rtol=tol)

    @pytest.mark.parametrize(
        "dtype", [torch.bfloat16, torch.float32], ids=["bfloat16", "float32"]
    )
    @pytest.mark.parametrize("num_tokens", [0, 1, 7, 20, 64, 128])
    @pytest.mark.parametrize("use_norm", [False, True], ids=["no_norm", "with_norm"])
    def test_mhc_fused_post_pre_cpu(self, dtype, num_tokens, use_norm):
        torch.manual_seed(321)
        hc_mult, hidden_size = 4, 256 if num_tokens not in (20, 128) else 4096
        hc_mult3 = hc_mult * (2 + hc_mult)
        hc_dim = hc_mult * hidden_size

        x = torch.randn(num_tokens, hidden_size, dtype=dtype) * 0.5
        residual = torch.randn(num_tokens, hc_mult, hidden_size, dtype=dtype) * 0.5
        post_prev = torch.rand(num_tokens, hc_mult, 1, dtype=torch.float32) * 2.0
        comb_prev = torch.rand(num_tokens, hc_mult, hc_mult, dtype=torch.float32) * 0.25
        fn = torch.randn(hc_mult3, hc_dim, dtype=torch.float32) * 0.02
        hc_scale = torch.tensor([0.5, 0.25, 0.25], dtype=torch.float32)
        hc_base = torch.randn(hc_mult3, dtype=torch.float32) * 0.1
        norm_weight = (
            torch.randn(hidden_size, dtype=dtype) * 0.5 + 1.0 if use_norm else None
        )

        cur_res, post_out, comb_out, layer_out = kernel.mhc_fused_post_pre_cpu(
            x,
            residual,
            post_prev,
            comb_prev,
            fn,
            hc_scale,
            hc_base,
            1e-6,
            1e-6,
            1e-6,
            2.0,
            20,
            norm_weight,
            1e-6,
            False,
        )

        assert cur_res.shape == residual.shape
        assert post_out.shape == (num_tokens, hc_mult, 1)
        assert comb_out.shape == (num_tokens, hc_mult, hc_mult)
        assert layer_out.shape == (num_tokens, hidden_size)
        if num_tokens == 0:
            return

        res_ref = _mhc_post_torch(x, residual, post_prev, comb_prev)
        post_ref, comb_ref, layer_ref = _mhc_pre_ref(
            residual=res_ref,
            fn=fn,
            hc_scale=hc_scale,
            hc_base=hc_base,
            rms_eps=1e-6,
            hc_pre_eps=1e-6,
            hc_sinkhorn_eps=1e-6,
            hc_post_mult_value=2.0,
            sinkhorn_repeat=20,
            norm_weight=norm_weight,
            norm_eps=1e-6,
        )

        tol = precision[dtype]
        torch.testing.assert_close(cur_res, res_ref, atol=tol, rtol=tol)
        torch.testing.assert_close(post_out, post_ref, atol=5e-4, rtol=5e-4)
        torch.testing.assert_close(comb_out, comb_ref, atol=5e-4, rtol=5e-4)
        layer_tol = 2e-2 if (use_norm and dtype == torch.bfloat16) else tol
        torch.testing.assert_close(layer_out, layer_ref, atol=layer_tol, rtol=layer_tol)

    def test_apply_mhc_post_pre_boundary_cpu(self):
        from sglang.srt.models.deepseek_common.amd.deepseek_v4_fused_mhc import (
            apply_mhc_post_pre_boundary,
        )

        torch.manual_seed(55)
        num_tokens, hc_mult, hidden_size = 20, 4, 256
        hc_mult3 = hc_mult * (2 + hc_mult)
        dtype = torch.bfloat16

        x = torch.randn(num_tokens, hidden_size, dtype=dtype) * 0.5
        residual = torch.randn(num_tokens, hc_mult, hidden_size, dtype=dtype) * 0.5
        post_prev = torch.rand(num_tokens, hc_mult, dtype=torch.float32) * 2.0
        comb_prev = torch.rand(num_tokens, hc_mult, hc_mult, dtype=torch.float32) * 0.25
        fn = torch.randn(hc_mult3, hc_mult * hidden_size, dtype=torch.float32) * 0.02
        hc_scale = torch.tensor([0.5, 0.25, 0.25], dtype=torch.float32)
        hc_base = torch.randn(hc_mult3, dtype=torch.float32) * 0.1
        norm_weight = torch.randn(hidden_size, dtype=dtype) * 0.5 + 1.0

        fused = apply_mhc_post_pre_boundary(
            layer_input=x,
            residual=residual,
            post=post_prev,
            comb=comb_prev,
            hc_fn=fn,
            hc_scale=hc_scale,
            hc_base=hc_base,
            hc_mult=hc_mult,
            rms_eps=1e-6,
            hc_eps=1e-6,
            hc_post_mult=2.0,
            sinkhorn_iters=20,
            norm_weight=norm_weight,
            norm_eps=1e-6,
            fn_transpose=True,
        )
        assert fused is not None
        next_res, layer_out, post_out, comb_out, norm_fused = fused
        assert norm_fused is True

        res_ref = _mhc_post_torch(x, residual, post_prev.unsqueeze(-1), comb_prev)
        post_ref, comb_ref, layer_ref = _mhc_pre_ref(
            residual=res_ref,
            fn=fn,
            hc_scale=hc_scale,
            hc_base=hc_base,
            rms_eps=1e-6,
            hc_pre_eps=1e-6,
            hc_sinkhorn_eps=1e-6,
            hc_post_mult_value=2.0,
            sinkhorn_repeat=20,
            norm_weight=norm_weight,
            norm_eps=1e-6,
        )
        torch.testing.assert_close(
            next_res, res_ref, atol=precision[dtype], rtol=precision[dtype]
        )
        torch.testing.assert_close(post_out, post_ref.squeeze(-1), atol=5e-4, rtol=5e-4)
        torch.testing.assert_close(comb_out, comb_ref, atol=5e-4, rtol=5e-4)
        torch.testing.assert_close(layer_out, layer_ref, atol=2e-2, rtol=2e-2)

    @pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
    @pytest.mark.parametrize("num_tokens", [0, 1, 7, 64, 128])
    def test_dsv41_split_ops_cpu(self, dtype, num_tokens):
        from sglang.kernels.ops.layernorm.mhc import (
            hc_mix_stats_sinkhorn,
            hc_split_sinkhorn,
            mhc_combine,
        )

        torch.manual_seed(77)
        hc_mult, hidden_size = 4, 256 if num_tokens < 128 else 5120
        hc_mult3 = hc_mult * (2 + hc_mult)
        hc_dim = hc_mult * hidden_size
        rms_eps, hc_eps = 1e-6, 1e-6

        residual = torch.randn(num_tokens, hc_mult, hidden_size, dtype=dtype) * 0.5
        x_flat = residual.reshape(num_tokens, hc_dim)
        fn = torch.randn(hc_mult3, hc_dim, dtype=torch.float32) * 0.02
        hc_scale = torch.tensor([0.5, 0.25, 0.25], dtype=torch.float32)
        hc_base = torch.randn(hc_mult3, dtype=torch.float32) * 0.1

        pre, post, comb = hc_mix_stats_sinkhorn(
            x_flat, fn, hc_scale, hc_base, hc_mult, 20, rms_eps, hc_eps
        )
        y = mhc_combine(x_flat, pre, hc_mult, dtype)

        assert pre.shape == (num_tokens, hc_mult)
        assert post.shape == (num_tokens, hc_mult)
        assert comb.shape == (num_tokens, hc_mult, hc_mult)
        assert y.shape == (num_tokens, hidden_size)
        if num_tokens == 0:
            return

        x_f = x_flat.float()
        rsqrt = torch.rsqrt(x_f.square().mean(-1, keepdim=True) + rms_eps)
        mixes = (F.linear(x_f, fn) * rsqrt).unsqueeze(1)
        pre_s, post_s, comb_s = hc_split_sinkhorn(
            mixes, hc_scale, hc_base, hc_mult, 20, hc_eps
        )

        post_ref, comb_ref, y_ref = _mhc_pre_ref(
            residual=residual,
            fn=fn,
            hc_scale=hc_scale,
            hc_base=hc_base,
            rms_eps=rms_eps,
            hc_pre_eps=hc_eps,
            hc_sinkhorn_eps=hc_eps,
            hc_post_mult_value=2.0,
            sinkhorn_repeat=20,
        )
        tol = 3e-4 if (dtype == torch.bfloat16 and num_tokens >= 128) else 1e-4
        torch.testing.assert_close(post, post_ref.squeeze(-1), atol=tol, rtol=tol)
        torch.testing.assert_close(comb, comb_ref, atol=tol, rtol=tol)
        torch.testing.assert_close(pre, pre_s.squeeze(1), atol=tol, rtol=tol)
        torch.testing.assert_close(post, post_s.squeeze(1), atol=tol, rtol=tol)
        torch.testing.assert_close(comb, comb_s.squeeze(1), atol=tol, rtol=tol)
        torch.testing.assert_close(
            y, y_ref, atol=precision[dtype], rtol=precision[dtype]
        )

    def test_mhc_non_4_mult_fallback_cpu(self):
        from sglang.srt.models.deepseek_common.amd.deepseek_v4_fused_mhc import (
            apply_mhc_post_pre_boundary,
        )

        torch.manual_seed(88)
        num_tokens, hc_mult, hidden_size = 6, 2, 64
        hc_mult3 = hc_mult * (2 + hc_mult)
        dtype = torch.bfloat16

        x_flat = torch.randn(num_tokens, hc_mult * hidden_size, dtype=dtype) * 0.5
        residual = x_flat.view(num_tokens, hc_mult, hidden_size)
        fn = torch.randn(hc_mult3, hc_mult * hidden_size, dtype=torch.float32) * 0.02
        hc_scale = torch.tensor([0.5, 0.25, 0.25], dtype=torch.float32)
        hc_base = torch.randn(hc_mult3, dtype=torch.float32) * 0.1
        norm_weight = torch.randn(hidden_size, dtype=dtype) * 0.5 + 1.0

        layer_input, h_res, h_post, norm_fused = hc_pre(
            x=x_flat,
            hc_fn=fn,
            hc_scale=hc_scale,
            hc_base=hc_base,
            hc_mult=hc_mult,
            rms_eps=1e-6,
            hc_eps=1e-6,
            sinkhorn_iters=20,
            post_mult_value=2.0,
            out_norm_weight=norm_weight,
            out_norm_eps=1e-6,
        )
        assert norm_fused is False
        post_ref, comb_ref, layer_ref = _mhc_pre_torch(
            residual=residual,
            fn=fn,
            hc_scale=hc_scale,
            hc_base=hc_base,
            rms_eps=1e-6,
            hc_pre_eps=1e-6,
            hc_sinkhorn_eps=1e-6,
            hc_post_mult_value=2.0,
            sinkhorn_repeat=20,
        )
        torch.testing.assert_close(layer_input, layer_ref)
        torch.testing.assert_close(
            h_res, comb_ref.reshape(num_tokens, hc_mult * hc_mult)
        )
        torch.testing.assert_close(h_post, post_ref.reshape(num_tokens, hc_mult))

        y = torch.randn(num_tokens, hidden_size, dtype=dtype) * 0.5
        out = hc_post(x=y, residual=x_flat, h_post=h_post, h_res=h_res, hc_mult=hc_mult)
        out_ref = _mhc_post_torch(y, residual, post_ref, comb_ref).reshape(
            num_tokens, hc_mult * hidden_size
        )
        torch.testing.assert_close(out, out_ref)

        fused = apply_mhc_post_pre_boundary(
            layer_input=y,
            residual=residual,
            post=h_post,
            comb=comb_ref,
            hc_fn=fn,
            hc_scale=hc_scale,
            hc_base=hc_base,
            hc_mult=hc_mult,
            rms_eps=1e-6,
            hc_eps=1e-6,
            hc_post_mult=2.0,
            sinkhorn_iters=20,
            norm_weight=norm_weight,
            norm_eps=1e-6,
            fn_transpose=True,
        )
        assert fused is None

    def test_mhc_cpu_compile_fake_ops(self):
        from sglang.srt.model_executor.cpu_graph_runner import register_fake_ops

        register_fake_ops(tp_size=1)
        torch.manual_seed(99)
        num_tokens, hc_mult, hidden_size = 8, 4, 128
        hc_mult3 = hc_mult * (2 + hc_mult)
        dtype = torch.bfloat16

        x = torch.randn(num_tokens, hidden_size, dtype=dtype) * 0.5
        residual = torch.randn(num_tokens, hc_mult, hidden_size, dtype=dtype) * 0.5
        x_flat = residual.reshape(num_tokens, hc_mult * hidden_size)
        fn = torch.randn(hc_mult3, hc_mult * hidden_size, dtype=torch.float32) * 0.02
        hc_scale = torch.tensor([0.5, 0.25, 0.25], dtype=torch.float32)
        hc_base = torch.randn(hc_mult3, dtype=torch.float32) * 0.1
        norm_weight = torch.randn(hidden_size, dtype=dtype) * 0.5 + 1.0
        post_prev = torch.rand(num_tokens, hc_mult, 1, dtype=torch.float32) * 2.0
        comb_prev = torch.rand(num_tokens, hc_mult, hc_mult, dtype=torch.float32) * 0.25
        mixes = torch.randn(num_tokens, 1, hc_mult3, dtype=torch.float32) * 0.5

        def run_all(
            x,
            residual,
            x_flat,
            fn,
            hc_scale,
            hc_base,
            norm_weight,
            post_prev,
            comb_prev,
            mixes,
        ):
            post1, comb1, layer1 = kernel.mhc_pre_cpu(
                residual,
                fn,
                hc_scale,
                hc_base,
                1e-6,
                1e-6,
                1e-6,
                2.0,
                20,
                norm_weight,
                1e-6,
                False,
            )
            res2 = kernel.mhc_post_cpu(x, residual, post1, comb1)
            cur_res, post3, comb3, layer3 = kernel.mhc_fused_post_pre_cpu(
                x,
                residual,
                post_prev,
                comb_prev,
                fn,
                hc_scale,
                hc_base,
                1e-6,
                1e-6,
                1e-6,
                2.0,
                20,
                norm_weight,
                1e-6,
                False,
            )
            pre_s, post_s, comb_s = kernel.hc_split_sinkhorn_cpu(
                mixes, hc_scale, hc_base, 20, 1e-6
            )
            pre_m, post_m, comb_m = kernel.hc_mix_stats_sinkhorn_cpu(
                x_flat, fn, hc_scale, hc_base, 20, 1e-6, 1e-6
            )
            combined = kernel.hc_combine_cpu(x_flat, pre_m)
            return (
                post1,
                comb1,
                layer1,
                res2,
                cur_res,
                post3,
                comb3,
                layer3,
                pre_s,
                post_s,
                comb_s,
                pre_m,
                post_m,
                comb_m,
                combined,
            )

        inputs = (
            x,
            residual,
            x_flat,
            fn,
            hc_scale,
            hc_base,
            norm_weight,
            post_prev,
            comb_prev,
            mixes,
        )
        eager_outs = run_all(*inputs)
        compiled_fn = torch.compile(run_all, fullgraph=True)
        compiled_outs = compiled_fn(*inputs)

        assert len(compiled_outs) == len(eager_outs)
        for compiled_out, eager_out in zip(compiled_outs, eager_outs):
            assert compiled_out.shape == eager_out.shape
            assert compiled_out.dtype == eager_out.dtype
            torch.testing.assert_close(compiled_out, eager_out)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
