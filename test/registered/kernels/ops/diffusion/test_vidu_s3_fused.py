# SPDX-License-Identifier: Apache-2.0
"""Lossless-tier admission of the Vidu S3 fused norm and QKV/RoPE kernels."""

import unittest

import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention.vidu_s3_rope import (
    apply_rotary,
    temporal_rotary,
    video_rotary,
)
from sglang.kernels.ops.diffusion import (
    vidu_dense_residual_and_norm,
    vidu_dense_rms_affine,
    vidu_qkv_qk_rmsnorm_rope,
    vidu_refiner_residual_and_norm,
)
from sglang.multimodal_gen.runtime.models.dits.vidu_s3.refiner import refiner_affine
from sglang.multimodal_gen.test.quality_tier_admission import (
    assert_error_no_worse_than_reference,
    assert_special_values_match,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _bf16(shape, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(shape, device="cuda", generator=g)
    if x.shape[-1] >= 97:
        x[..., ::97] *= 8.0  # a few large channels, as in DiT activations
    return x.to(torch.bfloat16)


def _norm64(x, weight=None):
    x = x.double()
    out = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
    return out if weight is None else out * weight.double()


def _rotate64(x, rope):
    """FP64 RoPE over the split-half sections of ``rope.widths``."""
    out, col, tab = x.clone(), 0, 0
    cos, sin = rope.cos.double()[:, None], rope.sin.double()[:, None]
    for width in rope.widths:
        half = width // 2
        a, b = x[..., col : col + half], x[..., col + half : col + width]
        c, s = cos[..., tab : tab + half], sin[..., tab : tab + half]
        out[..., col : col + half] = a * c - b * s
        out[..., col + half : col + width] = b * c + a * s
        col, tab = col + width, tab + half
    return out


def _admit(reference, baseline, candidate, label):
    assert_error_no_worse_than_reference(
        reference_fp64=reference, baseline=baseline, candidate=candidate, label=label
    )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestViduS3FusedKernels(CustomTestCase):
    def test_refiner_residual_and_norm(self):
        t, c = 513, 3072
        x, res = _bf16((1, t, c), 1), _bf16((1, t, c), 2)
        scale = torch.randn((2, c), device="cuda") * 0.5 + 1.0
        next_scale = torch.randn((2, c), device="cuda") * 0.5 + 1.0
        for dtype in (torch.long, torch.bool):
            selector = (torch.arange(t, device="cuda") >= t // 2).to(dtype)
            index = selector.long()
            new, out = vidu_refiner_residual_and_norm(
                x, scale, res, next_scale, selector=selector
            )
            base_new = refiner_affine(x, scale, residual=res, selector=selector)
            ref_new = res.double() + _norm64(x) * scale[index].double()
            _admit(ref_new, base_new, new, f"refiner residual ({dtype})")
            _admit(
                _norm64(ref_new) * next_scale[index].double(),
                refiner_affine(base_new, next_scale, selector=selector),
                out,
                f"refiner norm ({dtype})",
            )

        nan_x, inf_x = x[:, :4].clone(), x[:, :4].clone()
        nan_x[0, 1, 7] = float("nan")
        inf_x[0, 2, 3], inf_x[0, 3, 5] = float("inf"), float("-inf")
        assert_special_values_match(
            baseline=lambda v: refiner_affine(
                refiner_affine(v, scale[0], residual=res[:, : v.shape[1]]),
                next_scale[0],
            ),
            candidate=lambda v: vidu_refiner_residual_and_norm(
                v, scale[0], res[:, : v.shape[1]], next_scale[0]
            )[1],
            cases={
                "nan": (nan_x,),
                "inf": (inf_x,),
                "empty": (x[:, :0],),
                "strided": (x[:, ::2],),
            },
            label="vidu_refiner_residual_and_norm",
        )

    def test_dense_norms(self):
        for c in (3072, 4096):
            x, res = _bf16((321, c), 10 + c), _bf16((321, c), 20 + c)
            gate, scale = _bf16((c,), 30 + c) * 0.25, _bf16((c,), 40 + c) + 1.0

            def norm(v):
                return F.rms_norm(v.float(), (c,), eps=1e-6).to(v.dtype)

            _admit(
                _norm64(x) * scale.double(),
                norm(x) * scale,
                vidu_dense_rms_affine(x, scale),
                f"rms_affine C={c}",
            )
            new, out = vidu_dense_residual_and_norm(x, gate, res, scale)
            base_new = res + norm(x) * gate
            ref_new = res.double() + _norm64(x) * gate.double()
            _admit(ref_new, base_new, new, f"residual C={c}")
            _admit(
                _norm64(ref_new) * scale.double(),
                norm(base_new) * scale,
                out,
                f"norm C={c}",
            )

    def test_qkv_rmsnorm_rope(self):
        heads, dim, grid, audio = 24, 128, (2, 13, 12), 27
        video = grid[0] * grid[1] * grid[2]
        qkv_v, qkv_a = (
            _bf16((video, heads, 3, dim), 101),
            _bf16((audio, heads, 3, dim), 102),
        )
        qw, kw, aqw, akw = (_bf16((dim,), seed) + 1.0 for seed in range(103, 107))
        vrope = video_rotary((grid,), 0, dim, qkv_v.device, mode="exp")
        arope = temporal_rotary(0, audio, dim // 4, qkv_v.device, mode="exp")

        # Refiner: FP32 norm and rotation, video and audio written into one buffer.
        q, k, v = (
            torch.empty(video + audio, heads, dim, device="cuda", dtype=torch.bfloat16)
            for _ in range(3)
        )
        for qkv, w, rope, rows in (
            (qkv_v, (qw, kw), vrope, slice(0, video)),
            (qkv_a, (aqw, akw), arope, slice(video, None)),
        ):
            vidu_qkv_qk_rmsnorm_rope(
                qkv,
                *w,
                rope.cos,
                rope.sin,
                rope.widths,
                round_norm_before_rope=False,
                out_q=q[rows],
                out_k=k[rows],
                out_v=v[rows],
            )
        for i, name, out in ((0, "q", q), (1, "k", k)):
            base, ref = [], []
            for qkv, w, rope in ((qkv_v, (qw, kw), vrope), (qkv_a, (aqw, akw), arope)):
                x = qkv[:, :, i].float()  # the eager refiner norm stays in FP32
                normed = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
                normed = normed * w[i].float()
                base.append(apply_rotary(normed, rope, output_dtype=torch.bfloat16))
                ref.append(_rotate64(_norm64(qkv[:, :, i], w[i]), rope))
            _admit(torch.cat(ref), torch.cat(base), out, f"refiner {name}")
        self.assertTrue(torch.equal(v, torch.cat((qkv_v[:, :, 2], qkv_a[:, :, 2]))))

        # Dense: BF16 norm before RoPE, plus the Avatar identity and the raw key.
        identity = _bf16((dim,), 107) * 0.1
        q, k, v, raw_k = vidu_qkv_qk_rmsnorm_rope(
            qkv_v,
            qw,
            kw,
            vrope.cos,
            vrope.sin,
            vrope.widths,
            round_norm_before_rope=True,
            identity=identity,
            return_raw_k=True,
        )
        for i, w, name, out in ((0, qw, "q", q), (1, kw, "k", k)):
            normed = F.rms_norm(qkv_v[:, :, i].float(), (dim,), w.float(), eps=1e-6)
            normed = normed.to(torch.bfloat16)
            ref = _rotate64(_norm64(qkv_v[:, :, i], w), vrope) + identity.double()
            _admit(ref, apply_rotary(normed, vrope) + identity, out, f"dense {name}")
            if i == 1:
                _admit(_norm64(qkv_v[:, :, 1], kw), normed, raw_k, "dense raw k")
        self.assertTrue(torch.equal(v, qkv_v[:, :, 2]))


if __name__ == "__main__":
    unittest.main()
