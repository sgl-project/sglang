# SPDX-License-Identifier: Apache-2.0
"""Lossless-tier FP64-oracle & parity tests for Vidu S3 fused Triton kernels."""

import unittest

import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention.vidu_s3_rope import (
    apply_rotary,
    temporal_rotary,
    video_rotary,
)
from sglang.kernels.ops.diffusion import (
    VIDU_S3_FUSED_OPS,
    vidu_dense_residual_and_norm,
    vidu_dense_rms_affine,
    vidu_qkv_qk_rmsnorm_rope,
    vidu_refiner_residual_and_norm,
)
from sglang.kernels.ops.gemm.vidu_s3_int8 import (
    int8_linear,
    int8_swiglu_linear,
    quantize_rows,
    swiglu_quantize_rows,
)
from sglang.multimodal_gen.runtime.models.dits.vidu_s3.refiner import refiner_affine
from sglang.multimodal_gen.test.quality_tier_admission import (
    assert_error_no_worse_than_reference,
    assert_special_values_match,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")


def _dit_bf16(shape, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(shape, device="cuda", dtype=torch.float32, generator=g)
    if x.shape[-1] >= 97:
        x[..., ::97] *= 8.0
    return x.to(torch.bfloat16)


def _fp64_rms_norm(x: torch.Tensor, weight: torch.Tensor | None = None, eps=1e-6):
    xd = x.double()
    out = xd * torch.rsqrt(xd.square().mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        out = out * weight.double()
    return out


def _fp64_rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, widths):
    xd = x.double()
    out = xd.clone()
    col_off = 0
    tbl_off = 0
    c64 = cos.double()[:, None, :]
    s64 = sin.double()[:, None, :]
    for w in widths:
        half = w // 2
        a = xd[..., col_off : col_off + half]
        b = xd[..., col_off + half : col_off + w]
        cc = c64[..., tbl_off : tbl_off + half]
        ss = s64[..., tbl_off : tbl_off + half]
        out[..., col_off : col_off + half] = a * cc - b * ss
        out[..., col_off + half : col_off + w] = b * cc + a * ss
        col_off += w
        tbl_off += half
    return out


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestViduS3FusedKernels(CustomTestCase):
    def test_refiner_residual_norm_admission(self):
        b, t, c = 1, 513, 3072
        x = _dit_bf16((b, t, c), seed=1)
        res = _dit_bf16((b, t, c), seed=2)
        scale = torch.randn((2, c), device="cuda", dtype=torch.float32) * 0.5 + 1.0
        next_scale = torch.randn((2, c), device="cuda", dtype=torch.float32) * 0.5 + 1.0
        for selector_dtype in (torch.long, torch.bool):
            selector = (torch.arange(t, device="cuda") >= t // 2).to(selector_dtype)
            idx = selector.long()
            base_new = refiner_affine(x, scale, residual=res, selector=selector)
            base_in = refiner_affine(base_new, next_scale, selector=selector)
            ref64_new = res.double() + _fp64_rms_norm(x) * scale[idx].double()
            ref64_in = _fp64_rms_norm(ref64_new) * next_scale[idx].double()
            cand_new, cand_in = vidu_refiner_residual_and_norm(
                x, scale, res, next_scale, selector=selector
            )
            assert_error_no_worse_than_reference(
                reference_fp64=ref64_new,
                baseline=base_new,
                candidate=cand_new,
                label=f"vidu_refiner_residual_and_norm[res,{selector_dtype}]",
            )
            assert_error_no_worse_than_reference(
                reference_fp64=ref64_in,
                baseline=base_in,
                candidate=cand_in,
                label=f"vidu_refiner_residual_and_norm[norm,{selector_dtype}]",
            )

        # special values (NaN, Inf, empty, non-contiguous)
        nan_x = x[:, :4].clone()
        nan_x[0, 1, 7] = float("nan")
        inf_x = x[:, :4].clone()
        inf_x[0, 2, 3] = float("inf")
        inf_x[0, 3, 5] = float("-inf")
        assert_special_values_match(
            baseline=lambda t_in: refiner_affine(
                refiner_affine(t_in, scale[0], residual=res[:, : t_in.shape[1]]),
                next_scale[0],
            ),
            candidate=lambda t_in: vidu_refiner_residual_and_norm(
                t_in, scale[0], res[:, : t_in.shape[1]], next_scale[0]
            )[1],
            cases={
                "nan": (nan_x,),
                "inf": (inf_x,),
                "empty": (x[:, :0],),
                "strided": (x[:, ::2],),
            },
            label="vidu_refiner_residual_and_norm",
        )

    def test_dense_rms_affine_and_residual_norm_admission(self):
        for c in (3072, 4096):
            t = 321
            x = _dit_bf16((t, c), seed=10 + c)
            res = _dit_bf16((t, c), seed=20 + c)
            gate = _dit_bf16((c,), seed=30 + c) * 0.25
            next_scale = _dit_bf16((c,), seed=40 + c) + 1.0

            def eager_norm(v):
                return F.rms_norm(v.float(), (c,), None, eps=1e-6).to(v.dtype)

            base_a = eager_norm(x) * next_scale
            cand_a = vidu_dense_rms_affine(x, next_scale)
            assert_error_no_worse_than_reference(
                reference_fp64=_fp64_rms_norm(x) * next_scale.double(),
                baseline=base_a,
                candidate=cand_a,
                label=f"vidu_dense_rms_affine(C={c})",
            )

            base_res = res + eager_norm(x) * gate
            base_in = eager_norm(base_res) * next_scale
            cand_res, cand_in = vidu_dense_residual_and_norm(x, gate, res, next_scale)
            ref64_res = res.double() + _fp64_rms_norm(x) * gate.double()
            ref64_in = _fp64_rms_norm(ref64_res) * next_scale.double()
            assert_error_no_worse_than_reference(
                reference_fp64=ref64_res,
                baseline=base_res,
                candidate=cand_res,
                label=f"vidu_dense_residual_and_norm[res](C={c})",
            )
            assert_error_no_worse_than_reference(
                reference_fp64=ref64_in,
                baseline=base_in,
                candidate=cand_in,
                label=f"vidu_dense_residual_and_norm[norm](C={c})",
            )

    def test_qkv_qk_rmsnorm_rope_refiner_and_dense_admission(self):
        heads, dim = 24, 128
        frames, h, w = 2, 13, 12
        t_v = frames * h * w
        t_a = 27
        qkv_v = _dit_bf16((t_v, heads, 3, dim), seed=101)
        qkv_a = _dit_bf16((t_a, heads, 3, dim), seed=102)
        qw = _dit_bf16((dim,), seed=103) + 1.0
        kw = _dit_bf16((dim,), seed=104) + 1.0
        aqw = _dit_bf16((dim,), seed=105) + 1.0
        akw = _dit_bf16((dim,), seed=106) + 1.0
        vrope = video_rotary(((frames, h, w),), 0, dim, qkv_v.device, mode="exp")
        arope = temporal_rotary(0, t_a, dim // 4, qkv_v.device, mode="exp")

        # --- Refiner mode (round_norm_before_rope=False, zero-cat video + audio) ---
        q_all = torch.empty(
            (t_v + t_a, heads, dim), device="cuda", dtype=torch.bfloat16
        )
        k_all = torch.empty_like(q_all)
        v_all = torch.empty_like(q_all)
        vidu_qkv_qk_rmsnorm_rope(
            qkv_v,
            qw,
            kw,
            vrope.cos,
            vrope.sin,
            vrope.widths,
            round_norm_before_rope=False,
            out_q=q_all[:t_v],
            out_k=k_all[:t_v],
            out_v=v_all[:t_v],
        )
        vidu_qkv_qk_rmsnorm_rope(
            qkv_a,
            aqw,
            akw,
            arope.cos,
            arope.sin,
            arope.widths,
            round_norm_before_rope=False,
            out_q=q_all[t_v:],
            out_k=k_all[t_v:],
            out_v=v_all[t_v:],
        )

        def refiner_norm_f32(t_in, weight):
            v = t_in.float()
            return (
                v
                * torch.rsqrt(v.square().mean(dim=-1, keepdim=True) + 1e-6)
                * weight.float()
            )

        base_qv = apply_rotary(
            refiner_norm_f32(qkv_v[:, :, 0], qw), vrope, output_dtype=torch.bfloat16
        )
        base_kv = apply_rotary(
            refiner_norm_f32(qkv_v[:, :, 1], kw), vrope, output_dtype=torch.bfloat16
        )
        base_qa = apply_rotary(
            refiner_norm_f32(qkv_a[:, :, 0], aqw), arope, output_dtype=torch.bfloat16
        )
        base_ka = apply_rotary(
            refiner_norm_f32(qkv_a[:, :, 1], akw), arope, output_dtype=torch.bfloat16
        )
        base_q = torch.cat((base_qv, base_qa), dim=0)
        base_k = torch.cat((base_kv, base_ka), dim=0)
        base_v = torch.cat((qkv_v[:, :, 2], qkv_a[:, :, 2]), dim=0)

        ref64_q = torch.cat(
            (
                _fp64_rotate(
                    _fp64_rms_norm(qkv_v[:, :, 0], qw),
                    vrope.cos,
                    vrope.sin,
                    vrope.widths,
                ),
                _fp64_rotate(
                    _fp64_rms_norm(qkv_a[:, :, 0], aqw),
                    arope.cos,
                    arope.sin,
                    arope.widths,
                ),
            ),
            dim=0,
        )
        ref64_k = torch.cat(
            (
                _fp64_rotate(
                    _fp64_rms_norm(qkv_v[:, :, 1], kw),
                    vrope.cos,
                    vrope.sin,
                    vrope.widths,
                ),
                _fp64_rotate(
                    _fp64_rms_norm(qkv_a[:, :, 1], akw),
                    arope.cos,
                    arope.sin,
                    arope.widths,
                ),
            ),
            dim=0,
        )
        assert_error_no_worse_than_reference(
            reference_fp64=ref64_q,
            baseline=base_q,
            candidate=q_all,
            label="refiner_qkv_q",
        )
        assert_error_no_worse_than_reference(
            reference_fp64=ref64_k,
            baseline=base_k,
            candidate=k_all,
            label="refiner_qkv_k",
        )
        self.assertTrue(torch.equal(v_all, base_v))

        # --- Dense mode (round_norm_before_rope=True, identity, raw K) ---
        identity = _dit_bf16((dim,), seed=107) * 0.1
        q_d, k_d, v_d, k_raw_d = vidu_qkv_qk_rmsnorm_rope(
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
        base_q_norm = F.rms_norm(
            qkv_v[:, :, 0].float(), (dim,), qw.float(), eps=1e-6
        ).to(torch.bfloat16)
        base_k_norm = F.rms_norm(
            qkv_v[:, :, 1].float(), (dim,), kw.float(), eps=1e-6
        ).to(torch.bfloat16)
        base_q_d = apply_rotary(base_q_norm, vrope) + identity
        base_k_d = apply_rotary(base_k_norm, vrope) + identity
        ref64_q_d = (
            _fp64_rotate(
                _fp64_rms_norm(qkv_v[:, :, 0], qw), vrope.cos, vrope.sin, vrope.widths
            )
            + identity.double()
        )
        ref64_k_d = (
            _fp64_rotate(
                _fp64_rms_norm(qkv_v[:, :, 1], kw), vrope.cos, vrope.sin, vrope.widths
            )
            + identity.double()
        )
        assert_error_no_worse_than_reference(
            reference_fp64=ref64_q_d,
            baseline=base_q_d,
            candidate=q_d,
            label="dense_qkv_q",
        )
        assert_error_no_worse_than_reference(
            reference_fp64=ref64_k_d,
            baseline=base_k_d,
            candidate=k_d,
            label="dense_qkv_k",
        )
        assert_error_no_worse_than_reference(
            reference_fp64=_fp64_rms_norm(qkv_v[:, :, 1], kw),
            baseline=base_k_norm,
            candidate=k_raw_d,
            label="dense_qkv_raw_k",
        )
        self.assertTrue(torch.equal(v_d, qkv_v[:, :, 2]))

    def test_int8_swiglu_linear_parity_and_admission(self):
        m, k, n, g = 513, 2048, 3072, 64
        fc1_out = _dit_bf16((m, 2 * k), seed=201)
        weight = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8)
        ws = (torch.rand((n, k // g), device="cuda", dtype=torch.float32) + 0.1) * 0.02

        gate, up = fc1_out.chunk(2, dim=-1)
        hidden = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)
        base = int8_linear(hidden, weight, ws)
        cand = int8_swiglu_linear(fc1_out, weight, ws)

        # Evaluate dequantized FP64 reference for the quantized GEMM
        ref_hid = F.silu(gate.double()) * up.double()
        w_deq = (weight.double().view(n, k // g, g) * ws.double().unsqueeze(-1)).view(
            n, k
        )
        ref64 = ref_hid @ w_deq.T
        assert_error_no_worse_than_reference(
            reference_fp64=ref64,
            baseline=base,
            candidate=cand,
            label="int8_swiglu_linear",
        )
        # Also verify TP FP32 out_dtype path
        base_f32 = int8_linear(hidden.float(), weight, ws)
        cand_f32 = int8_swiglu_linear(fc1_out, weight, ws, out_dtype=torch.float32)
        assert_error_no_worse_than_reference(
            reference_fp64=ref64,
            baseline=base_f32,
            candidate=cand_f32,
            label="int8_swiglu_linear(fp32)",
        )
        # Exhaustive bit-exactness across all 65,536 BF16 values.
        bits = (
            torch.arange(0, 65536, dtype=torch.int32)
            .to(torch.uint16)
            .cuda()
            .view(torch.bfloat16)
        )
        g_fin = torch.where(torch.isfinite(bits), bits, torch.zeros_like(bits)).reshape(
            1024, 64
        )
        u_fin = torch.full_like(g_fin, -1.375)
        hid_all = (F.silu(g_fin.float()) * u_fin.float()).to(torch.bfloat16)
        q1, s1 = quantize_rows(hid_all, 64)
        q2, s2 = swiglu_quantize_rows(
            torch.cat([g_fin, u_fin], dim=-1).contiguous(), 64
        )
        self.assertTrue(torch.equal(q1, q2))
        self.assertTrue(torch.equal(s1, s2))

    def test_quality_gate_mount_unmount(self):
        m = torch.nn.Linear(16, 16)
        VIDU_S3_FUSED_OPS.mark(m)
        self.assertFalse(VIDU_S3_FUSED_OPS.is_enabled(m))
        self.assertTrue(VIDU_S3_FUSED_OPS.mount(m))
        self.assertTrue(VIDU_S3_FUSED_OPS.is_enabled(m))
        VIDU_S3_FUSED_OPS.unmount(m)
        self.assertFalse(VIDU_S3_FUSED_OPS.is_enabled(m))


if __name__ == "__main__":
    unittest.main()
