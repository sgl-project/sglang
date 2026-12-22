"""gfx950 small-M W8A8 FP8 GEMM and fused output-side FP8 quant, Qwen3.5 AttnFP8 TP4 and TP2 shapes."""

import itertools
import os
import types
import unittest
from unittest.mock import patch

import torch

from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")


def _off():
    """The kernel as it is off gfx950 (or after a failed build): not loaded."""
    from sglang.kernels.ops.gemm import smallm_fp8_gfx950

    return patch.object(smallm_fp8_gfx950, "_mod", False)


def _per_token_scheme():
    from sglang.srt.layers.quantization.quark.schemes.quark_w8a8_fp8 import (
        QuarkW8A8Fp8,
    )

    return QuarkW8A8Fp8(
        {"qscheme": "per_channel"}, {"qscheme": "per_channel", "is_dynamic": True}
    )


@unittest.skipUnless(is_gfx95_supported(), "gfx950 (MI35x) only")
class TestSmallMFp8ProjGfx950(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("SGLANG_USE_AITER", "1")
        from aiter.ops.shuffle import shuffle_weight

        from sglang.kernels.ops.quantization.fp8_kernel import (
            per_token_group_quant_fp8,
        )
        from sglang.srt.layers.quantization import fp8_utils

        cls.fp8_utils, cls.quant = fp8_utils, staticmethod(per_token_group_quant_fp8)
        torch.manual_seed(0)
        # packed GDN in_proj, attention qkv_proj, GDN out_proj / attention o_proj at TP4 then TP2; max M sent to
        # the new kernel
        cls.shapes = []
        for n, k, max_m in (
            (5184, 4096, 28),
            (4608, 4096, 28),
            (4096, 2048, 36),
            (10304, 4096, 32),
            (8704, 4096, 16),
            (4096, 4096, 40),
        ):
            w = (torch.randn(n, k, device="cuda") * 0.05).to(torch.float8_e4m3fn)
            s = torch.rand(n, 1, device="cuda") * 0.01 + 1e-3
            cls.shapes.append((shuffle_weight(w, (16, 16)).t(), s, max_m))

    def linear(self, x, w, s):
        x, xs = x if isinstance(x, tuple) else (x, None)
        return self.fp8_utils.apply_fp8_linear(
            x, w, s, input_scale=xs, use_per_token_if_dynamic=True
        )

    def run_counted(self, *thunks):
        calls, real = [], self.fp8_utils.smallm_fp8_gemm
        with patch.object(
            self.fp8_utils,
            "smallm_fp8_gemm",
            lambda *a, **k: calls.append(1) or real(*a, **k),
        ):
            return [f() for f in thunks], len(calls)

    def cases(self):
        """(n, m, w, s, in range, x, q, xs, aiter ref) on both sides of each shape's max M."""
        from aiter import gemm_a8w8_bpreshuffle

        for w, s, max_m in self.shapes:
            for m in (1, 4, 8, 9, 16, 17, 24, 29, 33, 36, 41):
                x = torch.randn(m, w.shape[0], device="cuda", dtype=torch.bfloat16)
                q, xs = self.quant(x, group_size=x.shape[1])
                ref = gemm_a8w8_bpreshuffle(q, w.t(), xs, s, None, torch.bfloat16)
                yield w.shape[1], m, w, s, m <= max_m, x, q, xs, ref.float()

    def test_empty_channelwise_batch(self):
        weight, weight_scale, _ = self.shapes[1]
        fp8 = self.fp8_utils
        cases = (
            ((0, 4096), torch.bfloat16, None, False, torch.bfloat16),
            ((0, 4096), torch.float8_e4m3fn, None, False, torch.bfloat16),
            ((0, 4096), torch.float8_e4m3fn, torch.float16, False, torch.float16),
            ((2, 0, 4096), torch.bfloat16, None, False, torch.bfloat16),
            ((0, 4096), torch.bfloat16, None, True, torch.bfloat16),
        )
        for shape, dtype, requested_dtype, with_bias, expected_dtype in cases:
            with self.subTest(
                shape=shape, dtype=dtype, output_dtype=requested_dtype, bias=with_bias
            ):
                x = torch.empty(shape, device=weight.device, dtype=dtype)
                scales = (
                    torch.empty(0, 1, device=x.device, dtype=torch.float32)
                    if dtype == torch.float8_e4m3fn
                    else None
                )
                bias = (
                    torch.ones(weight.shape[1], device=x.device, dtype=expected_dtype)
                    if with_bias
                    else None
                )
                with (
                    patch.object(
                        fp8,
                        "per_token_group_quant_fp8",
                        wraps=fp8.per_token_group_quant_fp8,
                    ) as quantize,
                    patch.object(
                        fp8, "scaled_fp8_quant", wraps=fp8.scaled_fp8_quant
                    ) as scaled_quantize,
                    patch.object(
                        fp8, "smallm_fp8_gemm", wraps=fp8.smallm_fp8_gemm
                    ) as smallm,
                    patch.object(
                        fp8, "gemm_a8w8_bpreshuffle", wraps=fp8.gemm_a8w8_bpreshuffle
                    ) as fallback,
                ):
                    out = fp8.apply_fp8_linear(
                        x,
                        weight,
                        weight_scale,
                        input_scale=scales,
                        bias=bias,
                        use_per_token_if_dynamic=True,
                        pre_quant_output_dtype=requested_dtype,
                    )
                for op in (quantize, scaled_quantize, smallm, fallback):
                    op.assert_not_called()
                self.assertEqual(out.shape, (*shape[:-1], weight.shape[1]))
                self.assertEqual(out.dtype, expected_dtype)
                self.assertEqual(out.device, x.device)

        x = torch.zeros(1, weight.shape[0], device=weight.device, dtype=torch.bfloat16)
        (out,), calls = self.run_counted(lambda: self.linear(x, weight, weight_scale))
        self.assertEqual(calls, 1)
        self.assertTrue(torch.equal(out, torch.zeros_like(out)))

    def test_empty_prequantized_input_requires_valid_scale(self):
        weight, weight_scale, _ = self.shapes[1]
        x = torch.empty(0, weight.shape[0], device=weight.device, dtype=weight.dtype)
        for scale in (None, torch.ones(2, device=x.device)):
            with self.subTest(scale=scale), self.assertRaises(AssertionError):
                self.fp8_utils.apply_fp8_linear(
                    x,
                    weight,
                    weight_scale,
                    input_scale=scale,
                    use_per_token_if_dynamic=True,
                )

    def test_empty_batch_preserves_operand_validation(self):
        fp8 = self.fp8_utils
        weight = torch.empty(64, 32, device="cuda", dtype=torch.float8_e4m3fn).t()
        weight_scale = torch.ones((), device=weight.device)
        x = torch.empty(0, 32, device=weight.device, dtype=weight.dtype)
        scalar = torch.ones((), device=x.device)
        wrong_k = torch.empty(0, 48, device=x.device, dtype=x.dtype)
        bad_bias = torch.empty(63, device=x.device, dtype=torch.bfloat16)
        bad_static_scale = torch.ones(2, device=x.device)

        for invalid_input, kwargs in (
            (wrong_k, {"input_scale": scalar}),
            (x, {"input_scale": scalar, "bias": bad_bias}),
        ):
            with self.subTest(shape=invalid_input.shape, bias="bias" in kwargs):
                with self.assertRaises((RuntimeError, ValueError)):
                    fp8.apply_fp8_linear(invalid_input, weight, weight_scale, **kwargs)
        for compressed_tensor_quant in (False, True):
            with (
                self.subTest(compressed_tensor_quant=compressed_tensor_quant),
                self.assertRaises(AssertionError),
            ):
                fp8.apply_fp8_linear(
                    x.to(torch.bfloat16),
                    weight,
                    weight_scale,
                    input_scale=bad_static_scale,
                    compressed_tensor_quant=compressed_tensor_quant,
                )

    def test_empty_fp8_linear_without_aiter(self):
        fp8 = self.fp8_utils
        weight = torch.empty(8, 16, device="cuda", dtype=torch.float8_e4m3fn).t()
        weight_scale = torch.ones(weight.shape[1], 1, device=weight.device)
        x = torch.empty(0, weight.shape[0], device=weight.device, dtype=weight.dtype)
        with (
            patch.object(fp8, "_use_aiter_ck", False),
            patch.object(fp8, "per_token_group_quant_fp8") as quantize,
            patch.object(fp8, "scaled_fp8_quant") as scaled_quantize,
            patch.object(fp8, "smallm_fp8_gemm", create=True) as smallm,
            patch.object(fp8, "gemm_a8w8_bpreshuffle", create=True) as fallback,
            patch.object(torch, "_scaled_mm") as scaled_mm,
        ):
            for activation, scale in (
                (x.to(torch.bfloat16), None),
                (x, torch.ones((), device=x.device)),
                (x, torch.empty(0, 1, device=x.device)),
            ):
                out = fp8.apply_fp8_linear(
                    activation,
                    weight,
                    weight_scale,
                    input_scale=scale,
                    use_per_token_if_dynamic=True,
                )
                self.assertEqual(out.shape, (0, weight.shape[1]))
                self.assertEqual(out.dtype, torch.bfloat16)
                self.assertEqual(out.device, x.device)
        for op in (quantize, scaled_quantize, smallm, fallback, scaled_mm):
            op.assert_not_called()

    def test_gemm_matches_aiter(self):
        for n, m, w, s, in_range, x, _, _, ref in self.cases():
            with self.subTest(n=n, m=m):
                (got,), calls = self.run_counted(lambda: self.linear(x, w, s))
                self.assertEqual(calls, int(in_range))
                ulp = torch.exp2(torch.floor(torch.log2(ref.abs() + 1e-30)) - 7)
                err = (got.float() - ref).abs()
                self.assertTrue((err <= ulp + 1e-5 * ref.abs().max()).all())

    def test_tuple_input_matches_bf16(self):
        for n, m, w, s, in_range, x, q, xs, _ in self.cases():
            with self.subTest(n=n, m=m):
                (got, got_tuple), calls = self.run_counted(
                    lambda: self.linear(x, w, s), lambda: self.linear((q, xs), w, s)
                )
                self.assertEqual(calls, 2 * in_range)
                self.assertTrue(torch.equal(got, got_tuple))

    def test_falls_back_without_kernel(self):
        for n, m, w, s, _, x, _, _, ref in self.cases():
            with self.subTest(n=n, m=m), _off():
                (off,), calls = self.run_counted(lambda: self.linear(x, w, s))
                self.assertEqual(calls, 0)
                self.assertTrue(torch.equal(off.float(), ref))

    def test_producer_guard(self):
        from sglang.srt.models import qwen3_5

        scheme = _per_token_scheme()
        fwd = types.SimpleNamespace(sp_active=False)
        # weight is [K, N] after Quark loading; TP4 o_proj (N, K) = (4096, 2048)
        o_proj = types.SimpleNamespace(scheme=scheme, weight=torch.empty(2048, 4096))
        other = types.SimpleNamespace(scheme=scheme, weight=torch.empty(2048, 1024))
        with patch.object(qwen3_5, "get_forward", return_value=fwd):
            fp8_in = qwen3_5._fp8_tuple_input
            self.assertTrue(fp8_in(o_proj, 36))
            self.assertFalse(fp8_in(o_proj, 37))
            self.assertFalse(fp8_in(other, 4))  # shape outside SHAPES
            self.assertFalse(fp8_in(torch.nn.Linear(8, 8), 4))  # BF16 MTP layer
            with _off():
                self.assertFalse(fp8_in(o_proj, 4))

    def producers(self, t, trial=0, tp=4):
        from sglang.kernels.ops.attention.fla.layernorm_gated import (
            _layer_norm_fwd,
            rms_norm_gated,
        )
        from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul

        # per rank: GDN RMSNormGated over 64 / tp heads x 128; attention gate over 32 / tp heads x 256
        nv, na = 64 // tp, 32 // tp
        x = torch.randn(t * nv, 128, device="cuda", dtype=torch.bfloat16) * (1 + trial)
        z = torch.randn_like(x) * 3
        w = torch.randn(128, device="cuda", dtype=torch.bfloat16) * 0.5 + 1
        a = torch.randn(t, na * 256, device="cuda", dtype=torch.bfloat16) * (1 + trial)
        g = torch.randn(t, na, 512, device="cuda", dtype=torch.bfloat16)[:, :, 256:]
        fused = (
            lambda: _layer_norm_fwd(
                x, w, None, 1e-6, z=z, is_rms_norm=True, quant_heads=nv
            )[0],
            lambda: fused_sigmoid_mul(a, g, quant=True),
        )
        norm = rms_norm_gated(x=x, weight=w, bias=None, z=z, eps=1e-6, is_rms_norm=True)
        plain = (norm.view(t, nv * 128), fused_sigmoid_mul(a.clone(), g))
        unfused = tuple(self.quant(p, group_size=p.shape[1]) for p in plain)
        return fused, unfused, plain

    def test_fused_quant_bit_exact(self):
        for tp, t in itertools.product((4, 2), (1, 4, 16, 33, 40)):
            for trial in range(5):
                fused, unfused, _ = self.producers(t, trial, tp)
                for f, (rq, rs) in zip(fused, unfused):
                    q, s = f()
                    self.assertTrue(
                        torch.equal(q.view(torch.uint8), rq.view(torch.uint8))
                    )
                    self.assertTrue(torch.equal(s, rs))

    def test_quark_row_linear_takes_producer_tuple(self):
        from sglang.srt.layers.linear import RowParallelLinear
        from sglang.srt.layers.quantization.quark.quark import QuarkLinearMethod
        from sglang.srt.runtime_context import get_context, get_parallel
        from sglang.test.layer_ut_utils import init_single_process_dist

        class _QuarkPerToken:
            def get_quant_method(self, layer, prefix):
                layer.scheme = _per_token_scheme()
                return QuarkLinearMethod(self)

        init_single_process_dist()
        with (
            get_parallel().override(tp_size=1, tp_rank=0),
            get_context().override_server_args(),
        ):
            # TP4 GDN out_proj / attention o_proj, loaded the way Quark checkpoints are
            proj = RowParallelLinear(
                2048,
                4096,
                bias=False,
                reduce_results=False,
                params_dtype=torch.bfloat16,
                quant_config=_QuarkPerToken(),
            ).cuda()
            proj.weight.data.copy_(
                (torch.randn(4096, 2048, device="cuda") * 0.05).to(torch.float8_e4m3fn)
            )
            proj.weight_scale.data.copy_(torch.rand(4096, device="cuda") * 0.01 + 1e-3)
            proj.quant_method.process_weights_after_loading(proj)
            for t in (1, 4, 36):
                fused, _, plain = self.producers(t)
                for f, p in zip(fused, plain):
                    with self.subTest(t=t):
                        (got, ref), n = self.run_counted(
                            lambda: proj(f())[0], lambda: proj(p)[0]
                        )
                        self.assertEqual(n, 2)
                        self.assertTrue(torch.equal(got, ref))
            with _off(), self.assertRaises(AssertionError):
                proj(fused[0]())

    def test_graph_replay_matches_eager(self):
        (w_in, s_in, _), _, (w_out, s_out, _) = self.shapes[:3]
        x = torch.randn(4, 4096, device="cuda", dtype=torch.bfloat16)
        (norm_q, sig_q), *_ = self.producers(4)

        def run():
            return (
                self.linear(x, w_in, s_in),
                self.linear(norm_q(), w_out, s_out),
                self.linear(sig_q(), w_out, s_out),
            )

        eager = [o.clone() for o in run()]
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            outs = run()
        g.replay()
        torch.cuda.synchronize()
        for e, o in zip(eager, outs):
            self.assertTrue(torch.equal(e, o))


if __name__ == "__main__":
    unittest.main()
