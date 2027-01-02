"""Unit tests for Blackwell fused (residual-add +) RMSNorm + 1x128 UE8M0 FP8 group quant."""

import unittest

import torch

from sglang.kernels.fused_op import get_fused_op_backend, set_fused_op_backend
from sglang.kernels.ops.layernorm.norm import fused_add_rmsnorm, rmsnorm
from sglang.kernels.ops.layernorm.rmsnorm_fp8_group_quant import (
    fused_rmsnorm_fp8_group_quant_fp32,
    fused_rmsnorm_fp8_group_quant_ue8m0,
    is_supported_rmsnorm_fp8_group_quant_hidden_size,
)
from sglang.kernels.ops.quantization.fp8_kernel import (
    sglang_per_token_group_quant_fp8,
)
from sglang.kernels.spec import KernelBackend
from sglang.srt.layers.layer_boundary.residual.add_norm import (
    NORM_QUANT_READOUT,
    PLAIN_ADD,
)
from sglang.srt.layers.layernorm import GemmaRMSNorm, RMSNorm
from sglang.srt.layers.quantization.fp8_utils import (
    _deepgemm_packed_input_valid,
    deepgemm_w8a8_block_fp8_linear_with_fallback,
)
from sglang.srt.utils import get_device_sm
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=25, stage="base-b", runner_config="4-gpu-b200")


def _unfused_ref(x, weight, eps, residual=None):
    if x.shape[0] == 0:
        q, s = sglang_per_token_group_quant_fp8(
            x,
            group_size=128,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=True,
        )
        return (q, s), (x if residual is None else residual)
    if residual is not None:
        x_copy = x.clone()
        res_copy = residual.clone()
        fused_add_rmsnorm(x_copy, res_copy, weight, eps=eps)
        normed = x_copy
        res_out = res_copy
    else:
        normed = torch.empty_like(x)
        rmsnorm(x, weight, out=normed, eps=eps)
        res_out = x
    q, s = sglang_per_token_group_quant_fp8(
        normed,
        group_size=128,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    return (q, s), res_out


@unittest.skipUnless(
    get_device_sm() in (100, 103), "Blackwell UE8M0 RMSNorm+FP8 quant kernel"
)
class TestRMSNormFP8GroupQuant(CustomTestCase):
    @torch.inference_mode()
    def test_bit_exact_parity_shapes_and_modes(self):
        """Fused kernel must match unfused RMSNorm + per_token_group_quant bit-for-bit."""
        torch.manual_seed(42)
        eps = 1e-6
        # Include G % 4 in {0, 1, 2, 3}, B200 schedule overrides (1536, 3072), and max H=16384.
        dims = (
            128,
            256,
            384,
            512,
            640,
            1536,
            2048,
            3072,
            4096,
            5120,
            7168,
            8192,
            16384,
        )
        # Cover empty, unaligned TMA M, decode/prefill schedule thresholds (128/129, 512/513).
        ms = (0, 1, 3, 4, 16, 64, 128, 129, 512, 513, 1024)
        for dim in dims:
            self.assertTrue(is_supported_rmsnorm_fp8_group_quant_hidden_size(dim))
            weight = torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0
            for m in ms:
                for fused_add in (False, True):
                    with self.subTest(dim=dim, m=m, fused_add=fused_add):
                        x = torch.randn(m, dim, device="cuda", dtype=torch.bfloat16)
                        res = (
                            torch.randn(m, dim, device="cuda", dtype=torch.bfloat16)
                            if fused_add
                            else None
                        )
                        (q_ref, s_ref), r_ref = _unfused_ref(x, weight, eps, res)
                        res_fused = res.clone() if fused_add else None
                        (q_out, s_out), r_out = fused_rmsnorm_fp8_group_quant_ue8m0(
                            x, weight, eps, residual=res_fused
                        )
                        self.assertEqual(q_out.dtype, torch.float8_e4m3fn)
                        self.assertEqual(s_out.dtype, torch.int32)
                        self.assertEqual(q_out.shape, (m, dim))
                        self.assertEqual(s_out.shape, s_ref.shape)
                        self.assertEqual(s_out.stride(), s_ref.stride())
                        if m > 0:
                            self.assertTrue(
                                torch.equal(
                                    q_out.view(torch.uint8), q_ref.view(torch.uint8)
                                )
                            )
                            self.assertTrue(torch.equal(s_out, s_ref))
                            self.assertTrue(torch.equal(r_out, r_ref))

    @torch.inference_mode()
    def test_edge_values_and_strided_rows(self):
        """Zero rows, small/large scales, and strided rows must stay bit-exact."""
        torch.manual_seed(7)
        dim = 640  # G = 5 (G % 4 == 1)
        m = 13
        eps = 1e-6
        weight = torch.randn(dim, device="cuda", dtype=torch.bfloat16)

        for scale in (0.0, 1e-4, 1.0, 50.0):
            with self.subTest(scale=scale):
                x = torch.randn(m, dim, device="cuda", dtype=torch.bfloat16) * scale
                res = torch.randn(m, dim, device="cuda", dtype=torch.bfloat16) * scale
                (q_ref, s_ref), r_ref = _unfused_ref(x, weight, eps, res)
                res_fused = res.clone()
                (q_out, s_out), r_out = fused_rmsnorm_fp8_group_quant_ue8m0(
                    x, weight, eps, residual=res_fused
                )
                self.assertTrue(
                    torch.equal(q_out.view(torch.uint8), q_ref.view(torch.uint8))
                )
                self.assertTrue(torch.equal(s_out, s_ref))
                self.assertTrue(torch.equal(r_out, r_ref))

        # 32-byte aligned non-contiguous row stride (stride(0) == dim + 16).
        buf_x = torch.randn(m, dim + 16, device="cuda", dtype=torch.bfloat16)
        buf_r = torch.randn(m, dim + 16, device="cuda", dtype=torch.bfloat16)
        x_strided = buf_x[:, :dim]
        r_strided = buf_r[:, :dim]
        (q_ref, s_ref), r_ref = _unfused_ref(
            x_strided.contiguous(), weight, eps, r_strided.contiguous()
        )
        (q_out, s_out), r_out = fused_rmsnorm_fp8_group_quant_ue8m0(
            x_strided, weight, eps, residual=r_strided
        )
        self.assertTrue(torch.equal(q_out.view(torch.uint8), q_ref.view(torch.uint8)))
        self.assertTrue(torch.equal(s_out, s_ref))
        self.assertTrue(torch.equal(r_out, r_ref))

    @torch.inference_mode()
    def test_deepgemm_consumption_and_cuda_graph_replay(self):
        """Packed output must satisfy DeepGEMM contracts and match through GEMM + graph replay."""
        from sglang.srt.layers.linear import ColumnParallelLinear
        from sglang.srt.layers.quantization.fp8 import Fp8Config
        from sglang.srt.model_loader.utils import set_default_torch_dtype
        from sglang.test.layer_ut_utils import init_single_process_dist

        init_single_process_dist()
        torch.manual_seed(99)
        dim, out_dim, eps = 1536, 512, 1e-6
        config = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[128, 128],
        )
        with set_default_torch_dtype(torch.bfloat16):
            linear = ColumnParallelLinear(
                dim, out_dim, bias=False, quant_config=config, gather_output=False
            ).cuda()
        with torch.no_grad():
            w = (
                torch.randn(linear.weight.shape, device="cuda", dtype=torch.bfloat16)
                * 0.02
            )
            linear.weight.copy_(w.to(torch.float8_e4m3fn))
            linear.weight_scale_inv.fill_(1.0)
            linear.quant_method.process_weights_after_loading(linear)

        weight = torch.randn(dim, device="cuda", dtype=torch.bfloat16) + 1.0
        for m in (0, 1, 17, 64, 128, 129, 513):
            with self.subTest(m=m):
                x = torch.randn(m, dim, device="cuda", dtype=torch.bfloat16)
                res = torch.randn(m, dim, device="cuda", dtype=torch.bfloat16)

                # Fused: one-shot RMSNorm+quant -> DeepGEMM packed input path.
                res_fused = res.clone()
                (q, s), r_out = fused_rmsnorm_fp8_group_quant_ue8m0(
                    x, weight, eps, residual=res_fused
                )
                self.assertTrue(
                    _deepgemm_packed_input_valid(
                        q, linear.weight, s, linear.weight_scale_inv
                    )
                )
                actual = deepgemm_w8a8_block_fp8_linear_with_fallback(
                    q,
                    linear.weight,
                    [128, 128],
                    linear.weight_scale_inv,
                    input_scale=s,
                )
                if m == 0:
                    self.assertEqual(actual.shape, (0, out_dim))
                    self.assertEqual(actual.dtype, torch.bfloat16)
                    continue

                # Reference: unfused fused_add_rmsnorm + DeepGEMM quantizing internally.
                x_ref = x.clone()
                res_ref = res.clone()
                fused_add_rmsnorm(x_ref, res_ref, weight, eps)
                expected = deepgemm_w8a8_block_fp8_linear_with_fallback(
                    x_ref, linear.weight, [128, 128], linear.weight_scale_inv
                )
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(r_out, res_ref, rtol=0, atol=0)

        # CUDA graph capture and replay across amplitudes.
        m = 32
        x = torch.randn(m, dim, device="cuda", dtype=torch.bfloat16)
        res_in = torch.randn(m, dim, device="cuda", dtype=torch.bfloat16)
        res_buf = res_in.clone()
        # Warmup before capture.
        fused_rmsnorm_fp8_group_quant_ue8m0(x, weight, eps, residual=res_buf)
        res_buf.copy_(res_in)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            (q_g, s_g), r_g = fused_rmsnorm_fp8_group_quant_ue8m0(
                x, weight, eps, residual=res_buf
            )
            y_g = deepgemm_w8a8_block_fp8_linear_with_fallback(
                q_g, linear.weight, [128, 128], linear.weight_scale_inv, input_scale=s_g
            )
        for amp in (0.0, 0.25, 4.0):
            x.normal_().mul_(amp)
            res_in.normal_().mul_(amp)
            res_buf.copy_(res_in)
            graph.replay()
            x_ref = x.clone()
            res_ref = res_in.clone()
            fused_add_rmsnorm(x_ref, res_ref, weight, eps)
            y_ref = deepgemm_w8a8_block_fp8_linear_with_fallback(
                x_ref, linear.weight, [128, 128], linear.weight_scale_inv
            )
            torch.testing.assert_close(y_g, y_ref, rtol=0, atol=0)
            torch.testing.assert_close(r_g, res_ref, rtol=0, atol=0)

    @torch.inference_mode()
    def test_norm_quant_readout_dispatch_and_fallbacks(self):
        """NORM_QUANT_READOUT must fuse on supported RMSNorm and fall back cleanly otherwise."""
        dim = 512
        m = 8
        norm = RMSNorm(dim).cuda().to(torch.bfloat16)
        x = torch.randn(m, dim, device="cuda", dtype=torch.bfloat16)
        res = torch.randn(m, dim, device="cuda", dtype=torch.bfloat16)

        # Supported read (no residual) and update_and_read (with residual).
        out_read, r_read = NORM_QUANT_READOUT.read(x, norm, quant_format="fp8_ue8m0")
        self.assertIsInstance(out_read, tuple)
        self.assertEqual(out_read[0].dtype, torch.float8_e4m3fn)
        self.assertEqual(out_read[1].dtype, torch.int32)
        self.assertIs(r_read, x)

        res_copy = res.clone()
        out_upd, r_upd = NORM_QUANT_READOUT.update_and_read(
            PLAIN_ADD, x, res_copy, norm, quant_format="fp8_ue8m0"
        )
        self.assertIsInstance(out_upd, tuple)
        self.assertIs(r_upd, res_copy)

        # Fallbacks must return plain BF16 tensors instead of tuples.
        out_addend, _ = NORM_QUANT_READOUT.update_and_read(
            PLAIN_ADD,
            x.clone(),
            res.clone(),
            norm,
            quant_format="fp8_ue8m0",
            post_residual_addition=torch.ones_like(x),
        )
        self.assertIsInstance(out_addend, torch.Tensor)

        gemma = GemmaRMSNorm(dim).cuda().to(torch.bfloat16)
        out_gemma, _ = NORM_QUANT_READOUT.read(x, gemma, quant_format="fp8_ue8m0")
        self.assertIsInstance(out_gemma, torch.Tensor)

        native_norm = RMSNorm(dim, force_native=True).cuda().to(torch.bfloat16)
        out_native, _ = NORM_QUANT_READOUT.read(
            x, native_norm, quant_format="fp8_ue8m0"
        )
        self.assertIsInstance(out_native, torch.Tensor)

        old_backend = get_fused_op_backend()
        try:
            set_fused_op_backend(KernelBackend.TORCH)
            out_torch, _ = NORM_QUANT_READOUT.read(x, norm, quant_format="fp8_ue8m0")
            self.assertIsInstance(out_torch, torch.Tensor)
        finally:
            set_fused_op_backend(old_backend)

        # Broadcast residual (stride(0) == 0 < D) must be rejected by the kernel
        # and materialize independent storage on fallback so distinct rows do not alias.
        x_bcast = torch.ones((2, dim), device="cuda", dtype=torch.bfloat16)
        x_bcast[1].fill_(2.0)
        broadcast_res = torch.zeros_like(x_bcast[:1]).expand(2, -1)
        with self.assertRaises(RuntimeError):
            fused_rmsnorm_fp8_group_quant_ue8m0(
                x_bcast, norm.weight.data, norm.variance_epsilon, residual=broadcast_res
            )
        out_bcast, _ = NORM_QUANT_READOUT.update_and_read(
            PLAIN_ADD,
            x_bcast.clone(),
            broadcast_res.clone(),
            norm,
            quant_format="fp8_ue8m0",
        )
        self.assertIsInstance(out_bcast, tuple)
        out_bcast_view, res_bcast_view = NORM_QUANT_READOUT.update_and_read(
            PLAIN_ADD,
            x_bcast.clone(),
            broadcast_res,
            norm,
            quant_format="fp8_ue8m0",
        )
        self.assertIsInstance(out_bcast_view, torch.Tensor)
        self.assertEqual(res_bcast_view.stride(), (dim, 1))
        torch.testing.assert_close(res_bcast_view, x_bcast, rtol=0, atol=0)
        torch.testing.assert_close(
            out_bcast_view, norm(x_bcast.clone()), rtol=0, atol=0
        )

        # Kernel registry lookup must resolve the registered JIT op.
        from sglang.kernels import select_kernel

        spec = select_kernel(
            "layernorm.fused_rmsnorm_fp8_group_quant_ue8m0",
            backend=KernelBackend.JIT,
        )
        self.assertIs(spec.load(), fused_rmsnorm_fp8_group_quant_ue8m0)


@unittest.skipUnless(
    get_device_sm() in (120, 121), "SM120 FP32-scale RMSNorm+FP8 quant kernel"
)
class TestRMSNormFP8GroupQuantFP32Sm120(CustomTestCase):
    @torch.inference_mode()
    def test_fp32_scale_parity_and_cutlass_consumption(self):
        from sglang.srt.layers.linear import ColumnParallelLinear
        from sglang.srt.layers.quantization.fp8 import Fp8Config
        from sglang.srt.layers.quantization.fp8_utils import (
            cutlass_w8a8_block_fp8_linear_with_fallback,
        )
        from sglang.srt.model_loader.utils import set_default_torch_dtype
        from sglang.test.layer_ut_utils import init_single_process_dist

        init_single_process_dist()
        torch.manual_seed(42)
        eps = 1e-6
        for dim in (128, 512, 2048, 4096):
            weight = torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0
            for m in (0, 1, 3, 4, 16, 127, 128, 129, 512):
                for fused_add in (False, True):
                    x = torch.randn(m, dim, device="cuda", dtype=torch.bfloat16)
                    res = (
                        torch.randn(m, dim, device="cuda", dtype=torch.bfloat16)
                        if fused_add
                        else None
                    )
                    res_fused = res.clone() if fused_add else None
                    (q_out, s_out), r_out = fused_rmsnorm_fp8_group_quant_fp32(
                        x, weight, eps, residual=res_fused
                    )
                    self.assertEqual(q_out.shape, (m, dim))
                    self.assertEqual(s_out.shape, (m, dim // 128))
                    self.assertEqual(s_out.dtype, torch.float32)
                    if m == 0:
                        continue
                    self.assertEqual(s_out.stride(), (1, m))
                    if fused_add:
                        x_ref = x.clone()
                        r_ref = res.clone()
                        fused_add_rmsnorm(x_ref, r_ref, weight, eps)
                    else:
                        x_ref = torch.empty_like(x)
                        rmsnorm(x, weight, out=x_ref, eps=eps)
                        r_ref = x
                    q_ref, s_ref = sglang_per_token_group_quant_fp8(
                        x_ref,
                        group_size=128,
                        column_major_scales=True,
                        scale_tma_aligned=False,
                        scale_ue8m0=False,
                    )
                    torch.testing.assert_close(r_out, r_ref, rtol=0, atol=0)
                    torch.testing.assert_close(s_out, s_ref, rtol=1e-5, atol=1e-6)
                    torch.testing.assert_close(
                        q_out.float(), q_ref.float(), rtol=0, atol=0
                    )

        dim, out_dim = 2048, 512
        config = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[128, 128],
        )
        with set_default_torch_dtype(torch.bfloat16):
            linear = ColumnParallelLinear(
                dim, out_dim, bias=False, quant_config=config, gather_output=False
            ).cuda()
        with torch.no_grad():
            w = (
                torch.randn(linear.weight.shape, device="cuda", dtype=torch.bfloat16)
                * 0.02
            )
            linear.weight.copy_(w.to(torch.float8_e4m3fn))
            linear.weight_scale_inv.fill_(0.01)
            linear.quant_method.process_weights_after_loading(linear)

        norm = RMSNorm(dim).cuda().to(torch.bfloat16)
        for m in (1, 3, 16, 128, 256):
            x = torch.randn(m, dim, device="cuda", dtype=torch.bfloat16)
            res = torch.randn(m, dim, device="cuda", dtype=torch.bfloat16)
            out_tuple, r_upd = NORM_QUANT_READOUT.update_and_read(
                PLAIN_ADD, x.clone(), res.clone(), norm, quant_format="fp8_cutlass"
            )
            self.assertIsInstance(out_tuple, tuple)
            actual = cutlass_w8a8_block_fp8_linear_with_fallback(
                out_tuple[0],
                linear.weight,
                [128, 128],
                linear.weight_scale_inv,
                input_scale=out_tuple[1],
            )
            x_ref = x.clone()
            r_ref = res.clone()
            fused_add_rmsnorm(x_ref, r_ref, norm.weight.data, norm.variance_epsilon)
            expected = cutlass_w8a8_block_fp8_linear_with_fallback(
                x_ref, linear.weight, [128, 128], linear.weight_scale_inv
            )
            torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(r_upd, r_ref, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
