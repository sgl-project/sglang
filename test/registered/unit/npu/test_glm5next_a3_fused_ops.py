import ast
import pathlib
import unittest
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.glm5next import glm5next_a3_fused_ops as ops
from sglang.srt.hardware_backend.npu.glm5next.glm5next_a3_fused_ops import (
    _can_use_fused_split_l2norm,
    glm5next_kda_gate_beta,
    glm5next_qk_l2norm,
    glm5next_rms_norm_gated,
    is_glm5next_a3_kda_gate_beta_fusion_enabled,
    is_glm5next_a3_kda_glue_fusion_enabled,
    is_glm5next_a3_kda_int8_allgather_enabled,
    is_glm5next_a3_o_norm_fusion_enabled,
    ref_glm5next_kda_gate_beta,
    ref_glm5next_qk_l2norm,
    ref_glm5next_rms_norm_gated,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestGlm5NextA3FusedOps(unittest.TestCase):
    def test_env_defaults_and_hardware_gates(self):
        cases = [
            (
                envs.SGLANG_OPT_GLM5NEXT_A3_KDA_GLUE_FUSION,
                is_glm5next_a3_kda_glue_fusion_enabled,
                False,
            ),
            (
                envs.SGLANG_OPT_GLM5NEXT_A3_KDA_INT8_ALLGATHER,
                is_glm5next_a3_kda_int8_allgather_enabled,
                False,
            ),
            (
                envs.SGLANG_OPT_GLM5NEXT_A3_KDA_GATE_BETA_FUSION,
                is_glm5next_a3_kda_gate_beta_fusion_enabled,
                False,
            ),
            (
                envs.SGLANG_OPT_GLM5NEXT_A3_O_NORM_FUSION,
                is_glm5next_a3_o_norm_fusion_enabled,
                False,
            ),
        ]
        for env_flag, gate_fn, expected_default in cases:
            with self.subTest(flag=env_flag.name):
                self.assertEqual(env_flag.default, expected_default)
                with (
                    patch.object(ops, "is_npu", return_value=True),
                    patch.object(ops, "is_npu_arch35", return_value=False),
                ):
                    with env_flag.override(True):
                        self.assertTrue(gate_fn())
                    with env_flag.override(False):
                        self.assertFalse(gate_fn())
                with (
                    patch.object(ops, "is_npu", return_value=True),
                    patch.object(ops, "is_npu_arch35", return_value=True),
                ):
                    with env_flag.override(True):
                        self.assertFalse(gate_fn())
                with (
                    patch.object(ops, "is_npu", return_value=False),
                    patch.object(ops, "is_npu_arch35", return_value=False),
                ):
                    with env_flag.override(True):
                        self.assertFalse(gate_fn())

    def test_qk_l2norm_reference_and_strided_views(self):
        for num_heads in (4, 8):
            for num_tokens in (1, 64, 1024, 2048):
                with self.subTest(T=num_tokens, num_heads=num_heads):
                    mixed_qkv = torch.randn(
                        num_tokens, 3 * num_heads * 128, dtype=torch.bfloat16
                    )
                    q_s, k_s, _ = mixed_qkv.split(
                        [num_heads * 128, num_heads * 128, num_heads * 128], dim=-1
                    )
                    q_view = q_s.unflatten(-1, (-1, 128)).unsqueeze(0)
                    k_view = k_s.unflatten(-1, (-1, 128)).unsqueeze(0)
                    self.assertTrue(
                        _can_use_fused_split_l2norm(
                            q_view.squeeze(0), k_view.squeeze(0)
                        )
                    )
                    if num_tokens > 1:
                        self.assertFalse(q_view.is_contiguous())
                        self.assertFalse(k_view.is_contiguous())

                    q_out, k_out = glm5next_qk_l2norm(q_view, k_view, eps=1e-6)
                    q_ref, k_ref = ref_glm5next_qk_l2norm(q_view, k_view, eps=1e-6)
                    self.assertTrue(q_out.is_contiguous())
                    self.assertTrue(k_out.is_contiguous())
                    self.assertEqual(q_out.shape, (1, num_tokens, num_heads, 128))
                    torch.testing.assert_close(q_out, q_ref, rtol=0, atol=0)
                    torch.testing.assert_close(k_out, k_ref, rtol=0, atol=0)

        # Non-split-eligible stride returns False from fast predicate
        q_ns = torch.randn(16, 6, 128, dtype=torch.bfloat16)
        k_ns = torch.randn(16, 6, 128, dtype=torch.bfloat16)
        self.assertFalse(_can_use_fused_split_l2norm(q_ns, k_ns))

        # Contiguous 3D input
        q_c = torch.randn(32, 4, 128, dtype=torch.bfloat16)
        k_c = torch.randn(32, 4, 128, dtype=torch.bfloat16)
        qo_c, ko_c = glm5next_qk_l2norm(q_c, k_c)
        qr_c, kr_c = ref_glm5next_qk_l2norm(q_c, k_c)
        torch.testing.assert_close(qo_c, qr_c, rtol=0, atol=0)
        torch.testing.assert_close(ko_c, kr_c, rtol=0, atol=0)

        # Empty T=0 batch
        q_empty = torch.empty(1, 0, 8, 128, dtype=torch.bfloat16)
        k_empty = torch.empty(1, 0, 8, 128, dtype=torch.bfloat16)
        qo_e, ko_e = glm5next_qk_l2norm(q_empty, k_empty)
        self.assertEqual(qo_e.shape, q_empty.shape)
        self.assertEqual(ko_e.shape, k_empty.shape)

        # Mismatched shapes rejected
        with self.assertRaises(ValueError):
            glm5next_qk_l2norm(torch.empty(1, 4, 4, 128), torch.empty(1, 4, 8, 128))

    def test_kda_gate_beta_reference_and_cpu_guard(self):
        for num_tokens in (1, 64, 512):
            for lower_bound in (-5.0, None):
                for use_bias in (True, False):
                    with self.subTest(T=num_tokens, lb=lower_bound, use_bias=use_bias):
                        h, d = 4, 128
                        gate = torch.randn(1, num_tokens, h * d, dtype=torch.bfloat16)
                        a_log = torch.randn(1, 1, h, 1, dtype=torch.float32)
                        beta = torch.randn(1, num_tokens, h, dtype=torch.bfloat16)
                        bias = (
                            torch.randn(h * d, dtype=torch.float32)
                            if use_bias
                            else None
                        )

                        g_ref, b_ref = ref_glm5next_kda_gate_beta(
                            gate,
                            a_log,
                            beta,
                            d,
                            gate_bias=bias,
                            lower_bound=lower_bound,
                        )
                        self.assertEqual(g_ref.dtype, torch.float32)
                        self.assertEqual(b_ref.dtype, torch.float32)
                        self.assertEqual(g_ref.shape, (1, num_tokens, h, d))
                        self.assertEqual(b_ref.shape, (1, num_tokens, h))
                        self.assertTrue(torch.isfinite(g_ref).all())
                        self.assertTrue(torch.isfinite(b_ref).all())
                        torch.testing.assert_close(
                            b_ref, beta.float().sigmoid(), rtol=0, atol=0
                        )
                        # On CPU, fused launcher returns None so caller falls back cleanly.
                        self.assertIsNone(
                            glm5next_kda_gate_beta(
                                gate,
                                a_log,
                                beta,
                                d,
                                gate_bias=bias,
                                lower_bound=lower_bound,
                            )
                        )

        # Empty T=0 returns empty FP32 tensors with expected shapes
        ge, be = glm5next_kda_gate_beta(
            torch.empty(1, 0, 4, 128, dtype=torch.bfloat16),
            torch.randn(1, 1, 4, 1, dtype=torch.float32),
            torch.empty(1, 0, 4, dtype=torch.bfloat16),
            128,
        )
        self.assertEqual(ge.shape, (1, 0, 4, 128))
        self.assertEqual(be.shape, (1, 0, 4))

    def test_rms_norm_gated_reference_and_cpu_guard(self):
        for activation in ("sigmoid", "silu"):
            with self.subTest(activation=activation):
                x = torch.randn(1, 64, 4, 128, dtype=torch.bfloat16)
                g = torch.randn(1, 64, 4, 128, dtype=torch.bfloat16)
                w = torch.randn(128, dtype=torch.bfloat16)
                y_ref = ref_glm5next_rms_norm_gated(
                    x, g, w, eps=1e-5, activation=activation
                )
                self.assertEqual(y_ref.shape, x.shape)
                self.assertEqual(y_ref.dtype, x.dtype)
                self.assertTrue(torch.isfinite(y_ref).all())
                self.assertIsNone(
                    glm5next_rms_norm_gated(x, g, w, eps=1e-5, activation=activation)
                )

        # Unsupported activation raises on ref and returns None on fused launcher
        with self.assertRaises(ValueError):
            ref_glm5next_rms_norm_gated(
                torch.randn(2, 128),
                torch.randn(2, 128),
                torch.randn(128),
                activation="gelu",
            )
        self.assertIsNone(
            glm5next_rms_norm_gated(
                torch.randn(2, 128),
                torch.randn(2, 128),
                torch.randn(128),
                activation="gelu",
            )
        )

    def test_triton_module_ast_and_kernel_definitions(self):
        ops_path = pathlib.Path(ops.__file__)
        source = ops_path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        defined_funcs = {
            node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
        }
        expected_kernels = {
            "_glm5next_qk_l2norm_kernel",
            "_glm5next_qk_fused_split_l2norm_kernel",
            "_glm5next_kda_gate_beta_kernel",
            "_glm5next_rms_norm_gated_kernel",
        }
        self.assertTrue(expected_kernels.issubset(defined_funcs))
        if ops.HAS_TRITON_GLM5NEXT_A3_FUSED_OPS:
            for name in expected_kernels:
                self.assertTrue(hasattr(ops, name), f"Missing Triton kernel {name}")

    def test_can_kda_cp_int8_allgather_unwraps_kda_npu_w8a8(self):
        from types import SimpleNamespace

        from sglang.srt.models import glm5_next

        method = object.__new__(glm5_next._KdaNpuW8A8LinearMethod)
        method._quantized = True
        attn = SimpleNamespace(
            do_fuse_qkvbfg=True,
            fused_qkvbfg_a_proj=SimpleNamespace(quant_method=method),
        )
        fb = SimpleNamespace(attn_cp_metadata=SimpleNamespace(gather_index=None))
        x = torch.zeros(16, 4096, dtype=torch.bfloat16)
        with (
            patch.object(
                glm5_next._cp_interleave, "is_interleave_extend", return_value=True
            ),
            patch.object(
                glm5_next._cp_interleave, "_use_interleave_rows", return_value=True
            ),
        ):
            self.assertTrue(glm5_next._can_kda_cp_int8_allgather(attn, x, fb))
            method._quantized = False
            self.assertFalse(glm5_next._can_kda_cp_int8_allgather(attn, x, fb))
            direct = type("NPUW8A8Int8DynamicLinearMethod", (), {})()
            attn.fused_qkvbfg_a_proj.quant_method = direct
            self.assertTrue(glm5_next._can_kda_cp_int8_allgather(attn, x, fb))


if __name__ == "__main__":
    unittest.main()
