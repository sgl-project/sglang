import itertools
import math
import unittest

import sgl_kernel  # noqa: F401
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import (
    BLOCK_K,
    BLOCK_N,
    factor_for_scale,
    fp8_max,
    fp8_min,
    fp8_w8a8_linear_reference,
    per_token_quant_int8,
    precision,
    scaled_weight,
    torch_naive_moe,
    torch_w8a8_per_column_moe,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="extra-test-cpu-intel")

torch.manual_seed(1234)


class TestSharedExpert(CustomTestCase):
    M = [2, 121]
    N = [32, 32 * 4]
    K = [32, 32 * 2]
    routed_scaling_factor = [16]
    apply_scaling_factor = [True, False]

    M_fp8 = [2, 12]
    N_fp8 = [512]
    K_fp8 = [256]

    def test_fp8_w8a8_shared_expert(self):
        for m, n, k, inplace in [
            (0, 128, 128, False),
            (1, 128, 256, True),
            (35, 256, 128, False),
        ]:
            with self.subTest(m=m, n=n, k=k, inplace=inplace):
                x = torch.randn(m, k, dtype=torch.bfloat16) / math.sqrt(k)
                if m > 1:
                    x[0].zero_()
                    x[-1, 0] = 4
                w1 = (torch.randn(2 * n, k) * 8).to(torch.float8_e4m3fn)
                w2 = (torch.randn(k, n) * 8).to(torch.float8_e4m3fn)
                s1 = torch.rand(2 * n // 128, k // 128) * 0.1
                s2 = torch.rand(k // 128, n // 128) * 0.1
                p1, ps1 = torch.ops.sgl_kernel.fp8_linear_prepack_cpu(
                    w1, s1, [128, 128], False
                )
                p2, ps2 = torch.ops.sgl_kernel.fp8_linear_prepack_cpu(
                    w2, s2, [128, 128], False
                )
                if p1.ndim != 4:
                    self.skipTest("native AMX-FP8 BRGEMM is unavailable")
                routed = torch.randn_like(x) / 10
                gate_up = fp8_w8a8_linear_reference(x, w1, s1)
                gate, up = gate_up.float().chunk(2, dim=-1)
                hidden = (torch.nn.functional.silu(gate) * up).bfloat16()
                down = fp8_w8a8_linear_reference(hidden, w2, s2)
                expected = (down.float() + routed.float() * 1.5).bfloat16()
                actual = torch.ops.sgl_kernel.shared_expert_cpu(
                    x.clone(),
                    p1,
                    p2,
                    routed,
                    1.5,
                    inplace,
                    False,
                    True,
                    ps1,
                    ps2,
                    [128, 128],
                    True,
                )
                torch.testing.assert_close(actual, expected, atol=0.003, rtol=0.08)

    def _bf16_shared_expert(self, m, n, k, routed_scaling_factor, apply_scaling_factor):
        dtype = torch.bfloat16

        hidden_states = torch.randn(m, k, dtype=dtype) / k
        w1 = torch.randn(2 * n, k, dtype=dtype)
        w2 = torch.randn(k, n, dtype=dtype)
        fused_output = (
            torch.randn(m, k, dtype=dtype) / k if apply_scaling_factor else None
        )
        routed_scaling_factor = routed_scaling_factor if apply_scaling_factor else None

        # fused moe mutates content in hs
        hidden_states2 = hidden_states.clone()

        # bfloat16
        ref = torch_naive_moe(
            hidden_states,
            w1,
            w2,
            fused_output,
            routed_scaling_factor,
            output_dtype=dtype,
        )
        out = torch.ops.sgl_kernel.shared_expert_cpu(
            hidden_states2,
            w1,
            w2,
            fused_output,
            routed_scaling_factor,
            True,
            False,
            False,
            None,
            None,
            None,
            False,
        )

        atol = rtol = precision[ref.dtype]
        torch.testing.assert_close(ref, out, atol=atol, rtol=rtol)

    def test_bf16_shared_expert(self):
        for params in itertools.product(
            self.M,
            self.N,
            self.K,
            self.routed_scaling_factor,
            self.apply_scaling_factor,
        ):
            with self.subTest(
                m=params[0],
                n=params[1],
                k=params[2],
                routed_scaling_factor=params[3],
                apply_scaling_factor=params[4],
            ):
                self._bf16_shared_expert(*params)

    def _int8_shared_expert(self, m, n, k, routed_scaling_factor, apply_scaling_factor):
        dtype = torch.bfloat16

        hidden_states = torch.randn(m, k, dtype=dtype) / k
        w1 = torch.randn(2 * n, k, dtype=dtype)
        w2 = torch.randn(k, n, dtype=dtype)
        fused_output = (
            torch.randn(m, k, dtype=dtype) / k if apply_scaling_factor else None
        )
        routed_scaling_factor = routed_scaling_factor if apply_scaling_factor else None

        # fused moe mutates content in hs
        hidden_states2 = hidden_states.clone()

        w1_q, w1_s = per_token_quant_int8(w1)
        w2_q, w2_s = per_token_quant_int8(w2)
        ref = torch_w8a8_per_column_moe(
            hidden_states,
            w1_q,
            w2_q,
            w1_s,
            w2_s,
            fused_output,
            routed_scaling_factor,
        )
        out = torch.ops.sgl_kernel.shared_expert_cpu(
            hidden_states2,
            w1_q,
            w2_q,
            fused_output,
            routed_scaling_factor,
            True,
            True,
            False,
            w1_s,
            w2_s,
            None,
            False,
        )

        atol = rtol = precision[ref.dtype]
        torch.testing.assert_close(ref, out, atol=atol, rtol=rtol)

    def test_int8_shared_expert(self):
        for params in itertools.product(
            self.M,
            self.N,
            self.K,
            self.routed_scaling_factor,
            self.apply_scaling_factor,
        ):
            with self.subTest(
                m=params[0],
                n=params[1],
                k=params[2],
                routed_scaling_factor=params[3],
                apply_scaling_factor=params[4],
            ):
                self._int8_shared_expert(*params)

    def _fp8_shared_expert(self, m, n, k, routed_scaling_factor, apply_scaling_factor):
        dtype = torch.bfloat16

        hidden_states = torch.randn(m, k, dtype=dtype) / math.sqrt(k)

        w1_fp32 = torch.randn(1, 2 * n, k)
        w1 = (w1_fp32 * fp8_max).clamp(min=fp8_min, max=fp8_max).to(torch.float8_e4m3fn)

        w2_fp32 = torch.randn(1, k, n)
        w2 = (w2_fp32 * fp8_max).clamp(min=fp8_min, max=fp8_max).to(torch.float8_e4m3fn)

        w1s = torch.randn(1, 2 * n // BLOCK_N, k // BLOCK_K) * factor_for_scale
        w2s = torch.randn(1, k // BLOCK_N, n // BLOCK_K) * factor_for_scale

        w1_scaled = scaled_weight(w1, w1s).view(2 * n, k)
        w2_scaled = scaled_weight(w2, w2s).view(k, n)

        # change back to 2D
        w1, w2 = w1.squeeze(0), w2.squeeze(0)
        w1s, w2s = w1s.squeeze(0), w2s.squeeze(0)
        w1_scaled, w2_scaled = w1_scaled.squeeze(0), w2_scaled.squeeze(0)

        fused_output = (
            torch.randn(m, k, dtype=dtype) / math.sqrt(k)
            if apply_scaling_factor
            else None
        )
        routed_scaling_factor = routed_scaling_factor if apply_scaling_factor else None
        hidden_states2 = hidden_states.clone()

        # ref with bfloat16
        ref = torch_naive_moe(
            hidden_states,
            w1_scaled,
            w2_scaled,
            fused_output,
            routed_scaling_factor,
            output_dtype=dtype,
        )

        w1 = torch.ops.sgl_kernel.convert_weight_packed(w1)  # [2N, K]
        w2 = torch.ops.sgl_kernel.convert_weight_packed(w2)  # [K, N]
        out = torch.ops.sgl_kernel.shared_expert_cpu(
            hidden_states2,
            w1,
            w2,
            fused_output,
            routed_scaling_factor,
            True,
            False,
            True,
            w1s,
            w2s,
            [BLOCK_N, BLOCK_K],
            True,
        )

        atol = rtol = precision[ref.dtype]
        torch.testing.assert_close(ref, out, atol=atol, rtol=rtol)

    def test_fp8_shared_expert(self):
        for params in itertools.product(
            self.M_fp8,
            self.N_fp8,
            self.K_fp8,
            self.routed_scaling_factor,
            self.apply_scaling_factor,
        ):
            with self.subTest(
                m=params[0],
                n=params[1],
                k=params[2],
                routed_scaling_factor=params[3],
                apply_scaling_factor=params[4],
            ):
                self._fp8_shared_expert(*params)

    def test_shared_expert_swiglu_limit(self):
        dtype = torch.bfloat16
        swiglu_limit = 10.0

        for m in [2, 35]:
            # BF16 (m=2 exercises tinygemm, m=35 exercises brgemm)
            n, k = 64, 128
            hidden_states = torch.randn(m, k, dtype=dtype) * 1.5
            w1 = torch.randn(2 * n, k, dtype=dtype)
            w2 = torch.randn(k, n, dtype=dtype) * (0.05 / math.sqrt(n))
            fused_output = torch.randn(m, k, dtype=dtype) * 0.1
            routed_scaling_factor = 2.0

            ic0 = hidden_states.float() @ w1.float().t()
            gate, up = ic0[..., :n], ic0[..., n:]
            ic1 = (
                (
                    torch.nn.functional.silu(gate.clamp(max=swiglu_limit))
                    * up.clamp(min=-swiglu_limit, max=swiglu_limit)
                )
                .to(dtype)
                .float()
            )
            ref = (
                ic1 @ w2.float().t() + fused_output.float() * routed_scaling_factor
            ).to(dtype)

            out = torch.ops.sgl_kernel.shared_expert_cpu(
                hidden_states.clone(),
                w1,
                w2,
                fused_output,
                routed_scaling_factor,
                True,
                False,
                False,
                None,
                None,
                None,
                False,
                swiglu_limit,
            )
            atol = rtol = precision[dtype]
            torch.testing.assert_close(ref, out, atol=atol, rtol=rtol)

            # FP8 W8A16
            n_fp8, k_fp8 = 128, 128
            hidden_states = torch.randn(m, k_fp8, dtype=dtype) * 1.5
            w1_fp32 = torch.randn(1, 2 * n_fp8, k_fp8)
            w1_fp8 = (
                (w1_fp32 * fp8_max)
                .clamp(min=fp8_min, max=fp8_max)
                .to(torch.float8_e4m3fn)
            )
            w2_fp32 = torch.randn(1, k_fp8, n_fp8)
            w2_fp8 = (
                (w2_fp32 * fp8_max)
                .clamp(min=fp8_min, max=fp8_max)
                .to(torch.float8_e4m3fn)
            )
            w1s = (
                torch.rand(1, 2 * n_fp8 // BLOCK_N, k_fp8 // BLOCK_K) + 0.5
            ) * factor_for_scale
            w2s = (
                torch.rand(1, k_fp8 // BLOCK_N, n_fp8 // BLOCK_K)
                * factor_for_scale
                * (0.05 / math.sqrt(n_fp8))
            )
            w1_scaled = scaled_weight(w1_fp8, w1s).view(2 * n_fp8, k_fp8)
            w2_scaled = scaled_weight(w2_fp8, w2s).view(k_fp8, n_fp8)
            w1_fp8, w2_fp8 = w1_fp8.squeeze(0), w2_fp8.squeeze(0)
            w1s, w2s = w1s.squeeze(0), w2s.squeeze(0)
            fused_output = torch.randn(m, k_fp8, dtype=dtype) * 0.1

            ic0 = hidden_states.float() @ w1_scaled.float().t()
            gate, up = ic0[..., :n_fp8], ic0[..., n_fp8:]
            ic1 = (
                (
                    torch.nn.functional.silu(gate.clamp(max=swiglu_limit))
                    * up.clamp(min=-swiglu_limit, max=swiglu_limit)
                )
                .to(dtype)
                .float()
            )
            ref = (
                ic1 @ w2_scaled.float().t()
                + fused_output.float() * routed_scaling_factor
            ).to(dtype)

            out = torch.ops.sgl_kernel.shared_expert_cpu(
                hidden_states.clone(),
                torch.ops.sgl_kernel.convert_weight_packed(w1_fp8),
                torch.ops.sgl_kernel.convert_weight_packed(w2_fp8),
                fused_output,
                routed_scaling_factor,
                True,
                False,
                True,
                w1s,
                w2s,
                [BLOCK_N, BLOCK_K],
                True,
                swiglu_limit,
            )
            torch.testing.assert_close(ref, out, atol=atol, rtol=rtol)

        # INT8 W8A8 rejects clamp limit explicitly
        m, n, k = 2, 64, 64
        hidden_states = torch.randn(m, k, dtype=dtype)
        w1_q, w1_s = per_token_quant_int8(torch.randn(2 * n, k, dtype=dtype))
        w2_q, w2_s = per_token_quant_int8(torch.randn(k, n, dtype=dtype))
        with self.assertRaises(RuntimeError):
            torch.ops.sgl_kernel.shared_expert_cpu(
                hidden_states,
                w1_q,
                w2_q,
                None,
                None,
                True,
                True,
                False,
                w1_s,
                w2_s,
                None,
                False,
                swiglu_limit,
            )


if __name__ == "__main__":
    unittest.main()
