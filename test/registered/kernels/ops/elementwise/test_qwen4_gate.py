"""Correctness coverage for Qwen4 PLE norm + gate kernels."""

import unittest

import torch

from sglang.kernels.ops.elementwise.qwen4_gate import (
    can_fuse_qwen4_gate_reduce,
    can_fuse_qwen4_norm_gate_norm,
    fused_qwen4_gate_reduce,
    fused_qwen4_norm_gate_norm,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")

requires_cuda = unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")


def _grouped_gemma_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    if x.numel() == 0:
        return x.clone()
    x_f32 = x.float()
    var = x_f32.pow(2).mean(dim=-1, keepdim=True)
    w_f32 = weight.float().view(1, x.shape[1], x.shape[2]) + 1.0
    return (x_f32 * torch.rsqrt(var + eps) * w_f32).to(x.dtype)


def _reference_norm_gate_norm(
    key: torch.Tensor,
    query: torch.Tensor,
    value: torch.Tensor,
    w_key: torch.Tensor,
    w_query: torch.Tensor,
    w_conv: torch.Tensor,
    *,
    key_eps: float,
    query_eps: float,
    conv_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    hidden_size = key.shape[-1]
    key_normed = _grouped_gemma_rmsnorm(key, w_key, key_eps)
    query_normed = _grouped_gemma_rmsnorm(query, w_query, query_eps)
    gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / (hidden_size**0.5)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gate = torch.sigmoid(gate)
    gated_value = gate * value.unsqueeze(-2)
    gated_value_normed = _grouped_gemma_rmsnorm(gated_value, w_conv, conv_eps)
    return gated_value, gated_value_normed


def _assert_bf16_ulp(actual: torch.Tensor, expected: torch.Tensor, max_ulp: int):
    if actual.numel() == 0:
        return
    a_bits = actual.view(torch.uint16).to(torch.int32)
    e_bits = expected.view(torch.uint16).to(torch.int32)
    diff = (a_bits - e_bits).abs().max().item()
    if diff > max_ulp:
        torch.testing.assert_close(
            actual.float(), expected.float(), rtol=1.6e-2, atol=1e-3
        )


@requires_cuda
class TestQwen4Gate(CustomTestCase):
    def test_norm_gate_norm_matches_unfused_reference(self):
        generator = torch.Generator(device="cuda").manual_seed(42)
        for hc_count, hidden_size in (
            (4, 2048),
            (4, 2560),
            (1, 2048),
            (2, 4096),
        ):
            for weight_dtype in (torch.bfloat16, torch.float32):
                for tokens in (0, 1, 7, 65):
                    with self.subTest(
                        hc_count=hc_count,
                        hidden_size=hidden_size,
                        weight_dtype=weight_dtype,
                        tokens=tokens,
                    ):
                        key = torch.randn(
                            (tokens, hc_count, hidden_size),
                            device="cuda",
                            dtype=torch.bfloat16,
                            generator=generator,
                        )
                        query = torch.randn(
                            (tokens, hc_count, hidden_size),
                            device="cuda",
                            dtype=torch.bfloat16,
                            generator=generator,
                        )
                        value = torch.randn(
                            (tokens, hidden_size),
                            device="cuda",
                            dtype=torch.bfloat16,
                            generator=generator,
                        )
                        w_key = torch.randn(
                            (hc_count * hidden_size,),
                            device="cuda",
                            dtype=weight_dtype,
                            generator=generator,
                        )
                        w_query = torch.randn(
                            (hc_count * hidden_size,),
                            device="cuda",
                            dtype=weight_dtype,
                            generator=generator,
                        )
                        w_conv = torch.randn(
                            (hc_count * hidden_size,),
                            device="cuda",
                            dtype=weight_dtype,
                            generator=generator,
                        )

                        expected_gv, expected_normed = _reference_norm_gate_norm(
                            key,
                            query,
                            value,
                            w_key,
                            w_query,
                            w_conv,
                            key_eps=1e-5,
                            query_eps=1e-3,
                            conv_eps=1e-2,
                        )
                        actual_gv, actual_normed = fused_qwen4_norm_gate_norm(
                            key,
                            query,
                            value,
                            w_key,
                            w_query,
                            w_conv,
                            key_eps=1e-5,
                            query_eps=1e-3,
                            conv_eps=1e-2,
                        )
                        _assert_bf16_ulp(actual_gv, expected_gv, max_ulp=2)
                        _assert_bf16_ulp(actual_normed, expected_normed, max_ulp=2)

    def test_gate_reduce_generalizes_hidden_size(self):
        generator = torch.Generator(device="cuda").manual_seed(7)
        for hc_count, hidden_size in ((4, 2048), (4, 2560), (2, 1024)):
            key = torch.randn(
                (16, hc_count, hidden_size),
                device="cuda",
                dtype=torch.bfloat16,
                generator=generator,
            )
            query = torch.randn(
                (16, hc_count, hidden_size),
                device="cuda",
                dtype=torch.bfloat16,
                generator=generator,
            )
            value = torch.randn(
                (16, hidden_size),
                device="cuda",
                dtype=torch.bfloat16,
                generator=generator,
            )
            self.assertTrue(can_fuse_qwen4_gate_reduce(key, query, value))
            actual_reduce = fused_qwen4_gate_reduce(key, query, value)

            gate = (key * query).sum(dim=-1, keepdim=True) / (hidden_size**0.5)
            gate_ref = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
            expected = torch.sigmoid(gate_ref) * value.unsqueeze(-2)
            _assert_bf16_ulp(actual_reduce, expected, max_ulp=2)

    def test_predicates_reject_invalid_inputs(self):
        key = torch.randn((4, 4, 2048), device="cuda", dtype=torch.bfloat16)
        query = torch.randn((4, 4, 2048), device="cuda", dtype=torch.bfloat16)
        value = torch.randn((4, 2048), device="cuda", dtype=torch.bfloat16)
        w = torch.zeros((4 * 2048,), device="cuda", dtype=torch.bfloat16)
        self.assertTrue(can_fuse_qwen4_norm_gate_norm(key, query, value, w, w, w))
        self.assertFalse(
            can_fuse_qwen4_norm_gate_norm(key.float(), query, value, w, w, w)
        )
        self.assertFalse(can_fuse_qwen4_norm_gate_norm(key, query, value, w[:-1], w, w))
        self.assertFalse(
            can_fuse_qwen4_norm_gate_norm(key, query, value, w.cpu(), w, w)
        )

    def test_cuda_graph_capture_and_replay(self):
        key = torch.randn((8, 4, 2048), device="cuda", dtype=torch.bfloat16)
        query = torch.randn((8, 4, 2048), device="cuda", dtype=torch.bfloat16)
        value = torch.randn((8, 2048), device="cuda", dtype=torch.bfloat16)
        w_key = torch.randn((8192,), device="cuda", dtype=torch.bfloat16)
        w_query = torch.randn((8192,), device="cuda", dtype=torch.bfloat16)
        w_conv = torch.randn((8192,), device="cuda", dtype=torch.bfloat16)

        fused_qwen4_norm_gate_norm(key, query, value, w_key, w_query, w_conv)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_gv, out_normed = fused_qwen4_norm_gate_norm(
                key, query, value, w_key, w_query, w_conv
            )

        key.normal_()
        query.normal_()
        value.normal_()
        graph.replay()
        ref_gv, ref_normed = fused_qwen4_norm_gate_norm(
            key, query, value, w_key, w_query, w_conv
        )
        self.assertTrue(torch.equal(out_gv, ref_gv))
        self.assertTrue(torch.equal(out_normed, ref_normed))


if __name__ == "__main__":
    unittest.main()
