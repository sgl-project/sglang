"""Dynamic FP8 MoE activations must use per-token scales with per-tensor weights."""

import unittest

import torch
import triton.language as tl

from sglang.kernels.ops.moe.fused_moe_triton_kernels import (
    fused_moe_kernel,
    invoke_fused_moe_kernel,
)
from sglang.kernels.ops.quantization.fp8_kernel import scaled_fp8_quant
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _align(topk_ids: torch.Tensor, num_experts: int, block_m: int):
    """Sort routes by expert and pad each expert to whole BLOCK_SIZE_M tiles."""
    flat = topk_ids.flatten()
    sorted_ids, expert_ids = [], []
    for expert in range(num_experts):
        routes = (flat == expert).nonzero().flatten().tolist()
        if not routes:
            continue
        routes += [flat.numel()] * (-len(routes) % block_m)
        sorted_ids += routes
        expert_ids += [expert] * (len(routes) // block_m)
    return (
        torch.tensor(sorted_ids, device=topk_ids.device, dtype=torch.int32),
        torch.tensor(expert_ids, device=topk_ids.device, dtype=torch.int32),
        torch.tensor([len(sorted_ids)], device=topk_ids.device, dtype=torch.int32),
    )


def _reference_moe_gemm(
    a_q: torch.Tensor,
    a_scale: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    per_channel_weight: bool,
) -> torch.Tensor:
    """Exact FP32 dequantized reference for invoke_fused_moe_kernel."""
    m, top_k = topk_ids.shape
    n = w_q.shape[1]
    a_f = a_q.float() * a_scale.float()
    ref = torch.empty((m, top_k, n), device=a_q.device, dtype=torch.bfloat16)
    for row in range(m):
        for k_idx in range(top_k):
            expert = int(topk_ids[row, k_idx].item())
            w_s = w_scale[expert].float()
            if per_channel_weight:
                w_f = w_q[expert].float() * w_s[:, None]
            else:
                w_f = w_q[expert].float() * w_s
            ref[row, k_idx] = (a_f[row : row + 1] @ w_f.t())[0].to(torch.bfloat16)
    return ref


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9),
    "Requires SM89+ for FP8 GEMM",
)
class TestFusedMoeFp8PerTokenAct(CustomTestCase):
    def _make_weights(self, num_experts: int, n: int, k: int, per_channel: bool):
        torch.manual_seed(0)
        w_bf16 = torch.randn(num_experts, n, k, device="cuda", dtype=torch.bfloat16)
        # Distinct per-expert magnitudes verify expert-level B_scale indexing.
        for e in range(num_experts):
            w_bf16[e] *= (e + 1) * 0.3

        w_q = torch.empty_like(w_bf16, dtype=torch.float8_e4m3fn)
        if per_channel:
            w_s = torch.empty((num_experts, n), device="cuda", dtype=torch.float32)
            for e in range(num_experts):
                w_q[e], s = scaled_fp8_quant(w_bf16[e], use_per_token_if_dynamic=True)
                w_s[e] = s.squeeze(-1)
        else:
            w_s = torch.empty((num_experts,), device="cuda", dtype=torch.float32)
            for e in range(num_experts):
                w_q[e], s = scaled_fp8_quant(w_bf16[e], use_per_token_if_dynamic=False)
                w_s[e] = s.squeeze()
        return w_q, w_s

    def test_dynamic_fp8_per_token_isolation_and_accuracy(self):
        num_experts, n, k, top_k = 8, 256, 256, 2
        w_q, w_s = self._make_weights(num_experts, n, k, per_channel=False)

        for m, block_m in [(1, 16), (8, 16), (8, 64), (33, 64)]:
            with self.subTest(m=m, block_m=block_m):
                torch.manual_seed(42 + m)
                x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.5
                topk_ids = (
                    torch.arange(m * top_k, device="cuda", dtype=torch.int32).view(
                        m, top_k
                    )
                    % (num_experts - 1)
                    + 1
                )
                topk_weights = torch.full(
                    (m, top_k), 1.0 / top_k, device="cuda", dtype=torch.float32
                )
                cfg = {
                    "BLOCK_SIZE_M": block_m,
                    "BLOCK_SIZE_N": 64,
                    "BLOCK_SIZE_K": 64,
                    "GROUP_SIZE_M": 8,
                    "num_warps": 4,
                    "num_stages": 3,
                }
                sorted_ids, expert_ids, num_post = _align(
                    topk_ids, num_experts, block_m
                )

                c1 = torch.empty((m, top_k, n), device="cuda", dtype=torch.bfloat16)
                invoke_fused_moe_kernel(
                    x,
                    w_q,
                    None,
                    c1,
                    None,
                    w_s,
                    None,
                    topk_weights,
                    topk_ids,
                    sorted_ids,
                    expert_ids,
                    num_post,
                    False,
                    top_k,
                    cfg,
                    tl.bfloat16,
                    use_fp8_w8a8=True,
                    use_int8_w8a8=False,
                    use_int8_w8a16=False,
                    use_int4_w4a16=False,
                    per_channel_quant=False,
                    block_shape=None,
                )

                # Verify agreement with per-token activation + per-expert weight ref.
                a_q, a_s = scaled_fp8_quant(x, None, use_per_token_if_dynamic=True)
                ref = _reference_moe_gemm(
                    a_q, a_s, w_q, w_s, topk_ids, per_channel_weight=False
                )
                torch.testing.assert_close(c1, ref, rtol=2e-2, atol=2e-1)

                # Perturbing the last token must not alter earlier tokens.
                if m > 1:
                    x_outlier = x.clone()
                    x_outlier[-1] *= 50.0
                    c2 = torch.empty_like(c1)
                    invoke_fused_moe_kernel(
                        x_outlier,
                        w_q,
                        None,
                        c2,
                        None,
                        w_s,
                        None,
                        topk_weights,
                        topk_ids,
                        sorted_ids,
                        expert_ids,
                        num_post,
                        False,
                        top_k,
                        cfg,
                        tl.bfloat16,
                        use_fp8_w8a8=True,
                        use_int8_w8a8=False,
                        use_int8_w8a16=False,
                        use_int4_w4a16=False,
                        per_channel_quant=False,
                        block_shape=None,
                    )
                    max_diff = (c1[:-1] - c2[:-1]).abs().max().item()
                    self.assertTrue(
                        torch.equal(c1[:-1], c2[:-1]),
                        f"Cross-token leak detected: max_diff={max_diff}",
                    )

    def test_static_fp8_tensor_scale_and_per_channel_preserved(self):
        num_experts, m, n, k, top_k = 8, 8, 256, 256, 2
        torch.manual_seed(7)
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.5
        topk_ids = torch.tensor(
            [[1, 2], [3, 4], [5, 6], [7, 1], [2, 3], [4, 5], [6, 7], [1, 7]],
            device="cuda",
            dtype=torch.int32,
        )
        topk_weights = torch.full((m, top_k), 0.5, device="cuda", dtype=torch.float32)
        cfg = {
            "BLOCK_SIZE_M": 64,
            "BLOCK_SIZE_N": 64,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 8,
            "num_warps": 4,
            "num_stages": 3,
        }
        sorted_ids, expert_ids, num_post = _align(topk_ids, num_experts, 64)

        # 1. Static scalar A_scale + per-tensor weight scale
        w_q_t, w_s_t = self._make_weights(num_experts, n, k, per_channel=False)
        static_a_scale = (
            x.abs().max().float() / torch.finfo(torch.float8_e4m3fn).max
        ).reshape(1)
        c_static = torch.empty((m, top_k, n), device="cuda", dtype=torch.bfloat16)
        invoke_fused_moe_kernel(
            x,
            w_q_t,
            None,
            c_static,
            static_a_scale,
            w_s_t,
            None,
            topk_weights,
            topk_ids,
            sorted_ids,
            expert_ids,
            num_post,
            False,
            top_k,
            cfg,
            tl.bfloat16,
            use_fp8_w8a8=True,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            per_channel_quant=False,
            block_shape=None,
        )
        a_q_s, a_s_s = scaled_fp8_quant(
            x, static_a_scale, use_per_token_if_dynamic=False
        )
        ref_static = _reference_moe_gemm(
            a_q_s, a_s_s, w_q_t, w_s_t, topk_ids, per_channel_weight=False
        )
        torch.testing.assert_close(c_static, ref_static, rtol=2e-2, atol=2e-1)

        # 2. Per-channel weight scale + dynamic per-token activation scale
        w_q_c, w_s_c = self._make_weights(num_experts, n, k, per_channel=True)
        c_chan = torch.empty((m, top_k, n), device="cuda", dtype=torch.bfloat16)
        invoke_fused_moe_kernel(
            x,
            w_q_c,
            None,
            c_chan,
            None,
            w_s_c,
            None,
            topk_weights,
            topk_ids,
            sorted_ids,
            expert_ids,
            num_post,
            False,
            top_k,
            cfg,
            tl.bfloat16,
            use_fp8_w8a8=True,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            per_channel_quant=True,
            block_shape=None,
        )
        a_q_c, a_s_c = scaled_fp8_quant(x, None, use_per_token_if_dynamic=True)
        ref_chan = _reference_moe_gemm(
            a_q_c, a_s_c, w_q_c, w_s_c, topk_ids, per_channel_weight=True
        )
        torch.testing.assert_close(c_chan, ref_chan, rtol=2e-2, atol=2e-1)

    def test_direct_kernel_call_backwards_compatible(self):
        """Direct fused_moe_kernel callers omitting per_act_token_quant stay valid."""
        num_experts, m, n, k, top_k = 4, 8, 64, 64, 1
        torch.manual_seed(11)
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.5
        w_q, w_s = self._make_weights(num_experts, n, k, per_channel=True)
        a_q, a_s = scaled_fp8_quant(x, None, use_per_token_if_dynamic=True)
        topk_ids = (
            torch.arange(m, device="cuda", dtype=torch.int32).view(m, 1) % num_experts
        )
        topk_weights = torch.ones((m, 1), device="cuda", dtype=torch.float32)
        sorted_ids, expert_ids, num_post = _align(topk_ids, num_experts, 16)
        out = torch.empty((m, 1, n), device="cuda", dtype=torch.bfloat16)

        grid = (sorted_ids.shape[0] // 16,)
        fused_moe_kernel[grid](
            a_q,
            None,
            w_q,
            None,
            None,
            out,
            a_s,
            w_s,
            topk_weights,
            sorted_ids,
            expert_ids,
            num_post,
            None,
            n,
            k,
            sorted_ids.shape[0],
            topk_ids.numel(),
            a_q.stride(0),
            a_q.stride(1),
            w_q.stride(0),
            w_q.stride(2),
            w_q.stride(1),
            0,
            0,
            out.stride(-2),
            out.stride(-1),
            a_s.stride(0),
            a_s.stride(1),
            w_s.stride(0),
            0,
            w_s.stride(1),
            0,
            0,
            BLOCK_SIZE_M=16,
            BLOCK_SIZE_N=64,
            BLOCK_SIZE_K=64,
            GROUP_SIZE_M=1,
            MUL_ROUTED_WEIGHT=False,
            top_k=top_k,
            compute_type=tl.bfloat16,
            use_fp8_w8a8=True,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            per_channel_quant=True,
            even_Ks=True,
            c_sorted=False,
            swap_ab=False,
            FUSE_ADD_TO_OUTPUT=False,
            MASK_OUTPUT=False,
            FUSE_SUM_ALL_REDUCE=False,
            ROUTER_TOPK=1,
            num_warps=4,
            num_stages=2,
        )
        ref = _reference_moe_gemm(a_q, a_s, w_q, w_s, topk_ids, per_channel_weight=True)
        torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-1)


if __name__ == "__main__":
    unittest.main()
