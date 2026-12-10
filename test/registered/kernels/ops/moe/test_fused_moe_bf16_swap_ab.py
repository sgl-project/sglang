"""BF16/FP16 SM90 swap_ab numerical parity and built-in config selection tests."""

import itertools
import unittest

import torch
import triton.language as tl

from sglang.kernels.ops.moe.fused_moe_triton_kernels import (
    fused_moe_kernel,
    invoke_fused_moe_kernel,
    should_enable_swap_ab,
)
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_config import (
    get_moe_configs,
)
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.srt.utils import is_cuda, is_sm90_supported
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")


def _reference_moe_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    mul_routed_weight: bool,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    num_tokens, top_k = topk_ids.shape
    out = torch.empty(
        (num_tokens, top_k, b.shape[1]), device=a.device, dtype=torch.float32
    )
    for t in range(num_tokens):
        for k_idx in range(top_k):
            e = int(topk_ids[t, k_idx].item())
            acc = a[t].float() @ b[e].float().T
            if bias is not None:
                acc = acc + bias[e].float()
            if mul_routed_weight:
                acc = acc * topk_weights[t, k_idx].float()
            out[t, k_idx] = acc
    return out


@unittest.skipUnless(
    is_cuda() and is_sm90_supported(),
    "Requires CUDA SM90 for Hopper BF16/FP16 swap_ab path",
)
class TestFusedMoeBf16SwapAb(CustomTestCase):
    def test_kernel_swap_ab_parity_bf16_and_fp16(self):
        torch.manual_seed(42)
        num_experts = 8
        top_k = 2
        shapes = [
            (1, 128, 256, 16, 64, 128),
            (7, 640, 512, 16, 64, 128),
            (16, 512, 320, 16, 128, 64),
            (19, 320, 640, 16, 64, 64),
        ]
        for dtype, (m, n, k, bm, bn, bk), mul_wt, use_bias in itertools.product(
            (torch.bfloat16, torch.float16),
            shapes,
            (False, True),
            (False, True),
        ):
            compute_type = tl.bfloat16 if dtype == torch.bfloat16 else tl.float16
            rtol, atol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (5e-3, 5e-3)
            with self.subTest(
                dtype=dtype, m=m, n=n, k=k, mul_wt=mul_wt, use_bias=use_bias
            ):
                a = torch.randn((m, k), device="cuda", dtype=dtype) * 0.25
                b = (
                    torch.randn((num_experts, n, k), device="cuda", dtype=dtype)
                    * 0.25
                )
                bias = (
                    torch.randn((num_experts, n), device="cuda", dtype=dtype) * 0.1
                    if use_bias
                    else None
                )
                topk_ids = torch.randint(
                    0, num_experts, (m, top_k), device="cuda", dtype=torch.int32
                )
                topk_weights = torch.softmax(
                    torch.randn((m, top_k), device="cuda", dtype=torch.float32),
                    dim=-1,
                )
                sorted_ids, expert_ids, num_post_padded = moe_align_block_size(
                    topk_ids, bm, num_experts
                )
                ref = _reference_moe_gemm(
                    a,
                    b,
                    topk_ids,
                    topk_weights,
                    mul_routed_weight=mul_wt,
                    bias=bias,
                ).to(dtype)

                outputs = {}
                grid = ((sorted_ids.shape[0] // bm) * (n // bn),)
                for swap_ab in (False, True):
                    c = torch.empty((m, top_k, n), device="cuda", dtype=dtype)
                    fused_moe_kernel[grid](
                        a_ptr=a,
                        a_desc=None,
                        b_ptr=b,
                        b_desc=None,
                        bias_ptr=bias,
                        c_ptr=c,
                        a_scale_ptr=None,
                        b_scale_ptr=None,
                        topk_weights_ptr=topk_weights,
                        sorted_token_ids_ptr=sorted_ids,
                        expert_ids_ptr=expert_ids,
                        num_tokens_post_padded_ptr=num_post_padded,
                        add_mask_ptr=None,
                        N=n,
                        K=k,
                        EM=sorted_ids.shape[0],
                        num_valid_tokens=topk_ids.numel(),
                        stride_am=a.stride(0),
                        stride_ak=a.stride(1),
                        stride_be=b.stride(0),
                        stride_bk=b.stride(2),
                        stride_bn=b.stride(1),
                        stride_bias_e=bias.stride(0) if bias is not None else 0,
                        stride_bias_n=bias.stride(1) if bias is not None else 0,
                        stride_cm=c.view(-1, n).stride(0),
                        stride_cn=c.view(-1, n).stride(1),
                        stride_asm=0,
                        stride_ask=0,
                        stride_bse=0,
                        stride_bsk=0,
                        stride_bsn=0,
                        group_n=0,
                        group_k=0,
                        BLOCK_SIZE_M=bm,
                        BLOCK_SIZE_N=bn,
                        BLOCK_SIZE_K=bk,
                        GROUP_SIZE_M=1,
                        MUL_ROUTED_WEIGHT=mul_wt,
                        top_k=top_k,
                        compute_type=compute_type,
                        use_fp8_w8a8=False,
                        use_int8_w8a8=False,
                        use_int8_w8a16=False,
                        per_channel_quant=False,
                        even_Ks=(k % bk == 0),
                        c_sorted=False,
                        swap_ab=swap_ab,
                        FUSE_ADD_TO_OUTPUT=False,
                        MASK_OUTPUT=False,
                        FUSE_SUM_ALL_REDUCE=False,
                        ROUTER_TOPK=top_k,
                        num_warps=4,
                        num_stages=3,
                    )
                    outputs[swap_ab] = c

                self.assertTrue(torch.isfinite(outputs[True]).all())
                torch.testing.assert_close(
                    outputs[True], outputs[False], rtol=rtol, atol=atol
                )
                torch.testing.assert_close(outputs[True], ref, rtol=rtol, atol=atol)

    def test_invoke_fused_moe_kernel_decode_prefill_and_lora_slices(self):
        torch.manual_seed(7)
        num_experts = 16
        top_k = 4
        m, n, k = 12, 640, 320

        self.assertTrue(should_enable_swap_ab(16, 64))
        self.assertTrue(should_enable_swap_ab(16, 128))
        self.assertFalse(should_enable_swap_ab(64, 128))

        for dtype, block_m, block_n, block_k in (
            (torch.bfloat16, 16, 64, 128),
            (torch.bfloat16, 64, 128, 64),
            (torch.float16, 16, 128, 64),
        ):
            compute_type = tl.bfloat16 if dtype == torch.bfloat16 else tl.float16
            rtol, atol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (5e-3, 5e-3)
            with self.subTest(
                dtype=dtype, block_m=block_m, block_n=block_n, block_k=block_k
            ):
                a = torch.randn((m, k), device="cuda", dtype=dtype) * 0.25
                b = (
                    torch.randn((num_experts, n, k), device="cuda", dtype=dtype)
                    * 0.25
                )
                topk_ids = torch.randint(
                    0, num_experts, (m, top_k), device="cuda", dtype=torch.int32
                )
                topk_weights = torch.softmax(
                    torch.randn((m, top_k), device="cuda", dtype=torch.float32), dim=-1
                )
                sorted_ids, expert_ids, num_post_padded = moe_align_block_size(
                    topk_ids, block_m, num_experts
                )
                c = torch.empty((m, top_k, n), device="cuda", dtype=dtype)
                invoke_fused_moe_kernel(
                    a,
                    b,
                    None,
                    c,
                    None,
                    None,
                    None,
                    topk_weights,
                    topk_ids,
                    sorted_ids,
                    expert_ids,
                    num_post_padded,
                    mul_routed_weight=True,
                    top_k=top_k,
                    config={
                        "BLOCK_SIZE_M": block_m,
                        "BLOCK_SIZE_N": block_n,
                        "BLOCK_SIZE_K": block_k,
                        "GROUP_SIZE_M": 1,
                        "num_warps": 4,
                        "num_stages": 3,
                    },
                    compute_type=compute_type,
                    use_fp8_w8a8=False,
                    use_int8_w8a8=False,
                    use_int8_w8a16=False,
                    use_int4_w4a16=False,
                    per_channel_quant=False,
                )
                ref = _reference_moe_gemm(
                    a, b, topk_ids, topk_weights, mul_routed_weight=True
                ).to(dtype)
                torch.testing.assert_close(c, ref, rtol=rtol, atol=atol)

        # Verify a_output_slices=2 LoRA add path keeps swap_ab disabled.
        k_half = 128
        n_lora = 128
        slice_w = n_lora // 2
        a2 = torch.randn((m, 2 * k_half), device="cuda", dtype=torch.bfloat16) * 0.25
        b2 = (
            torch.randn(
                (num_experts, n_lora, k_half), device="cuda", dtype=torch.bfloat16
            )
            * 0.25
        )
        topk_ids = torch.randint(
            0, num_experts, (m, 1), device="cuda", dtype=torch.int32
        )
        topk_weights = torch.ones((m, 1), device="cuda", dtype=torch.float32)
        sorted_ids, expert_ids, num_post_padded = moe_align_block_size(
            topk_ids, 16, num_experts
        )
        base_out = (
            torch.randn((m, 1, n_lora), device="cuda", dtype=torch.bfloat16) * 0.1
        )
        c2 = base_out.clone()
        mask = torch.ones((m,), device="cuda", dtype=torch.bool)
        invoke_fused_moe_kernel(
            a2,
            b2,
            None,
            c2,
            None,
            None,
            None,
            topk_weights,
            topk_ids,
            sorted_ids,
            expert_ids,
            num_post_padded,
            mul_routed_weight=False,
            top_k=1,
            config={
                "BLOCK_SIZE_M": 16,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 1,
                "num_warps": 4,
                "num_stages": 3,
            },
            compute_type=tl.bfloat16,
            use_fp8_w8a8=False,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            per_channel_quant=False,
            fuse_add_to_output=True,
            add_output_mask=mask,
            a_output_slices=2,
        )
        ref2 = base_out.clone().float()
        for t in range(m):
            e = int(topk_ids[t, 0].item())
            ref2[t, 0, :slice_w] += a2[t, :k_half].float() @ b2[e, :slice_w].float().T
            ref2[t, 0, slice_w:] += a2[t, k_half:].float() @ b2[e, slice_w:].float().T
        torch.testing.assert_close(c2, ref2.to(torch.bfloat16), rtol=2e-2, atol=2e-2)

    def test_builtin_sm90_bf16_moe_config_selection(self):
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        get_moe_configs.cache_clear()
        up_cfgs = get_moe_configs(256, 320, None, down_moe=False)
        down_cfgs = get_moe_configs(256, 320, None, down_moe=True)
        self.assertIsNotNone(up_cfgs)
        self.assertIsNotNone(down_cfgs)
        self.assertEqual(up_cfgs[128]["BLOCK_SIZE_M"], 16)
        self.assertEqual(up_cfgs[128]["BLOCK_SIZE_N"], 64)
        self.assertEqual(up_cfgs[128]["BLOCK_SIZE_K"], 128)
        self.assertEqual(down_cfgs[128]["BLOCK_SIZE_M"], 16)
        self.assertEqual(down_cfgs[128]["BLOCK_SIZE_N"], 128)
        self.assertEqual(down_cfgs[128]["BLOCK_SIZE_K"], 64)
        self.assertEqual(up_cfgs[896]["BLOCK_SIZE_M"], 64)
        self.assertEqual(down_cfgs[896]["BLOCK_SIZE_M"], 64)

        # Quantized, block-quant, or non-matching shapes must stay off Beam configs.
        self.assertNotEqual(
            get_moe_configs(256, 320, "fp8_w8a8", block_n=128, block_k=128), up_cfgs
        )
        self.assertIsNone(get_moe_configs(256, 320, None, block_n=128, block_k=128))
        self.assertIsNone(get_moe_configs(128, 320, None))


if __name__ == "__main__":
    unittest.main()
