import unittest

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.moe.iquest_router import (
    ROUTER_MAX_TOKENS,
    ROUTER_NUM_EXPERTS,
    ROUTER_TOPK,
    ROUTER_WARPS,
    can_use_iquest_router_mma,
    iquest_router_mma,
    resolve_router_split_k,
    router_weight_image,
    split_router_weights,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _reference_router(x: torch.Tensor, w: torch.Tensor):
    # Accumulate in FP64 so TF32 matmul flags cannot perturb the reference.
    logits = torch.matmul(x.double(), w.double().t()).float()
    top_vals, top_ids = torch.topk(
        logits, k=ROUTER_TOPK, dim=-1, largest=True, sorted=True
    )
    weights = torch.softmax(top_vals, dim=-1)
    return weights, top_ids.to(torch.int32)


def _supports_sm80_cuda() -> bool:
    if not torch.cuda.is_available() or torch.version.cuda is None:
        return False
    cuda = current_arch().cuda
    return cuda is not None and cuda.is_sm_at_least(8)


@unittest.skipUnless(_supports_sm80_cuda(), "iquest_router_mma requires SM80+ CUDA")
class TestIQuestQ1RouterMma(CustomTestCase):
    def test_matches_fp32_reference_across_shapes(self):
        torch.manual_seed(17)
        for hidden_size in (512, 2048, 3072):
            split = resolve_router_split_k(hidden_size)
            self.assertIsNotNone(split)
            w = torch.randn(
                ROUTER_NUM_EXPERTS, hidden_size, device="cuda", dtype=torch.float32
            ) * (hidden_size**-0.5)
            w_img = router_weight_image(w, split=split, warps=ROUTER_WARPS)
            hi, lo = split_router_weights(w)
            w_split = hi.float() + lo.float()

            token_counts = (
                (0, 1, 4, 8, 9, 16, 17, 64, 256, 257, 1024)
                if hidden_size == 3072
                else (0, 1, 7, 33)
            )
            for num_tokens in token_counts:
                with self.subTest(hidden_size=hidden_size, num_tokens=num_tokens):
                    x = torch.randn(
                        num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16
                    )
                    actual_w, actual_ids = iquest_router_mma(
                        x, w_img, split=split, warps=ROUTER_WARPS
                    )
                    self.assertEqual(actual_w.shape, (num_tokens, ROUTER_TOPK))
                    self.assertEqual(actual_ids.shape, (num_tokens, ROUTER_TOPK))
                    self.assertEqual(actual_w.dtype, torch.float32)
                    self.assertEqual(actual_ids.dtype, torch.int32)
                    if num_tokens == 0:
                        continue

                    expected_w, expected_ids = _reference_router(x, w_split)
                    torch.testing.assert_close(actual_ids, expected_ids, rtol=0, atol=0)
                    torch.testing.assert_close(
                        actual_w, expected_w, rtol=1e-5, atol=1e-5
                    )

    def test_tie_breaking_prefers_lowest_expert_id(self):
        hidden_size = 3072
        split = resolve_router_split_k(hidden_size)
        # Constant zero weights produce all-zero logits; negative zero on some
        # lanes must still tie with +0.0 and select experts 0..7 in order.
        w = torch.zeros(
            ROUTER_NUM_EXPERTS, hidden_size, device="cuda", dtype=torch.float32
        )
        w_img = router_weight_image(w, split=split, warps=ROUTER_WARPS)
        x = torch.randn(5, hidden_size, device="cuda", dtype=torch.bfloat16)
        weights, ids = iquest_router_mma(x, w_img, split=split, warps=ROUTER_WARPS)
        expected_ids = (
            torch.arange(ROUTER_TOPK, device="cuda", dtype=torch.int32)
            .unsqueeze(0)
            .expand(5, -1)
        )
        expected_w = torch.full(
            (5, ROUTER_TOPK), 1.0 / ROUTER_TOPK, device="cuda", dtype=torch.float32
        )
        torch.testing.assert_close(ids, expected_ids, rtol=0, atol=0)
        torch.testing.assert_close(weights, expected_w, rtol=1e-6, atol=1e-6)

        # Two tied top groups: experts {130, 5, 200, 12} with equal positive score
        # must appear before experts {131, 6, 201, 13} with a slightly lower score,
        # each ordered ascending by expert id.
        w2 = torch.zeros_like(w)
        for e in (130, 5, 200, 12):
            w2[e, 0] = 2.0
        for e in (131, 6, 201, 13):
            w2[e, 0] = 1.0
        w2_img = router_weight_image(w2, split=split, warps=ROUTER_WARPS)
        x2 = torch.ones(3, hidden_size, device="cuda", dtype=torch.bfloat16)
        _, ids2 = iquest_router_mma(x2, w2_img, split=split, warps=ROUTER_WARPS)
        expected_order = (
            torch.tensor(
                [5, 12, 130, 200, 6, 13, 131, 201], device="cuda", dtype=torch.int32
            )
            .unsqueeze(0)
            .expand(3, -1)
        )
        torch.testing.assert_close(ids2, expected_order, rtol=0, atol=0)

    def test_batch_invariance(self):
        torch.manual_seed(41)
        hidden_size = 3072
        split = resolve_router_split_k(hidden_size)
        w = torch.randn(
            ROUTER_NUM_EXPERTS, hidden_size, device="cuda", dtype=torch.float32
        ) * (hidden_size**-0.5)
        w_img = router_weight_image(w, split=split, warps=ROUTER_WARPS)
        x = torch.randn(300, hidden_size, device="cuda", dtype=torch.bfloat16)

        full_w, full_ids = iquest_router_mma(x, w_img, split=split, warps=ROUTER_WARPS)
        for idx in (0, 7, 16, 129, 299):
            single_w, single_ids = iquest_router_mma(
                x[idx : idx + 1].contiguous(),
                w_img,
                split=split,
                warps=ROUTER_WARPS,
            )
            torch.testing.assert_close(single_ids[0], full_ids[idx], rtol=0, atol=0)
            torch.testing.assert_close(single_w[0], full_w[idx], rtol=0, atol=0)

    def test_guard_rejects_unsupported_inputs(self):
        w = torch.randn(ROUTER_NUM_EXPERTS, 3072, device="cuda", dtype=torch.float32)
        x_bf16 = torch.randn(4, 3072, device="cuda", dtype=torch.bfloat16)
        self.assertTrue(can_use_iquest_router_mma(x_bf16, w))
        self.assertFalse(can_use_iquest_router_mma(x_bf16.float(), w))
        self.assertFalse(can_use_iquest_router_mma(x_bf16[:, ::2], w[:, ::2]))
        self.assertFalse(
            can_use_iquest_router_mma(
                torch.empty(
                    ROUTER_MAX_TOKENS + 1, 3072, device="cuda", dtype=torch.bfloat16
                ),
                w,
            )
        )
        self.assertFalse(
            can_use_iquest_router_mma(
                x_bf16, torch.randn(128, 3072, device="cuda", dtype=torch.float32)
            )
        )


if __name__ == "__main__":
    unittest.main()
