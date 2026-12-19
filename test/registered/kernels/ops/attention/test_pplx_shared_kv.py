"""Plan, validation, CUDA parity, and isolation tests for pplx_shared_kv_attention."""

import unittest

import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention.pplx_shared_kv import (
    QUERY_TILE,
    SharedKVPlan,
    build_shared_kv_plan,
    pplx_shared_kv_attention,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _build_context_indices(
    context_lengths: list[int],
    question_lengths: list[int],
    owners: list[int],
    device: str | torch.device,
) -> torch.Tensor:
    indices: list[int] = []
    offset = 0
    question = 0
    for owner, context in enumerate(context_lengths):
        indices.extend(range(offset, offset + context))
        offset += context
        while question < len(owners) and owners[question] == owner:
            offset += question_lengths[question]
            question += 1
    return torch.tensor(indices, dtype=torch.int64, device=device)


def _dense_shared_kv_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    context_lengths: list[int],
    question_lengths: list[int],
    owners: list[int],
    scale: float,
) -> torch.Tensor:
    tokens = q.shape[0]
    allowed = torch.zeros((tokens, tokens), dtype=torch.bool, device=q.device)
    offset = 0
    question = 0
    for owner, context in enumerate(context_lengths):
        begin = offset + context
        q_spans: list[tuple[int, int]] = []
        while question < len(owners) and owners[question] == owner:
            size = question_lengths[question]
            q_spans.append((begin, begin + size))
            begin += size
            question += 1
        allowed[offset : offset + context, offset:begin] = True
        for q_start, q_end in q_spans:
            allowed[q_start:q_end, offset : offset + context] = True
            allowed[q_start:q_end, q_start:q_end] = True
        offset = begin
    return (
        F.scaled_dot_product_attention(
            q.permute(1, 0, 2).unsqueeze(0),
            k.permute(1, 0, 2).unsqueeze(0),
            v.permute(1, 0, 2).unsqueeze(0),
            attn_mask=allowed,
            enable_gqa=q.shape[1] != k.shape[1],
            scale=scale,
        )[0]
        .permute(1, 0, 2)
        .contiguous()
    )


class TestPplxSharedKV(CustomTestCase):
    def test_build_shared_kv_plan_multi_request_tiling(self):
        plan = build_shared_kv_plan(
            context_lengths=[67, 1],
            question_lengths=[1, 71, 1, 2],
            owners=[0, 0, 1, 1],
            device="cpu",
        )
        self.assertIsInstance(plan, SharedKVPlan)
        self.assertEqual(plan.cu_contexts.dtype, torch.int32)
        self.assertEqual(plan.cu_requests.dtype, torch.int32)
        self.assertEqual(plan.tiles.dtype, torch.int32)
        self.assertEqual(plan.cu_contexts.tolist(), [0, 67, 68])
        self.assertEqual(plan.cu_requests.tolist(), [0, 139, 143])
        self.assertEqual(plan.max_context, 67)
        self.assertEqual(plan.max_request, 139)
        self.assertEqual(plan.tokens, 143)
        self.assertEqual(plan.context_tokens, 68)
        self.assertEqual(
            plan.tiles.tolist(),
            [
                [0, 67, 67, 1, 0],
                [0, 67, 68, 71, 0],
                [0, 67, 68, 71, QUERY_TILE],
                [139, 1, 140, 1, 0],
                [139, 1, 141, 2, 0],
            ],
        )
        with self.assertRaises(AttributeError):
            plan.tokens = 0

    def test_build_shared_kv_plan_validation(self):
        bad_cases = (
            ([], [], []),
            ([2], [1, 1], [0]),
            ([0], [1], [0]),
            ([2], [0], [0]),
            ([2, 3], [1], [0]),
            ([2, 3], [1, 1, 1], [0, 1, 0]),
            ([2], [1, 1], [0, 1]),
        )
        for context_lengths, question_lengths, owners in bad_cases:
            with self.subTest(
                context_lengths=context_lengths,
                question_lengths=question_lengths,
                owners=owners,
            ):
                with self.assertRaises(ValueError):
                    build_shared_kv_plan(
                        context_lengths=context_lengths,
                        question_lengths=question_lengths,
                        owners=owners,
                        device="cpu",
                    )

    def test_attention_validation_rejects_invalid_inputs_and_cpu(self):
        context_lengths = [2, 1]
        question_lengths = [2, 2, 1]
        owners = [0, 0, 1]
        plan = build_shared_kv_plan(
            context_lengths=context_lengths,
            question_lengths=question_lengths,
            owners=owners,
            device="cpu",
        )
        context_indices = _build_context_indices(
            context_lengths, question_lengths, owners, "cpu"
        )
        q = torch.randn(plan.tokens, 4, 64, dtype=torch.bfloat16)
        k = torch.randn(plan.tokens, 2, 64, dtype=torch.bfloat16)
        v = torch.randn(plan.tokens, 2, 64, dtype=torch.bfloat16)
        scale = 64**-0.5

        with self.assertRaisesRegex(ValueError, "Expected packed"):
            pplx_shared_kv_attention(q.unsqueeze(0), k, v, plan, context_indices, scale)
        with self.assertRaisesRegex(ValueError, "Expected packed"):
            pplx_shared_kv_attention(q, k, v[:, :1], plan, context_indices, scale)
        with self.assertRaisesRegex(ValueError, "Invalid Shared-KV layout"):
            pplx_shared_kv_attention(
                q[:-1], k[:-1], v[:-1], plan, context_indices, scale
            )
        with self.assertRaisesRegex(ValueError, "Invalid Shared-KV layout"):
            pplx_shared_kv_attention(
                torch.randn(plan.tokens, 4, 96, dtype=torch.bfloat16),
                torch.randn(plan.tokens, 2, 96, dtype=torch.bfloat16),
                torch.randn(plan.tokens, 2, 96, dtype=torch.bfloat16),
                plan,
                context_indices,
                scale,
            )
        with self.assertRaisesRegex(ValueError, "Invalid Shared-KV layout"):
            pplx_shared_kv_attention(
                torch.randn(plan.tokens, 3, 64, dtype=torch.bfloat16),
                k,
                v,
                plan,
                context_indices,
                scale,
            )
        with self.assertRaisesRegex(ValueError, "Invalid Shared-KV layout"):
            pplx_shared_kv_attention(
                q, k, v, plan, context_indices.to(torch.int32), scale
            )
        with self.assertRaisesRegex(ValueError, "matching FP16 or BF16"):
            pplx_shared_kv_attention(
                q.float(), k.float(), v.float(), plan, context_indices, scale
            )
        with self.assertRaisesRegex(ValueError, "matching FP16 or BF16"):
            pplx_shared_kv_attention(
                q, k.half(), v.half(), plan, context_indices, scale
            )
        with self.assertRaisesRegex(ValueError, "contiguous head dimension"):
            q_noncontig = q.transpose(1, 2).contiguous().transpose(1, 2)
            pplx_shared_kv_attention(q_noncontig, k, v, plan, context_indices, scale)
        with self.assertRaisesRegex(ValueError, "inference-only"):
            q_grad = q.clone().requires_grad_(True)
            pplx_shared_kv_attention(q_grad, k, v, plan, context_indices, scale)
        with self.assertRaisesRegex(ValueError, "single CUDA device"):
            pplx_shared_kv_attention(q, k, v, plan, context_indices, scale)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_single_and_multi_request_matches_dense_oracle(self):
        torch.manual_seed(123)
        cases = (
            ([3], [2, 4], [0, 0]),
            ([2, 1], [2, 2, 1], [0, 0, 1]),
        )
        with torch.inference_mode():
            for context_lengths, question_lengths, owners in cases:
                plan = build_shared_kv_plan(
                    context_lengths=context_lengths,
                    question_lengths=question_lengths,
                    owners=owners,
                    device="cuda",
                )
                context_indices = _build_context_indices(
                    context_lengths, question_lengths, owners, "cuda"
                )
                q = torch.randn(plan.tokens, 2, 64, device="cuda", dtype=torch.bfloat16)
                k = torch.randn(plan.tokens, 1, 64, device="cuda", dtype=torch.bfloat16)
                v = torch.randn(plan.tokens, 1, 64, device="cuda", dtype=torch.bfloat16)
                scale = 64**-0.5
                with self.subTest(context_lengths=context_lengths):
                    actual = pplx_shared_kv_attention(
                        q, k, v, plan, context_indices, scale
                    )
                    expected = _dense_shared_kv_oracle(
                        q, k, v, context_lengths, question_lengths, owners, scale
                    )
                    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_tiled_noncontiguous_projections_and_isolation(self):
        torch.manual_seed(789)
        context_lengths = [67, 1]
        question_lengths = [1, 71, 1, 2]
        owners = [0, 0, 1, 1]
        plan = build_shared_kv_plan(
            context_lengths=context_lengths,
            question_lengths=question_lengths,
            owners=owners,
            device="cuda",
        )
        context_indices = _build_context_indices(
            context_lengths, question_lengths, owners, "cuda"
        )

        with torch.inference_mode():
            for dtype in (torch.float16, torch.bfloat16):
                for dim, kv_heads in ((64, 4), (128, 2), (256, 1)):
                    with self.subTest(dtype=dtype, dim=dim, kv_heads=kv_heads):
                        packed = torch.randn(
                            plan.tokens,
                            4 + 2 * kv_heads,
                            dim,
                            device="cuda",
                            dtype=dtype,
                        )
                        q, k, v = packed.split((4, kv_heads, kv_heads), dim=1)
                        scale = 0.85 * dim**-0.5
                        expected = _dense_shared_kv_oracle(
                            q, k, v, context_lengths, question_lengths, owners, scale
                        )
                        actual = pplx_shared_kv_attention(
                            q, k, v, plan, context_indices, scale
                        )
                        torch.testing.assert_close(
                            actual, expected, atol=0.02, rtol=0.02
                        )
                        # Request 0: context [0:67], q0 [67:68], q1 [68:139];
                        # Request 1: context [139:140], q2 [140:141], q3 [141:143].
                        for token, protected, affected_context in (
                            (67, [slice(68, None)], slice(0, 67)),
                            (138, [slice(67, 68), slice(139, None)], slice(0, 67)),
                            (142, [slice(None, 139), slice(140, 141)], slice(139, 140)),
                        ):
                            saved = v[token].clone()
                            v[token] += 10
                            changed = pplx_shared_kv_attention(
                                q, k, v, plan, context_indices, scale
                            )
                            v[token].copy_(saved)
                            for region in protected:
                                torch.testing.assert_close(
                                    actual[region], changed[region], atol=0, rtol=0
                                )
                            self.assertFalse(
                                torch.equal(
                                    actual[affected_context], changed[affected_context]
                                )
                            )


if __name__ == "__main__":
    unittest.main()
