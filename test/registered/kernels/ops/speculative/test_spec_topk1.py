from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=10, stage="base-b", runner_config="1-gpu-small-amd")

import unittest

import torch

from sglang.kernels.ops.speculative.topk1 import (
    draft_topk1_argmax_only,
    draft_topk1_postprocess,
)
from sglang.test.test_utils import CustomTestCase


def _make_logits_with_unique_argmax(
    batch_size: int,
    vocab_size: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=device).manual_seed(seed)
    logits = torch.randn(
        (batch_size, vocab_size), dtype=dtype, device=device, generator=g
    )
    expected_index = (
        torch.arange(batch_size, dtype=torch.long, device=device) * 9973 + 17
    ) % vocab_size
    logits.scatter_(1, expected_index[:, None], 1000.0)
    return logits, expected_index[:, None]


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for this test.")
class TestSpecTopk1Triton(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.device = torch.device("cuda")

    def test_draft_topk1_postprocess_matches_argmax_and_position_add(self):
        configs = [
            (1, 127, torch.float32),
            (4, 8192, torch.float16),
            (7, 8193, torch.bfloat16),
            (3, 50000, torch.float32),
        ]
        for batch_size, vocab_size, dtype in configs:
            with self.subTest(
                batch_size=batch_size, vocab_size=vocab_size, dtype=dtype
            ):
                logits, expected_index = _make_logits_with_unique_argmax(
                    batch_size,
                    vocab_size,
                    dtype=dtype,
                    device=self.device,
                    seed=vocab_size,
                )
                positions = torch.arange(
                    batch_size, dtype=torch.long, device=self.device
                )
                expected_positions = positions + 1

                topk_p, topk_index = draft_topk1_postprocess(logits, positions)

                torch.testing.assert_close(topk_index, expected_index, rtol=0, atol=0)
                torch.testing.assert_close(
                    topk_p,
                    torch.ones(
                        (batch_size, 1), dtype=torch.float32, device=self.device
                    ),
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    positions, expected_positions, rtol=0, atol=0
                )

    def test_draft_topk1_masks_vocab_tail_and_nan(self):
        for vocab_size in (151666, 248320):
            cases = {
                "all_nan": torch.full(
                    (2, vocab_size),
                    float("nan"),
                    dtype=torch.float32,
                    device=self.device,
                ),
                "all_neg_inf": torch.full(
                    (2, vocab_size),
                    -float("inf"),
                    dtype=torch.float32,
                    device=self.device,
                ),
                "all_negative": torch.full(
                    (2, vocab_size),
                    -1.0,
                    dtype=torch.float32,
                    device=self.device,
                ),
            }
            partial_nan = (
                torch.arange(vocab_size, dtype=torch.float32, device=self.device)
                .remainder(97)
                .repeat(2, 1)
            )
            partial_nan[:, vocab_size // 2] = float("nan")
            cases["partial_nan"] = partial_nan

            for name, logits in cases.items():
                with self.subTest(vocab_size=vocab_size, case=name):
                    expected_logits = torch.where(
                        torch.isnan(logits),
                        torch.full_like(logits, -1e30),
                        logits,
                    )
                    expected_index = torch.argmax(expected_logits, dim=-1, keepdim=True)

                    topk_p, topk_index = draft_topk1_argmax_only(logits)

                    torch.testing.assert_close(
                        topk_index, expected_index, rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        topk_p, torch.ones_like(topk_p), rtol=0, atol=0
                    )
                    self.assertTrue(torch.all(topk_index >= 0).item())
                    self.assertTrue(torch.all(topk_index < vocab_size).item())

    def test_draft_topk1_postprocess_can_write_draft_token_column(self):
        batch_size = 17
        # Multi-split vocab so the fused write composes with the split reduction.
        vocab_size = 50000
        logits, expected_index = _make_logits_with_unique_argmax(
            batch_size,
            vocab_size,
            dtype=torch.float32,
            device=self.device,
            seed=0,
        )
        positions = torch.zeros(batch_size, dtype=torch.long, device=self.device)
        backing = torch.full((batch_size, 5), -1, dtype=torch.long, device=self.device)
        draft_tokens = backing[:, 1:4]

        topk_p, topk_index = draft_topk1_postprocess(
            logits, positions, draft_tokens, draft_token_column=2
        )

        torch.testing.assert_close(topk_index, expected_index, rtol=0, atol=0)
        torch.testing.assert_close(topk_p, torch.ones_like(topk_p), rtol=0, atol=0)
        # Exactly one backing column is written; both neighbors stay untouched.
        expected_backing = torch.full_like(backing, -1)
        expected_backing[:, 3] = expected_index[:, 0]
        torch.testing.assert_close(backing, expected_backing, rtol=0, atol=0)
        torch.testing.assert_close(
            positions, torch.ones_like(positions), rtol=0, atol=0
        )

    def test_row_strided_logits_view_matches_argmax(self):
        batch_size = 5
        vocab_size = 8193
        # Poison the padding columns: if the kernel used the dense vocab width
        # as the row stride it would read them and pick the wrong index.
        backing = torch.full(
            (batch_size, vocab_size + 64),
            2000.0,
            dtype=torch.float32,
            device=self.device,
        )
        logits, expected_index = _make_logits_with_unique_argmax(
            batch_size,
            vocab_size,
            dtype=torch.float32,
            device=self.device,
            seed=1,
        )
        backing[:, :vocab_size] = logits
        strided_logits = backing[:, :vocab_size]
        self.assertFalse(strided_logits.is_contiguous())
        positions = torch.zeros(batch_size, dtype=torch.long, device=self.device)

        topk_p, topk_index = draft_topk1_postprocess(strided_logits, positions)

        torch.testing.assert_close(topk_index, expected_index, rtol=0, atol=0)
        torch.testing.assert_close(topk_p, torch.ones_like(topk_p), rtol=0, atol=0)
        torch.testing.assert_close(
            positions, torch.ones_like(positions), rtol=0, atol=0
        )

    def test_empty_batch(self):
        logits = torch.empty((0, 1024), dtype=torch.float32, device=self.device)
        positions = torch.empty((0,), dtype=torch.long, device=self.device)
        draft_tokens = torch.empty((0, 3), dtype=torch.long, device=self.device)

        topk_p, topk_index = draft_topk1_postprocess(
            logits, positions, draft_tokens, draft_token_column=1
        )

        self.assertEqual(topk_p.shape, (0, 1))
        self.assertEqual(topk_index.shape, (0, 1))
        self.assertEqual(draft_tokens.numel(), 0)


    def test_draft_topk1_postprocess_with_hot_token_id_and_draft_column(self):
        for hot_dtype in (torch.int32, torch.int64):
            with self.subTest(hot_dtype=hot_dtype):
                batch_size = 9
                vocab_size = 32000
                logits, raw_index = _make_logits_with_unique_argmax(
                    batch_size,
                    vocab_size,
                    dtype=torch.bfloat16,
                    device=self.device,
                    seed=42,
                )
                hot_token_id = (
                    torch.arange(vocab_size, dtype=hot_dtype, device=self.device) * 3
                    + 7
                )
                expected_mapped = hot_token_id[raw_index].to(torch.long)
                positions = torch.arange(
                    batch_size, dtype=torch.long, device=self.device
                )
                draft_tokens = torch.full(
                    (batch_size, 5), -1, dtype=torch.long, device=self.device
                )

                topk_p, topk_index = draft_topk1_postprocess(
                    logits,
                    positions,
                    draft_tokens,
                    draft_token_column=3,
                    hot_token_id=hot_token_id,
                )

                torch.testing.assert_close(
                    topk_index, expected_mapped, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    topk_p, torch.ones_like(topk_p), rtol=0, atol=0
                )
                expected_draft = torch.full_like(draft_tokens, -1)
                expected_draft[:, 3] = expected_mapped[:, 0]
                torch.testing.assert_close(
                    draft_tokens, expected_draft, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    positions,
                    torch.arange(1, batch_size + 1, dtype=torch.long, device=self.device),
                    rtol=0,
                    atol=0,
                )

                # Verify CUDA graph capture and replay with hot_token_id
                graph_positions = torch.zeros(
                    batch_size, dtype=torch.long, device=self.device
                )
                graph_draft = torch.full(
                    (batch_size, 5), -1, dtype=torch.long, device=self.device
                )
                _ = draft_topk1_postprocess(
                    logits,
                    graph_positions,
                    graph_draft,
                    draft_token_column=2,
                    hot_token_id=hot_token_id,
                )
                graph_positions.zero_()
                graph_draft.fill_(-1)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    _, g_index = draft_topk1_postprocess(
                        logits,
                        graph_positions,
                        graph_draft,
                        draft_token_column=2,
                        hot_token_id=hot_token_id,
                    )
                g.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(g_index, expected_mapped, rtol=0, atol=0)
                torch.testing.assert_close(
                    graph_draft[:, 2], expected_mapped[:, 0], rtol=0, atol=0
                )
                torch.testing.assert_close(
                    graph_positions,
                    torch.ones(batch_size, dtype=torch.long, device=self.device),
                    rtol=0,
                    atol=0,
                )

    def test_draft_topk1_argmax_only_with_hot_token_id(self):
        batch_size = 5
        vocab_size = 32000
        logits, raw_index = _make_logits_with_unique_argmax(
            batch_size,
            vocab_size,
            dtype=torch.bfloat16,
            device=self.device,
            seed=7,
        )
        hot_token_id = (
            torch.arange(vocab_size, dtype=torch.int32, device=self.device) * 4 + 11
        )
        expected_mapped = hot_token_id[raw_index].to(torch.long)

        topk_p, topk_index = draft_topk1_argmax_only(logits, hot_token_id=hot_token_id)

        torch.testing.assert_close(topk_index, expected_mapped, rtol=0, atol=0)
        torch.testing.assert_close(topk_p, torch.ones_like(topk_p), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
