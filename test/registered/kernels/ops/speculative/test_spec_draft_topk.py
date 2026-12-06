from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd")

import unittest

import torch

from sglang.kernels.ops.speculative.draft_topk import (
    DRAFT_TOPK_MAX_K,
    draft_topk_finalize,
    draft_topk_partials,
    draft_topk_postprocess,
)
from sglang.test.test_utils import CustomTestCase


def _reference(logits: torch.Tensor, topk: int):
    ref = torch.nan_to_num(logits.float(), nan=float("-inf"))
    probs, ids = torch.topk(torch.softmax(ref, dim=-1), topk, dim=-1)
    return ref, probs, ids


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for this test.")
class TestSpecDraftTopk(CustomTestCase):
    def test_matches_softmax_topk(self):
        device = torch.device("cuda")
        gen = torch.Generator(device=device).manual_seed(0)
        # GLM-5.3 and DSV4-sized vocabularies, block boundaries, less than a block
        for vocab_size in (154880, 151552, 8192, 8193, 1000, 37):
            for dtype in (torch.float32, torch.bfloat16, torch.float16):
                for rows in (1, 5, 64):
                    for topk in (2, 3, DRAFT_TOPK_MAX_K):
                        with self.subTest(
                            vocab_size=vocab_size, dtype=dtype, rows=rows, topk=topk
                        ):
                            logits = (
                                torch.randn(
                                    (rows, vocab_size), device=device, generator=gen
                                )
                                * 4
                            ).to(dtype)
                            ref, ref_p, ref_ids = _reference(logits, topk)
                            probs, ids = draft_topk_postprocess(logits, topk)
                            self.assertEqual(probs.dtype, torch.float32)
                            self.assertEqual(ids.dtype, torch.int64)
                            # half-precision logits tie: compare the selected
                            # logits, which are unique up to the order of ties
                            self.assertTrue(
                                torch.equal(
                                    torch.gather(ref, 1, ids),
                                    torch.gather(ref, 1, ref_ids),
                                )
                            )
                            if dtype == torch.float32:
                                self.assertTrue(torch.equal(ids, ref_ids))
                            self.assertTrue((ids[:, 1:] != ids[:, :-1]).all())
                            torch.testing.assert_close(
                                probs, ref_p, rtol=2e-5, atol=1e-30
                            )

    def test_masked_and_nan_logits(self):
        device = torch.device("cuda")
        logits = torch.randn((4, 20000), device=device) * 4
        logits[:, ::7] = float("-inf")
        logits[0, 3] = float("nan")
        logits[1, 8192:16384] = float("-inf")  # a whole block masked
        ref, ref_p, ref_ids = _reference(logits, 4)
        probs, ids = draft_topk_postprocess(logits, 4)
        self.assertTrue(torch.equal(ids, ref_ids))
        torch.testing.assert_close(probs, ref_p, rtol=2e-5, atol=1e-30)
        self.assertFalse((ids[0] == 3).any())

    def test_ties_return_lowest_id_first(self):
        device = torch.device("cuda")
        logits = torch.zeros((3, 20000), device=device)
        for column, value in ((9000, 5.0), (100, 5.0), (19999, 5.0), (8192, 4.0)):
            logits[:, column] = value
        _, ids = draft_topk_postprocess(logits, 4)
        self.assertEqual(ids.tolist(), [[100, 9000, 19999, 8192]] * 3)

    def test_advances_positions(self):
        device = torch.device("cuda")
        logits = torch.randn((6, 4096), device=device)
        positions = torch.arange(6, device=device, dtype=torch.int64) * 3
        expected = positions + 1
        draft_topk_postprocess(logits, 2, positions)
        self.assertTrue(torch.equal(positions, expected))

    def test_vocab_shards_match_full_logits(self):
        # Each rank scans its own shard of the LM head (the last one padded past
        # the vocabulary) and the ranks' partials are finalized together.
        device = torch.device("cuda")
        gen = torch.Generator(device=device).manual_seed(1)
        for vocab_size, world in ((154880, 4), (154880, 8), (151552, 4), (20001, 2)):
            for dtype in (torch.float32, torch.bfloat16):
                for topk in (2, 3, DRAFT_TOPK_MAX_K):
                    with self.subTest(
                        vocab_size=vocab_size, world=world, dtype=dtype, topk=topk
                    ):
                        rows = 9
                        logits = (
                            torch.randn(
                                (rows, vocab_size), device=device, generator=gen
                            )
                            * 4
                        ).to(dtype)
                        if dtype == torch.float32:
                            logits[:, ::5] = float("-inf")
                            logits[2, 7] = float("nan")
                        width = -(-vocab_size // world)
                        width += -width % 64  # padded local LM-head width
                        padded = torch.full(
                            (rows, world * width), 123.0, dtype=dtype, device=device
                        )
                        padded[:, :vocab_size] = logits
                        partials = torch.stack(
                            [
                                draft_topk_partials(
                                    padded[:, r * width : (r + 1) * width].contiguous(),
                                    topk,
                                    start=r * width,
                                    valid=min(width, max(vocab_size - r * width, 0)),
                                    vocab_size=vocab_size,
                                )
                                for r in range(world)
                            ]
                        )
                        positions = torch.zeros(rows, dtype=torch.int64, device=device)
                        probs, ids = draft_topk_finalize(partials, topk, positions)
                        full_p, full_ids = draft_topk_postprocess(logits, topk)
                        ref, ref_p, ref_ids = _reference(logits, topk)
                        self.assertTrue(torch.equal(ids, full_ids))
                        self.assertTrue(
                            torch.equal(
                                torch.gather(ref, 1, ids), torch.gather(ref, 1, ref_ids)
                            )
                        )
                        torch.testing.assert_close(probs, ref_p, rtol=2e-5, atol=1e-30)
                        torch.testing.assert_close(probs, full_p, rtol=2e-5, atol=1e-30)
                        self.assertTrue(bool((positions == 1).all()))

    def test_strided_rows_and_empty_batch(self):
        device = torch.device("cuda")
        wide = torch.randn((8, 5000), device=device)
        logits = wide[::2]  # row stride 2 * vocab
        _, ref_p, ref_ids = _reference(logits, 3)
        probs, ids = draft_topk_postprocess(logits, 3)
        self.assertTrue(torch.equal(ids, ref_ids))
        torch.testing.assert_close(probs, ref_p, rtol=2e-5, atol=1e-30)
        probs, ids = draft_topk_postprocess(wide[:0], 2)
        self.assertEqual(tuple(probs.shape), (0, 2))
        self.assertEqual(tuple(ids.shape), (0, 2))


if __name__ == "__main__":
    unittest.main()
