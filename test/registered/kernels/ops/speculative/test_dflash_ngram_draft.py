"""N-gram drafts of the DFlash worker (srt/speculative/dflash_ngram_draft.py).

A request's row holds its prompt; a draft block whose anchor continues text the
prompt already contains is overwritten with the tokens behind the earlier
occurrence. The target model's verify is not part of this module, so the cases
check the drafts only: what is copied, and every case that must leave the draft
model's tokens alone.
"""

import array
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")

BLOCK = 8
REPEAT = 64  # length of the passage the prompt holds twice
SEEN = 40  # tokens of its second copy that the prompt ends with
WRONG = 7  # the draft model's token; never part of a prompt below


def _request(slot: int, tokens: list[int]) -> SimpleNamespace:
    return SimpleNamespace(
        req_pool_idx=slot,
        full_untruncated_fill_ids=array.array("q", tokens),
        extend_end=len(tokens),
    )


def _prompts():
    """(prompt, passage): distinct tokens; the passage once in full, then its start."""
    passage = list(range(1000, 1000 + REPEAT))
    before = list(range(2000, 2100))
    between = list(range(3000, 3050))
    return before + passage + between + passage[:SEEN], passage


@unittest.skipIf(not torch.cuda.is_available(), "the draft kernels are Triton on CUDA")
class TestDFlashNgramDraft(CustomTestCase):
    def setUp(self):
        from sglang.srt.speculative import dflash_ngram_draft

        self.module = dflash_ngram_draft
        self.prompt, self.passage = _prompts()

    def _drafts(self, num_slots: int = 4):
        with patch.dict("os.environ", {"SGLANG_DFLASH_NGRAM_DRAFT": "1"}):
            drafts = self.module.build_prompt_lookup(
                block_size=BLOCK, num_slots=num_slots, device="cuda"
            )
        self.assertIsNotNone(drafts)
        return drafts

    def _prefill(self, drafts, slot: int, prompt: list[int], follow: int) -> None:
        next_token_ids = torch.tensor([follow], device="cuda")
        drafts.note_prefill([_request(slot, prompt)], next_token_ids)

    def _propose(self, drafts, slot: int, prefix: int, anchor: int, replace=True):
        block = torch.full((1, BLOCK), WRONG, dtype=torch.int64, device="cuda")
        block[0, 0] = anchor
        drafts.propose(
            torch.tensor([slot], device="cuda"),
            torch.tensor([prefix], device="cuda"),
            block,
            replace=replace,
        )
        torch.cuda.synchronize()
        return block[0].tolist()

    def test_repeated_passage_is_copied(self):
        drafts = self._drafts()
        anchor = self.passage[SEEN]
        self._prefill(drafts, 1, self.prompt, anchor)
        block = self._propose(drafts, 1, len(self.prompt), anchor)
        self.assertEqual(block[0], anchor)
        self.assertEqual(block[1:], self.passage[SEEN + 1 : SEEN + BLOCK])

    def test_committed_tokens_extend_the_row(self):
        drafts = self._drafts()
        anchor = self.passage[SEEN]
        self._prefill(drafts, 1, self.prompt, anchor)
        block = self._propose(drafts, 1, len(self.prompt), anchor)
        # The verify step accepts the first three copied tokens.
        accepted = 3
        out_tokens = torch.tensor([block[1:] + [WRONG]], device="cuda")
        commit_lens = torch.tensor([accepted], dtype=torch.int32, device="cuda")
        drafts.note_commit(out_tokens, commit_lens)
        anchor = block[accepted]
        block = self._propose(drafts, 1, len(self.prompt) + accepted, anchor)
        start = SEEN + accepted + 1
        self.assertEqual(block[1:], self.passage[start : start + BLOCK - 1])

    def test_drafts_that_must_stay(self):
        anchor = self.passage[SEEN]
        untouched = [anchor] + [WRONG] * (BLOCK - 1)
        with self.subTest("sampled or grammar-constrained step"):
            drafts = self._drafts()
            self._prefill(drafts, 1, self.prompt, anchor)
            block = self._propose(drafts, 1, len(self.prompt), anchor, replace=False)
            self.assertEqual(block, untouched)
        with self.subTest("a prompt that repeats nothing"):
            drafts = self._drafts()
            prompt = list(range(5000, 5300))
            self._prefill(drafts, 1, prompt, anchor)
            block = self._propose(drafts, 1, len(prompt), anchor)
            self.assertEqual(block, untouched)
        with self.subTest("a prefix that is not the row's text"):
            drafts = self._drafts()
            self._prefill(drafts, 1, self.prompt, anchor)
            block = self._propose(drafts, 1, len(self.prompt) - 1, anchor)
            self.assertEqual(block, untouched)
        with self.subTest("a slot that never prefilled"):
            drafts = self._drafts()
            self._prefill(drafts, 1, self.prompt, anchor)
            block = self._propose(drafts, 2, len(self.prompt), anchor)
            self.assertEqual(block, untouched)

    def test_two_slots_on_one_row_do_not_share_text(self):
        # Two rows: slots 1 and 3 share row 1; the later prefill owns it.
        drafts = self._drafts(num_slots=2)
        anchor = self.passage[SEEN]
        self._prefill(drafts, 1, self.prompt, anchor)
        self._prefill(drafts, 3, list(range(5000, 5300)), anchor)
        block = self._propose(drafts, 1, len(self.prompt), anchor)
        self.assertEqual(block, [anchor] + [WRONG] * (BLOCK - 1))

    def test_switched_off_or_unsupported_builds_nothing(self):
        build = self.module.build_prompt_lookup
        # Opt-in: nothing is built unless the switch is set.
        with patch.dict("os.environ"):
            os.environ.pop("SGLANG_DFLASH_NGRAM_DRAFT", None)
            self.assertIsNone(build(block_size=BLOCK, num_slots=4, device="cuda"))
        with patch.dict("os.environ", {"SGLANG_DFLASH_NGRAM_DRAFT": "1"}):
            self.assertIsNone(build(block_size=BLOCK, num_slots=4, device="cpu"))
            self.assertIsNone(build(block_size=1, num_slots=4, device="cuda"))
            self.assertIsNone(build(block_size=BLOCK, num_slots=0, device="cuda"))


if __name__ == "__main__":
    unittest.main()
