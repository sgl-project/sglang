"""Ids outside the draft vocab never reach the DSpark Markov head's gather: a NaN
logits row selects a vocab id, and an out-of-range anchor embeds to zeros."""

import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.speculative.dspark.simulated_bonus import (
    simulated_bonus_select_partials,
)
from sglang.srt.models.dspark import VanillaMarkov
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dspark_components.dspark_draft import (
    DraftNoise,
    sample_draft_block,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

# Kimi-K3.1 target and draft vocab; the served markov_rank is 512, kept small here.
VOCAB, RANK, GAMMA, QUERY = 163840, 8, 5, 5
# simulated_bonus_partials_graph's split layout at this vocab: 40 vocab splits of
# 4096, padded to 64 splits.
SPLIT, NSPLIT, REAL_SPLITS = 4096, 64, 40
RUNNING, PREFILL, GRAPH_BS = 17, 9, 26


def _nan_row_partials() -> tuple[torch.Tensor, torch.Tensor]:
    """The per-split maxima of an all-NaN logits row: every vocab split is NaN and
    the padding splits hold no vocab lane (-inf at ``vocab``)."""
    val = torch.full((1, NSPLIT), float("-inf"))
    idx = torch.full((1, NSPLIT), VOCAB, dtype=torch.int32)
    val[0, :REAL_SPLITS] = float("nan")
    idx[0, :REAL_SPLITS] = torch.arange(REAL_SPLITS, dtype=torch.int32) * SPLIT
    return val, idx


def _future_input(slots: list[int]) -> DFlashDraftInputV2:
    draft_input = DFlashDraftInputV2.create_idle_input(device=torch.device("cpu"))
    draft_input.future_indices = torch.tensor(slots, dtype=torch.int64)
    return draft_input


class TestSimulatedBonusNanRow(CustomTestCase):
    def test_nan_row_selects_a_vocab_id(self):
        val, idx = _nan_row_partials()
        bonus = simulated_bonus_select_partials(part_val=val, part_idx=idx, vocab=VOCAB)
        # The lowest NaN index wins, as torch.argmax picks it.
        self.assertEqual(int(bonus), 0)

    def test_finite_rows_unchanged(self):
        torch.manual_seed(0)
        val = torch.randn(4, NSPLIT)
        idx = torch.randint(0, VOCAB, (4, NSPLIT), dtype=torch.int32)
        val[:, REAL_SPLITS:] = float("-inf")
        idx[:, REAL_SPLITS:] = VOCAB
        val[1, 7] = val[1, 3] = 50.0  # a tie keeps the lower index
        expected = idx.long().gather(
            1,
            torch.where(
                val == val.max(dim=1, keepdim=True).values, idx.long(), VOCAB
            ).argmin(dim=1, keepdim=True),
        )
        got = simulated_bonus_select_partials(part_val=val, part_idx=idx, vocab=VOCAB)
        self.assertTrue(torch.equal(got, expected.view(-1)))


class TestMergedPrefillDraftAnchors(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.head = VanillaMarkov(vocab_size=VOCAB, markov_rank=RANK)

    def _anchors_after_merge(self) -> tuple[torch.Tensor, list[int]]:
        """The bs-26 draft graph's anchor column after the overlap scheduler merges
        a prefill into the running batch; returns it and the out-of-range rows."""
        # FutureMap.output_tokens_buf, indexed by req pool slot (slot 0 is padding).
        relay = torch.randint(0, VOCAB, (64,), dtype=torch.int64)
        running = _future_input(list(range(1, 1 + RUNNING)))
        # The 9th prefill request is chunked and stays out of the running batch.
        prefill = _future_input(list(range(30, 30 + PREFILL - 1)))
        # A running row's verify bonus from the simulated-bonus reduction of a NaN
        # row, and a new request's prefill token from a greedy sampler's sentinel.
        val, idx = _nan_row_partials()
        relay[5] = simulated_bonus_select_partials(
            part_val=val, part_idx=idx, vocab=VOCAB
        )
        relay[33] = VOCAB
        running.merge_batch(prefill)
        bonus = relay[running.future_indices]
        live = bonus.numel()
        self.assertEqual(live, GRAPH_BS - 1)
        # The draft graph's input_ids slot: the head is copied each replay, the padded
        # tail keeps an earlier replay's ids (PaddingPolicy.FOREACH_COPY).
        input_ids = torch.randint(0, VOCAB, (48 * QUERY,), dtype=torch.int64)
        block = torch.full((live, QUERY), VOCAB - 1, dtype=torch.int64)
        block[:, 0] = bonus
        input_ids[: live * QUERY].copy_(block.view(-1))
        anchors = input_ids[: GRAPH_BS * QUERY].view(GRAPH_BS, QUERY)[:, 0]
        oob = [i for i, t in enumerate(anchors.tolist()) if not 0 <= t < VOCAB]
        return anchors, oob

    def _draft(self, anchors: torch.Tensor, base: torch.Tensor):
        bs = anchors.numel()
        greedy = SimpleNamespace(
            facts=SamplingFacts(),
            temperatures=torch.ones(bs, 1),
            top_ks=torch.ones(bs, dtype=torch.int64),
        )
        return sample_draft_block(
            base_logits=base,
            anchor_tokens=anchors,
            draft_hidden=None,
            sampling_info=greedy,
            markov_head=self.head,
            noise=DraftNoise(key=3, offset=torch.zeros(1, dtype=torch.int64)),
            device="cpu",
            tp_sync=SimpleNamespace(sync=lambda site, tokens: tokens),
            greedy_draft=False,
        )

    def test_merged_prefill_in_padded_bs26_graph(self):
        anchors, oob = self._anchors_after_merge()
        base = torch.randn(GRAPH_BS, GAMMA, VOCAB)
        block = self._draft(anchors, base)
        tokens = block.draft_tokens
        self.assertEqual(tuple(tokens.shape), (GRAPH_BS, GAMMA))
        self.assertTrue(bool(((tokens >= 0) & (tokens < VOCAB)).all()))
        # Rows are independent: each in-vocab row drafts what it drafts alone.
        rows = [i for i in range(GRAPH_BS) if i not in oob]
        alone = self._draft(anchors[rows], base[rows]).draft_tokens
        self.assertTrue(torch.equal(tokens[rows], alone))

    def test_out_of_vocab_ids_embed_to_zero(self):
        ids = torch.tensor([-1, 0, 17, VOCAB - 1, VOCAB, VOCAB + 5, 2**31 - 1])
        emb = self.head.get_prev_embeddings(ids)
        weight = self.head.markov_w1.weight
        self.assertTrue(torch.equal(emb[[1, 2, 3]], weight[[0, 17, VOCAB - 1]]))
        self.assertEqual(int(emb[[0, 4, 5, 6]].count_nonzero()), 0)


if __name__ == "__main__":
    unittest.main()
