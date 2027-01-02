import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.models.deepseek_v4_dspark import DSparkV4MarkovHead
from sglang.srt.models.dspark import (
    RNNHead,
    VanillaMarkov,
)
from sglang.srt.sampling import sampling_params_pool as sp_pool
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_params_pool import (
    SamplingParamsPool,
)
from sglang.srt.speculative.dspark_components.dspark_draft import (
    DraftNoise,
    DraftParams,
    ForceGreedy,
    resolve_draft_params_by_slot,
    sample_draft_block,
)
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

VOCAB, RANK, HIDDEN, BS, GAMMA = 211, 8, 16, 4, 5
# The draft batch's slots: each row reads the padding slot's greedy entry.
SLOTS = torch.zeros(BS, dtype=torch.int64)


def _draft(head, sampling_info, offset, greedy_draft=False):
    torch.manual_seed(0)
    base = torch.randn(BS, GAMMA, VOCAB).to(torch.bfloat16)
    hidden = torch.randn(BS, GAMMA, HIDDEN).to(torch.bfloat16)
    anchor = torch.randint(0, VOCAB, (BS,))
    block = sample_draft_block(
        base_logits=base,
        anchor_tokens=anchor,
        draft_hidden=hidden,
        sampling_info=sampling_info,
        markov_head=head,
        noise=DraftNoise(key=3, offset=offset),
        device="cpu",
        tp_sync=SimpleNamespace(sync=lambda site, tokens: tokens),
        greedy_draft=greedy_draft,
    )
    return block, base, hidden, anchor


def _step_logits_along(head, base, hidden, anchor, tokens):
    state = head.init_state(hidden)
    prev = anchor
    rows = []
    for step in range(GAMMA):
        bias, state = head.step_bias(prev, hidden_states=hidden[:, step], state=state)
        rows.append(base[:, step] + bias)
        prev = tokens[:, step]
    return torch.stack(rows, dim=1)


class TestSampleDraftBlock(CustomTestCase):
    def test_greedy_rows_take_the_argmax_and_keep_their_logits(self):
        for head in (
            VanillaMarkov(vocab_size=VOCAB, markov_rank=RANK),
            RNNHead(vocab_size=VOCAB, markov_rank=RANK, hidden_size=HIDDEN),
        ):
            head = head.to(torch.bfloat16)
            # top_k <= 1 marks a greedy request; rows 0 and 2 are greedy.
            sampling_info = SimpleNamespace(
                facts=SamplingFacts(),
                temperatures=torch.tensor([[0.7], [1.0], [1.0], [1.3]]),
                top_ks=torch.tensor([1, 50, 1, 50]),
            )
            offset = torch.zeros(1, dtype=torch.int64)
            block, base, hidden, anchor = _draft(head, sampling_info, offset)
            logits = _step_logits_along(head, base, hidden, anchor, block.draft_tokens)
            self.assertEqual(block.corrected_logits.dtype, logits.dtype)
            self.assertTrue(torch.equal(block.corrected_logits, logits))
            greedy = torch.tensor([True, False, True, False])
            self.assertTrue(
                torch.equal(
                    block.draft_tokens[greedy], logits[greedy].float().argmax(-1)
                )
            )
            # The sampled rows drew noise: they leave the argmax somewhere.
            self.assertFalse(
                torch.equal(
                    block.draft_tokens[~greedy], logits[~greedy].float().argmax(-1)
                )
            )
            self.assertEqual(block.greedy_mask.tolist(), greedy.tolist())
            self.assertEqual(offset.item(), 1)

    def test_greedy_draft_takes_every_argmax_and_keeps_no_logits(self):
        head = VanillaMarkov(vocab_size=VOCAB, markov_rank=RANK).to(torch.bfloat16)
        # Sampling requests too: a greedy draft ignores their temperatures.
        sampling_info = SimpleNamespace(
            facts=SamplingFacts(),
            temperatures=torch.tensor([[0.7], [1.0], [1.0], [1.3]]),
            top_ks=torch.tensor([50, 50, 1, 50]),
        )
        offset = torch.zeros(1, dtype=torch.int64)
        block, base, hidden, anchor = _draft(
            head, sampling_info, offset, greedy_draft=True
        )
        logits = _step_logits_along(head, base, hidden, anchor, block.draft_tokens)
        self.assertTrue(torch.equal(block.draft_tokens, logits.float().argmax(-1)))
        self.assertIsNone(block.corrected_logits)
        self.assertTrue(block.greedy_draft)

    def test_one_row_greedy_draft_keeps_the_step_logit_transforms(self):
        """A one-row greedy draft must pick the argmax of the softcapped, vocab-limited
        step logits: never a token past the limit, and the first of a softcap tie."""
        limit = VOCAB - 11
        tail = torch.zeros(VOCAB)
        tail[limit:] = 100.0
        tie = torch.zeros(VOCAB)
        # Both cap to 1.0 in fp32; the uncapped argmax is token 1.
        tie[0], tie[1] = 20.0, 21.0
        cases = (
            ("vocab_limit", dict(step_vocab_limit=limit), tail, limit - 1),
            ("softcap", dict(step_softcap=1.0), tie, 0),
        )
        for name, transforms, logits, max_token in cases:
            with self.subTest(name):
                head = VanillaMarkov(vocab_size=VOCAB, markov_rank=RANK)
                head = head.to(torch.bfloat16)
                with torch.no_grad():
                    head.markov_w2.weight.zero_()
                self.assertIsNotNone(head.greedy_w2_weight())
                for attr, value in transforms.items():
                    setattr(head, attr, value)
                block = sample_draft_block(
                    base_logits=logits.expand(1, GAMMA, VOCAB).to(torch.bfloat16),
                    anchor_tokens=torch.zeros(1, dtype=torch.long),
                    draft_hidden=None,
                    sampling_info=SamplingBatchInfo.greedy(
                        1, vocab_size=VOCAB, device="cpu"
                    ),
                    markov_head=head,
                    noise=DraftNoise(key=3, offset=torch.zeros(1, dtype=torch.int64)),
                    device="cpu",
                    tp_sync=SimpleNamespace(sync=lambda site, tokens: tokens),
                    greedy_draft=True,
                )
                self.assertTrue(bool((block.draft_tokens <= max_token).all()))


class TestV4HeadGreedyW2Weight(CustomTestCase):
    """DSparkV4MarkovHead.greedy_w2_weight: the fused greedy step and the int8
    walk recompute the unsharded bias; a vocab shard must keep them off."""

    def setUp(self):
        # The head's markov_w1 is a VocabParallelEmbedding that reads the
        # parallel context at construction; CPU tests publish a world of 1.
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy", device="cuda", tp_size=1), role="test")

    def _head(self):
        head = DSparkV4MarkovHead(vocab_size=VOCAB, markov_rank=RANK)
        return head.to(torch.bfloat16)

    def test_unsharded_head_returns_its_own_w2_weight(self):
        # The fused kernel recomputes the bias from this exact tensor.
        head = self._head()
        self.assertIs(head.greedy_w2_weight(), head.markov_w2.weight)

    def test_vocab_shard_refuses(self):
        # A rank holding a vocab slice would let the fused kernel pick a
        # token from one slice's columns only.
        head = self._head()
        head.vocab_shard = SimpleNamespace()
        self.assertIsNone(head.greedy_w2_weight())

    def test_one_row_greedy_draft_takes_the_fused_step_and_matches(self):
        # bs=1 + greedy draft is the fused step's one serving shape; its
        # tokens must match the reference walk (near-ties aside).
        head = self._head()
        torch.manual_seed(0)
        base = torch.randn(1, GAMMA, VOCAB).to(torch.bfloat16)
        anchor = torch.randint(0, VOCAB, (1,))
        block = sample_draft_block(
            base_logits=base,
            anchor_tokens=anchor,
            draft_hidden=None,
            sampling_info=SamplingBatchInfo.greedy(1, vocab_size=VOCAB, device="cpu"),
            markov_head=head,
            noise=DraftNoise(key=3, offset=torch.zeros(1, dtype=torch.int64)),
            device="cpu",
            tp_sync=SimpleNamespace(sync=lambda site, tokens: tokens),
            greedy_draft=True,
        )
        state = head.init_state(None)
        prev = anchor
        for step in range(GAMMA):
            bias, state = head.step_bias(prev, hidden_states=None, state=state)
            row = (base[:, step] + bias).float()
            self.assertEqual(
                int(block.draft_tokens[0, step]), int(row.argmax(-1)[0])
            )
            prev = block.draft_tokens[:, step]


def _activated_along(head, base, hidden, anchor, tokens, activation):
    state = head.init_state(hidden)
    prev = anchor
    rows = []
    for step in range(base.shape[1]):
        bias, state = head.step_bias(prev, hidden_states=hidden[:, step], state=state)
        refined = base[:, step].float()
        refined[:, : bias.shape[1]] += bias.float()
        rows.append(activation(refined.to(head.step_logits_dtype(base.dtype))))
        prev = tokens[:, step]
    return torch.stack(rows, dim=1)


class TestStepLogitsActivation(CustomTestCase):
    """ERNIE's draft applies multimax after the Markov refine, to base + bias.
    A non-monotone activation makes the order visible in the drafted tokens."""

    def _head(self):
        head = VanillaMarkov(vocab_size=VOCAB, markov_rank=RANK).to(torch.bfloat16)
        head.step_logits_activation = torch.neg
        return head

    def test_activation_runs_on_base_plus_bias(self):
        head = self._head()
        sampling_info = SimpleNamespace(
            is_all_greedy=False,
            temperatures=torch.tensor([[0.7], [1.0], [1.0], [1.3]]),
            top_ks=torch.tensor([1, 50, 1, 50]),
        )
        block, base, hidden, anchor = _draft(
            head, sampling_info, torch.zeros(1, dtype=torch.int64)
        )
        logits = _activated_along(
            head, base, hidden, anchor, block.draft_tokens, torch.neg
        )
        self.assertTrue(torch.equal(block.corrected_logits, logits))
        greedy = torch.tensor([True, False, True, False])
        self.assertTrue(
            torch.equal(block.draft_tokens[greedy], logits[greedy].float().argmax(-1))
        )

    def test_one_greedy_row_skips_the_fused_kernel(self):
        # The fused greedy step argmaxes base + bias with no activation.
        head = self._head()
        torch.manual_seed(0)
        base = torch.randn(1, GAMMA, VOCAB).to(torch.bfloat16)
        hidden = torch.randn(1, GAMMA, HIDDEN).to(torch.bfloat16)
        anchor = torch.randint(0, VOCAB, (1,))
        block = sample_draft_block(
            base_logits=base,
            anchor_tokens=anchor,
            draft_hidden=hidden,
            sampling_info=SimpleNamespace(
                is_all_greedy=True,
                temperatures=torch.ones(1, 1),
                top_ks=torch.ones(1, dtype=torch.long),
            ),
            markov_head=head,
            noise=DraftNoise(key=3, offset=torch.zeros(1, dtype=torch.int64)),
            device="cpu",
            tp_sync=SimpleNamespace(sync=lambda site, tokens: tokens),
            greedy_draft=True,
        )
        logits = _activated_along(
            head, base, hidden, anchor, block.draft_tokens, torch.neg
        )
        self.assertTrue(torch.equal(block.draft_tokens, logits.float().argmax(-1)))


def _admit(pool, slot, *, temperature, top_k):
    with patch.object(sp_pool, "_deterministic", return_value=False):
        pool.write(
            [
                SimpleNamespace(
                    kv=SimpleNamespace(req_pool_idx=slot),
                    sampling_params=SimpleNamespace(
                        temperature=temperature,
                        top_p=1.0,
                        top_k=top_k,
                        min_p=0.0,
                        sampling_seed=None,
                        logit_bias=None,
                    ),
                    filler_seed=0,
                    penalty_index=None,
                    logit_bias_entries=None,
                )
            ]
        )


class TestDraftParamsBySlot(CustomTestCase):
    def test_a_replay_reads_a_reused_slots_new_params(self):
        """The draft graph reads its rows' params by slot on each replay: a new
        request admitted into a reused slot, with the same batch shape, drafts with
        its own params, and the greedy switch overrides every row."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        with patch.object(sp_pool, "num_watermark_fields", return_value=0):
            pool = SamplingParamsPool(num_rows=4, vocab_size=1, device=device)
        table = pool.table
        _admit(pool, 1, temperature=0.7, top_k=50)
        _admit(pool, 2, temperature=0.5, top_k=1)
        slots = torch.tensor([1, 2], dtype=torch.int64, device=device)
        force_greedy = ForceGreedy(device)
        params = DraftParams(
            temperatures=torch.zeros(4, device=device),
            greedy_mask=torch.zeros(4, dtype=torch.bool, device=device),
            step_temperatures=torch.zeros(4, device=device),
        )

        def resolve():
            resolve_draft_params_by_slot(
                table, slots, force_greedy=force_greedy.flag, out=params
            )

        replay = resolve
        if device == "cuda":
            resolve()  # warm up outside the capture
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                resolve()
            replay = graph.replay

        def drafted():
            replay()
            return [buf[:2].tolist() for buf in params]

        def f32(x):
            return torch.tensor(x, dtype=torch.float32).item()

        self.assertEqual(drafted(), [[f32(0.7), 0.5], [False, True], [f32(0.7), 0.0]])
        # Slot 1's request retires; a greedy one is admitted into it.
        _admit(pool, 1, temperature=0.3, top_k=1)
        self.assertEqual(drafted(), [[f32(0.3), 0.5], [True, True], [0.0, 0.0]])
        _admit(pool, 1, temperature=0.9, top_k=20)
        force_greedy.set(True)
        self.assertEqual(drafted(), [[1.0, 1.0], [True, True], [0.0, 0.0]])
        force_greedy.set(False)
        self.assertEqual(drafted(), [[f32(0.9), 0.5], [False, True], [f32(0.9), 0.0]])


if __name__ == "__main__":
    unittest.main()
