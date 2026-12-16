import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import Qwen3Config

from sglang.srt.models.dspark import (
    DSparkDraftModel,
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
from sglang.test.ci.ci_register import register_cpu_ci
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


class TestDSparkDraftModelVocabParallelHip(CustomTestCase):
    def _make_stub_draft(self, *, vocab_size=16, markov_rank=4):
        config = Qwen3Config(
            hidden_size=4,
            num_hidden_layers=1,
            vocab_size=vocab_size,
            markov_rank=markov_rank,
            markov_head_type="vanilla",
            dflash_config={"target_layer_ids": [0]},
        )
        with patch.object(DSparkDraftModel, "decoder_layer_cls") as layer_cls:
            layer_cls.return_value = torch.nn.Module()
            layer_cls.return_value.self_attn = torch.nn.Identity()
            return DSparkDraftModel(config).to(torch.bfloat16)

    def _make_stub_lm_head(
        self,
        *,
        org_vocab_size=16,
        padded_vocab_size=16,
        tp_size=2,
        rank=1,
        weight_dtype=torch.bfloat16,
    ):
        from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

        per_partition = padded_vocab_size // tp_size
        indices = VocabParallelEmbedding._get_indices(
            padded_vocab_size,
            padded_vocab_size,
            org_vocab_size,
            org_vocab_size,
            rank,
            tp_size,
        )
        return SimpleNamespace(
            tp_size=tp_size,
            org_vocab_size=org_vocab_size,
            num_embeddings_per_partition=per_partition,
            use_attn_tp_group=False,
            shard_indices=indices,
            weight=torch.empty((per_partition, 4), dtype=weight_dtype),
        )

    def test_rocm_enables_tp_sharded_markov_bias_slice_parity(self):
        from sglang.srt.environ import envs

        torch.manual_seed(0)
        draft_hip = self._make_stub_draft(vocab_size=16, markov_rank=4)
        ref_head = VanillaMarkov(vocab_size=16, markov_rank=4).to(torch.bfloat16)
        ref_head.load_state_dict(draft_hip.markov_head.state_dict())

        lm_head = self._make_stub_lm_head(
            org_vocab_size=16, padded_vocab_size=16, tp_size=2, rank=1
        )
        embed = torch.nn.Embedding(16, 4)
        tp_group = SimpleNamespace(world_size=2, rank_in_group=1)
        prev = torch.tensor([1, 5, 11], dtype=torch.int64)

        with (
            patch("sglang.srt.models.dspark.is_hip", return_value=True),
            patch(
                "sglang.srt.models.dspark.get_parallel",
                return_value=SimpleNamespace(tp_group=tp_group),
            ),
            envs.SGLANG_DSPARK_NVLINK_VOCAB_GATHER.override(False),
            envs.SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD.override(True),
        ):
            draft_hip.attach_shared_modules(embed_tokens=embed, lm_head=lm_head)
            shard = draft_hip.markov_head.vocab_shard
            self.assertIsNotNone(shard)
            self.assertEqual((shard.start, shard.width), (8, 8))
            local_bias, _ = draft_hip.markov_head.step_bias(
                prev, hidden_states=None, state=None
            )
            full_bias, _ = ref_head.step_bias(prev, hidden_states=None, state=None)
            torch.testing.assert_close(local_bias, full_bias[:, 8:16])

        draft_flag_off = self._make_stub_draft()
        with (
            patch("sglang.srt.models.dspark.is_hip", return_value=True),
            patch("sglang.srt.models.dspark.MultimemAllGatherer", return_value=None),
            envs.SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD.override(False),
        ):
            draft_flag_off.attach_shared_modules(embed_tokens=embed, lm_head=lm_head)
            self.assertIsNone(draft_flag_off.markov_head.vocab_shard)

        draft_non_hip = self._make_stub_draft()
        with (
            patch("sglang.srt.models.dspark.is_hip", return_value=False),
            envs.SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD.override(True),
        ):
            draft_non_hip.attach_shared_modules(embed_tokens=embed, lm_head=lm_head)
            self.assertIsNone(draft_non_hip.markov_head.vocab_shard)

    def test_tp_shard_handles_fp8_lm_head_and_empty_padded_tail_shard(self):
        from sglang.kernels.ops.speculative.dspark.markov_sample import MarkovSampleStep
        from sglang.srt.environ import envs

        embed = torch.nn.Embedding(64, 4)

        # Quantized FP8 lm_head weight must not fail torch.promote_types.
        draft_fp8 = self._make_stub_draft(vocab_size=64, markov_rank=4)
        lm_fp8 = self._make_stub_lm_head(
            org_vocab_size=64,
            padded_vocab_size=64,
            tp_size=8,
            rank=3,
            weight_dtype=torch.float8_e4m3fn,
        )
        tp_group_fp8 = SimpleNamespace(world_size=8, rank_in_group=3)
        with (
            patch("sglang.srt.models.dspark.is_hip", return_value=True),
            patch(
                "sglang.srt.models.dspark.get_parallel",
                return_value=SimpleNamespace(tp_group=tp_group_fp8),
            ),
            envs.SGLANG_DSPARK_NVLINK_VOCAB_GATHER.override(False),
            envs.SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD.override(True),
        ):
            draft_fp8.attach_shared_modules(embed_tokens=embed, lm_head=lm_fp8)
            self.assertIsNotNone(draft_fp8.markov_head.vocab_shard)
            self.assertEqual(draft_fp8.markov_head.vocab_shard.width, 8)

        # Empty padded tail rank (vocab=51 padded to 64 at TP=8, rank 7 -> width=0)
        # must keep vocab_start 4-aligned for MarkovSampleStep.
        draft_tail = self._make_stub_draft(vocab_size=51, markov_rank=4)
        lm_tail = self._make_stub_lm_head(
            org_vocab_size=51, padded_vocab_size=64, tp_size=8, rank=7
        )
        tp_group_tail = SimpleNamespace(world_size=8, rank_in_group=7)
        with (
            patch("sglang.srt.models.dspark.is_hip", return_value=True),
            patch(
                "sglang.srt.models.dspark.get_parallel",
                return_value=SimpleNamespace(tp_group=tp_group_tail),
            ),
            envs.SGLANG_DSPARK_NVLINK_VOCAB_GATHER.override(False),
            envs.SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD.override(True),
        ):
            draft_tail.attach_shared_modules(embed_tokens=embed, lm_head=lm_tail)
            shard = draft_tail.markov_head.vocab_shard
            self.assertIsNotNone(shard)
            self.assertEqual(shard.width, 0)
            self.assertEqual(shard.start % 4, 0)
            bias, _ = draft_tail.markov_head.step_bias(
                torch.tensor([1]), hidden_states=None, state=None
            )
            self.assertEqual(bias.shape, (1, 0))
            picked = MarkovSampleStep.torch(
                base_logits=torch.zeros(1, 8, dtype=torch.bfloat16),
                bias=bias,
                temperatures=torch.zeros(1, dtype=torch.float32),
                key=1,
                offset=torch.zeros(1, dtype=torch.int64),
                step=0,
                step_dtype=torch.bfloat16,
                vocab_start=shard.start,
                gather=lambda partial: partial.repeat(8, 1),
            )
            self.assertEqual(picked.shape, (1,))

    def test_tp_shard_rejects_split_added_vocab_unaligned_org_layout(self):
        from sglang.srt.environ import envs
        from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

        # org_padded=64, total_padded=128, tp=32 -> per_partition=4 but org_width=2.
        indices = VocabParallelEmbedding._get_indices(128, 64, 67, 51, 1, 32)
        lm_head = SimpleNamespace(
            tp_size=32,
            org_vocab_size=51,
            num_embeddings_per_partition=4,
            use_attn_tp_group=False,
            shard_indices=indices,
            weight=torch.empty((4, 4), dtype=torch.bfloat16),
        )
        draft = self._make_stub_draft(vocab_size=51, markov_rank=4)
        tp_group = SimpleNamespace(world_size=32, rank_in_group=1)
        with (
            patch("sglang.srt.models.dspark.is_hip", return_value=True),
            patch(
                "sglang.srt.models.dspark.get_parallel",
                return_value=SimpleNamespace(tp_group=tp_group),
            ),
            envs.SGLANG_DSPARK_NVLINK_VOCAB_GATHER.override(False),
            envs.SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD.override(True),
        ):
            draft.attach_shared_modules(
                embed_tokens=torch.nn.Embedding(51, 4), lm_head=lm_head
            )
            self.assertIsNone(draft.markov_head.vocab_shard)

        # Fallback gather on a split org+added vocab must slice to org rows before all-gather.

        per_rank_org = []
        for rank in range(32):
            idx = VocabParallelEmbedding._get_indices(128, 64, 67, 51, rank, 32)
            row = [
                *range(idx.org_vocab_start_index, idx.org_vocab_end_index),
                *([-1] * idx.num_org_vocab_padding),
                *range(idx.added_vocab_start_index, idx.added_vocab_end_index),
                *([-1] * idx.num_added_vocab_padding),
            ]
            per_rank_org.append(row[: idx.num_org_elements_padded])
        gathered_org = torch.tensor(per_rank_org).reshape(1, -1)
        split_narrow_draft = self._make_stub_draft(vocab_size=50, markov_rank=4)
        split_narrow_draft.logits_mup_width_multiplier = None
        with (
            patch("sglang.srt.models.dspark.is_hip", return_value=True),
            patch(
                "sglang.srt.models.dspark.MultimemAllGatherer",
                return_value=lambda _x: self.fail(
                    "should bypass multimem gatherer on split vocab"
                ),
            ),
            envs.SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD.override(True),
        ):
            split_narrow_draft.attach_shared_modules(
                embed_tokens=torch.nn.Embedding(51, 4), lm_head=lm_head
            )
        with (
            patch(
                "sglang.srt.models.dspark.project_through_lm_head",
                return_value=torch.zeros((1, 4)),
            ),
            patch(
                "sglang.srt.models.dspark.tensor_model_parallel_all_gather",
                side_effect=lambda x, dim=-1: (
                    self.assertEqual(x.shape[-1], 2) or gathered_org
                ),
            ),
        ):
            full, _ = split_narrow_draft.compute_base_logits(torch.zeros((1, 4)))
            self.assertEqual(full[0, :8].tolist(), list(range(8)))

        # Narrower Markov vocab keeps the unsharded path instead of aborting startup.
        narrow_draft = self._make_stub_draft(vocab_size=12, markov_rank=4)
        wide_lm = self._make_stub_lm_head(
            org_vocab_size=16, padded_vocab_size=16, tp_size=2, rank=0
        )
        with (
            patch("sglang.srt.models.dspark.is_hip", return_value=True),
            patch("sglang.srt.models.dspark.MultimemAllGatherer", return_value=None),
            envs.SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD.override(True),
        ):
            narrow_draft.attach_shared_modules(
                embed_tokens=torch.nn.Embedding(16, 4), lm_head=wide_lm
            )
            self.assertIsNone(narrow_draft.markov_head.vocab_shard)

    def test_sharded_accept_gate_checks_recorder_and_target_vocab_match(self):
        from sglang.srt.environ import envs
        from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
            _should_use_sharded_accept,
        )

        sharded_head = SimpleNamespace(vocab_shard=object(), vocab_size=201024)
        with (
            patch(
                "sglang.srt.speculative.dspark_components.dspark_worker_v2.is_hip",
                return_value=True,
            ),
            envs.SGLANG_DSPARK_BLOCK_ACCEPT_ONLINE_INTERVAL.override(0),
        ):
            with envs.SGLANG_DSPARK_BLOCK_ACCEPT_ESTIMATE_PATH.override(""):
                self.assertTrue(
                    _should_use_sharded_accept(
                        greedy_draft=False,
                        acceptance_estimator=None,
                        markov_head=sharded_head,
                        target_vocab_size=201024,
                    )
                )
                # Padded LM head (201024) with cropped target logits (200058) must
                # disable sharded accept uniformly across all ranks.
                self.assertFalse(
                    _should_use_sharded_accept(
                        greedy_draft=False,
                        acceptance_estimator=None,
                        markov_head=sharded_head,
                        target_vocab_size=200058,
                    )
                )
            with envs.SGLANG_DSPARK_BLOCK_ACCEPT_ESTIMATE_PATH.override(
                "/tmp/rec.jsonl"
            ):
                self.assertFalse(
                    _should_use_sharded_accept(
                        greedy_draft=False,
                        acceptance_estimator=None,
                        markov_head=sharded_head,
                        target_vocab_size=201024,
                    )
                )


if __name__ == "__main__":
    unittest.main()
