import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import Qwen3Config

from sglang.kernels.ops.speculative.dspark.markov_sample import MarkovSampleStep
from sglang.srt.distributed.device_communicators.vocab_gather import NcclVocabGather
from sglang.srt.environ import envs
from sglang.srt.layers.vocab_parallel_embedding import (
    VocabParallelEmbeddingShardIndices,
)
from sglang.srt.models import dspark
from sglang.srt.models.dspark import (
    DSparkDraftModel,
    Qwen3DSparkModel,
    RNNHead,
    VanillaMarkov,
    gather_and_crop_vocab,
    project_through_lm_head,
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
from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
    should_use_sharded_accept,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

VOCAB, RANK, HIDDEN, BS, GAMMA = 211, 8, 16, 4, 5
# Stands in for the multimem all-gather, which needs a symmetric-memory group.
_MULTIMEM = object()
# The runtime spec config with no DSpark fp8/mxfp8 lm_head override.
_DENSE_LM_HEAD_SPEC = SimpleNamespace(speculative_dspark_lm_head_dtype=None)


class _DequantLinearMethod:
    """A CPU stand-in for a weight-only quantized lm_head method: it dequantizes
    the stored weight and returns logits in the activation dtype."""

    def apply(self, layer, x, bias):
        weight = layer.weight.to(x.dtype) * layer.weight_scale.to(x.dtype)
        return x @ weight.T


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


def _shard_indices(
    *, rank, tp_size, org_vocab_size, org_per_rank, added_per_rank=0
) -> VocabParallelEmbeddingShardIndices:
    """A rank's lm_head shard: org rows, then added rows, each padded per rank."""
    org_start = rank * org_per_rank
    added_start = tp_size * org_per_rank + rank * added_per_rank
    return VocabParallelEmbeddingShardIndices(
        padded_org_vocab_start_index=org_start,
        padded_org_vocab_end_index=org_start + org_per_rank,
        padded_added_vocab_start_index=added_start,
        padded_added_vocab_end_index=added_start + added_per_rank,
        org_vocab_start_index=min(org_start, org_vocab_size),
        org_vocab_end_index=min(org_start + org_per_rank, org_vocab_size),
        added_vocab_start_index=org_vocab_size,
        added_vocab_end_index=org_vocab_size,
    )


class _AllPlatformDraft(DSparkDraftModel):
    # Stands in for DSparkMiniMaxDraftModel, which shards on every platform.
    supports_vocab_parallel_draft_logits = True


class TestDSparkDraftModelVocabParallelHip(CustomTestCase):
    def _make_stub_draft(
        self,
        *,
        vocab_size,
        draft_cls=DSparkDraftModel,
        hidden_size=4,
        markov_dtype=None,
        with_input_layernorm=True,
    ):
        """markov_dtype None casts the whole draft to bf16; otherwise only the
        Markov head moves, and the backbone keeps the default (fp32) dtype."""
        config = Qwen3Config(
            hidden_size=hidden_size,
            num_hidden_layers=1,
            vocab_size=vocab_size,
            markov_rank=4,
            markov_head_type="vanilla",
            dflash_config={"target_layer_ids": [0]},
        )
        with patch.object(draft_cls, "decoder_layer_cls") as layer_cls:
            layer_cls.return_value = torch.nn.Module()
            layer_cls.return_value.self_attn = torch.nn.Identity()
            if with_input_layernorm:
                layer_cls.return_value.input_layernorm = torch.nn.LayerNorm(hidden_size)
            draft = draft_cls(config)
        if markov_dtype is None:
            return draft.to(torch.bfloat16)
        draft.markov_head.to(markov_dtype)
        return draft

    def _make_stub_lm_head(
        self,
        *,
        rank,
        tp_size,
        org_vocab_size,
        org_per_rank,
        added_per_rank=0,
        weight_dtype=torch.bfloat16,
        quant_method=None,
        hidden_size=4,
    ):
        per_partition = org_per_rank + added_per_rank
        return SimpleNamespace(
            quant_method=quant_method,
            tp_size=tp_size,
            org_vocab_size=org_vocab_size,
            num_embeddings_per_partition=per_partition,
            use_attn_tp_group=False,
            shard_indices=_shard_indices(
                rank=rank,
                tp_size=tp_size,
                org_vocab_size=org_vocab_size,
                org_per_rank=org_per_rank,
                added_per_rank=added_per_rank,
            ),
            weight=torch.ones((per_partition, hidden_size)).to(weight_dtype),
            weight_scale=torch.tensor(0.5),
        )

    def _attach(
        self,
        draft,
        lm_head,
        *,
        hip=True,
        shard_flag=True,
        spec=_DENSE_LM_HEAD_SPEC,
        embed_dtype=torch.float32,
    ):
        """Attach on a stub TP group; returns the dtypes the vocab gathers were built with."""
        gather_dtypes = []

        def make_gather(group, *, local_width, dtype, prefer_nvlink):
            gather_dtypes.append(dtype)
            return NcclVocabGather(group)

        rank = lm_head.shard_indices.padded_org_vocab_start_index // (
            lm_head.shard_indices.num_org_elements_padded
        )
        tp_group = SimpleNamespace(world_size=lm_head.tp_size, rank_in_group=rank)
        with (
            patch("sglang.srt.models.dspark.is_hip", return_value=hip),
            patch(
                "sglang.srt.models.dspark.get_parallel",
                return_value=SimpleNamespace(tp_group=tp_group),
            ),
            patch("sglang.srt.models.dspark.make_vocab_gather", make_gather),
            patch("sglang.srt.models.dspark.get_spec", return_value=spec),
            patch(
                "sglang.srt.models.dspark.MultimemAllGatherer", return_value=_MULTIMEM
            ),
            envs.SGLANG_DSPARK_NVLINK_VOCAB_GATHER.override(False),
            envs.SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD.override(shard_flag),
        ):
            draft.attach_shared_modules(
                embed_tokens=torch.nn.Embedding(
                    lm_head.org_vocab_size, 4, dtype=embed_dtype
                ),
                lm_head=lm_head,
            )
        return gather_dtypes

    def test_tp_shard_bias_matches_full_bias_slice(self):
        torch.manual_seed(0)
        draft = self._make_stub_draft(vocab_size=16)
        ref_head = VanillaMarkov(vocab_size=16, markov_rank=4).to(torch.bfloat16)
        ref_head.load_state_dict(draft.markov_head.state_dict())
        lm_head = self._make_stub_lm_head(
            rank=1, tp_size=2, org_vocab_size=16, org_per_rank=8
        )
        self._attach(draft, lm_head)

        shard = draft.markov_head.vocab_shard
        self.assertEqual((shard.start, shard.width), (8, 8))
        prev = torch.tensor([1, 5, 11], dtype=torch.int64)
        local_bias, _ = draft.markov_head.step_bias(
            prev, hidden_states=None, state=None
        )
        full_bias, _ = ref_head.step_bias(prev, hidden_states=None, state=None)
        torch.testing.assert_close(local_bias, full_bias[:, 8:16])

    def test_flag_off_keeps_gathered_base_logits(self):
        draft = self._make_stub_draft(vocab_size=16)
        lm_head = self._make_stub_lm_head(
            rank=1, tp_size=2, org_vocab_size=16, org_per_rank=8
        )
        self._attach(draft, lm_head, shard_flag=False)
        self.assertIsNone(draft.markov_head.vocab_shard)
        self.assertIs(draft._base_logits_gatherer, _MULTIMEM)

    def test_non_hip_keeps_whole_vocab(self):
        draft = self._make_stub_draft(vocab_size=16)
        lm_head = self._make_stub_lm_head(
            rank=1, tp_size=2, org_vocab_size=16, org_per_rank=8
        )
        self._attach(draft, lm_head, hip=False)
        self.assertIsNone(draft.markov_head.vocab_shard)

    def test_dspark_subclass_keeps_whole_vocab_on_hip(self):
        """Subclasses of DSparkDraftModel do not inherit ROCm sharding automatically."""
        draft = self._make_stub_draft(vocab_size=16, draft_cls=Qwen3DSparkModel)
        lm_head = self._make_stub_lm_head(
            rank=1, tp_size=2, org_vocab_size=16, org_per_rank=8
        )
        self._attach(draft, lm_head)
        self.assertIsNone(draft.markov_head.vocab_shard)

    def test_quantized_lm_head_falls_back_to_multimem_gather(self):
        """A quant method's apply has no established output dtype for the W2 gather."""
        draft = self._make_stub_draft(vocab_size=64)
        lm_head = self._make_stub_lm_head(
            rank=3,
            tp_size=8,
            org_vocab_size=64,
            org_per_rank=8,
            weight_dtype=torch.float8_e4m3fn,
            quant_method=_DequantLinearMethod(),
        )
        self.assertEqual(self._attach(draft, lm_head), [])
        self.assertIsNone(draft.markov_head.vocab_shard)
        self.assertIs(draft._base_logits_gatherer, _MULTIMEM)

    def _attach_dtype_case(self, *, spec, weight_dtype, embed_dtype, norm_dtype):
        draft = self._make_stub_draft(
            vocab_size=16, hidden_size=16, markov_dtype=torch.bfloat16
        )
        draft.layers[0].input_layernorm.to(norm_dtype)
        lm_head = self._make_stub_lm_head(
            rank=1,
            tp_size=2,
            org_vocab_size=16,
            org_per_rank=8,
            weight_dtype=weight_dtype,
            hidden_size=16,
        )
        gather_dtypes = self._attach(draft, lm_head, spec=spec, embed_dtype=embed_dtype)
        return draft, lm_head, gather_dtypes

    def test_tp_shard_gather_dtype_matches_real_step_logits(self):
        """The W2 gather carries base_logits + bias, so its dtype must be the
        promotion of the real projection and bias dtypes. forward() runs the
        backbone in layers[0].input_layernorm's dtype, set here by the test."""
        fp8_spec = SimpleNamespace(speculative_dspark_lm_head_dtype="fp8")
        f32, bf16 = torch.float32, torch.bfloat16
        # name: (spec, lm_head weight, embedding, input_layernorm = hidden, expected)
        cases = {
            # The fp8 lm_head matmul returns the hidden dtype.
            "fp8_fp32_hidden": (fp8_spec, bf16, f32, f32, f32),
            "fp8_bf16_hidden": (fp8_spec, bf16, bf16, bf16, bf16),
            # fp32 embedding storage is cast to the bf16 norm dtype before layer 0.
            "fp8_embed_cast": (fp8_spec, bf16, f32, bf16, bf16),
            # The dense matmul returns the weight dtype, whatever the hidden dtype.
            "dense_fp32_hidden": (_DENSE_LM_HEAD_SPEC, bf16, f32, f32, bf16),
        }
        for name, (spec, weight, embed, hidden_dtype, expected) in cases.items():
            with self.subTest(name):
                draft, lm_head, gather_dtypes = self._attach_dtype_case(
                    spec=spec,
                    weight_dtype=weight,
                    embed_dtype=embed,
                    norm_dtype=hidden_dtype,
                )
                # CPU _scaled_mm takes per-tensor scales only, so project one vocab row.
                one_row_head = SimpleNamespace(
                    quant_method=None, weight=lm_head.weight[:1]
                )
                hidden = torch.ones((1, 16), dtype=hidden_dtype)
                with patch("sglang.srt.models.dspark.get_spec", return_value=spec):
                    logits = project_through_lm_head(hidden, one_row_head)
                bias, _ = draft.markov_head.step_bias(
                    torch.tensor([1]), hidden_states=None, state=None
                )
                real_dtype = torch.promote_types(logits.dtype, bias.dtype)
                self.assertEqual(real_dtype, expected)
                self.assertEqual(gather_dtypes, [expected])

    def test_dense_lm_head_without_input_layernorm_shards_in_weight_dtype(self):
        """A dense head's logits dtype is its weight's, so the missing draft
        activation dtype must not block sharding."""
        draft = self._make_stub_draft(
            vocab_size=16,
            hidden_size=16,
            markov_dtype=torch.bfloat16,
            with_input_layernorm=False,
        )
        lm_head = self._make_stub_lm_head(
            rank=1,
            tp_size=2,
            org_vocab_size=16,
            org_per_rank=8,
            weight_dtype=torch.float16,
            hidden_size=16,
        )
        # promote(fp16 weight, bf16 bias) = fp32.
        self.assertEqual(self._attach(draft, lm_head), [torch.float32])
        self.assertEqual(draft.markov_head.vocab_shard.width, 8)

    def test_fp8_lm_head_without_input_layernorm_falls_back(self):
        """Without layers[0].input_layernorm the embedding storage dtype says
        nothing about the hidden dtype the fp8 lm_head matmul returns."""
        draft = self._make_stub_draft(
            vocab_size=16,
            hidden_size=16,
            markov_dtype=torch.bfloat16,
            with_input_layernorm=False,
        )
        lm_head = self._make_stub_lm_head(
            rank=1, tp_size=2, org_vocab_size=16, org_per_rank=8, hidden_size=16
        )
        fp8_spec = SimpleNamespace(speculative_dspark_lm_head_dtype="fp8")
        self.assertEqual(self._attach(draft, lm_head, spec=fp8_spec), [])
        self.assertIsNone(draft.markov_head.vocab_shard)
        self.assertIs(draft._base_logits_gatherer, _MULTIMEM)

    def test_reattach_drops_previous_layout(self):
        draft = self._make_stub_draft(vocab_size=12)
        self._attach(
            draft,
            self._make_stub_lm_head(
                rank=1, tp_size=2, org_vocab_size=12, org_per_rank=6
            ),
        )
        self.assertIs(draft._base_logits_gatherer, _MULTIMEM)
        self._attach(
            draft,
            self._make_stub_lm_head(
                rank=1, tp_size=2, org_vocab_size=12, org_per_rank=8, added_per_rank=4
            ),
        )
        self.assertIsNone(draft._base_logits_gatherer)

    def test_reattach_unsharded_restores_full_vocab_bias(self):
        draft = self._make_stub_draft(vocab_size=16)
        self._attach(
            draft,
            self._make_stub_lm_head(
                rank=1, tp_size=2, org_vocab_size=16, org_per_rank=8
            ),
        )
        self.assertIsNotNone(draft.markov_head.vocab_shard)
        self._attach(
            draft,
            self._make_stub_lm_head(
                rank=1, tp_size=2, org_vocab_size=16, org_per_rank=8
            ),
            shard_flag=False,
        )
        self.assertIsNone(draft.markov_head.vocab_shard)
        bias, _ = draft.markov_head.step_bias(
            torch.tensor([1]), hidden_states=None, state=None
        )
        self.assertEqual(bias.shape, (1, 16))

    def test_weight_refresh_after_a_layout_change_drops_the_quantized_shard(self):
        """An mxfp8 markov_w2 copy of the shard must not take the full vocab's rows on refresh."""
        head = VanillaMarkov(vocab_size=16, markov_rank=4)
        w2 = head.markov_w2
        head._w2_rows = slice(8, 16)
        shard = head._w2_weight()
        w_q, w_sf = shard.detach().clone(), torch.zeros(8)
        dspark._mxfp8_weight_cache[w2] = (dspark._weight_cache_key(shard), w_q, w_sf)

        def quantize(weight):
            return weight.detach().clone(), torch.ones(weight.shape[0])

        with patch.object(dspark, "_mxfp8_quantize_weight", quantize):
            with torch.no_grad():
                w2.weight.add_(1)
            head.refresh_mxfp8_bias_weight()
            # Same layout: captured graphs keep reading the same tensors.
            self.assertIs(dspark._mxfp8_weight_cache[w2][1], w_q)
            self.assertTrue(torch.equal(w_q, w2.weight[8:16]))
            head.clear_tp_shard()
            head.refresh_mxfp8_bias_weight()
        self.assertNotIn(w2, dspark._mxfp8_weight_cache)

    def test_off_hip_all_platform_draft_keeps_unconditional_shard(self):
        """Off ROCm a draft that shards everywhere (DSparkMiniMaxDraftModel) keeps
        sharding layouts the ROCm path rejects, and a vocab mismatch fails startup."""
        unaligned = self._make_stub_lm_head(
            rank=1, tp_size=2, org_vocab_size=12, org_per_rank=6
        )
        draft = self._make_stub_draft(vocab_size=12, draft_cls=_AllPlatformDraft)
        self._attach(draft, unaligned, hip=False)
        self.assertEqual(draft.markov_head.vocab_shard.width, 6)

        narrow = self._make_stub_draft(vocab_size=8, draft_cls=_AllPlatformDraft)
        with self.assertRaisesRegex(ValueError, "org_vocab_size == markov vocab_size"):
            self._attach(narrow, unaligned, hip=False)

    def test_empty_padded_tail_shard_keeps_aligned_start(self):
        # vocab=51 padded to 64 at TP=8: rank 7 owns rows [51, 51), clamped start 51.
        draft = self._make_stub_draft(vocab_size=51)
        lm_head = self._make_stub_lm_head(
            rank=7, tp_size=8, org_vocab_size=51, org_per_rank=8
        )
        self._attach(draft, lm_head)

        shard = draft.markov_head.vocab_shard
        self.assertEqual((shard.start, shard.width), (0, 0))
        bias, _ = draft.markov_head.step_bias(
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

    def test_split_added_vocab_skips_shard_and_multimem_gather(self):
        # A 4-aligned org shard, so only the added vocab rows disqualify it.
        draft = self._make_stub_draft(vocab_size=8)
        lm_head = self._make_stub_lm_head(
            rank=1, tp_size=2, org_vocab_size=8, org_per_rank=4, added_per_rank=4
        )
        self._attach(draft, lm_head)
        self.assertIsNone(draft.markov_head.vocab_shard)
        self.assertIsNone(draft._base_logits_gatherer)

    def test_unaligned_org_shard_falls_back_to_multimem_gather(self):
        # 4-wide Philox quads cannot straddle two ranks' vocab slices.
        draft = self._make_stub_draft(vocab_size=12)
        lm_head = self._make_stub_lm_head(
            rank=1, tp_size=2, org_vocab_size=12, org_per_rank=6
        )
        self._attach(draft, lm_head)
        self.assertIsNone(draft.markov_head.vocab_shard)
        self.assertIs(draft._base_logits_gatherer, _MULTIMEM)

    def test_narrower_markov_vocab_falls_back_to_multimem_gather(self):
        draft = self._make_stub_draft(vocab_size=12)
        lm_head = self._make_stub_lm_head(
            rank=0, tp_size=2, org_vocab_size=16, org_per_rank=8
        )
        self._attach(draft, lm_head)
        self.assertIsNone(draft.markov_head.vocab_shard)
        self.assertIs(draft._base_logits_gatherer, _MULTIMEM)

    def test_gather_and_crop_vocab_drops_added_rows_before_gather(self):
        """Each rank's local logits are [org rows | added rows]; gathering them whole
        interleaves rank 0's added rows into the org vocab."""
        org_per_rank, added_per_rank = 4, 4
        # Logit value = global vocab id; added and padding rows are -1.
        rank0_local = torch.tensor([[0, 1, 2, 3, -1, -1, -1, -1]])
        rank1_local = torch.tensor([[4, 5, -1, -1, -1, -1, -1, -1]])

        def all_gather_as_rank1(local, dim=-1):
            return torch.cat([rank0_local[..., : local.shape[-1]], local], dim=dim)

        lm_head = SimpleNamespace(
            org_vocab_size=6,
            shard_indices=_shard_indices(
                rank=1,
                tp_size=2,
                org_vocab_size=6,
                org_per_rank=org_per_rank,
                added_per_rank=added_per_rank,
            ),
        )
        with patch(
            "sglang.srt.models.dspark.tensor_model_parallel_all_gather",
            all_gather_as_rank1,
        ):
            full = gather_and_crop_vocab(rank1_local, lm_head)
        self.assertEqual(full.tolist(), [list(range(6))])


class TestShouldUseShardedAccept(CustomTestCase):
    def _use_sharded_accept(self, *, target_vocab_size, estimate_path=""):
        sharded_head = SimpleNamespace(vocab_shard=object(), vocab_size=201024)
        with (
            patch(
                "sglang.srt.speculative.dspark_components.dspark_worker_v2.is_hip",
                return_value=True,
            ),
            envs.SGLANG_DSPARK_BLOCK_ACCEPT_ONLINE_INTERVAL.override(0),
            envs.SGLANG_DSPARK_BLOCK_ACCEPT_ESTIMATE_PATH.override(estimate_path),
        ):
            return should_use_sharded_accept(
                greedy_draft=False,
                acceptance_estimator=None,
                markov_head=sharded_head,
                target_vocab_size=target_vocab_size,
            )

    def test_off_for_cropped_target_vocab(self):
        # A padded LM head (201024) over cropped target logits (200058) must
        # disable sharded accept on every rank.
        self.assertTrue(self._use_sharded_accept(target_vocab_size=201024))
        self.assertFalse(self._use_sharded_accept(target_vocab_size=200058))

    def test_off_while_recording_block_estimates(self):
        self.assertTrue(self._use_sharded_accept(target_vocab_size=201024))
        self.assertFalse(
            self._use_sharded_accept(
                target_vocab_size=201024, estimate_path="/tmp/rec.jsonl"
            )
        )


if __name__ == "__main__":
    unittest.main()
