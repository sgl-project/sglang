"""CPU coverage for running the draft extend after a prefill as a KV-only pass
over every token but each request's tail, plus a pass over the tails."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative.eagle_utils import (
    _MAX_UNSPLIT_PREFILL_DRAFT_EXTEND_TOKENS,
    prefill_draft_extend_tail_lens,
    should_split_prefill_draft_extend,
    split_prefill_draft_extend,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _prefill_batch(prefix_lens, extend_lens, *, mlp_sync=False, multimodal=False):
    num_tokens = sum(extend_lens)
    seq_lens = [p + n for p, n in zip(prefix_lens, extend_lens)]
    # Without attention DP the MLP sync lists hold this rank's counts.
    sync = [num_tokens] if mlp_sync else None
    sync_for_logprob = [len(extend_lens)] if mlp_sync else None
    return SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        input_embeds=None,
        replace_embeds=None,
        tbo_split_seq_index=None,
        reqs=[
            SimpleNamespace(multimodal_inputs=object() if multimodal else None)
            for _ in extend_lens
        ],
        input_ids=torch.arange(100, 100 + num_tokens),
        out_cache_loc=torch.arange(1000, 1000 + num_tokens),
        prefix_lens=list(prefix_lens),
        extend_lens=list(extend_lens),
        extend_num_tokens=num_tokens,
        seq_lens=torch.tensor(seq_lens),
        seq_lens_cpu=torch.tensor(seq_lens),
        seq_lens_sum=sum(seq_lens),
        return_logprob=True,
        extend_input_logprob_token_ids=torch.zeros(num_tokens),
        global_num_tokens=sync,
        global_num_tokens_for_logprob=sync_for_logprob,
        draft_global_num_tokens=sync,
        draft_global_num_tokens_for_logprob=sync_for_logprob,
    )


def _draft_rows(batch, hidden_rows):
    """(draft input, position, KV slot, target hidden row) of every row."""
    positions = [
        p + i
        for p, n in zip(batch.prefix_lens, batch.extend_lens, strict=True)
        for i in range(n)
    ]
    return list(
        zip(
            batch.input_ids.tolist(),
            positions,
            batch.out_cache_loc.tolist(),
            hidden_rows.tolist(),
            strict=True,
        )
    )


def _should_split(
    batch,
    *,
    mm_input_embeds=None,
    draft_prefill_graph_max_tokens=0,
    target_prefill_graph_max_tokens=0,
    tail_lens=None,
):
    return should_split_prefill_draft_extend(
        batch,
        mm_input_embeds=mm_input_embeds,
        draft_prefill_graph_max_tokens=draft_prefill_graph_max_tokens,
        target_prefill_graph_max_tokens=target_prefill_graph_max_tokens,
        tail_lens=tail_lens,
    )


def _single_draft_rows(batch, tail_tokens):
    """The rows of the unsplit draft extend: the next prompt token, or the tail
    token at a request's last row."""
    single_ids, start = [], 0
    for tail, n in zip(tail_tokens.tolist(), batch.extend_lens):
        single_ids += batch.input_ids[start + 1 : start + n].tolist() + [tail]
        start += n
    return _draft_rows(
        SimpleNamespace(
            input_ids=torch.tensor(single_ids),
            out_cache_loc=batch.out_cache_loc,
            prefix_lens=batch.prefix_lens,
            extend_lens=batch.extend_lens,
        ),
        torch.arange(batch.extend_num_tokens),
    )


# Enough KV-only tokens for the split when no graph is captured, in a request
# longer than DSA's dense-attention length (2048 by default).
_LONG = _MAX_UNSPLIT_PREFILL_DRAFT_EXTEND_TOKENS + 2


class TestSplitPrefillDraftExtend(CustomTestCase):
    def test_split_rows_match_the_single_draft_extend(self):
        """Both passes together must feed every prefill row the input of the
        single draft extend: the next prompt token, or the tail at a request's
        last row, at the same position and KV slot."""
        prefix_lens, extend_lens = [0, 6, 3], [5, 2, 9]
        batch = _prefill_batch(prefix_lens, extend_lens)
        tail_tokens = torch.tensor([7, 8, 9])
        single = _single_draft_rows(batch, tail_tokens)

        kv_batch, last_batch, kv_rows, last_rows, last_input_rows = (
            split_prefill_draft_extend(batch, tail_tokens=tail_tokens)
        )

        split = _draft_rows(kv_batch, kv_rows) + _draft_rows(last_batch, last_rows)
        self.assertEqual(sorted(split, key=lambda row: row[3]), single)
        self.assertEqual(kv_batch.extend_num_tokens, 13)
        self.assertEqual(last_batch.extend_num_tokens, 3)
        # The KV-only batch ends before, and the last-token batch at, the last token.
        self.assertEqual(kv_batch.seq_lens.tolist(), [4, 7, 11])
        self.assertEqual(kv_batch.seq_lens_cpu.tolist(), [4, 7, 11])
        self.assertEqual(kv_batch.seq_lens_sum, 22)
        self.assertEqual(last_batch.seq_lens.tolist(), [5, 8, 12])
        for sub_batch in (kv_batch, last_batch):
            self.assertFalse(sub_batch.return_logprob)
            self.assertIsNone(sub_batch.extend_input_logprob_token_ids)
            self.assertIsNone(sub_batch.global_num_tokens)
        self.assertEqual(batch.extend_lens, extend_lens)
        self.assertTrue(batch.return_logprob)
        # The default one-token tails keep the DSA path as it was: the tail batch
        # embeds the tail tokens themselves.
        self.assertIs(last_batch.input_ids, tail_tokens)
        self.assertIs(last_input_rows, last_rows)
        self.assertIsNone(prefill_draft_extend_tail_lens(batch, qsa_compress_ratio=1))

    def test_multi_token_tails_take_the_next_prompt_inputs(self):
        """A QSA tail longer than one token feeds each row the next prompt token and
        embedding, like the single draft extend, and starts on a group boundary."""
        prefix_lens, extend_lens = [0, 6, 4], [5, 6, 9]
        batch = _prefill_batch(prefix_lens, extend_lens)
        tail_lens = prefill_draft_extend_tail_lens(batch, qsa_compress_ratio=4)
        self.assertEqual(tail_lens, [1, 4, 1])
        tail_tokens = torch.tensor([7, 8, 9])

        kv_batch, tail_batch, kv_rows, tail_rows, tail_input_rows = (
            split_prefill_draft_extend(
                batch, tail_tokens=tail_tokens, tail_lens=tail_lens
            )
        )

        split = _draft_rows(kv_batch, kv_rows) + _draft_rows(tail_batch, tail_rows)
        self.assertEqual(
            sorted(split, key=lambda row: row[3]),
            _single_draft_rows(batch, tail_tokens),
        )
        self.assertEqual(kv_batch.extend_lens, [4, 2, 8])
        self.assertEqual(tail_batch.extend_lens, [1, 4, 1])
        self.assertEqual(tail_batch.prefix_lens, [4, 8, 12])
        self.assertEqual(kv_batch.seq_lens.tolist(), [4, 8, 12])
        self.assertEqual(kv_batch.seq_lens_cpu.tolist(), [4, 8, 12])
        self.assertEqual(kv_batch.seq_lens_sum, 24)
        # Embeddings rotate like the ids; each request's last row is embedded
        # from its tail token by the draft model, so it points at itself.
        self.assertEqual(tail_rows.tolist(), [4, 7, 8, 9, 10, 19])
        self.assertEqual(tail_input_rows.tolist(), [4, 8, 9, 10, 10, 19])

    def test_qsa_long_prompt_keeps_its_kv_only_prefix_beside_a_short_one(self):
        """At ratio 4 a 4,097-token prompt batched with an 8-token prompt splits:
        the long one runs 4,096 KV-only rows, the short one a 4-token tail."""
        batch = _prefill_batch([0, 0], [4097, 8])
        tail_lens = prefill_draft_extend_tail_lens(batch, qsa_compress_ratio=4)
        self.assertEqual(tail_lens, [1, 4])
        self.assertTrue(_should_split(batch, tail_lens=tail_lens))
        kv_batch, tail_batch, *_ = split_prefill_draft_extend(
            batch, tail_tokens=torch.tensor([1, 2]), tail_lens=tail_lens
        )
        self.assertEqual(kv_batch.extend_lens, [4096, 4])
        self.assertEqual(tail_batch.extend_lens, [1, 4])
        self.assertEqual(tail_batch.prefix_lens, [4096, 4])

    def test_tail_without_kv_only_rows_keeps_the_single_draft_extend(self):
        """A request whose whole extend is its tail would leave the KV-only batch an
        empty extend, so the batch stays whole."""
        batch = _prefill_batch([0, 0], [8200, 3])
        self.assertFalse(
            _should_split(
                batch,
                tail_lens=prefill_draft_extend_tail_lens(batch, qsa_compress_ratio=4),
            )
        )
        self.assertTrue(
            _should_split(
                batch,
                tail_lens=prefill_draft_extend_tail_lens(batch, qsa_compress_ratio=1),
            )
        )

    def test_each_pass_syncs_its_own_token_count(self):
        """With MLP sync, a pass that kept the prefill's token count would be
        padded to every prefill row and compute them all."""
        batch = _prefill_batch([0, 6], [5, 9], mlp_sync=True)
        kv_batch, last_batch, *_ = split_prefill_draft_extend(
            batch, tail_tokens=torch.tensor([7, 8])
        )
        for sub_batch, num_tokens in ((kv_batch, 12), (last_batch, 2)):
            for counts in (
                sub_batch.global_num_tokens,
                sub_batch.draft_global_num_tokens,
            ):
                self.assertEqual(counts, [num_tokens])
            for counts in (
                sub_batch.global_num_tokens_for_logprob,
                sub_batch.draft_global_num_tokens_for_logprob,
            ):
                self.assertEqual(counts, [2])
        self.assertEqual(batch.global_num_tokens, [14])

    def test_one_token_extend_keeps_the_single_draft_extend(self):
        """The KV-only pass has no rows for a request extending by one token, and
        the KV pool planner rejects an empty extend, so such a batch stays whole."""
        self.assertTrue(_should_split(_prefill_batch([0, 4], [_LONG, 2])))
        self.assertFalse(_should_split(_prefill_batch([0, 4], [_LONG, 1])))

    def test_multimodal_batch_needs_the_target_embeddings(self):
        """The KV-only pass embeds token ids, so a multimodal batch splits only
        when the target passes its embeddings along."""
        batch = _prefill_batch([0], [_LONG], multimodal=True)
        self.assertFalse(_should_split(batch))
        self.assertTrue(_should_split(batch, mm_input_embeds=torch.zeros(_LONG, 2)))

    def test_dsa_draft_keeps_the_fp8_flashmla_prefill_exclusion(self):
        """An FP8 DSA prefill on these backends reads fresh KV while the last-token
        pass reads the cache, so such a DSA draft never splits."""
        from types import MethodType
        from unittest.mock import patch

        from sglang.srt.models import deepseek_nextn

        mixin = deepseek_nextn.DeepseekMLAForwardMixin
        attn = SimpleNamespace(use_dsa=True, rotary_emb=None)
        attn.run_mla_indexer = MethodType(mixin.run_mla_indexer, attn)
        attn.prepare_mla_qkv = MethodType(mixin.prepare_mla_qkv, attn)
        model = deepseek_nextn.DeepseekV3ForCausalLMNextN.__new__(
            deepseek_nextn.DeepseekV3ForCausalLMNextN
        )
        model.model = SimpleNamespace(decoder=SimpleNamespace(self_attn=attn))
        exec_cfg = SimpleNamespace(
            kernel=SimpleNamespace(
                dsa_prefill_backend="flashmla_auto", dsa_decode_backend="flashmla_auto"
            )
        )
        with patch.object(deepseek_nextn, "get_exec", return_value=exec_cfg):
            self.assertTrue(
                model.supports_forward_kv_only(kv_cache_dtype=torch.bfloat16)
            )
            self.assertFalse(
                model.supports_forward_kv_only(kv_cache_dtype=torch.float8_e4m3fn)
            )


if __name__ == "__main__":
    unittest.main()
