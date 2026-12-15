import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.attention.dsa.litetopk_prefill.fp8_indexer import (
    FP8_INDEXER_CAP,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa import dsa_indexer
from sglang.srt.layers.attention.dsa.dsa_fp4_indexer import Fp4Indexer
from sglang.srt.layers.attention.dsa.dsa_indexer import (
    FLASHINDEXER_TOPK_HEADS,
    Indexer,
    SampledPrefillTopk,
)
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.layers.attention.dsa.halops_prefill_topk import _estimate_ragged_work
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

LITE_TOPK, HALOPS = SampledPrefillTopk.LITE_TOPK, SampledPrefillTopk.HALOPS


def _indexer(cls=Indexer, n_heads=64, gated=False):
    indexer = object.__new__(cls)
    indexer.n_heads, indexer.head_dim, indexer.index_topk = n_heads, 128, 2048
    indexer.num_init_tokens = indexer.num_local_tokens = 0
    indexer.linear_gate = object() if gated else None
    indexer.sm_count = 148
    return indexer


def _halops_config(qkv_dtype, num_heads):
    return dict(
        qkv_dtype=qkv_dtype, num_heads=num_heads, head_dim=128, topk=2048, num_sms=148
    )


class TestChooseSampledPrefillTopk(CustomTestCase):
    def test_choice_per_layer(self):
        flash = _halops_config("fp8", FLASHINDEXER_TOPK_HEADS)
        fp4 = _halops_config("mxfp4", 64)
        # (layer, env on, HALOps serves the config, choice, config HALOps was asked)
        cases = (
            (_indexer(), False, True, None, None),
            (_indexer(gated=True), False, True, None, None),
            (_indexer(Fp4Indexer), False, True, None, None),
            (_indexer(n_heads=32), True, True, LITE_TOPK, None),
            (_indexer(n_heads=64), True, True, LITE_TOPK, None),
            (_indexer(gated=True), True, True, HALOPS, flash),
            (_indexer(Fp4Indexer), True, True, HALOPS, fp4),
            (_indexer(gated=True), True, False, None, flash),
        )
        for indexer, env_on, halops_serves, expected, asked in cases:
            halops = mock.Mock(return_value=halops_serves)
            with (
                self.subTest(layer=type(indexer).__name__, env_on=env_on),
                mock.patch.multiple(
                    dsa_indexer,
                    _is_cuda=True,
                    is_fp8_indexer_supported=lambda: True,
                    warmup_halops_prefill_topk=halops,
                ),
                envs.SGLANG_OPT_USE_PREFILL_LITE_TOPK.override(env_on),
                envs.SGLANG_DSA_FUSE_TOPK.override(True),
            ):
                self.assertIs(indexer._choose_sampled_prefill_topk(), expected)
                if asked is None:
                    halops.assert_not_called()
                else:
                    self.assertEqual(halops.call_args.kwargs, asked)


class TestLiteTopkContextCutoff(CustomTestCase):
    def test_32_head_indexers_need_twice_the_keys(self):
        """Lite top-k only pays off past the measured crossover: 8 x topk keys with 64
        index heads, 16 x with 32 (half the dense logits work; ML4 at 16k keys is slower)."""
        for n_heads, max_seq_len, want in (
            (64, 16384, True),
            (64, 16383, False),
            (32, 16384, False),
            (32, 32768, True),
        ):
            indexer = _indexer(n_heads=n_heads)
            indexer.sampled_prefill_topk = LITE_TOPK
            got = indexer._sampled_prefill_topk_pays_off(
                None,
                None,
                num_heads=n_heads,
                max_seq_len=max_seq_len,
                num_rows=512,
                row_lo=0,
                row_hi=512,
                num_kv_rows=max_seq_len,
            )
            self.assertEqual(got, want, (n_heads, max_seq_len))


class TestLiteTopkRowChunks(CustomTestCase):
    def test_candidate_slabs_fit_the_logits_budget(self):
        """Each lite top-k launch keeps its candidate slabs within the MQA-logits budget,
        and the launches cover every query row once, with operands from the same rows."""
        row_bytes = FP8_INDEXER_CAP * (4 + 4)  # fp32 score + int32 index
        num_kv = 64
        kv = (torch.zeros(num_kv, 128), torch.zeros(num_kv))
        for num_rows, budget_rows, launches in (
            (1000, 300, 4),
            (1000, 2000, 1),
            (0, 1, 0),
        ):
            indexer = _indexer()
            indexer.sampled_prefill_topk = LITE_TOPK
            indexer._get_mqa_logits_budget_bytes = lambda _: budget_rows * row_bytes
            row_ids = torch.arange(num_rows, dtype=torch.int32)
            q = row_ids.view(-1, 1, 1).expand(num_rows, 64, 128)
            weights = row_ids.view(-1, 1).expand(num_rows, 64)
            metadata = SimpleNamespace(
                attn_metadata=SimpleNamespace(topk_indices_offset=row_ids + 5),
                topk_transform_method=TopkTransformMethod.RAGGED,
            )
            out = torch.full((num_rows, 2048), -1, dtype=torch.int32)
            seen = []

            def fake_topk(
                q, weights, kv_fp8, kv_scale, ks, ke, topk, *, out_offsets, out
            ):
                seen.append(ks.shape[0])
                for t in (q[:, 0, 0], weights[:, 0], ke - num_kv, out_offsets - 5):
                    self.assertTrue(torch.equal(t, ks))
                out[:, 0] = ks

            with (
                self.subTest(num_rows=num_rows, budget_rows=budget_rows),
                mock.patch.object(dsa_indexer, "fp8_indexer_topk", fake_topk),
            ):
                indexer._run_sampled_prefill_topk(
                    q, weights, kv, row_ids, row_ids + num_kv, metadata, out, row_lo=0
                )
                self.assertEqual(len(seen), launches)
                self.assertTrue(all(rows <= budget_rows for rows in seen))
                self.assertTrue(torch.equal(out[:, 0], row_ids))


def _rank_rows(seq_lens, extend_lens, *, cp_size, cp_rank):
    """(visible keys, seq_len, request) of each row this rank holds, in order."""
    rows, q_offset = [], 0
    for request, (seq_len, extend_len) in enumerate(zip(seq_lens, extend_lens)):
        for i in range(extend_len):
            if (q_offset + i) % cp_size == cp_rank:
                rows.append((seq_len - extend_len + 1 + i, seq_len, request))
        q_offset += extend_len
    return rows


class TestEstimateRaggedWork(CustomTestCase):
    def test_closed_form_matches_row_by_row_count(self):
        """Prefill CP deals rows round-robin and ShardQ scores a slice of them; the estimate counts only those."""
        seq_lens, extend_lens = [9000, 40, 3000, 7], [5000, 40, 1, 7]
        for cp_size in (1, 2, 3):
            for cp_rank in range(cp_size):
                rows = _rank_rows(
                    seq_lens, extend_lens, cp_size=cp_size, cp_rank=cp_rank
                )
                n = len(rows)
                for row_lo, row_hi in (
                    (0, n),
                    (0, n // 3),
                    (n // 3, n - 20),
                    (n - 1, n),
                    (7, 7),
                ):
                    scored = rows[row_lo:row_hi]
                    with self.subTest(cp=(cp_size, cp_rank), rows=(row_lo, row_hi)):
                        self.assertEqual(
                            _estimate_ragged_work(
                                torch.tensor(seq_lens),
                                extend_lens,
                                n,
                                cp_size=cp_size,
                                cp_rank=cp_rank,
                                row_lo=row_lo,
                                row_hi=row_hi,
                            ),
                            (
                                sum(keys for keys, _, _ in scored),
                                sum(seq_len for _, seq_len, _ in scored),
                                len({request for _, _, request in scored}),
                            ),
                        )


if __name__ == "__main__":
    unittest.main()
