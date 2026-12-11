"""CPU-only unit tests for LogitsLayout, VocabSlice, and LogitsProcessorOutput."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.logits_layout import LogitsLayout, VocabSlice
from sglang.srt.layers.logits_processor import (
    LogitsMetadata,
    LogitsProcessor,
    LogitsProcessorOutput,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _FakeGroup:
    def __init__(self, peers: list[torch.Tensor], rank_in_group: int = 0):
        self.world_size = len(peers)
        self.rank_in_group = rank_in_group
        self._peers = peers

    def all_gather_into_tensor(self, out: torch.Tensor, local: torch.Tensor) -> None:
        stacked = torch.stack(self._peers, dim=0)
        out.copy_(stacked.reshape_as(out))


class TestLogitsLayout(CustomTestCase):
    def test_vocab_layout_to_full_with_softcap_and_valid_vocab_masking(self):
        torch.manual_seed(0)
        raw_full = torch.randn(3, 12, dtype=torch.bfloat16)
        shard0, shard1 = raw_full[:, :6], raw_full[:, 6:]
        vocab = VocabSlice(start=0, valid=6, vocab_size=10)
        layout = LogitsLayout(kind="vocab", group="tp", vocab=vocab, softcap=20.0)
        got = layout.to_full(shard0, group=_FakeGroup([shard0, shard1]))
        want = 20.0 * torch.tanh(raw_full[:, :10].float() / 20.0)
        self.assertEqual(got.dtype, torch.float32)
        torch.testing.assert_close(got, want)

        # valid_vocab_size masks padded columns to -inf on to_full.
        masked_layout = LogitsLayout(
            kind="vocab",
            group="tp",
            vocab=VocabSlice(start=0, valid=6, vocab_size=12),
            valid_vocab_size=9,
        )
        got_masked = masked_layout.to_full(shard0, group=_FakeGroup([shard0, shard1]))
        self.assertEqual(got_masked.shape, (3, 12))
        self.assertTrue(torch.isneginf(got_masked[:, 9:]).all().item())
        self.assertTrue(torch.equal(got_masked[:, :9], raw_full[:, :9].float()))

        # raw_num_tokens slices materialized output.
        got_trimmed = masked_layout.to_full(
            shard0, raw_num_tokens=2, group=_FakeGroup([shard0, shard1])
        )
        self.assertEqual(got_trimmed.shape, (2, 12))
        self.assertTrue(torch.equal(got_trimmed, got_masked[:2]))

    def test_logits_processor_output_trim_and_materialize(self):
        torch.manual_seed(1)
        raw_full = torch.randn(6, 16, dtype=torch.bfloat16)
        shard0, shard1 = raw_full[:, :8], raw_full[:, 8:]
        vocab = VocabSlice(start=0, valid=8, vocab_size=14)
        layout = LogitsLayout(kind="vocab", group="tp", vocab=vocab)
        out = LogitsProcessorOutput(
            next_token_logits=shard0,
            next_token_logits_layout=layout,
        )
        self.assertEqual(out.trim_next_token_logits(4).shape, (4, 8))
        out.next_token_logits = out.trim_next_token_logits(4)

        with mock.patch.object(
            LogitsLayout,
            "process_group",
            return_value=_FakeGroup([shard0[:4], shard1[:4]]),
        ):
            full = out.gather_vocab_shard()
        self.assertIsNone(out.next_token_logits_layout)
        self.assertEqual(full.shape, (4, 14))
        self.assertTrue(torch.equal(full, raw_full[:4, :14].float()))

    def test_forward_attaches_deferred_vocab_layout_and_respects_patched_get_logits(
        self,
    ):
        with published_topology():
            lp = LogitsProcessor(SimpleNamespace(vocab_size=16))
            lp.defer_verify_gather = True
            lp.valid_vocab_size = 14
            shard = torch.ones((2, 8), dtype=torch.bfloat16)
            verify_meta = LogitsMetadata(forward_mode=ForwardMode.TARGET_VERIFY)
            fake_tp = SimpleNamespace(rank_in_group=1, world_size=2)
            with (
                mock.patch.object(lp, "_get_logits", return_value=shard) as m,
                mock.patch(
                    "sglang.srt.layers.logits_processor.get_parallel",
                    return_value=SimpleNamespace(tp_group=fake_tp),
                ),
            ):
                out = lp(
                    torch.zeros(2, dtype=torch.long),
                    torch.zeros((2, 3), dtype=torch.bfloat16),
                    None,
                    verify_meta,
                )
            m.assert_called_once()
            self.assertIs(out.next_token_logits, shard)
            self.assertEqual(
                out.next_token_logits_layout,
                LogitsLayout(
                    kind="vocab",
                    group="tp",
                    vocab=VocabSlice(start=8, valid=6, vocab_size=16),
                    softcap=None,
                    valid_vocab_size=14,
                ),
            )

            # Plain decode / full logits leaves layout as None.
            full = torch.ones((2, 16), dtype=torch.float32)
            decode_meta = LogitsMetadata(forward_mode=ForwardMode.DECODE)
            with mock.patch.object(lp, "_get_logits", return_value=full) as m2:
                out_full = lp(
                    torch.zeros(2, dtype=torch.long),
                    torch.zeros((2, 3), dtype=torch.float32),
                    None,
                    decode_meta,
                )
            m2.assert_called_once()
            self.assertIs(out_full.next_token_logits, full)
            self.assertIsNone(out_full.next_token_logits_layout)

    def test_deferred_gather_and_local_argmax_respect_valid_vocab_size(self):
        with published_topology():
            lp = LogitsProcessor(SimpleNamespace(vocab_size=16))
            lp.valid_vocab_size = 13

            # Plain finish_deferred_gather masks padded columns [13:16].
            lp.final_logit_softcapping = None
            lp._logits_gatherer = lambda x: torch.ones((2, 16), dtype=torch.bfloat16)
            got_plain = lp.finish_deferred_gather(
                torch.ones((2, 8), dtype=torch.bfloat16)
            )
            self.assertEqual(got_plain.dtype, torch.float32)
            self.assertTrue(torch.isfinite(got_plain[:, :13]).all().item())
            self.assertTrue(torch.isneginf(got_plain[:, 13:]).all().item())

            # Softcap-fused finish_deferred_gather also masks [13:16].
            lp.final_logit_softcapping = 20.0
            fake_tp = _FakeGroup(
                [torch.ones((2, 8)), torch.ones((2, 8))], rank_in_group=1
            )
            with (
                mock.patch(
                    "sglang.srt.layers.logits_processor.get_parallel",
                    return_value=SimpleNamespace(tp_group=fake_tp),
                ),
                mock.patch(
                    "sglang.srt.layers.logits_processor.gathered_softcap_logits",
                    side_effect=lambda g, sc, out: out.fill_(1.5),
                ),
            ):
                got_sc = lp.finish_deferred_gather(torch.ones((2, 8)))
            self.assertTrue(torch.equal(got_sc[:, :13], torch.full((2, 13), 1.5)))
            self.assertTrue(torch.isneginf(got_sc[:, 13:]).all().item())

            # deferred_local_argmax bounds valid_width by valid_vocab_size (13 - 8 = 5).
            seen = {}

            def fake_argmax(logits, softcap, valid_width, col_offset):
                seen["valid_width"] = valid_width
                seen["col_offset"] = col_offset
                return torch.zeros((logits.shape[0], 2), dtype=torch.float32)

            with (
                mock.patch(
                    "sglang.srt.layers.logits_processor.get_parallel",
                    return_value=SimpleNamespace(tp_group=fake_tp),
                ),
                mock.patch(
                    "sglang.srt.layers.logits_processor.softcap_row_argmax",
                    side_effect=fake_argmax,
                ),
            ):
                lp.deferred_local_argmax(torch.ones((2, 8)))
            self.assertEqual(seen, {"valid_width": 5, "col_offset": 8})

    def test_to_full_edge_cases_and_sparse_verify_valid_vocab_guard(self):
        from sglang.srt.distributed.device_communicators.vocab_exchange import (
            gather_full_logits,
        )
        from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
        from sglang.srt.speculative.dflash_sparse_verify import DFlashSparseVerify

        # Already-full logits with stale vocab layout do not double-gather or re-softcap.
        already_full = torch.full((2, 10), 2.5, dtype=torch.float32)
        stale_layout = LogitsLayout(
            kind="vocab",
            group="tp",
            vocab=VocabSlice(start=0, valid=5, vocab_size=10),
            softcap=20.0,
            valid_vocab_size=8,
        )
        got = stale_layout.to_full(
            already_full,
            group=SimpleNamespace(
                all_gather_into_tensor=mock.Mock(
                    side_effect=AssertionError("must not re-gather full logits")
                )
            ),
        )
        self.assertTrue(torch.equal(got[:, :8], torch.full((2, 8), 2.5)))
        self.assertTrue(torch.isneginf(got[:, 8:]).all().item())
        # Original buffer was not mutated in place.
        self.assertTrue(torch.equal(already_full, torch.full((2, 10), 2.5)))

        # softcap=0.0 is treated as disabled in gather_full_logits (no div-by-zero NaN).
        s0, s1 = torch.ones((2, 5)), torch.full((2, 5), 2.0)
        gathered = gather_full_logits(
            s0,
            VocabSlice(start=0, valid=5, vocab_size=10),
            _FakeGroup([s0, s1]),
            softcap=0.0,
        )
        self.assertTrue(torch.isfinite(gathered).all().item())
        self.assertTrue(torch.equal(gathered, torch.cat([s0, s1], dim=1)))

        # distinct_batches=True fails loudly on to_full instead of invalid all-gather.
        vp_layout = LogitsLayout(
            kind="vocab",
            group="lm_head_vp",
            distinct_batches=True,
            vocab=VocabSlice(start=0, valid=5, vocab_size=10),
        )
        with self.assertRaises(NotImplementedError):
            vp_layout.to_full(s0, group=_FakeGroup([s0, s1]))

        # DFlashSparseVerify rejects padded valid_vocab_size < vocab_size.
        fake_lm_head = object.__new__(VocabParallelEmbedding)
        fake_lm_head.num_embeddings_per_partition = 8
        fake_lp = SimpleNamespace(
            vocab_size=16, valid_vocab_size=14, final_logit_softcapping=20.0
        )
        with mock.patch(
            "sglang.srt.speculative.dflash_sparse_verify.is_cuda", return_value=True
        ):
            self.assertIsNone(
                DFlashSparseVerify.create(
                    logits_processor=fake_lp,
                    tp_size=2,
                    has_selector=True,
                    block_verification=False,
                    lm_head=fake_lm_head,
                )
            )


if __name__ == "__main__":
    unittest.main()
