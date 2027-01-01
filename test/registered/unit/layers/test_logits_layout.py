import itertools
import unittest
from types import SimpleNamespace
from unittest import mock

import msgspec
import torch

from sglang.srt.layers.logits_layout import LogitsLayout, VocabSlice
from sglang.srt.layers.logits_processor import (
    LogitsMetadata,
    LogitsProcessor,
    LogitsProcessorOutput,
)
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils import capture_mode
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

        got_trimmed = masked_layout.to_full(
            shard0, raw_num_tokens=2, group=_FakeGroup([shard0, shard1])
        )
        self.assertEqual(got_trimmed.shape, (2, 12))
        self.assertTrue(torch.equal(got_trimmed, got_masked[:2]))

    def test_logits_processor_output_materialize(self):
        torch.manual_seed(1)
        raw_full = torch.randn(6, 16, dtype=torch.bfloat16)
        shard0, shard1 = raw_full[:, :8], raw_full[:, 8:]
        vocab = VocabSlice(start=0, valid=8, vocab_size=14)
        layout = LogitsLayout(kind="vocab", group="tp", vocab=vocab)
        out = LogitsProcessorOutput(
            next_token_logits=shard0[:4],
            next_token_logits_layout=layout,
        )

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

            lp.final_logit_softcapping = None
            lp._logits_gatherer = lambda x: torch.ones((2, 16), dtype=torch.bfloat16)
            got_plain = lp.finish_deferred_gather(
                torch.ones((2, 8), dtype=torch.bfloat16)
            )
            self.assertEqual(got_plain.dtype, torch.float32)
            self.assertTrue(torch.isfinite(got_plain[:, :13]).all().item())
            self.assertTrue(torch.isneginf(got_plain[:, 13:]).all().item())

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

            seen = {}

            def fake_argmax(
                logits, softcap, valid_width, col_offset, *, split_rows=False
            ):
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

    def test_to_full_edge_cases_and_binding_deferred_gather(self):
        from sglang.srt.distributed.device_communicators.vocab_exchange import (
            gather_full_logits,
        )
        from sglang.srt.kernel_plugins.nvidia.kimi_k31_dflash_binding import (
            DFlashBinding,
        )

        full_buf = torch.full((2, 10), 2.5, dtype=torch.float32)
        full_layout = LogitsLayout(kind="full", valid_vocab_size=8)
        masked = full_layout.to_full(full_buf)
        self.assertTrue(torch.equal(masked[:, :8], torch.full((2, 8), 2.5)))
        self.assertTrue(torch.isneginf(masked[:, 8:]).all().item())
        self.assertTrue(torch.equal(full_buf, torch.full((2, 10), 2.5)))

        with published_topology():
            lp = LogitsProcessor(SimpleNamespace(vocab_size=10))
            lp.valid_vocab_size = 8
            lp._logits_gatherer = lambda x: torch.full(
                (2, 10), 2.5, dtype=torch.bfloat16
            )
            shard_out = LogitsProcessorOutput(
                next_token_logits=torch.ones((2, 5), dtype=torch.bfloat16),
                next_token_logits_layout=LogitsLayout(
                    kind="vocab",
                    group="tp",
                    vocab=VocabSlice(start=0, valid=5, vocab_size=10),
                    valid_vocab_size=8,
                ),
            )
            binding = DFlashBinding(
                SimpleNamespace(_target_logits_processor=lp), frozenset()
            )
            got = binding.finish_deferred_gather(shard_out)
            self.assertIs(got, shard_out.next_token_logits)
            self.assertIsNone(shard_out.next_token_logits_layout)
            self.assertTrue(torch.equal(got[:, :8], torch.full((2, 8), 2.5)))
            self.assertTrue(torch.isneginf(got[:, 8:]).all().item())

            self.assertIs(binding.finish_deferred_gather(shard_out), got)

        s0, s1 = torch.ones((2, 5)), torch.full((2, 5), 2.0)
        gathered = gather_full_logits(
            s0,
            VocabSlice(start=0, valid=5, vocab_size=10),
            _FakeGroup([s0, s1]),
            softcap=0.0,
        )
        self.assertTrue(torch.isfinite(gathered).all().item())
        self.assertTrue(torch.equal(gathered, torch.cat([s0, s1], dim=1)))

    def test_position_scores_exchange_only_labels_and_normalizers(self):
        """Each position uses all valid logits, even on a rank with no labels."""
        vocab, width = 47, 16
        labels = [41, 0, 41]
        logits = torch.randn(6, 3 * width, generator=torch.Generator().manual_seed(42))
        logits[:, vocab:] = 1e9  # padding must not win the maximum
        logits[1, :vocab] = 1e8  # adding the normalizer to the max would lose it
        logits[4, width] = 24  # no label is on the rank with the largest logit
        positions = [torch.tensor([0, 1]), torch.tensor([1])]
        expected = logits[[0, 1, 4], :vocab].double().log_softmax(-1)[:, labels]

        packets = []

        def gather(packet, dim):
            self.assertLessEqual(packet.numel(), 3 * (len(labels) + 2))
            packets.append(packet)
            # Only the last invocation has seen every peer's contribution.
            return torch.cat(packets + [packet] * (3 - len(packets)), dim=dim)

        group = SimpleNamespace(world_size=3, all_gather=gather)
        with published_topology():
            processor = LogitsProcessor(SimpleNamespace(vocab_size=vocab))
            processor.do_tensor_parallel_all_gather = True
            processor.input_logprob_processor.enable_fast_input_logprobs = True
            head = mock.Mock(spec=VocabParallelEmbedding)
            head.tp_group = group
            head.num_embeddings_per_partition = width
            head.org_vocab_size = head.num_embeddings = vocab
            meta = LogitsMetadata(
                forward_mode=ForwardMode.EXTEND,
                extend_seq_lens_cpu=[3, 3],
                extend_token_ids_logprob=True,
                token_ids_logprobs=[labels, labels],
            )
            with (
                mock.patch(
                    "sglang.srt.layers.logits_processor.get_parallel",
                    return_value=SimpleNamespace(tp_group=group),
                ),
                mock.patch.object(
                    processor,
                    "_get_logits",
                    side_effect=AssertionError("full vocab gather"),
                ) as full_logits,
            ):
                for rank, shard in enumerate(logits.split(width, dim=1)):
                    head.shard_indices = VocabParallelEmbedding._get_indices(
                        3 * width, 3 * width, vocab, vocab, rank, 3
                    )
                    head.weight = shard.T.contiguous()
                    out = processor.compute_logprobs_at_positions(
                        torch.arange(6), torch.eye(6), head, meta, positions
                    )

                # A shared label list would score the wrong tokens for request two.
                meta.token_ids_logprobs = [labels, [0, 41]]
                full_logits.side_effect = None
                full_logits.return_value = logits[[0, 1, 4], :vocab]
                mixed = processor.compute_logprobs_for_multi_item_scoring(
                    torch.arange(6),
                    torch.eye(6),
                    head,
                    meta,
                    [p + 1 for p in positions],
                )
                torch.testing.assert_close(
                    mixed.input_token_ids_logprobs_val[1], expected[2:, [1, 2]].float()
                )
        self.assertEqual(len(packets), 3)
        self.assertEqual(out.input_token_ids_logprobs_idx, [[labels, labels], [labels]])
        self.assertEqual(meta.extend_logprob_pruned_lens_cpu, [2, 1])
        scores = torch.cat(out.input_token_ids_logprobs_val)
        torch.testing.assert_close(scores, expected.float(), rtol=1e-5, atol=1e-5)

    def test_sharded_position_scores_keep_chunk_boundaries_and_empty_requests(self):
        labels = [0, 41, 0]
        anchors = [[0, 2, 3, 7], [], [1], [2, 2, 5]]
        hidden = torch.randn(32, 47, generator=torch.Generator().manual_seed(12))
        group = SimpleNamespace(world_size=3)
        with published_topology():
            processor = LogitsProcessor(SimpleNamespace(vocab_size=47))
            processor.do_tensor_parallel_all_gather = True
            processor.input_logprob_processor.enable_fast_input_logprobs = True
            processor.input_logprob_processor.enable_logprobs_chunk = True
            processor.input_logprob_processor.logprobs_chunk_size = 3
            head = mock.Mock(spec=VocabParallelEmbedding)
            head.tp_group = group
            head.num_embeddings_per_partition = 16
            head.org_vocab_size = head.num_embeddings = 47
            meta = LogitsMetadata(
                forward_mode=ForwardMode.EXTEND,
                extend_seq_lens_cpu=[8] * 4,
                extend_token_ids_logprob=True,
                token_ids_logprobs=[labels] * 4,
            )
            with (
                mock.patch(
                    "sglang.srt.layers.logits_processor.get_parallel",
                    return_value=SimpleNamespace(tp_group=group),
                ),
                mock.patch.object(
                    processor,
                    "_get_logits",
                    side_effect=AssertionError("full vocab gather"),
                ),
                mock.patch.object(
                    processor,
                    "_get_sharded_scores",
                    side_effect=lambda states, *_: states.log_softmax(-1)[:, labels],
                ) as score,
            ):
                output = processor.compute_logprobs_at_positions(
                    None,
                    hidden,
                    head,
                    meta,
                    [torch.tensor(a, dtype=torch.long) for a in anchors],
                )
            self.assertEqual([len(c.args[0]) for c in score.call_args_list], [3, 3, 2])
            self.assertEqual(output.input_token_logprobs.shape, (8,))
            for i, positions in enumerate(anchors):
                self.assertEqual(
                    output.input_token_ids_logprobs_idx[i], [labels] * len(positions)
                )
                if positions:
                    expected = hidden[i * 8 :][positions].log_softmax(-1)[:, labels]
                    torch.testing.assert_close(
                        output.input_token_ids_logprobs_val[i], expected
                    )
                else:
                    self.assertEqual(output.input_token_ids_logprobs_val[i], [])


class TestDraftVocabLayout(CustomTestCase):
    def test_slices_follow_the_stock_gather_columns(self):
        # 8 columns per rank: a short last shard, a valid_vocab_size cutting it
        # further, and a rank past the vocabulary.
        for rank, vocab, limit, start, valid in (
            (0, 30, None, 0, 8),
            (3, 30, None, 24, 6),
            (3, 30, 27, 24, 3),
            (3, 20, None, 24, 0),
        ):
            with self.subTest(rank=rank, vocab=vocab, limit=limit):
                with published_topology():
                    lp = LogitsProcessor(SimpleNamespace(vocab_size=vocab))
                lp.valid_vocab_size = limit
                lp.do_tensor_parallel_all_gather_dp_attn = True
                with published_topology(tp_size=4, ranks=dict(world_rank=rank)):
                    head = VocabParallelEmbedding(vocab, 2, padding_size=32)
                    layout = lp.draft_vocab_layout(head)
                self.assertEqual(
                    layout.vocab, VocabSlice(start=start, valid=valid, vocab_size=vocab)
                )

    def test_only_captured_draft_forwards_keep_logits_on_the_shard(self):
        drafts = (ForwardMode.DECODE, ForwardMode.DRAFT_EXTEND_V2)
        layout = LogitsLayout(
            kind="vocab", group="tp", vocab=VocabSlice(start=0, valid=8, vocab_size=16)
        )
        full = torch.full((2, 16), 3.0)
        with published_topology():
            lp = LogitsProcessor(SimpleNamespace(vocab_size=16), logit_scale=2.0)
            lp.do_tensor_parallel_all_gather = lp.use_attn_tp_group = True
            lp._draft_vocab_layout = layout
            for mode, captured in itertools.product(
                (*drafts, ForwardMode.TARGET_VERIFY), (False, True)
            ):
                on_shard = captured and mode in drafts
                with (
                    self.subTest(mode=mode.name, captured=captured),
                    mock.patch.object(
                        capture_mode, "get_is_capture_mode", return_value=captured
                    ),
                    mock.patch.multiple(
                        lp,
                        _gather_dp_attn_hidden_states=lambda h, m: (h, h),
                        _compute_lm_head=lambda *a, **k: torch.ones((2, 8)),
                        _can_gather_softcap_fused=lambda *a: False,
                        _gather_attn_tp_logits=lambda *a, **k: full,
                    ),
                ):
                    out = lp(
                        torch.zeros(2, dtype=torch.long),
                        torch.zeros((2, 3)),
                        None,
                        LogitsMetadata(forward_mode=mode),
                    )
                    # The shard comes back scaled and names this rank's two rows.
                    torch.testing.assert_close(
                        out.next_token_logits,
                        torch.full((2, 8), 2.0) if on_shard else full,
                    )
                    self.assertEqual(
                        out.next_token_logits_layout,
                        msgspec.structs.replace(layout, local_rows=2)
                        if on_shard
                        else None,
                    )


if __name__ == "__main__":
    unittest.main()
