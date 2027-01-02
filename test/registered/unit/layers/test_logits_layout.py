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

    def test_gather_attn_tp_logits_uses_padded_shard_width(self):
        # Covers padded divisible vocab (with non-contiguous input), vocab sizes
        # indivisible by attn_tp_size=2 and 3, zero-row batches, softcap, and the
        # 3D _casts_gathered_shards path.
        cases = [
            (30, 2, 32, 4, torch.bfloat16, None, False, True),
            (29, 2, 32, 4, torch.bfloat16, None, False, False),
            (31, 3, 16, 4, torch.bfloat16, None, False, False),
            (30, 2, 32, 0, torch.bfloat16, None, False, False),
            (30, 2, 32, 4, torch.bfloat16, 30.0, False, False),
            (31, 3, 16, 4, torch.bfloat16, None, True, False),
            (31, 3, 16, 0, torch.bfloat16, None, True, False),
        ]
        for (
            vocab_size,
            attn_tp_size,
            shard_width,
            rows,
            dtype,
            softcap,
            cast_3d,
            strided,
        ) in cases:
            with self.subTest(
                vocab_size=vocab_size,
                attn_tp_size=attn_tp_size,
                rows=rows,
                softcap=softcap,
                cast_3d=cast_3d,
                strided=strided,
            ):
                gathered_width = attn_tp_size * shard_width
                gen = torch.Generator().manual_seed(vocab_size * 17 + attn_tp_size)
                full_padded = torch.randn(
                    (rows, gathered_width), generator=gen, dtype=dtype
                )
                if gathered_width > vocab_size and rows > 0:
                    full_padded[:, vocab_size:] = 1e4
                shards = [
                    full_padded[:, r * shard_width : (r + 1) * shard_width].contiguous()
                    for r in range(attn_tp_size)
                ]
                local_input = shards[0]
                if strided:
                    wide = torch.empty((rows, shard_width * 2), dtype=dtype)
                    wide[:, ::2] = shards[0]
                    wide[:, 1::2] = -999.0
                    local_input = wide[:, ::2]
                    self.assertFalse(local_input.is_contiguous())

                fake_group = _FakeGroup(shards)

                def fake_all_gather(out: torch.Tensor, local: torch.Tensor):
                    self.assertEqual(
                        tuple(out.shape), (attn_tp_size * rows, shard_width)
                    )
                    self.assertTrue(local.is_contiguous())
                    self.assertEqual(tuple(local.shape), (rows, shard_width))
                    fake_group.all_gather_into_tensor(out, local)

                with published_topology():
                    cfg = SimpleNamespace(
                        vocab_size=vocab_size, final_logit_softcapping=softcap
                    )
                    lp = LogitsProcessor(cfg)
                    lp.use_attn_tp_group = True
                    lp.attn_tp_size = attn_tp_size
                    lp.do_tensor_parallel_all_gather = True
                    lp.do_tensor_parallel_all_gather_dp_attn = False

                    meta = LogitsMetadata(forward_mode=ForwardMode.DECODE)
                    with (
                        mock.patch(
                            "sglang.srt.layers.logits_processor.attn_tp_all_gather_into_tensor",
                            side_effect=fake_all_gather,
                        ),
                        mock.patch.object(
                            lp, "_casts_gathered_shards", return_value=cast_3d
                        ),
                        mock.patch(
                            "sglang.srt.layers.logits_processor.fused_softcap",
                            side_effect=lambda x, sc: x.div_(sc).tanh_().mul_(sc),
                        ),
                    ):
                        gathered = lp._gather_attn_tp_logits(local_input)
                        finished = lp._finish_logits(
                            gathered, meta, use_logits_buffer=False
                        )

                expected = full_padded[:, :vocab_size].float()
                if softcap is not None:
                    expected = softcap * torch.tanh(expected / softcap)
                self.assertEqual(tuple(finished.shape), (rows, vocab_size))
                self.assertEqual(finished.dtype, torch.float32)
                torch.testing.assert_close(finished, expected)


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
