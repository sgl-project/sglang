import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers import linear
from sglang.srt.layers import logits_processor as lp_module
from sglang.srt.layers import vocab_parallel_embedding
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


def _draft_head(*, rank, tp_size=4, vocab=30, added=0):
    """A tp-sharded lm_head: ``vocab`` padded to 8 columns per rank."""
    parallel = SimpleNamespace(tp_size=tp_size, tp_rank=rank, tp_group=None)
    with (
        mock.patch.object(
            vocab_parallel_embedding, "get_parallel", return_value=parallel
        ),
        mock.patch.object(linear, "get_parallel", return_value=parallel),
    ):
        return VocabParallelEmbedding(
            vocab + added, 2, org_num_embeddings=vocab, padding_size=8 * tp_size
        )


def _draft_lp(
    *, cls=LogitsProcessor, vocab=30, valid_vocab_size=None, dp_attn=True, softcap=None
):
    with published_topology():
        lp = cls(SimpleNamespace(vocab_size=vocab, final_logit_softcapping=softcap))
    lp.valid_vocab_size = valid_vocab_size
    lp.do_tensor_parallel_all_gather_dp_attn = dp_attn
    return lp


class TestDraftVocabLayout(CustomTestCase):
    def _layout(self, lp, head, tp_size=4):
        with mock.patch.object(
            lp_module, "get_parallel", return_value=SimpleNamespace(tp_size=tp_size)
        ):
            return lp.draft_vocab_layout(head)

    def test_slices_follow_the_stock_gather_columns(self):
        # (rank, vocab, valid_vocab_size) -> (start, valid): 8 columns per rank.
        cases = (
            ((0, 30, None), (0, 8)),
            ((3, 30, None), (24, 6)),  # short last shard
            ((3, 30, 27), (24, 3)),  # valid_vocab_size cuts the last shard
            ((3, 20, None), (24, 0)),  # rank past the vocabulary
        )
        for (rank, vocab, valid_vocab_size), (start, valid) in cases:
            with self.subTest(rank=rank, vocab=vocab, valid=valid_vocab_size):
                layout = self._layout(
                    _draft_lp(vocab=vocab, valid_vocab_size=valid_vocab_size),
                    _draft_head(rank=rank, vocab=vocab),
                )
                self.assertEqual(layout.kind, "vocab")
                self.assertEqual(layout.group, "tp")
                self.assertEqual(layout.valid_vocab_size, valid_vocab_size)
                self.assertEqual(
                    layout.vocab,
                    VocabSlice(start=start, valid=valid, vocab_size=vocab),
                )

    def test_other_heads_keep_the_stock_gather(self):
        class _CustomLP(LogitsProcessor):
            def _get_logits(self, *args, **kwargs):
                return super()._get_logits(*args, **kwargs)

        custom = _draft_lp(cls=_CustomLP)
        vp = _draft_lp()
        vp._lm_head_vp_group = vp_group = object()
        vp_head = _draft_head(rank=0)
        vp_head.tp_group = vp_group
        cases = (
            ("not a vocab-parallel head", _draft_lp(), SimpleNamespace(), 4),
            (
                "no DP attention gather",
                _draft_lp(dp_attn=False),
                _draft_head(rank=0),
                4,
            ),
            ("overridden _get_logits", custom, _draft_head(rank=0), 4),
            ("lm-head VP subgroup", vp, vp_head, 4),
            ("head not sharded over tp", _draft_lp(), _draft_head(rank=0), 8),
            ("added vocab", _draft_lp(), _draft_head(rank=0, added=4), 4),
            ("softcap", _draft_lp(softcap=30.0), _draft_head(rank=0), 4),
            ("float32 index limit", _draft_lp(vocab=2**24), _draft_head(rank=0), 4),
        )
        for reason, lp, head, tp_size in cases:
            with self.subTest(reason=reason):
                self.assertIsNone(self._layout(lp, head, tp_size=tp_size))
        self.assertIsNotNone(
            self._layout(_draft_lp(vocab=2**24 - 1), _draft_head(rank=0))
        )

    def test_layout_only_in_captured_draft_modes(self):
        lp = _draft_lp()
        layout = self._layout(lp, _draft_head(rank=1))
        lp._draft_vocab_layout = layout
        for mode in ForwardMode:
            for captured in (False, True):
                with (
                    self.subTest(mode=mode.name, captured=captured),
                    mock.patch.object(
                        capture_mode, "get_is_capture_mode", return_value=captured
                    ),
                ):
                    got = lp._active_draft_vocab_layout(
                        LogitsMetadata(forward_mode=mode)
                    )
                    if captured and mode in (
                        ForwardMode.DECODE,
                        ForwardMode.DRAFT_EXTEND_V2,
                    ):
                        self.assertIs(got, layout)
                    else:
                        self.assertIsNone(got)

    def test_captured_draft_logits_bypass_gather_after_projection_and_scale(self):
        class _StockGather(Exception):
            pass

        with published_topology():
            lp = LogitsProcessor(SimpleNamespace(vocab_size=16), logit_scale=2.0)
            lp.do_tensor_parallel_all_gather = True
            lp.use_attn_tp_group = True
            lp._draft_vocab_layout = LogitsLayout(
                kind="vocab",
                group="tp",
                vocab=VocabSlice(start=0, valid=8, vocab_size=16),
            )
            logits = torch.arange(32, dtype=torch.float32).reshape(4, 8)
            for mode in ForwardMode:
                for captured in (False, True):
                    meta = LogitsMetadata(forward_mode=mode)
                    with (
                        self.subTest(mode=mode.name, captured=captured),
                        mock.patch.object(
                            capture_mode, "get_is_capture_mode", return_value=captured
                        ),
                        mock.patch.object(
                            lp,
                            "_gather_dp_attn_hidden_states",
                            side_effect=lambda h, m: (h, h),
                        ) as gather_hidden,
                        mock.patch.object(
                            lp,
                            "_compute_lm_head",
                            side_effect=lambda *a, **k: logits.clone(),
                        ) as project,
                        mock.patch.object(
                            lp, "_can_gather_softcap_fused", return_value=False
                        ),
                        mock.patch.object(
                            lp, "_gather_attn_tp_logits", side_effect=_StockGather
                        ),
                    ):
                        if captured and mode in (
                            ForwardMode.DECODE,
                            ForwardMode.DRAFT_EXTEND_V2,
                        ):
                            got = lp._get_logits(
                                torch.zeros((4, 12)), SimpleNamespace(), meta
                            )
                            self.assertIsInstance(got, torch.Tensor)
                            torch.testing.assert_close(got, logits * 2.0)
                        else:
                            with self.assertRaises(_StockGather):
                                lp._get_logits(
                                    torch.zeros((4, 12)), SimpleNamespace(), meta
                                )
                        gather_hidden.assert_called_once()
                        project.assert_called_once()

    def test_forward_attaches_the_captured_draft_layout(self):
        with published_topology():
            lp = LogitsProcessor(SimpleNamespace(vocab_size=16))
            lp.do_tensor_parallel_all_gather = True
            lp.use_attn_tp_group = True
            layout = LogitsLayout(
                kind="vocab",
                group="tp",
                vocab=VocabSlice(start=0, valid=8, vocab_size=16),
            )
            lp._draft_vocab_layout = layout
            for mode in (ForwardMode.DECODE, ForwardMode.DRAFT_EXTEND_V2):
                for captured in (False, True):
                    shard, full = torch.ones((2, 8)), torch.full((2, 16), 2.0)
                    with (
                        self.subTest(mode=mode.name, captured=captured),
                        mock.patch.object(
                            capture_mode, "get_is_capture_mode", return_value=captured
                        ),
                        mock.patch.object(
                            lp,
                            "_gather_dp_attn_hidden_states",
                            side_effect=lambda h, m: (h, h),
                        ),
                        mock.patch.object(
                            lp, "_compute_lm_head", return_value=shard
                        ) as project,
                        mock.patch.object(
                            lp, "_can_gather_softcap_fused", return_value=False
                        ),
                        mock.patch.object(
                            lp, "_gather_attn_tp_logits", return_value=full
                        ) as gather_logits,
                    ):
                        out = lp(
                            torch.zeros(2, dtype=torch.long),
                            torch.zeros((2, 3)),
                            None,
                            LogitsMetadata(forward_mode=mode),
                        )
                    project.assert_called_once()
                    if captured:
                        gather_logits.assert_not_called()
                    else:
                        gather_logits.assert_called_once()
                    torch.testing.assert_close(
                        out.next_token_logits, shard if captured else full
                    )
                    self.assertIs(
                        out.next_token_logits_layout, layout if captured else None
                    )

    def test_get_logits_override_after_install_keeps_full_layout(self):
        with published_topology():
            lp = LogitsProcessor(SimpleNamespace(vocab_size=16))
            lp._draft_vocab_layout = LogitsLayout(
                kind="vocab",
                group="tp",
                vocab=VocabSlice(start=0, valid=8, vocab_size=16),
            )
            full = torch.ones((2, 16))
            for mode in (ForwardMode.DECODE, ForwardMode.DRAFT_EXTEND_V2):
                meta = LogitsMetadata(forward_mode=mode)
                with (
                    self.subTest(mode=mode.name),
                    mock.patch.object(
                        capture_mode, "get_is_capture_mode", return_value=True
                    ),
                    mock.patch.object(
                        lp, "_get_logits", return_value=full
                    ) as get_logits,
                ):
                    self.assertIsNone(lp._active_draft_vocab_layout(meta))
                    out = lp(
                        torch.zeros(2, dtype=torch.long),
                        torch.zeros((2, 3)),
                        None,
                        meta,
                    )
                get_logits.assert_called_once()
                self.assertIs(out.next_token_logits, full)
                self.assertIsNone(out.next_token_logits_layout)


if __name__ == "__main__":
    unittest.main()
