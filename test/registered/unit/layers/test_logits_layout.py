"""CPU-only unit tests for LogitsLayout, RowSlice, VocabSlice, and VerifyLogitsExchange."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers import logits_processor as lp_module
from sglang.srt.layers.logits_layout import (
    DraftVocabExchange,
    LogitsLayout,
    RowSlice,
    VocabSlice,
)
from sglang.srt.layers.logits_processor import (
    LogitsMetadata,
    LogitsProcessor,
    LogitsProcessorOutput,
)
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils import capture_mode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _FakeGroup:
    def __init__(self, peers: list[torch.Tensor]):
        self.world_size = len(peers)
        self._peers = peers

    def all_gather(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
        return torch.cat(self._peers, dim=dim)

    def all_gather_into_tensor(self, out: torch.Tensor, local: torch.Tensor) -> None:
        stacked = torch.stack(self._peers, dim=0)
        out.copy_(stacked.reshape_as(out))


class TestLogitsLayout(CustomTestCase):
    def test_row_slice_trims_partial_and_trailing_ranks(self):
        # 4 ranks, capacity 2 requests each, block size 4; live batch has 5 requests (20 tokens).
        block = 4
        raw_tokens = 5 * block
        slices = [
            RowSlice(first_request=r * 2, requests=2, rows_per_request=block)
            for r in range(4)
        ]
        self.assertEqual([s.local_requests(5) for s in slices], [2, 2, 1, 0])
        self.assertEqual([s.local_rows(raw_tokens) for s in slices], [8, 8, 4, 0])
        self.assertEqual(
            [s.request_slice(5) for s in slices],
            [slice(0, 2), slice(2, 4), slice(4, 5), slice(5, 5)],
        )

        # trim_to_batch drops live graph padding on partial/trailing ranks.
        full_buf = torch.arange(8 * 16, dtype=torch.float32).view(8, 16)
        for s, want_rows in zip(slices, (8, 8, 4, 0)):
            layout = LogitsLayout(kind="rows", group="attn_tp", rows=s)
            trimmed = layout.trim_to_batch(full_buf, raw_tokens)
            self.assertEqual(trimmed.shape, (want_rows, 16))
            self.assertTrue(torch.equal(trimmed, full_buf[:want_rows]))

    def test_layout_to_full_vocab_and_rows_with_softcap_and_padding(self):
        # Vocab layout with padded columns and softcap.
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

        # Rows layout with odd batch (bs=3, block=2 -> 6 tokens; 2 ranks with cap 2 reqs = 4 rows each).
        r0 = torch.randn(4, 10, dtype=torch.float32)
        r1_trimmed = torch.randn(2, 10, dtype=torch.float32)
        r1_padded = torch.cat([r1_trimmed, torch.zeros(2, 10)], dim=0)
        row_layout = LogitsLayout(
            kind="rows",
            group="attn_tp",
            vocab=VocabSlice(start=0, valid=10, vocab_size=10),
            rows=RowSlice(first_request=2, requests=2, rows_per_request=2),
        )
        got_full = row_layout.to_full(
            r1_trimmed, raw_num_tokens=6, group=_FakeGroup([r0, r1_padded])
        )
        self.assertEqual(got_full.shape, (6, 10))
        self.assertTrue(torch.equal(got_full, torch.cat([r0, r1_trimmed], dim=0)))

    def test_gather_results_pads_short_and_empty_ranks(self):
        # bs=3 across 2 ranks (cap=2 per rank): rank 1 holds 1 real request.
        r0 = torch.tensor([[10, 100], [20, 200]], dtype=torch.int64)
        r1 = torch.tensor([[30, 300]], dtype=torch.int64)
        r1_padded = torch.tensor([[30, 300], [0, 0]], dtype=torch.int64)
        layout = LogitsLayout(
            kind="rows",
            group="attn_tp",
            rows=RowSlice(first_request=2, requests=2, rows_per_request=4),
        )
        gathered = layout.gather_results(r1, bs=3, group=_FakeGroup([r0, r1_padded]))
        self.assertEqual(gathered.tolist(), [[10, 100], [20, 200], [30, 300]])

    def test_logits_processor_output_sync_trim_and_materialize(self):
        shard = VocabSlice(start=0, valid=8, vocab_size=14)
        logits = torch.randn(6, 8, dtype=torch.bfloat16)
        out = LogitsProcessorOutput(
            next_token_logits=logits, next_token_logits_vocab_shard=shard
        )
        self.assertIsNotNone(out.next_token_logits_layout)
        self.assertEqual(out.next_token_logits_layout.kind, "vocab")
        self.assertEqual(out.next_token_logits_layout.vocab, shard)
        self.assertEqual(out.trim_next_token_logits(4).shape, (4, 8))

        # Rows layout trim through LogitsProcessorOutput.
        rows_out = LogitsProcessorOutput(
            next_token_logits=torch.randn(8, 14),
            next_token_logits_layout=LogitsLayout(
                kind="rows",
                group="attn_tp",
                rows=RowSlice(first_request=2, requests=2, rows_per_request=4),
            ),
        )
        self.assertEqual(rows_out.trim_next_token_logits(12).shape, (4, 14))
        self.assertEqual(rows_out.trim_next_token_logits(8).shape, (0, 14))

    def test_set_verify_exchange_hook_and_subclass_guard(self):
        class _CustomLP(LogitsProcessor):
            def _get_logits(self, *args, **kwargs):
                return super()._get_logits(*args, **kwargs)

        custom = object.__new__(_CustomLP)
        with self.assertRaises(TypeError):
            custom.set_verify_exchange(
                SimpleNamespace(maybe_exchange=lambda *a, **k: None)
            )

        # Plain LogitsProcessor invokes VerifyLogitsExchange on target verify and
        # returns its (logits, layout) without running stock TP gather.
        lp = object.__new__(LogitsProcessor)
        lp.vocab_size = 16
        lp.logit_scale = None
        lp.final_logit_softcapping = None
        lp.do_tensor_parallel_all_gather = True
        lp.do_tensor_parallel_all_gather_dp_attn = False
        lp.use_attn_tp_group = True
        lp.defer_verify_gather = False
        lp.verify_lm_head = None
        lp._verify_exchange = None
        lp._lm_head_vp_group = None
        lp.valid_vocab_size = None
        lp._gather_dp_attn_hidden_states = lambda h, m: (h, h)
        lp._compute_lm_head = lambda h, lm_head, bias, out=None: h[:, :8]

        expected_layout = LogitsLayout(
            kind="rows",
            group="attn_tp",
            vocab=VocabSlice(start=0, valid=16, vocab_size=16),
            rows=RowSlice(first_request=0, requests=1, rows_per_request=2),
        )
        exchanged_tensor = torch.ones((2, 16), dtype=torch.float32)

        class _Exchange:
            def maybe_exchange(
                self, local_logits, lm_head, logits_metadata, *, softcap, out
            ):
                return exchanged_tensor, expected_layout

        lp.set_verify_exchange(_Exchange())
        meta = LogitsMetadata(forward_mode=ForwardMode.TARGET_VERIFY)
        with mock.patch.object(
            LogitsProcessor,
            "_gather_attn_tp_logits",
            side_effect=AssertionError("stock gather must not run"),
        ):
            got_logits, got_layout = lp._get_logits_with_layout(
                torch.zeros((4, 12)), SimpleNamespace(), meta
            )
        self.assertIs(got_logits, exchanged_tensor)
        self.assertEqual(got_layout, expected_layout)

    def test_instance_patched_get_logits_intercepts_forward(self):
        from sglang.test.test_utils import published_topology

        with published_topology():
            lp = LogitsProcessor(SimpleNamespace(vocab_size=4))
            meta = LogitsMetadata(
                forward_mode=ForwardMode.DECODE,
            )
            expected = torch.ones((2, 4), dtype=torch.float32)
            with mock.patch.object(lp, "_get_logits", return_value=expected) as m:
                out = lp(
                    torch.zeros(2, dtype=torch.long),
                    torch.zeros((2, 3), dtype=torch.float32),
                    None,
                    meta,
                )
            m.assert_called_once()
            self.assertIs(out.next_token_logits, expected)
            self.assertIsNone(out.next_token_logits_layout)


def _draft_head(*, rank, tp_size=4, vocab=30, added=0):
    """A bare tp-sharded lm_head: ``vocab`` padded to 8 columns per rank."""
    head = object.__new__(VocabParallelEmbedding)
    head.tp_size = tp_size
    head.tp_group = None
    head.num_embeddings_per_partition = 8 + added // tp_size
    org_padded = 8 * tp_size
    head.shard_indices = VocabParallelEmbedding._get_indices(
        org_padded + added, org_padded, vocab + added, vocab, rank, tp_size
    )
    return head


def _draft_lp(*, vocab=30, valid_vocab_size=None, dp_attn=True, softcap=None):
    lp = object.__new__(LogitsProcessor)
    lp.vocab_size = vocab
    lp.valid_vocab_size = valid_vocab_size
    lp.do_tensor_parallel_all_gather_dp_attn = dp_attn
    lp.final_logit_softcapping = softcap
    lp._lm_head_vp_group = None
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
                self.assertTrue(layout.distinct_batches)
                self.assertEqual(layout.valid_vocab_size, valid_vocab_size)
                self.assertEqual(
                    layout.vocab,
                    VocabSlice(start=start, valid=valid, vocab_size=vocab),
                )

    def test_other_heads_keep_the_stock_gather(self):
        class _CustomLP(LogitsProcessor):
            def _get_logits(self, *args, **kwargs):
                return super()._get_logits(*args, **kwargs)

        custom = object.__new__(_CustomLP)
        custom.__dict__.update(_draft_lp().__dict__)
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

    def test_exchange_only_in_captured_draft_modes(self):
        layout = self._layout(_draft_lp(), _draft_head(rank=1))
        exchange = DraftVocabExchange(layout=layout)
        logits = torch.randn(8, 8)
        for mode in ForwardMode:
            for captured in (False, True):
                with (
                    self.subTest(mode=mode.name, captured=captured),
                    mock.patch.object(
                        capture_mode, "get_is_capture_mode", return_value=captured
                    ),
                ):
                    got = exchange.maybe_exchange(
                        logits,
                        None,
                        LogitsMetadata(forward_mode=mode),
                        softcap=None,
                        out=None,
                    )
                    if captured and mode in (
                        ForwardMode.DECODE,
                        ForwardMode.DRAFT_EXTEND_V2,
                    ):
                        self.assertIs(got[0], logits)
                        self.assertEqual(got[1], layout)
                    else:
                        self.assertIsNone(got)

    def test_hook_runs_for_verify_and_draft_modes_only(self):
        lp = object.__new__(LogitsProcessor)
        lp.vocab_size = 16
        lp.logit_scale = None
        lp.final_logit_softcapping = None
        lp.do_tensor_parallel_all_gather = True
        lp.do_tensor_parallel_all_gather_dp_attn = False
        lp.use_attn_tp_group = True
        lp.defer_verify_gather = False
        lp.verify_lm_head = None
        lp._lm_head_vp_group = None
        lp.valid_vocab_size = None
        lp._gather_dp_attn_hidden_states = lambda h, m: (h, h)
        lp._compute_lm_head = lambda h, lm_head, bias, out=None: h[:, :8]
        lp._can_gather_softcap_fused = lambda *args: False
        calls = []
        sentinel = (
            torch.ones(2, 16),
            LogitsLayout(
                kind="vocab",
                group="tp",
                vocab=VocabSlice(start=0, valid=8, vocab_size=16),
            ),
        )

        class _Exchange:
            def maybe_exchange(self, local_logits, lm_head, metadata, *, softcap, out):
                calls.append(metadata.forward_mode)
                return sentinel

        class _StockGather(Exception):
            pass

        lp.set_verify_exchange(_Exchange())
        hooked = (
            ForwardMode.TARGET_VERIFY,
            ForwardMode.DECODE,
            ForwardMode.DRAFT_EXTEND_V2,
        )
        for mode in ForwardMode:
            calls.clear()
            meta = LogitsMetadata(forward_mode=mode)
            with (
                self.subTest(mode=mode.name),
                mock.patch.object(
                    LogitsProcessor, "_gather_attn_tp_logits", side_effect=_StockGather
                ),
            ):
                if mode in hooked:
                    got = lp._get_logits_with_layout(
                        torch.zeros((4, 12)), SimpleNamespace(), meta
                    )
                    self.assertIs(got, sentinel)
                    self.assertEqual(calls, [mode])
                else:
                    with self.assertRaises(_StockGather):
                        lp._get_logits_with_layout(
                            torch.zeros((4, 12)), SimpleNamespace(), meta
                        )
                    self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
