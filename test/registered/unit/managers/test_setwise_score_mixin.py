"""Unit tests for setwise result grouping on
``TokenizerManagerScoreMixin._process_single_item_scoring_results`` and
``_process_multi_item_extraction_results``.

Setwise scoring pools the SequenceClassification head at every occurrence of a
``score_extraction_token_id``, so each item carries a 2-D
``[num_positions x num_labels]`` embedding kept grouped (``per_item_matrix=True``)
as nested ``scores`` ``[num_items][Nᵢ x num_labels]``. These tests cover the
grouping, validation, anchor bucketing, and the serialization round-trip on CPU.
"""

import asyncio
import math
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import torch

from sglang.srt.managers.io_struct import RequestOutputStats
from sglang.srt.managers.tokenizer_manager_score_mixin import (
    TokenizerManagerScoreMixin,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_REQUEST_STATS = RequestOutputStats(
    prompt_tokens=0,
    cached_tokens=0,
    cached_tokens_details=None,
    retraction_count=0,
    image_tokens=0,
    audio_tokens=0,
    video_tokens=0,
    time_stats=None,
)

# Config that satisfies _validate_score_extraction (dedicated setwise endpoint).
_VALID_SETWISE_CONFIG = dict(
    disable_radix_cache=True,
    chunked_prefill_size=-1,
    allow_auto_truncate=False,
)


class _ClsHarness(TokenizerManagerScoreMixin):
    """Bare SequenceClassification harness for the pure result parser."""

    is_generation = False

    def __init__(self, architecture="Qwen3ForSequenceClassification"):
        self.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=[architecture])
        )


class _GenHarness(TokenizerManagerScoreMixin):
    """Bare CausalLM harness for the generation result parser."""

    is_generation = True

    def __init__(self, architecture="LlamaForCausalLM"):
        self.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=[architecture])
        )


class TestSingleItemScoringResults(CustomTestCase):
    @staticmethod
    def _result(embedding, phs=None, prompt_tokens=7):
        r = {
            "meta_info": {"id": "rid-1", "prompt_tokens": prompt_tokens},
            "embedding": embedding,
        }
        if phs is not None:
            r["pooled_hidden_state"] = phs
        return r

    def setUp(self):
        super().setUp()
        self.h = _ClsHarness()
        # _validate_score_extraction reads resolved config bags, so publish a
        # valid setwise config; validation tests re-publish with one field flipped.
        self._saved_server_args = get_context()._server_args
        self.addCleanup(self._restore_server_args)
        self._publish(**_VALID_SETWISE_CONFIG)

    def _restore_server_args(self):
        if self._saved_server_args is not None:
            get_context().set_server_args(self._saved_server_args)

    def _publish(self, **fields):
        override = get_context().override_server_args(**fields)
        override.install()
        self.addCleanup(override.restore)

    # ---- default (per-item) CLS behavior -------------------

    def test_mis_pooled_hidden_states_are_list_of_item_tensors(self):
        # Standard MIS returns one fused result with a row at each delimiter.
        # The first row is the query boundary and is discarded; the public
        # ScoreResult contract is one CPU tensor per remaining item.
        phs = torch.arange(12).reshape(3, 4)
        result = self._result([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], phs=phs)
        res = self.h._process_multi_item_scoring_results(
            [result],
            items=["item0", "item1"],
            label_token_ids=None,
            apply_softmax=False,
            return_pooled_hidden_states=True,
        )

        self.assertEqual(res.scores, [[1.0, 0.0], [0.0, 1.0]])
        self.assertIsInstance(res.pooled_hidden_states, list)
        self.assertEqual(len(res.pooled_hidden_states), 2)
        torch.testing.assert_close(res.pooled_hidden_states[0], phs[1])
        torch.testing.assert_close(res.pooled_hidden_states[1], phs[2])

    def test_mis_rejects_misaligned_pooled_hidden_state_rows(self):
        """Requested non-null hidden states must not silently disappear on a row mismatch."""
        for actual_count in (0, 2, 4):
            with self.subTest(actual_count=actual_count):
                result = self._result(
                    [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                    phs=torch.zeros(actual_count, 4),
                )
                with self.assertRaisesRegex(
                    RuntimeError,
                    rf"Expected 3 pooled hidden state rows.*got {actual_count}.*"
                    r"Request ID: rid-1",
                ):
                    self.h._process_multi_item_scoring_results(
                        [result],
                        items=["item0", "item1"],
                        label_token_ids=None,
                        apply_softmax=False,
                        return_pooled_hidden_states=True,
                    )

    def test_mis_returns_no_pooled_hidden_states_when_absent_or_unrequested(self):
        for fields, requested in (
            ({}, True),
            ({"pooled_hidden_state": None}, True),
            ({"pooled_hidden_state": torch.zeros(1, 4)}, False),
        ):
            with self.subTest(fields=fields, requested=requested):
                result = self._result([[0.0], [1.0], [2.0]])
                result.update(fields)
                res = self.h._process_multi_item_scoring_results(
                    [result],
                    items=["item0", "item1"],
                    label_token_ids=None,
                    apply_softmax=False,
                    return_pooled_hidden_states=requested,
                )
                self.assertEqual(res.scores, [[1.0], [2.0]])
                self.assertIsNone(res.pooled_hidden_states)

    def test_score_request_text_item_embed_overrides(self):
        """A bare string is one item, including tokenization and embedding injection."""
        for enable_mis in (False, True):
            for items in ("item", ["item", "next"]):
                with self.subTest(enable_mis=enable_mis, items=items):
                    self._publish(enable_mis=enable_mis)
                    num_items = 1 if isinstance(items, str) else len(items)
                    self.h.tokenizer = MagicMock(spec=["encode"])
                    self.h.tokenizer.encode.side_effect = [
                        [10, 11],
                        *[[42, 12 + i] for i in range(num_items)],
                    ]
                    rows = [[float(i), 1.0] for i in range(num_items)]
                    results = (
                        [self._result([[0.0, 0.0], *rows])]
                        if enable_mis
                        else [self._result(row) for row in rows]
                    )
                    self.h.generate_request = MagicMock(
                        return_value=SimpleNamespace(
                            __anext__=AsyncMock(return_value=results)
                        )
                    )
                    overrides = [torch.full((1, 4), float(i)) for i in range(num_items)]
                    res = asyncio.run(
                        self.h.score_request(
                            query="query",
                            items=items,
                            embed_override_token_id=42,
                            item_embed_overrides=[[tensor] for tensor in overrides],
                        )
                    )
                    self.assertEqual(res.scores, rows)
                    batch_request = self.h.generate_request.call_args.args[0]
                    positional = batch_request.positional_embed_overrides
                    self.assertEqual(len(positional), 1 if enable_mis else num_items)
                    torch.testing.assert_close(
                        torch.cat([override.embeds for override in positional]),
                        torch.cat(overrides),
                    )

    def test_score_request_rejects_wrong_item_embed_override_count(self):
        """Override count follows item count, not the character count of a bare string."""
        for items, num_items, count in (
            ("item", 1, 0),
            ("item", 1, 4),
            (["item", "next"], 2, 1),
        ):
            with self.subTest(items=items, count=count):
                with self.assertRaisesRegex(
                    ValueError,
                    rf"item_embed_overrides length \({count}\) "
                    rf"must match items length \({num_items}\)",
                ):
                    asyncio.run(
                        self.h.score_request(
                            query="query",
                            items=items,
                            embed_override_token_id=42,
                            item_embed_overrides=[None] * count,
                        )
                    )

    # ---- setwise: per_item_matrix=True ----------------------------------

    def test_setwise_multiple_items_grouped_per_item(self):
        # Two candidate sets scored independently -> one matrix per item (nested).
        res = self.h._process_single_item_scoring_results(
            [self._result([[1.0, 0.0], [0.0, 1.0]]), self._result([[0.5, 0.5]])],
            label_token_ids=None,
            apply_softmax=False,
            per_item_matrix=True,
        )
        self.assertEqual(res.scores, [[[1.0, 0.0], [0.0, 1.0]], [[0.5, 0.5]]])

    def test_setwise_rejects_non_matrix_scores(self):
        with self.assertRaisesRegex(ValueError, "expected a 2-D"):
            self.h._process_single_item_scoring_results(
                [self._result([0.1, 0.2])],
                label_token_ids=None,
                apply_softmax=False,
                per_item_matrix=True,
            )

    def test_anchor_counts_per_item_buckets_by_delimiter(self):
        # Fused: q <d0> item0(2 anchors) <d1> item1(1 anchor) <d2>.
        # delimiter_indices point at the delimiter tokens.
        delimiter_indices = [3, 8, 12]
        anchor_positions = [5, 7, 10]  # 5,7 in item0 (3<p<8); 10 in item1 (8<p<12)
        counts = self.h._anchor_counts_per_item(delimiter_indices, anchor_positions)
        self.assertEqual(counts, [2, 1])

    def test_anchor_counts_per_item_rejects_item_without_anchor(self):
        delimiter_indices = [3, 8, 12]
        anchor_positions = [5, 7]  # nothing in item1
        with self.assertRaisesRegex(ValueError, "at least one"):
            self.h._anchor_counts_per_item(delimiter_indices, anchor_positions)

    def test_anchor_counts_per_item_rejects_anchor_outside_items(self):
        # An anchor before the first delimiter (shared query prefix) is not
        # attributable to any item and must be rejected up front.
        delimiter_indices = [3, 8, 12]
        anchor_positions = [1, 5, 7, 10]  # position 1 is in the query region
        with self.assertRaisesRegex(ValueError, "outside the candidate items"):
            self.h._anchor_counts_per_item(delimiter_indices, anchor_positions)

    def test_multi_item_extraction_groups_scores_per_item(self):
        # Fused request returns one flat [ΣNᵢ, num_labels] embedding; split back
        # into one matrix per item using the per-item anchor counts.
        res = self.h._process_multi_item_extraction_results(
            [self._result([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])],
            per_item_anchor_counts=[2, 1],
            apply_softmax=False,
        )
        self.assertEqual(res.scores, [[[1.0, 0.0], [0.0, 1.0]], [[0.5, 0.5]]])
        self.assertEqual(res.prompt_tokens, 7)

    def test_multi_item_extraction_rejects_row_count_mismatch(self):
        with self.assertRaisesRegex(RuntimeError, "anchor rows"):
            self.h._process_multi_item_extraction_results(
                [self._result([[1.0, 0.0], [0.0, 1.0]])],
                per_item_anchor_counts=[2, 1],
                apply_softmax=False,
            )

    def test_text_extraction_tokenizes_combined_prompt_once(self):
        class _RecordingTokenizer:
            def __init__(self):
                self.inputs = []

            def encode(self, text):
                self.inputs.append(text)
                return [len(text)]

        self.h.tokenizer = _RecordingTokenizer()
        # anchor id 999 never appears (encode returns [len(text)]), so the
        # query-prefix guard passes; the query is scanned once and each item is
        # combined-encoded once.
        input_ids = self.h._build_score_extraction_text_inputs("query", ["a", "b"], 999)
        self.assertEqual(self.h.tokenizer.inputs, ["query", "querya", "queryb"])
        self.assertEqual(input_ids, [[6], [6]])

    def test_text_extraction_rejects_extraction_token_in_query(self):
        # A query-side anchor would emit an extra, misaligned row. anchor id 5 ==
        # len("query"), so encode("query") -> [5] contains it and must reject.
        class _LenTokenizer:
            def encode(self, text):
                return [len(text)]

        self.h.tokenizer = _LenTokenizer()
        with self.assertRaisesRegex(ValueError, "query prefix"):
            self.h._build_score_extraction_text_inputs("query", ["a"], 5)

    def test_reject_query_prefix_anchor_rejects_pretokenized_query(self):
        # A pre-tokenized query whose ids contain the extraction token is rejected:
        # the non-MIS path scans the whole query + item sequence.
        with self.assertRaisesRegex(ValueError, "query prefix"):
            self.h._reject_query_prefix_anchor([1, 7, 2], score_extraction_token_id=7)

    def test_resolve_indices_returns_positions_per_sequence(self):
        # anchor id = 7; positions are per-sequence, in order.
        indices = self.h._resolve_score_extraction_indices(
            [[1, 7, 2, 7], [7, 3]], score_extraction_token_id=7
        )
        self.assertEqual(indices, [[1, 3], [0]])

    def test_resolve_indices_rejects_any_sequence_without_anchor(self):
        # Second sequence has no anchor -> must fail (not silently drop its rows),
        # even though another sequence does contain the anchor.
        with self.assertRaisesRegex(ValueError, "one or more"):
            self.h._resolve_score_extraction_indices(
                [[1, 7, 2], [3, 4]], score_extraction_token_id=7
            )

    # ---- _resolve_multi_position_pooling (extraction-token pooling) -------

    def test_resolve_multi_position_pooling_batched_returns_no_counts(self):
        # No MIS: one sequence per item; anchors resolved per sequence and no
        # per-item anchor counts (the batched path splits by result, not counts).
        token_indices, counts = self.h._resolve_multi_position_pooling(
            [[1, 7, 2, 7], [7, 3]],
            score_extraction_token_id=7,
            use_multi_item_scoring=False,
            delimiter_indices=None,
        )
        self.assertEqual(token_indices, [[1, 3], [0]])
        self.assertIsNone(counts)

    def test_resolve_multi_position_pooling_mis_buckets_anchors_by_item(self):
        # MIS: items fused into one sequence with delimiters; anchors are scanned
        # over the fused sequence and bucketed back to items via the delimiters.
        # Fused (D=0, anchor=7): q q <D> 7 9 7 <D> 9 7 <D>
        #   positions:           0 1  2  3 4 5  6  7 8  9
        # delimiters at 2,6,9; anchors at 3,5,8 -> item0 has 2, item1 has 1.
        fused = [1, 1, 0, 7, 9, 7, 0, 9, 7, 0]
        token_indices, counts = self.h._resolve_multi_position_pooling(
            [fused],
            score_extraction_token_id=7,
            use_multi_item_scoring=True,
            delimiter_indices=[2, 6, 9],
        )
        self.assertEqual(token_indices, [[3, 5, 8]])
        self.assertEqual(counts, [2, 1])

    # ---- _multi_position_score_rows / _multi_position_phs_matrix helpers --


class TestGenerationSetwiseResults(CustomTestCase):
    """CausalLM setwise: label-token logprobs read at each anchor position.

    The head is the LM head; per-anchor logprobs arrive as the request's
    ``input_token_ids_logprobs`` (one entry per anchor), and the parser groups
    them into one ``[N x num_labels]`` matrix per item (nested), reusing the
    pointwise logprob->score conversion.
    """

    def setUp(self):
        super().setUp()
        self.h = _GenHarness()

    @staticmethod
    def _result(anchor_logprobs, prompt_tokens=7):
        # anchor_logprobs: list (per anchor) of [(logprob, token_id, text), ...].
        return {
            "meta_info": {
                "id": "rid-1",
                "prompt_tokens": prompt_tokens,
                "input_token_ids_logprobs": anchor_logprobs,
            }
        }

    def test_generation_setwise_multiple_items_grouped_per_item(self):
        r0 = self._result([[(-0.1, 10, "a")], [(-0.2, 10, "a")]])
        r1 = self._result([[(-0.3, 10, "a")]])
        res = self.h._process_single_item_scoring_results(
            [r0, r1],
            label_token_ids=[[10], [10]],
            apply_softmax=False,
            per_item_matrix=True,
        )
        self.assertEqual(len(res.scores), 2)
        self.assertEqual(len(res.scores[0]), 2)  # item 0: two anchors
        self.assertEqual(len(res.scores[1]), 1)  # item 1: one anchor

    def test_generation_setwise_softmax_over_labels(self):
        result = self._result([[(0.0, 10, "a"), (0.0, 20, "b")]])
        res = self.h._process_single_item_scoring_results(
            [result],
            label_token_ids=[[10, 20]],
            apply_softmax=True,
            per_item_matrix=True,
        )
        row = res.scores[0][0]
        self.assertAlmostEqual(sum(row), 1.0, places=5)
        self.assertAlmostEqual(row[0], 0.5, places=5)

    def test_generation_setwise_missing_label_is_zero(self):
        # A label token absent from an anchor's logprobs -> -inf -> 0.0 probability.
        result = self._result([[(-0.1, 10, "a")]])
        res = self.h._process_single_item_scoring_results(
            [result],
            label_token_ids=[[10, 999]],
            apply_softmax=False,
            per_item_matrix=True,
        )
        self.assertAlmostEqual(res.scores[0][0][0], math.exp(-0.1), places=5)
        self.assertEqual(res.scores[0][0][1], 0.0)

    def test_generation_setwise_empty_logprobs_raises(self):
        # No anchor logprobs -> hard error (a missing anchor would silently drop
        # that item's scores).
        with self.assertRaisesRegex(RuntimeError, "input_token_ids_logprobs"):
            self.h._process_single_item_scoring_results(
                [self._result([])],
                label_token_ids=[[10]],
                apply_softmax=False,
                per_item_matrix=True,
            )

    def test_generation_mis_extraction_groups_scores_per_item(self):
        # Fused --enable-mis request: one result with ΣNᵢ anchor logprobs, split
        # back per item via per_item_anchor_counts (nested scores).
        result = self._result(
            [
                [(-0.1, 10, "a"), (-2.0, 20, "b")],  # item 0, anchor 0
                [(-0.5, 10, "a"), (-1.0, 20, "b")],  # item 0, anchor 1
                [(-0.3, 10, "a"), (-1.5, 20, "b")],  # item 1, anchor 0
            ]
        )
        res = self.h._process_multi_item_extraction_results(
            [result],
            per_item_anchor_counts=[2, 1],
            apply_softmax=False,
            label_token_ids=[[10, 20], [10, 20]],
        )
        self.assertEqual(len(res.scores), 2)  # one matrix per item
        self.assertEqual(len(res.scores[0]), 2)  # item 0: two anchors
        self.assertEqual(len(res.scores[1]), 1)  # item 1: one anchor
        self.assertAlmostEqual(res.scores[0][0][0], math.exp(-0.1), places=5)
        self.assertAlmostEqual(res.scores[1][0][1], math.exp(-1.5), places=5)

    def test_generation_mis_extraction_row_count_mismatch_raises(self):
        # Anchor logprob count must equal sum(per_item_anchor_counts).
        result = self._result([[(-0.1, 10, "a")], [(-0.2, 10, "a")]])
        with self.assertRaisesRegex(RuntimeError, "anchor rows"):
            self.h._process_multi_item_extraction_results(
                [result],
                per_item_anchor_counts=[2, 1],
                apply_softmax=False,
                label_token_ids=[[10], [10]],
            )

    def test_generation_setwise_token_logprobs_grouped_per_item(self):
        # Raw logprobs follow each item's label order, one row per anchor, and
        # stay None unless requested, in both the batched and fused paths.
        rows = [
            [(-0.1, 10, "a"), (-2.0, 20, "b")],  # item 0, anchor 0
            [(-0.5, 10, "a"), (-1.0, 20, "b")],  # item 0, anchor 1
            [(-0.3, 10, "a"), (-1.5, 20, "b")],  # item 1, anchor 0
        ]
        labels = [[20, 10], [10, 20]]
        expected = [[[-2.0, -0.1], [-1.0, -0.5]], [[-0.3, -1.5]]]
        for requested in (True, False):
            with self.subTest(requested=requested):
                batched = self.h._process_single_item_scoring_results(
                    [self._result(rows[:2]), self._result(rows[2:])],
                    label_token_ids=labels,
                    apply_softmax=False,
                    per_item_matrix=True,
                    return_token_logprobs=requested,
                )
                fused = self.h._process_multi_item_extraction_results(
                    [self._result(rows)],
                    per_item_anchor_counts=[2, 1],
                    apply_softmax=False,
                    label_token_ids=labels,
                    return_token_logprobs=requested,
                )
                for result in (batched, fused):
                    self.assertEqual(
                        result.token_logprobs, expected if requested else None
                    )


class TestSetwisePooledHiddenStatesRoundTrip(CustomTestCase):
    """Validate per-position pooled hidden states survive scheduler serialization.

    The pooler's ``[num_positions, hidden]`` tensor is packed by
    ``stream_output_embedding`` (stacked when shapes match, list when they differ)
    and reconstructed on the receiver by index. These tests exercise that real
    transmission path, then confirm the parser groups it as one item's vectors.
    """

    @staticmethod
    def _run_stream_output_embedding(phs_per_req):
        # Lazy import so the heavier scheduler module loads only when this runs.
        from sglang.srt.managers.scheduler_components.output_streamer import (
            SchedulerOutputStreamer,
        )
        from sglang.test.scheduler_test_utils import FakeReq

        captured = []
        reqs = []
        for idx, phs in enumerate(phs_per_req):
            reqs.append(
                FakeReq(
                    finished=lambda: True,
                    rid=f"rid-{idx}",
                    http_worker_ipc=None,
                    finished_reason=SimpleNamespace(to_json=lambda: {"type": "stop"}),
                    embedding=[[0.0, 0.0] for _ in range(phs.shape[0])],
                    pooled_hidden_state=phs,
                )
            )

        fake_self = SimpleNamespace(
            build_request_stats=lambda req: _REQUEST_STATS,
            send_to_detokenizer=SimpleNamespace(
                send_output=lambda obj: captured.append(obj)
            ),
        )
        SchedulerOutputStreamer._stream_output_embedding(fake_self, reqs)
        out = captured[0]

        # Mirror the receiver-side reconstruction in tokenizer_manager.py: a
        # single stacked ``[stacked(N, ...)]`` (len 1, N > 1) is unwrapped back to
        # per-request indexing regardless of wire format.
        phs = out.pooled_hidden_states
        if phs is not None and len(phs) == 1 and len(reqs) > 1:
            out.pooled_hidden_states = phs[0]
        return out

    def test_uniform_anchor_counts_stack_and_reconstruct(self):
        # Two requests, each with 2 anchors -> stackable; receiver [i] must recover
        # each request's [num_positions, hidden] matrix intact.
        phs0 = torch.arange(8).float().reshape(2, 4)
        phs1 = (torch.arange(8).float() + 100).reshape(2, 4)
        out = self._run_stream_output_embedding([phs0, phs1])
        torch.testing.assert_close(torch.as_tensor(out.pooled_hidden_states[0]), phs0)
        torch.testing.assert_close(torch.as_tensor(out.pooled_hidden_states[1]), phs1)

    def test_ragged_anchor_counts_keep_list(self):
        # Different anchor counts cannot be stacked; the packer must fall back to a
        # list so per-request indexing stays correct.
        phs0 = torch.randn(3, 4)
        phs1 = torch.randn(1, 4)
        out = self._run_stream_output_embedding([phs0, phs1])
        self.assertEqual(torch.as_tensor(out.pooled_hidden_states[0]).shape, (3, 4))
        self.assertEqual(torch.as_tensor(out.pooled_hidden_states[1]).shape, (1, 4))
        torch.testing.assert_close(torch.as_tensor(out.pooled_hidden_states[0]), phs0)
        torch.testing.assert_close(torch.as_tensor(out.pooled_hidden_states[1]), phs1)

    def test_full_roundtrip_into_parser_groups_per_item(self):
        # pooler 2-D PHS -> stream_output_embedding -> receiver [i] -> parser:
        # the ScoreResult must hold the item's vectors grouped as one item.
        phs = torch.arange(6).float().reshape(3, 2)  # 3 positions, hidden=2
        out = self._run_stream_output_embedding([phs])
        received = out.pooled_hidden_states[0]  # receiver-side indexing

        parser = _ClsHarness()
        result = {
            "meta_info": {"id": "rid-0", "prompt_tokens": 5},
            "embedding": [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
            "pooled_hidden_state": received,
        }
        res = parser._process_single_item_scoring_results(
            [result],
            label_token_ids=None,
            apply_softmax=False,
            return_pooled_hidden_states=True,
            per_item_matrix=True,
        )
        self.assertIsNotNone(res.pooled_hidden_states)
        # One item -> one group of 3 position vectors.
        self.assertEqual(len(res.pooled_hidden_states), 1)
        self.assertEqual(len(res.pooled_hidden_states[0]), 3)
        for i in range(3):
            torch.testing.assert_close(res.pooled_hidden_states[0][i], phs[i])


if __name__ == "__main__":
    unittest.main()
