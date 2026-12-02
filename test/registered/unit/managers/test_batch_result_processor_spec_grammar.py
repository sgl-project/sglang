"""Unit tests for Spec V2 grammar truncation in resolve_output_ids.

The grammar-constrained spec path stops accepting at the grammar-terminating
token, so the over-drafted suffix is never committed to KV nor emitted.
"""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from sglang.srt.disaggregation.decode import DecodeRequest, DecodeTransferQueue
from sglang.srt.managers.req import Req
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.request_list import (
    KeyedReqList,
    ListKind,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.common import release_kv_cache
from sglang.srt.mem_cache.kv_weight_version_tracker import KvWeightVersionTracker
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import (
    REQUEST_REASONING_END_TOKEN_IDS_KEY,
    SamplingParams,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import release_only_retirer
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _FakeGrammar:
    """Grammar stub that terminates after `terminate_after` accepted tokens."""

    def __init__(self, terminate_after: int):
        self.accepted = []
        self.finished = False
        self._terminate_after = terminate_after

    def accept_token(self, token_id: int):
        self.accepted.append(token_id)

    def is_terminated(self) -> bool:
        return len(self.accepted) >= self._terminate_after


class _FakeSpecAlgorithm:
    def is_none(self) -> bool:
        return False

    def is_dflash(self) -> bool:
        return False


class _FakeForwardMode:
    def is_decode(self) -> bool:
        return True

    def is_extend(self) -> bool:
        return False


class _FakeBatch:
    def __init__(self, reqs):
        self.reqs = reqs
        self.has_grammar = any(req.grammar is not None for req in reqs)
        self.forward_mode = _FakeForwardMode()
        self.spec_algorithm = _FakeSpecAlgorithm()
        self.return_logprob = False


def _make_processor() -> SchedulerBatchResultProcessor:
    return SchedulerBatchResultProcessor(
        is_generation=True,
        disaggregation_mode=None,
        model_config=SimpleNamespace(
            think_end_ids=None,
            think_end_lookahead_id=None,
            self_opened_think_start_ids=None,
        ),
        token_to_kv_pool_allocator=None,
        tree_cache=None,
        hisparse_coordinator=None,
        req_to_token_pool=None,
        kv_weight_version_tracker=None,
        decode_offload_manager=None,
        metrics_collector=None,
        metrics_reporter=SimpleNamespace(
            snapshot_spec_decode_metrics=lambda batch, result: None,
        ),
        draft_worker=None,
        model_worker=SimpleNamespace(on_verify_complete_cpu=lambda *a, **k: None),
        logprob_result_processor=None,
        output_streamer=SimpleNamespace(),
        beam_coordinator=SimpleNamespace(),
        request_retirer=release_only_retirer(),
        abort_request=lambda *a, **k: None,
        still_in_batch=lambda req: True,
        prefill_launched_reqs=KeyedReqList(ListKind.PREFILL_LAUNCHED),
    )


def _make_req(terminate_after: int) -> Req:
    sp = SamplingParams(max_new_tokens=256, temperature=0)
    sp.normalize(None)
    req = Req(
        rid="r0",
        origin_input_text="",
        origin_input_ids=[1, 2, 3],
        sampling_params=sp,
    )
    req.grammar = _FakeGrammar(terminate_after=terminate_after)
    req.kv.kv_committed_len = 0
    return req


def _make_result(num_draft_tokens, accept_lens, flat_tokens):
    return GenerationBatchResult(
        next_token_ids=torch.tensor(flat_tokens, dtype=torch.long),
        accept_lens=torch.tensor(accept_lens, dtype=torch.long),
        speculative_num_draft_tokens=num_draft_tokens,
    )


def _decode_output_ids(processor, result, batch):
    output_ids, _ = processor._normalize_decode_outputs(
        batch=batch,
        result=result,
        still_in_batch_rows=[True] * len(batch.reqs),
        logits_output=None,
    )
    return output_ids


def _commit_disagg_handoff(
    req: Req,
    processor: SchedulerBatchResultProcessor,
    token_id: int,
    *,
    is_rebootstrap: bool = False,
) -> None:
    queue = DecodeTransferQueue.__new__(DecodeTransferQueue)
    queue.scheduler = SimpleNamespace(
        batch_result_processor=processor, kv_checksum_computer=None
    )
    queue.spec_algorithm = SimpleNamespace(is_none=lambda: True)
    queue.metadata_buffers = SimpleNamespace(
        get_buf=lambda _: (
            torch.tensor([token_id], dtype=torch.long),
            torch.zeros(7, dtype=torch.long),
            torch.zeros(1),
            torch.zeros(1, dtype=torch.long),
            torch.zeros(1),
            torch.zeros(1, dtype=torch.long),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            torch.tensor([1], dtype=torch.long),
        ),
        get_customized_info=lambda _: None,
    )
    req.bootstrap_host = "127.0.0.1"
    req.bootstrap_room = 1
    decode_req = DecodeRequest(
        req=req,
        kv_receiver=SimpleNamespace(clear=lambda: None),
        metadata_buffer_index=0,
        is_rebootstrap=is_rebootstrap,
    )

    queue._commit_transfer_to_req(decode_req)


class TestSpecV2GrammarTruncation(CustomTestCase):
    def test_grammar_commit_does_not_relabel_forward_recorded_kv(self) -> None:
        """Grammar commitment leaves forward-recorded provenance unchanged."""
        pool = SimpleNamespace(req_to_token=torch.tensor([[1, 2, 3, 7, 5, 6]]))
        tracker = KvWeightVersionTracker(
            num_slots=10, device="cpu", req_to_token_pool=pool
        )
        tracker.record(slot_indices=torch.tensor([1, 2, 3, 7, 5, 6]), version="v0")
        tracker.record(slot_indices=torch.tensor([7, 5, 6]), version="v1")
        req = _make_req(terminate_after=2)
        req.kv.req_pool_idx = 0
        req.kv.kv_committed_len = 3
        processor = replace(
            _make_processor(),
            req_to_token_pool=pool,
            kv_weight_version_tracker=tracker,
        )
        batch = _FakeBatch([req])
        batch.out_cache_loc = torch.tensor([1, 2, 3])
        result = _make_result(4, [3], [101, 102, 103, 0])

        _decode_output_ids(processor, result, batch)

        spans = tracker._lookup_spans(torch.tensor([1, 2, 3, 7, 5, 6]))
        self.assertEqual(
            [(span.version, span.start, span.end) for span in spans],
            [("v0", 0, 3), ("v1", 3, 6)],
        )
        self.assertEqual(req.kv.kv_committed_len, 5)

    def test_resolve_truncates_after_grammar_completion(self):
        req = _make_req(terminate_after=2)
        proc = _make_processor()
        # stride=4, accept_len=3 -> proposed [101, 102, 103]; grammar finishes at 102.
        result = _make_result(4, [3], [101, 102, 103, 0])

        predict_tokens = _decode_output_ids(proc, result, _FakeBatch([req]))

        self.assertEqual(predict_tokens, [[101, 102]])
        # No pre-claim: commit the full retained run (no -1 refund).
        self.assertEqual(req.kv.kv_committed_len, 2)

    def test_output_ids_the_barrier_resolved_advance_the_grammar_once(self):
        req = _make_req(terminate_after=2)
        proc = _make_processor()
        batch = _FakeBatch([req])
        result = _make_result(4, [3], [101, 102, 103, 0])

        # The sampling barrier, inside the next verify, then result processing.
        output_ids = proc.resolve_output_ids(result, batch)
        predict_tokens = _decode_output_ids(proc, result, batch)

        self.assertIs(predict_tokens, output_ids)
        self.assertEqual(predict_tokens, [[101, 102]])
        self.assertEqual(req.grammar.accepted, [101, 102])
        self.assertEqual(req.kv.kv_committed_len, 2)


class TestPrefillOutputIds(CustomTestCase):
    def test_a_spliced_window_prefill_adds_no_output_ids(self):
        spliced, sampled = _make_req(terminate_after=9), _make_req(terminate_after=9)
        proc = replace(
            _make_processor(),
            uocr_runtime=SimpleNamespace(splices_prefill=lambda req: req is spliced),
        )
        batch = SimpleNamespace(
            reqs=[spliced, sampled], chunked_req=None, forward_mode=ForwardMode.EXTEND
        )
        result = GenerationBatchResult(next_token_ids=torch.tensor([7, 8]))

        self.assertEqual(proc.resolve_output_ids(result, batch), [[], [8]])
        # Prefill result processing advances a spliced row's grammar too.
        self.assertEqual(spliced.grammar.accepted, [7])


class TestReasoningTokenAccounting(CustomTestCase):
    def test_reasoning_count_stops_before_lookahead(self):
        """The first tool token belongs to the call, including in batched decode."""
        processor = _make_processor()
        processor.model_config.think_end_ids = [7]
        processor.model_config.think_end_lookahead_id = 8
        for batches, expected in (
            ([10, [11, 7, 8]], 3),
            ([10, [11, 8, 12]], 2),
            ([8, 12], 0),
        ):
            with self.subTest(batches=batches):
                req = _make_req(terminate_after=99)
                req.require_reasoning = True
                for batch in batches:
                    processor._maybe_update_reasoning_tokens(req, batch)
                self.assertTrue(req._is_reasoning_over)
                self.assertEqual(req.reasoning_tokens, expected)

    def test_multi_token_end_can_span_decode_steps(self):
        req = _make_req(terminate_after=99)
        req.require_reasoning = True
        processor = _make_processor()
        processor.model_config.think_end_ids = [7, 8]

        processor._maybe_update_reasoning_tokens(req, [10, 7])
        processor._maybe_update_reasoning_tokens(req, [8, 11])

        self.assertEqual(req.reasoning_tokens, 3)
        self.assertTrue(req._is_reasoning_over)

    def test_request_selected_end_ignores_other_closer(self):
        req = _make_req(terminate_after=99)
        req.require_reasoning = True
        req.sampling_params.custom_params = {
            REQUEST_REASONING_END_TOKEN_IDS_KEY: [17, 18]
        }
        processor = _make_processor()
        processor.model_config.think_end_ids = [7, 8]
        processor.model_config.request_selectable_think_end_id_sequences = [
            [7, 8],
            [17, 18],
        ]

        # The global/default closer must not end a medium request.
        processor._maybe_update_reasoning_tokens(req, [10, 7])
        processor._maybe_update_reasoning_tokens(req, [8, 11])
        self.assertFalse(req._is_reasoning_over)

        processor._maybe_update_reasoning_tokens(req, [10, 17])
        processor._maybe_update_reasoning_tokens(req, [18, 11])

        self.assertEqual(req.reasoning_tokens, 7)
        self.assertTrue(req._is_reasoning_over)

    def test_disagg_handoff_can_start_multi_token_selected_end(self):
        req = _make_req(terminate_after=99)
        req.require_reasoning = True
        req.sampling_params.custom_params = {
            REQUEST_REASONING_END_TOKEN_IDS_KEY: [17, 18]
        }
        processor = _make_processor()
        processor.model_config.request_selectable_think_end_id_sequences = [
            [7, 8],
            [17, 18],
        ]

        _commit_disagg_handoff(req, processor, 17)
        self.assertEqual(req.reasoning_tokens, 1)
        self.assertFalse(req._is_reasoning_over)

        processor._maybe_update_reasoning_tokens(req, 18)

        self.assertEqual(req.reasoning_tokens, 2)
        self.assertTrue(req._is_reasoning_over)

    def test_unforced_reply_that_opens_thinking_counts_reasoning(self):
        """Adaptive thinking is not forced, so the model emits the start tag itself;
        that reasoning must be counted rather than reported as 0."""
        req = _make_req(terminate_after=99)
        processor = _make_processor()
        processor.model_config.think_end_ids = [9]
        processor.model_config.self_opened_think_start_ids = [5]

        for token in [5, 10, 10, 9, 11, 11]:
            processor._maybe_update_reasoning_tokens(req, token)

        self.assertEqual(req.reasoning_tokens, 4)

    def test_unforced_reply_without_start_tag_has_no_reasoning(self):
        processor = _make_processor()
        processor.model_config.think_end_ids = [9]
        processor.model_config.self_opened_think_start_ids = [5]
        # A direct answer, and a multi-turn reply opening with a stray closer.
        for output in ([11, 5, 10, 9], [9, 11, 11]):
            req = _make_req(terminate_after=99)
            for token in output:
                processor._maybe_update_reasoning_tokens(req, token)
            self.assertEqual(req.reasoning_tokens, 0)

    def test_disagg_rebootstrap_does_not_recount_boundary(self):
        req = _make_req(terminate_after=99)
        req.require_reasoning = True
        req.sampling_params.custom_params = {REQUEST_REASONING_END_TOKEN_IDS_KEY: [17]}
        processor = _make_processor()
        processor.model_config.request_selectable_think_end_id_sequences = [
            [7],
            [17],
        ]

        # The kept output id 17 was counted before the retract.
        req.output_ids = [17]
        _commit_disagg_handoff(req, processor, 17, is_rebootstrap=True)

        self.assertEqual(req.output_ids, [17])
        self.assertEqual(req.reasoning_tokens, 0)
        self.assertFalse(req._is_reasoning_over)


class TestFinishedMambaSpecCheckpoint(CustomTestCase):
    def test_finished_checkpoint_boundaries(self):
        processor = replace(
            _make_processor(),
            tree_cache=SimpleNamespace(
                supports_mamba=lambda: True, request_mamba_only=False
            ),
        )
        cases = (
            ("grammar", [4], 1, 1, 0, False),
            ("zero_commit", [], 0, 1, 0, False),
            ("eos_or_stop", None, 1, 1, 0, False),
            ("length", None, 2, 1, 0, False),
            ("aligned", None, 3, 1, 0, True),
            ("grammar_aligned", [4, 5, 6], 3, 1, 0, True),
            ("two_non_draft", [4, 5, 6], 3, 2, 0, False),
            ("dedicated_slot", [4], 1, 1, 1, True),
            ("ping_pong_slots", [4], 1, 1, 2, True),
        )
        for name, retained, finish_len, non_draft, slots, expected in cases:
            with (
                self.subTest(case=name),
                get_context().override_server_args(strip_thinking_cache=False),
            ):
                req = _make_req(1)
                req.output_ids = [4, 5, 6]
                req.finished_len = finish_len
                req.kv.kv_committed_len = 3 + (
                    len(retained) if retained is not None else 2 + non_draft
                )
                req.kv.mamba_ping_pong_track_buffer = (
                    torch.arange(slots) if slots else None
                )
                result = _make_result(3, [3], [4, 5, 6])
                result.num_correct_drafts_per_req_cpu = [2]
                result.num_non_draft_tokens_per_req = non_draft
                if retained is None:
                    req.grammar = None
                else:
                    result.output_ids = [retained]
                self.assertEqual(
                    processor._mamba_can_cache_finished_req(req, result, 0), expected
                )

    def test_skip_checkpoint_survives_deferred_release(self):
        with get_context().override_server_args(
            speculative_algorithm="EAGLE",
            mamba_radix_cache_strategy="no_buffer",
            disable_overlap_schedule=True,
            disaggregation_decode_enable_offload_kvcache=True,
        ):
            req = _make_req(1)
            req.output_ids = [3]
            req.kv.kv_committed_len = 3
            req.kv.kv_allocated_len = 6
            req.kv.req_pool_idx = 0
            result = _make_result(3, [3], [4, 5, 6])
            batch = _FakeBatch([req])
            batch.mamba_track_mask_cpu = None
            tree = MagicMock()
            tree.supports_mamba.return_value = True
            tree.request_mamba_only = False
            tree.claim_kv_row.return_value = False
            tree.token_to_kv_pool_allocator.page_size = 1
            tree.logical_page_size = 1
            processor = replace(
                _make_processor(),
                tree_cache=tree,
                decode_offload_manager=SimpleNamespace(
                    offload_kv_cache=lambda req: True,
                    finalize_release_on_finish=lambda req: None,
                ),
            )
            tokens = _decode_output_ids(processor, result, batch)[0]
            req.output_ids.extend(tokens)
            req.update_finish_state(len(tokens))
            self.assertTrue(req.finished())

            processor._handle_finish_state_updated_req(req, batch, result, 0, None)
            self.assertTrue(req.skip_radix_cache_insert)
            self.assertFalse(req.kv.is_kv_released)
            release_kv_cache(req, tree, checkpoint=True)
            tree.checkpoint.assert_not_called()
            self.assertTrue(req.kv.is_kv_released)


if __name__ == "__main__":
    unittest.main()
