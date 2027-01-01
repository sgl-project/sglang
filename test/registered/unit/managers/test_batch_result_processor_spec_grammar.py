"""Unit tests for Spec V2 grammar truncation in resolve_output_ids.

The grammar-constrained spec path stops accepting at the grammar-terminating
token, so the over-drafted suffix is never committed to KV nor emitted.
"""

import unittest
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from typing import Callable, List, Optional, Tuple
from unittest.mock import MagicMock, Mock, patch

import torch
from llguidance import LLTokenizer, grammar_from

from sglang.srt.constrained.llguidance_backend import GuidanceGrammar
from sglang.srt.disaggregation.decode import DecodeRequest, DecodeTransferQueue
from sglang.srt.disaggregation.decode_schedule_batch_mixin import (
    ScheduleBatchDisaggregationDecodeMixin,
)
from sglang.srt.layers.logits_processor import (
    LogitsProcessorOutput,
    TokenCustomizedInfo,
)
from sglang.srt.managers.io_struct import decode_customized_info, row_output_ids
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_LENGTH
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.output_streamer import (
    SchedulerOutputStreamer,
)
from sglang.srt.managers.scheduler_components.request_list import (
    KeyedReqList,
    ListKind,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.common import release_kv_cache
from sglang.srt.mem_cache.decode_tracking import settle_decode_tracking
from sglang.srt.mem_cache.kv_weight_version_tracker import KvWeightVersionTracker
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import (
    REQUEST_REASONING_END_TOKEN_IDS_KEY,
    SamplingParams,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.verify_progress import VerifyProgress
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import (
    make_inflight_steps,
    release_only_retirer,
)
from sglang.test.test_utils import CustomTestCase, enter_scope, published_topology

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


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
        self.is_prefill_only = False
        self.forward_iter = 1
        self.decode_tracking = None

    def batch_size(self) -> int:
        return len(self.reqs)


def _make_processor() -> SchedulerBatchResultProcessor:
    return SchedulerBatchResultProcessor(
        is_generation=True,
        model_config=SimpleNamespace(
            think_end_ids=None,
            think_end_lookahead_id=None,
            self_opened_think_start_ids=None,
            think_start_ids=None,
            think_implicit_end_ids=None,
            request_selectable_think_end_id_sequences=None,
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
        tp_worker=SimpleNamespace(),
        spec_worker=SimpleNamespace(on_verify_complete_cpu=lambda *a, **k: None),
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


def _make_running_req(rid: str, terminate_after: Optional[int]) -> Req:
    """A streaming request mid-decode, its prompt committed. ``terminate_after``
    is its grammar's length, None for a request without one."""
    req = _make_req(terminate_after=0)
    req.rid = rid
    req.stream = True
    req.grammar = None if terminate_after is None else _FakeGrammar(terminate_after)
    req.kv.kv_committed_len = len(req.origin_input_ids)
    return req


class _RecordingAuxiliaryOutput:
    """A host auxiliary output that keeps the commits it is given."""

    def __init__(self):
        self.consumed = []

    def consume(self, batch, commits) -> None:
        self.consumed.append(list(commits))


class _DecodeRetire:
    """A processor that retires decode results into a real output streamer.

    ``outputs`` holds each payload sent, ``released`` each request released, and
    ``left`` the requests that are no longer in the batch.
    """

    def __init__(self, test: CustomTestCase):
        enter_scope(test, published_topology(ranks={"dp_rank": 0}))
        self.outputs = []
        self.released = []
        self.left = []
        tree_cache = SimpleNamespace(
            supports_mamba=lambda: False, request_mamba_only=False
        )
        metrics_reporter = Mock()
        metrics_reporter.num_generated_tokens = 0
        metrics_reporter.forward_ct_decode = 0
        retirer = release_only_retirer(tree_cache=tree_cache)
        retirer.release_observer = self.released.append
        self.processor = replace(
            _make_processor(),
            token_to_kv_pool_allocator=Mock(),
            tree_cache=tree_cache,
            metrics_reporter=metrics_reporter,
            output_streamer=SchedulerOutputStreamer(
                send_to_detokenizer=SimpleNamespace(send_output=self.outputs.append),
                tree_cache=None,
                server_args=SimpleNamespace(enable_lmcache=False),
                is_generation=True,
                spec_algorithm=SpeculativeAlgorithm.EAGLE,
                skip_tokenizer_init=False,
                enable_hicache_storage=lambda: False,
            ),
            request_retirer=retirer,
            still_in_batch=lambda req: not any(req is gone for gone in self.left),
        )

    def sent_tokens(self) -> List[Tuple[str, List[int], Optional[dict]]]:
        """(rid, tokens, finish reason) of every row sent, in order."""
        return [
            (rid, list(row_output_ids(output, i)), output.finished_reasons[i])
            for output in self.outputs
            for i, rid in enumerate(output.rids)
        ]


def _req_state(req: Req) -> dict:
    """What a decode step leaves on a request, apart from what it sent."""
    return dict(
        output_ids=list(req.output_ids),
        kv_committed_len=req.kv.kv_committed_len,
        finished_len=req.finished_len,
        grammar_finished=None if req.grammar is None else req.grammar.finished,
        grammar_accepted=None if req.grammar is None else list(req.grammar.accepted),
        spec_verify_ct=req.spec_verify_ct,
        spec_num_correct_drafts=req.spec_num_correct_drafts,
        spec_num_proposed_drafts=req.spec_num_proposed_drafts,
        customized_info=req.customized_info,
        send_token_offset=req.send_token_offset,
        finished_output=req.finished_output,
    )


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


class TestDisaggHandoffGrammar(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.processor = _make_processor()
        self.req = Req("handoff", "", [1, 2, 3], SamplingParams())
        self.tokenizer = LLTokenizer("byte")
        self.req.grammar = GuidanceGrammar(self.tokenizer, grammar_from("regex", "ab"))
        self.a, self.b = self.tokenizer.tokenize_str("ab")

    def test_repeated_prebuilt_only_relays_the_committed_token(self):
        req = self.req
        _commit_disagg_handoff(req, self.processor, self.a)
        # A pause can rebootstrap a transferred request before its first PREBUILT.
        req.reset_for_retract()
        _commit_disagg_handoff(req, self.processor, self.b, is_rebootstrap=True)
        batch = SimpleNamespace(
            reqs=[req],
            req_pool_indices=torch.tensor([0]),
            tree_cache=None,
            device="cpu",
            spec_algorithm=SpeculativeAlgorithm.NONE,
        )
        future_map = Mock()
        branches = []
        with patch(
            "sglang.srt.mem_cache.common.checkpoint_kv_cache",
            side_effect=lambda row, cache: branches.append(row.swa_branching_seqlen),
        ):
            for _ in range(2):
                req.swa_branching_seqlen = 2
                ScheduleBatchDisaggregationDecodeMixin.process_prebuilt(
                    batch, future_map
                )
                req.reset_for_retract()
        self.assertEqual(branches, [None, None])
        self.assertEqual(
            [
                call.args[1].bonus_tokens.item()
                for call in future_map.stash.call_args_list
            ],
            [self.a, self.a],
        )
        self.assertIsNone(req.to_finish)
        self.assertEqual(list(req.output_ids), [self.a])
        self.assertTrue(req.grammar.try_accept_tokens([self.b]))

    def test_terminal_handoff_preserves_grammar_stop(self):
        eos = self.tokenizer.eos_tokens[0]
        self.req.grammar = GuidanceGrammar(
            self.tokenizer, grammar_from("lark", f"start: <[{eos}]>")
        )
        _commit_disagg_handoff(self.req, self.processor, eos)
        self.assertTrue(self.req.grammar.is_terminated())

    def test_invalid_handoff_defers_abort_to_result_processing(self):
        _commit_disagg_handoff(self.req, self.processor, self.b)
        self.assertFalse(self.req.finished())
        self.req.update_finish_state()
        self.assertIsInstance(self.req.finished_reason, FINISH_ABORT)
        self.assertEqual(self.req.finished_reason.status_code, 500)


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


class TestVerifyProgress(CustomTestCase):
    def test_verify_range_excludes_the_root_and_grammar_suffix(self):
        # Two correct drafts, the bonus token and a clean root before verify.
        for retained, expected in (
            (0, (2, 2, 6)),
            (1, (3, 3, 6)),
            (2, (3, 4, 6)),
            (4, (3, 6, 6)),
        ):
            with self.subTest(retained=retained):
                req = _make_req(1)
                req.output_ids = [4, 5, 6, 7][:retained]
                result = _make_result(3, [4], [4, 5, 6, 7])
                result.num_correct_drafts_per_req_cpu = [2]
                result.num_non_draft_tokens_per_req = 2
                result.output_ids = [req.output_ids]
                self.assertEqual(
                    VerifyProgress.from_result(req, result, 0),
                    VerifyProgress(*expected),
                )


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
                req.finished_reason = FINISH_LENGTH(length=finish_len)
                batch = _FakeBatch([req])
                batch.token_to_kv_pool_allocator = SimpleNamespace(
                    state=SimpleNamespace(tracks_decode_state=False)
                )
                checkpoint = settle_decode_tracking(
                    processor.tree_cache,
                    req,
                    batch,
                    0,
                    verify=VerifyProgress.from_result(req, result, 0),
                )
                self.assertEqual(checkpoint, expected)
                self.assertEqual(req.skip_radix_cache_insert, not expected)

    def test_stateless_verify_skips_progress_even_on_finish(self):
        retire = _DecodeRetire(self)
        finished = _make_running_req("finished", terminate_after=2)
        live = _make_running_req("live", terminate_after=None)
        batch = _FakeBatch([finished, live])
        result = _make_result(4, [3, 2], [101, 102, 103, 0, 201, 202, 0, 0])
        with patch.object(VerifyProgress, "from_result") as progress:
            retire.processor.process_batch_result_decode(batch, result)
            progress.assert_not_called()
        self.assertTrue(finished.finished())
        self.assertFalse(live.finished())

    def test_existing_request_veto_is_preserved(self):
        req = _make_req(1)
        req.finished_reason = FINISH_ABORT()
        req.skip_radix_cache_insert = True
        self.assertFalse(
            settle_decode_tracking(
                None,
                req,
                _FakeBatch([req]),
                0,
                verify=None,
            )
        )
        self.assertTrue(req.skip_radix_cache_insert)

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
            batch.decode_tracking = None
            tree = MagicMock()
            tree.supports_mamba.return_value = True
            tree.request_mamba_only = False
            tree.claim_kv_row.return_value = False
            tree.token_to_kv_pool_allocator.page_size = 1
            tree.logical_page_size = 1
            processor = replace(
                _make_processor(),
                tree_cache=tree,
                decode_offload_manager=Mock(),
            )
            tokens = _decode_output_ids(processor, result, batch)[0]
            req.output_ids.extend(tokens)
            req.update_finish_state(len(tokens))
            self.assertTrue(req.finished())

            releases = []
            processor._handle_finish_state_updated_req(
                req, batch, result, 0, None, release_ops=releases
            )
            self.assertTrue(req.skip_radix_cache_insert)
            processor.decode_offload_manager.offload_kv_cache.assert_not_called()
            self.assertEqual(len(releases), 1)
            releases[0]()
            processor.decode_offload_manager.offload_kv_cache.assert_called_once_with(
                req
            )
            processor.decode_offload_manager.finalize_release_on_finish.assert_called_once_with(
                req
            )
            self.assertFalse(req.kv.is_kv_released)
            release_kv_cache(req, tree, checkpoint=True)
            tree.checkpoint.assert_not_called()
            self.assertTrue(req.kv.is_kv_released)


class TestEmitDecodeOutput(CustomTestCase):
    """emit_decode_output sends a queued spec result ahead of its retire."""

    def test_only_ongoing_offload_can_be_deferred(self):
        for emit in (False, True):
            retire = _DecodeRetire(self)
            with (
                self.subTest(emit=emit),
                get_context().override_server_args(
                    disaggregation_decode_enable_offload_kvcache=True,
                ),
            ):
                manager = Mock()
                processor = replace(retire.processor, decode_offload_manager=manager)
                finished = _make_running_req("finished", terminate_after=2)
                live = _make_running_req("live", terminate_after=None)
                batch = _FakeBatch([finished, live])
                result = _make_result(4, [3, 2], [101, 102, 103, 0, 201, 202, 0, 0])
                if emit:
                    processor.emit_decode_output(result, batch)
                processor.process_batch_result_decode(batch, result)
                manager.offload_kv_cache.assert_called_once_with(finished)
                manager.finalize_release_on_finish.assert_called_once_with(finished)
                manager.offload_incremental.assert_called_once_with(live)
                self.assertEqual(len(retire.outputs), 1)

    def _retire_whole_and_split(
        self, build: Callable[[], Tuple[List[Req], GenerationBatchResult]]
    ) -> Tuple[_DecodeRetire, List[Req], GenerationBatchResult]:
        """Retire ``build``'s result whole, then a second copy as an early emit
        followed by its retire, and check both sent and left the same. Returns the
        split run."""
        whole = _DecodeRetire(self)
        whole_reqs, whole_result = build()
        whole.processor.process_batch_result_decode(
            _FakeBatch(whole_reqs), whole_result
        )

        split = _DecodeRetire(self)
        reqs, result = build()
        batch = _FakeBatch(reqs)
        committed_lens = [req.kv.kv_committed_len for req in reqs]
        split.processor.emit_decode_output(result, batch)
        # The emit sent the step and settled nothing that holds memory.
        self.assertEqual(len(split.outputs), 1)
        self.assertEqual(split.released, [])
        self.assertEqual([req.kv.kv_committed_len for req in reqs], committed_lens)
        split.processor.process_batch_result_decode(batch, result)

        self.assertEqual(split.outputs, whole.outputs)
        self.assertEqual(
            [_req_state(req) for req in reqs], [_req_state(req) for req in whole_reqs]
        )
        self.assertEqual(
            [req.rid for req in split.released], [req.rid for req in whole.released]
        )
        return split, reqs, result

    def test_running_requests_stream_once(self):
        """Grammar-truncated and plain rows go out at the emit; a row whose
        request already left sends nothing."""

        def build():
            reqs = [
                _make_running_req("grammar", terminate_after=99),
                _make_running_req("plain", terminate_after=None),
            ]
            return reqs, _make_result(4, [3, 2], [101, 102, 103, 0, 201, 202, 0, 0])

        split, reqs, _ = self._retire_whole_and_split(build)

        self.assertEqual(
            split.sent_tokens(),
            [("grammar", [101, 102, 103], None), ("plain", [201, 202], None)],
        )
        self.assertEqual([req.kv.kv_committed_len for req in reqs], [6, 5])
        self.assertEqual(split.released, [])

    def test_finishing_request_streams_its_finish_before_its_release(self):
        """The grammar ends inside the accepted run: the emit sends the kept
        tokens with the finish reason, and the retire releases the request."""

        def build():
            reqs = [_make_running_req("done", terminate_after=2)]
            return reqs, _make_result(4, [3], [101, 102, 103, 0])

        split, reqs, _ = self._retire_whole_and_split(build)

        [(rid, tokens, finish_reason)] = split.sent_tokens()
        self.assertEqual((rid, tokens), ("done", [101, 102]))
        self.assertEqual(finish_reason, reqs[0].finished_reason.to_json())
        self.assertTrue(reqs[0].grammar.finished)
        self.assertEqual(split.released, reqs)

    def test_aborted_request_streams_its_abort(self):
        """An abort that landed before the launch finishes the request at the
        emit, with the reason the whole retire reports."""

        def build():
            reqs = [_make_running_req("aborted", terminate_after=99)]
            reqs[0].to_finish = FINISH_ABORT("client disconnected")
            return reqs, _make_result(4, [2], [101, 102, 0, 0])

        split, reqs, _ = self._retire_whole_and_split(build)

        [(_, _, finish_reason)] = split.sent_tokens()
        self.assertIsInstance(reqs[0].finished_reason, FINISH_ABORT)
        self.assertEqual(finish_reason, reqs[0].finished_reason.to_json())
        self.assertEqual(split.released, reqs)

    def test_customized_info_and_auxiliary_output_go_out_with_the_emit(self):
        """Typed per-token values and the step's auxiliary output are collected
        once, for the tokens the emit commits."""
        auxiliary_outputs = []

        def build():
            reqs = [_make_running_req("probed", terminate_after=99)]
            result = _make_result(4, [2], [101, 102, 0, 0])
            result.logits_output = LogitsProcessorOutput(
                next_token_logits=None,
                customized_info={
                    "probe": TokenCustomizedInfo(torch.tensor([[0.25, 0.5, 0.75, 1.0]]))
                },
            )
            result.auxiliary_host_output = _RecordingAuxiliaryOutput()
            auxiliary_outputs.append(result.auxiliary_host_output)
            return reqs, result

        split, reqs, _ = self._retire_whole_and_split(build)

        [output] = split.outputs
        self.assertEqual(
            decode_customized_info(output.customized_info), {"probe": [[0.25, 0.5]]}
        )
        whole_auxiliary, split_auxiliary = auxiliary_outputs
        self.assertEqual(len(split_auxiliary.consumed), 1)
        self.assertEqual(split_auxiliary.consumed, whole_auxiliary.consumed)
        self.assertEqual(split_auxiliary.consumed[0][0].token_ids, (101, 102))

    def test_second_emit_sends_nothing(self):
        retire = _DecodeRetire(self)
        req = _make_running_req("once", terminate_after=99)
        batch = _FakeBatch([req])
        result = _make_result(4, [2], [101, 102, 0, 0])

        retire.processor.emit_decode_output(result, batch)
        retire.processor.emit_decode_output(result, batch)

        self.assertEqual(retire.sent_tokens(), [("once", [101, 102], None)])
        self.assertEqual(list(req.output_ids), [101, 102])
        self.assertEqual(req.spec_verify_ct, 1)

    def test_result_the_emit_refuses_is_retired_whole(self):
        """Without a grammar in the batch, or with output only the retire
        attaches, the emit leaves the result and its requests untouched."""

        def not_decode(batch, result, req):
            batch.forward_mode = SimpleNamespace(is_decode=lambda: False)

        def no_grammar(batch, result, req):
            batch.has_grammar = False

        def no_speculation(batch, result, req):
            batch.spec_algorithm = SpeculativeAlgorithm.NONE

        def batch_logprobs(batch, result, req):
            batch.return_logprob = True

        def hidden_states(batch, result, req):
            req.return_hidden_states = True

        def custom_logit_processor(batch, result, req):
            req.custom_logit_processor = "processor"

        def untyped_customized_info(batch, result, req):
            result.logits_output = LogitsProcessorOutput(
                next_token_logits=None, customized_info={"grounding": [None]}
            )

        def weight_version_record(batch, result, req):
            result.kv_weight_version_record = object()

        for refuse in (
            not_decode,
            no_grammar,
            no_speculation,
            batch_logprobs,
            hidden_states,
            custom_logit_processor,
            untyped_customized_info,
            weight_version_record,
        ):
            with self.subTest(case=refuse.__name__):
                retire = _DecodeRetire(self)
                req = _make_running_req("whole", terminate_after=99)
                batch = _FakeBatch([req])
                result = _make_result(4, [2], [101, 102, 0, 0])
                refuse(batch, result, req)

                retire.processor.emit_decode_output(result, batch)

                self.assertFalse(result.output_emitted)
                self.assertEqual(retire.outputs, [])
                self.assertEqual(list(req.output_ids), [])
                self.assertEqual(req.grammar.accepted, [])

    def test_retire_raises_when_its_rows_differ_from_the_emitted_rows(self):
        retire = _DecodeRetire(self)
        req = _make_running_req("left", terminate_after=99)
        batch = _FakeBatch([req])
        result = _make_result(4, [2], [101, 102, 0, 0])
        retire.processor.emit_decode_output(result, batch)

        retire.left.append(req)

        with self.assertRaises(RuntimeError):
            retire.processor.process_batch_result_decode(batch, result)

    def test_emit_raises_when_streaming_first_would_shorten_the_owned_kv(self):
        """A request that finishes without a stop position owns all the KV it
        committed; one that committed past its output cannot be streamed first."""
        retire = _DecodeRetire(self)
        req = _make_running_req("ahead", terminate_after=99)
        req.to_finish = FINISH_ABORT("client disconnected")
        req.kv.kv_committed_len += 1
        batch = _FakeBatch([req])
        result = _make_result(4, [2], [101, 102, 0, 0])

        with self.assertRaises(RuntimeError):
            retire.processor.emit_decode_output(result, batch)

        self.assertEqual(retire.outputs, [])


class _StreamModule:
    """Stands for the scheduler's device module: tracks the current stream."""

    def __init__(self, current: str) -> None:
        self.current = current

    @contextmanager
    def StreamContext(self, stream: str):
        previous, self.current = self.current, stream
        try:
            yield
        finally:
            self.current = previous


class TestSamplingBarrierOutput(CustomTestCase):
    """The sampling barrier streams queued results only on a scheduler that opts in."""

    def _run_barrier(self, scheduler_cls) -> Tuple[_DecodeRetire, Req, object]:
        """Runs the barrier as the worker's sample does, under the forward
        stream; ``sent_on`` holds the current stream at each payload sent."""
        retire = _DecodeRetire(self)
        req = _make_running_req("queued", terminate_after=99)
        result = _make_result(4, [2], [101, 102, 0, 0])
        scheduler = scheduler_cls.__new__(scheduler_cls)
        scheduler.batch_result_processor = retire.processor
        scheduler.inflight_steps = make_inflight_steps((_FakeBatch([req]), result))
        self.streams = _StreamModule(current="forward")
        scheduler.device_module = self.streams
        scheduler.schedule_stream = "schedule"
        self.sent_on = []
        sender = retire.processor.output_streamer.send_to_detokenizer
        send_output = sender.send_output

        def send_and_record_stream(output) -> None:
            self.sent_on.append(self.streams.current)
            send_output(output)

        sender.send_output = send_and_record_stream

        scheduler._sampling_barrier()

        return retire, req, result

    def test_stock_scheduler_only_advances_the_grammar(self):
        retire, req, result = self._run_barrier(Scheduler)

        self.assertEqual(req.grammar.accepted, [101, 102])
        self.assertFalse(result.output_emitted)
        self.assertEqual(retire.outputs, [])

    def test_scheduler_that_opts_in_streams_the_queued_result(self):
        class _EmittingScheduler(Scheduler):
            def _emits_output_at_grammar_barrier(self) -> bool:
                return True

        retire, req, result = self._run_barrier(_EmittingScheduler)

        self.assertEqual(req.grammar.accepted, [101, 102])
        self.assertEqual(retire.sent_tokens(), [("queued", [101, 102], None)])

    def test_barrier_streams_on_the_schedule_stream(self):
        """A streamer's device work at stream time must not queue on the forward
        stream behind the verify the barrier runs inside."""

        class _EmittingScheduler(Scheduler):
            def _emits_output_at_grammar_barrier(self) -> bool:
                return True

        self._run_barrier(_EmittingScheduler)

        self.assertEqual(self.sent_on, ["schedule"])
        self.assertEqual(self.streams.current, "forward")

    def test_adaptive_tier_switch_and_target_only_accumulate_proposed_drafts(self):
        """Proposed drafts are accumulated per verify step from each step's
        launched draft width, unaffected by adaptive tier switches inside
        ``on_verify_complete_cpu`` or target-only rounds, and match across
        Python's TokenizerManager and Rust's SchedulerOutputStreamer."""
        from sglang.srt.managers.tokenizer_manager import TokenizerManager

        with get_context().override_server_args(
            speculative_algorithm="EAGLE",
            speculative_num_draft_tokens=5,
        ):
            retire = _DecodeRetire(self)
            req = _make_running_req("adaptive", terminate_after=None)
            req.sampling_params.max_new_tokens = 7

            # Simulate the adaptive controller mutating speculative_num_draft_tokens
            # inside on_verify_complete_cpu before _record_spec_verify runs.
            def switch_tier(*_args, **_kwargs):
                get_context().override(
                    "adaptive_spec.restore",
                    speculative_num_draft_tokens=2,
                )

            retire.processor.model_worker.on_verify_complete_cpu = switch_tier

            # Round 1: launched at draft width 5 (4 proposals), 3 drafts + 1 bonus accepted.
            step1 = _make_result(5, [4], [11, 12, 13, 14, 0])
            retire.processor.process_batch_result_decode(_FakeBatch([req]), step1)
            self.assertEqual(req.spec_verify_ct, 1)
            self.assertEqual(req.spec_num_correct_drafts, 3)
            self.assertEqual(req.spec_num_proposed_drafts, 4)

            # Round 2: launched at draft width 2 (1 proposal), 1 draft + 1 bonus accepted.
            retire.processor.model_worker.on_verify_complete_cpu = lambda *_, **__: None
            step2 = _make_result(2, [2], [15, 16])
            retire.processor.process_batch_result_decode(_FakeBatch([req]), step2)
            self.assertEqual(req.spec_verify_ct, 2)
            self.assertEqual(req.spec_num_correct_drafts, 4)
            self.assertEqual(req.spec_num_proposed_drafts, 5)

            # Round 3: target-only round (0 proposals, 1 bonus token finishes max_new_tokens=7).
            class _TargetOnlyResult(GenerationBatchResult):
                @property
                def has_draft_proposals(self) -> bool:
                    return False

            step3 = _TargetOnlyResult(
                next_token_ids=torch.tensor([17], dtype=torch.long),
                accept_lens=torch.tensor([1], dtype=torch.long),
                speculative_num_draft_tokens=1,
            )
            retire.processor.process_batch_result_decode(_FakeBatch([req]), step3)
            self.assertTrue(req.finished())
            self.assertEqual(req.spec_verify_ct, 3)
            self.assertEqual(req.spec_target_only_ct, 1)
            self.assertEqual(req.spec_num_correct_drafts, 4)
            self.assertEqual(req.spec_num_proposed_drafts, 5)

            last_output = retire.outputs[-1]
            self.assertEqual(last_output.spec_num_proposed_drafts, [5])

            rust_stats = retire.processor.output_streamer.get_request_stats(
                req, completion_tokens=last_output.completion_tokens[0]
            )
            python_meta = {}
            TokenizerManager._calculate_spec_decoding_metrics(
                None,
                python_meta,
                last_output,
                0,
                last_output.request_stats[0],
            )
            for key in (
                "spec_verify_ct",
                "spec_target_only_ct",
                "spec_num_correct_drafts",
                "spec_num_proposed_drafts",
                "spec_accept_rate",
                "spec_accept_length",
                "spec_correct_drafts_histogram",
            ):
                self.assertEqual(python_meta[key], rust_stats[key], key)
            self.assertEqual(python_meta["spec_num_proposed_drafts"], 5)
            self.assertAlmostEqual(python_meta["spec_accept_rate"], 4 / 5)
            self.assertAlmostEqual(python_meta["spec_accept_length"], 7 / 3)


if __name__ == "__main__":
    unittest.main()
