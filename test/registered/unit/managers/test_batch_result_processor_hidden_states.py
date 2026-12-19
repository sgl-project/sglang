import unittest
from contextlib import nullcontext
from dataclasses import replace
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.logits_processor import (
    LogitsProcessorOutput,
    SamplingMaskOutput,
    SamplingMaskStatus,
)
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_MATCHED_TOKEN
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.request_list import (
    KeyedReqList,
    ListKind,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestOutcome
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq, release_only_retirer
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=7, suite="base-a-test-cpu")


def _make_processor(case, server_mode: str = "full") -> SchedulerBatchResultProcessor:
    # The server-side hidden-state ceiling is a bag leaf.
    override = get_context().override_server_args(
        enable_return_hidden_states=True,
        return_hidden_states_mode=server_mode,
    )
    override.install()
    case.addCleanup(override.restore)
    metrics_reporter = Mock()
    metrics_reporter.num_generated_tokens = 0
    metrics_reporter.forward_ct_decode = 0
    # A tree that leases no state slots ahead of the checkpoints.
    tree_cache = SimpleNamespace(
        lease_checkpoint_state_slots=lambda reqs: nullcontext()
    )
    return SchedulerBatchResultProcessor(
        is_generation=True,
        model_config=SimpleNamespace(
            think_end_ids=None, self_opened_think_start_ids=None
        ),
        token_to_kv_pool_allocator=Mock(),
        tree_cache=tree_cache,
        hisparse_coordinator=None,
        req_to_token_pool=None,
        kv_weight_version_tracker=None,
        decode_offload_manager=None,
        metrics_collector=None,
        metrics_reporter=metrics_reporter,
        draft_worker=None,
        model_worker=Mock(),
        logprob_result_processor=None,
        output_streamer=Mock(),
        beam_coordinator=Mock(),
        request_retirer=release_only_retirer(tree_cache=tree_cache),
        abort_request=lambda *args, **kwargs: None,
        still_in_batch=lambda req: True,
        prefill_launched_reqs=KeyedReqList(ListKind.PREFILL_LAUNCHED),
    )


class TestPrefillEmbeddingResults(CustomTestCase):
    def test_failed_kv_load_discarded_with_mixed_embedding_formats(self):
        reason = FINISH_ABORT("External KV cache load failed", 503)
        reqs = [
            FakeReq(
                encoding_format=encoding_format,
                discard_output_reason=discard_reason,
                is_retracted=False,
                embedding=None,
                pooled_hidden_state=None,
                return_pooled_hidden_states=True,
                output_ids=[],
                time_stats=Mock(),
                update_finish_state=Mock(),
                finished_reason=None,
                finished=lambda: True,
                kv=SimpleNamespace(
                    holds_kv=True, holds_mamba=False, retraction_backup=None
                ),
            )
            for encoding_format, discard_reason in (
                ("tensor", reason),
                ("tensor", None),
                ("float", None),
            )
        ]
        for req in reqs:
            req.request_finish = MethodType(Req.request_finish, req)
        batch = SimpleNamespace(
            reqs=reqs,
            chunked_req=None,
            return_logprob=False,
            prefill_stats=None,
        )
        result = SimpleNamespace(
            copy_done=None,
            embeddings=torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
            pooled_hidden_states=torch.tensor([[7.0], [8.0], [9.0]]),
            can_run_cuda_graph=False,
        )
        processor = replace(_make_processor(self), is_generation=False)

        with patch(
            "sglang.srt.managers.scheduler_components.request_retirer.release_kv_cache"
        ) as release:
            processor.process_batch_result_prefill(batch, result)

        discarded, tensor_req, float_req = reqs
        self.assertIs(discarded.to_finish, reason)
        self.assertIsNone(discarded.embedding)
        self.assertIsNone(discarded.pooled_hidden_state)
        self.assertEqual(discarded.output_ids, [])
        discarded.update_finish_state.assert_called_once_with(0)
        release.assert_any_call(discarded, processor.tree_cache, checkpoint=False)
        torch.testing.assert_close(tensor_req.embedding, torch.tensor([3.0, 4.0]))
        self.assertEqual(float_req.embedding, [5.0, 6.0])
        for req, hidden_state in ((tensor_req, [8.0]), (float_req, [9.0])):
            torch.testing.assert_close(
                req.pooled_hidden_state, torch.tensor(hidden_state)
            )
            self.assertEqual(req.output_ids, [0])
            release.assert_any_call(req, processor.tree_cache, checkpoint=True)


class TestSamplingMaskMaterialization(CustomTestCase):
    def test_selected_and_support_modes_share_one_batch(self):
        output = LogitsProcessorOutput(
            next_token_logits=None,
            sampling_mask_output=SamplingMaskOutput(
                token_ids=torch.tensor([[7, 8], [9, 10]], dtype=torch.int32),
                lengths=torch.tensor([2, 2]),
                selected_logprobs=torch.tensor([-0.5, -0.25]),
                support_logprobs=torch.tensor([[-0.25, -1.5]]),
                statuses=torch.tensor([SamplingMaskStatus.OK, SamplingMaskStatus.OK]),
            ),
        )
        SchedulerBatchResultProcessor.materialize_sampling_mask_output(
            reqs=[
                SimpleNamespace(
                    return_sampling_mask=True,
                    sampling_logprobs_mode="selected",
                ),
                SimpleNamespace(
                    return_sampling_mask=True,
                    sampling_logprobs_mode="support",
                ),
            ],
            output=output,
        )
        self.assertEqual(
            [row.tolist() for row in output.next_token_sampling_mask_idx],
            [[7, 8], [9, 10]],
        )
        self.assertEqual(
            [row.tolist() for row in output.next_token_sampling_logprobs],
            [[-0.5], [-0.25, -1.5]],
        )


class _PrefillReq(FakeReq):
    def __init__(self, *, rid: str, return_hidden_states):
        self.rid = rid
        self.return_hidden_states = return_hidden_states
        self.hidden_states = []
        self.is_retracted = False
        self.output_ids = []
        self.time_stats = Mock()
        self.return_logprob = False
        self.return_sampling_mask = False
        self.grammar = None
        self.require_reasoning = False
        self.customized_info = None
        self.beam_group = None
        self.discard_output_reason = None
        self.finished_reason = None

    def finished(self):
        return False

    def update_finish_state(self):
        return None


class _DecodeReq(FakeReq):
    request_finish = Req.request_finish

    def __init__(self):
        self.return_hidden_states = "last"
        self.hidden_states = []
        self.output_ids = []
        self.finished_len = None
        self.finished_reason = None
        self.is_retracted = False
        self.return_logprob = False
        self.return_sampling_mask = False
        self.grammar = None
        self.beam_group = None
        self.time_stats = Mock()
        self.kv = SimpleNamespace(
            holds_kv=True, holds_mamba=False, retraction_backup=None
        )

    def finished(self):
        return self.finished_len is not None

    def update_finish_state(self, new_accept_len):
        if len(self.output_ids) >= 6:
            self.finished_len = 5


class TestPrefillHiddenStateOffsets(CustomTestCase):
    def test_active_middle_chunk_advances_before_new_last_request(self):
        cases = (
            (
                "full",
                CaptureHiddenMode.FULL,
                torch.tensor([[10.0], [11.0], [20.0], [21.0], [22.0]]),
            ),
            (
                "last",
                CaptureHiddenMode.LAST,
                torch.tensor([[11.0], [22.0]]),
            ),
        )

        for server_mode, capture_mode, hidden_states in cases:
            with self.subTest(server_mode=server_mode):
                middle = _PrefillReq(rid="middle", return_hidden_states=False)
                last = _PrefillReq(rid="last", return_hidden_states="last")
                batch = SimpleNamespace(
                    reqs=[middle, last],
                    chunked_req=middle,
                    decoding_reqs=[],
                    return_logprob=False,
                    return_hidden_states=True,
                    return_hidden_states_mode=capture_mode,
                    spec_info=None,
                    prefill_stats=None,
                    dp_cooperation_info=None,
                )
                result = SimpleNamespace(
                    copy_done=None,
                    auxiliary_host_output=None,
                    routed_experts_output=None,
                    indexer_topk_output=None,
                    kv_weight_version_record=None,
                    logits_output=SimpleNamespace(
                        hidden_states=hidden_states,
                        customized_info=None,
                        sampling_mask_output=None,
                    ),
                    next_token_ids=torch.tensor([0, 1]),
                    extend_input_len_per_req=[2, 3],
                    extend_logprob_start_len_per_req=None,
                    output_ids=None,
                    can_run_cuda_graph=False,
                    skipped_output_comm=False,
                )
                processor = _make_processor(self, server_mode)

                with (
                    patch(
                        "sglang.srt.managers.scheduler_components."
                        "batch_result_processor.checkpoint_kv_cache"
                    ),
                    patch(
                        "sglang.srt.managers.scheduler_components."
                        "batch_result_processor.get_memory",
                        return_value=SimpleNamespace(enable_hisparse=False),
                    ),
                ):
                    processor.process_batch_result_prefill(batch, result)

                self.assertEqual(middle.hidden_states, [])
                self.assertEqual(last.hidden_states, [[22.0]])


class TestRowsStillInBatch(CustomTestCase):
    def test_only_rows_still_in_batch_commit(self):
        """A request that left the batch after launch gets no token, hidden state,
        logprob or streamed row, yet the row still in the batch reads its own slice
        of the step's result."""
        self._check_prefill()
        self._check_decode()

    def _check_prefill(self):
        cases = (
            (
                "full",
                CaptureHiddenMode.FULL,
                torch.tensor([[10.0], [11.0], [20.0], [21.0], [22.0]]),
            ),
            ("last", CaptureHiddenMode.LAST, torch.tensor([[11.0], [22.0]])),
        )

        for server_mode, capture_mode, hidden_states in cases:
            with self.subTest(server_mode=server_mode):
                left = _PrefillReq(rid="left", return_hidden_states="last")
                kept = _PrefillReq(rid="kept", return_hidden_states="last")
                batch = SimpleNamespace(
                    reqs=[left, kept],
                    chunked_req=None,
                    decoding_reqs=[],
                    return_logprob=False,
                    return_hidden_states=True,
                    return_hidden_states_mode=capture_mode,
                    spec_info=None,
                    prefill_stats=None,
                    dp_cooperation_info=None,
                )
                result = SimpleNamespace(
                    copy_done=None,
                    auxiliary_host_output=None,
                    routed_experts_output=None,
                    indexer_topk_output=None,
                    kv_weight_version_record=None,
                    logits_output=SimpleNamespace(
                        hidden_states=hidden_states,
                        customized_info=None,
                        sampling_mask_output=None,
                    ),
                    next_token_ids=torch.tensor([7, 8]),
                    extend_input_len_per_req=[2, 3],
                    extend_logprob_start_len_per_req=None,
                    output_ids=None,
                    can_run_cuda_graph=False,
                    skipped_output_comm=False,
                )
                processor = replace(
                    _make_processor(self, server_mode),
                    still_in_batch=lambda req, kept=kept: req is kept,
                )

                with (
                    patch(
                        "sglang.srt.managers.scheduler_components."
                        "batch_result_processor.checkpoint_kv_cache"
                    ),
                    patch(
                        "sglang.srt.managers.scheduler_components."
                        "batch_result_processor.get_memory",
                        return_value=SimpleNamespace(enable_hisparse=False),
                    ),
                ):
                    processor.process_batch_result_prefill(batch, result)

                self.assertEqual(left.output_ids, [])
                self.assertEqual(left.hidden_states, [])
                self.assertEqual(kept.output_ids, [8])
                self.assertEqual(kept.hidden_states, [[22.0]])
                processor.output_streamer.stream_output.assert_called_once_with(
                    [kept], False, None
                )

    def _check_decode(self):
        left = _DecodeReq()
        kept = _DecodeReq()
        for req in (left, kept):
            req.return_hidden_states = False
            req.return_logprob = True
        batch = SimpleNamespace(
            reqs=[left, kept],
            forward_mode=ForwardMode.DECODE,
            return_logprob=True,
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
            batch_size=lambda: 2,
            forward_iter=1,
        )
        result = GenerationBatchResult(
            logits_output=LogitsProcessorOutput(
                next_token_logits=None,
                next_token_logprobs=torch.tensor([-1.0, -2.0]),
            ),
            next_token_ids=torch.tensor([7, 8]),
        )
        processor = replace(
            _make_processor(self),
            still_in_batch=lambda req: req is kept,
            logprob_result_processor=Mock(),
        )

        with (
            patch.object(
                SchedulerBatchResultProcessor, "_maybe_update_reasoning_tokens"
            ),
            patch.object(
                SchedulerBatchResultProcessor, "_handle_finish_state_updated_req"
            ),
        ):
            processor.process_batch_result_decode(batch, result)

        self.assertEqual(left.output_ids, [])
        self.assertEqual(kept.output_ids, [8])
        append = processor.logprob_result_processor.append_output_token_logprobs
        append.assert_called_once()
        args, kwargs = append.call_args
        self.assertEqual(args, (kept, 8, -2.0))
        self.assertEqual(kwargs["row"], 1)
        processor.beam_coordinator.commit_decode.assert_called_once_with(
            [kept], batch.forward_iter
        )
        processor.output_streamer.stream_output.assert_called_once_with([kept], True)


class TestSamplingMaskStatusErrors(CustomTestCase):
    def test_decode_abort_releases_cache_without_committing_token(self):
        processor = _make_processor(self)
        req = _DecodeReq()
        req.rid = "decode-abort"
        req.output_ids = [7]
        req.return_sampling_mask = True
        req.multimodal_inputs = None
        req.update_finish_state = Mock()
        batch = SimpleNamespace(
            reqs=[req],
            forward_mode=ForwardMode.DECODE,
            return_logprob=False,
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
            batch_size=lambda: 1,
            forward_iter=1,
        )
        result = GenerationBatchResult(
            logits_output=LogitsProcessorOutput(
                next_token_logits=None,
                next_token_sampling_mask_status=[SamplingMaskStatus.OVERFLOW],
            ),
            next_token_ids=torch.tensor([8]),
        )
        with patch(
            "sglang.srt.managers.scheduler_components.request_retirer.release_kv_cache"
        ) as release:
            processor.process_batch_result_decode(batch, result)

        self.assertEqual(req.output_ids, [7])
        self.assertEqual(req.to_finish.status_code, 400)
        req.update_finish_state.assert_called_once_with(0)
        processor.model_worker.prepare_for_kv_cache_release.assert_called_once_with(req)
        release.assert_called_once_with(req, processor.tree_cache, checkpoint=False)
        processor.output_streamer.stream_output.assert_called_once_with([req], False)


class _TerminateOnFirstToken:
    """A grammar the first accepted token terminates, or rejects."""

    def __init__(self, reject: bool):
        self.reject = reject
        self.accepted = []
        self.finished = False

    def accept_token(self, token_id: int):
        if self.reject:
            raise ValueError(f"Tokens not accepted: {token_id}")
        self.accepted.append(token_id)

    def is_terminated(self) -> bool:
        return bool(self.accepted)


class TestNonSpecDecodeGrammar(CustomTestCase):
    """Non-spec decode advances the grammar before the row's finish check."""

    def _decode_one_token(self, grammar):
        sp = SamplingParams(max_new_tokens=16, temperature=0)
        sp.normalize(None)
        req = Req(
            rid="r",
            origin_input_text="",
            origin_input_ids=[1, 2, 3],
            sampling_params=sp,
        )
        req.output_ids = [5]
        req.grammar = grammar
        batch = SimpleNamespace(
            reqs=[req],
            forward_mode=ForwardMode.DECODE,
            return_logprob=False,
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
            batch_size=lambda: 1,
            forward_iter=1,
        )
        result = GenerationBatchResult(
            logits_output=LogitsProcessorOutput(next_token_logits=None),
            next_token_ids=torch.tensor([8]),
        )
        with (
            patch.object(
                SchedulerBatchResultProcessor, "_maybe_update_reasoning_tokens"
            ),
            patch.object(
                SchedulerBatchResultProcessor, "_handle_finish_state_updated_req"
            ),
        ):
            processor = _make_processor(self)
            processor.tree_cache.finish = Mock()
            processor.process_batch_result_decode(batch, result)
        return req, processor

    def test_grammar_terminating_token_finishes_its_own_step(self):
        # Token 8 is in no stop set: only the grammar ends the request.
        req, processor = self._decode_one_token(_TerminateOnFirstToken(reject=False))

        self.assertEqual(req.output_ids, [5, 8])
        self.assertEqual(req.grammar.accepted, [8])
        self.assertIsInstance(req.finished_reason, FINISH_MATCHED_TOKEN)
        self.assertEqual(req.finished_reason.matched, 8)
        self.assertTrue(req.grammar.finished)
        self.assertEqual(processor.metrics_reporter.num_generated_tokens, 1)

    def test_rejected_token_aborts_its_own_step_released_without_checkpoint(self):
        req, processor = self._decode_one_token(_TerminateOnFirstToken(reject=True))

        self.assertEqual(req.output_ids, [5])
        self.assertIsInstance(req.finished_reason, FINISH_ABORT)
        self.assertTrue(req.grammar.finished)
        processor.tree_cache.finish.assert_called_once_with(
            req.cache_request_handle, CacheRequestOutcome.ABORT
        )
        self.assertEqual(processor.metrics_reporter.num_generated_tokens, 0)


class TestPrefillGrammar(CustomTestCase):
    """Prefill advances the grammar before output commit, finish check, and KV release."""

    def _make_prefill_inputs(self, grammar):
        sp = SamplingParams(max_new_tokens=16, temperature=0)
        sp.normalize(None)
        req = Req(
            rid="r",
            origin_input_text="",
            origin_input_ids=[1, 2, 3],
            sampling_params=sp,
        )
        req.grammar = grammar
        req.kv.req_pool_idx = 0
        batch = SimpleNamespace(
            reqs=[req],
            chunked_req=None,
            decoding_reqs=None,
            forward_mode=ForwardMode.EXTEND,
            return_logprob=False,
            return_hidden_states=False,
            return_hidden_states_mode=CaptureHiddenMode.NULL,
            is_prefill_only=False,
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
            spec_info=None,
            batch_size=lambda: 1,
            forward_iter=1,
            prefill_stats=None,
            dp_cooperation_info=None,
        )
        result = GenerationBatchResult(
            logits_output=LogitsProcessorOutput(next_token_logits=None),
            next_token_ids=torch.tensor([8]),
        )
        return req, batch, result

    def _run_prefill(self, grammar, *, pre_resolve: bool = False):
        req, batch, result = self._make_prefill_inputs(grammar)
        with (
            patch.object(
                SchedulerBatchResultProcessor, "_maybe_update_reasoning_tokens"
            ),
            patch(
                "sglang.srt.managers.scheduler_components.request_retirer.release_kv_cache"
            ) as release,
            patch(
                "sglang.srt.managers.scheduler_components.batch_result_processor.checkpoint_kv_cache"
            ) as checkpoint,
        ):
            processor = _make_processor(self)
            processor.tree_cache.finish = Mock()
            if pre_resolve:
                processor.resolve_output_ids(result, batch)
            processor.process_batch_result_prefill(batch, result)
        return req, result, processor, release, checkpoint

    def test_grammar_terminating_token_finishes_prefill_step(self):
        # Token 8 is in no stop set: only the grammar ends the request.
        req, _result, processor, release, checkpoint = self._run_prefill(
            _TerminateOnFirstToken(reject=False)
        )

        self.assertEqual(list(req.output_ids), [8])
        self.assertEqual(req.grammar.accepted, [8])
        self.assertIsInstance(req.finished_reason, FINISH_MATCHED_TOKEN)
        self.assertEqual(req.finished_reason.matched, 8)
        self.assertTrue(req.grammar.finished)
        release.assert_called_once_with(req, processor.tree_cache, checkpoint=True)
        checkpoint.assert_not_called()

    def test_rejected_token_aborts_prefill_step_released_without_checkpoint(self):
        req, _result, processor, release, checkpoint = self._run_prefill(
            _TerminateOnFirstToken(reject=True)
        )

        self.assertEqual(list(req.output_ids), [])
        self.assertIsInstance(req.finished_reason, FINISH_ABORT)
        self.assertTrue(req.grammar.finished)
        processor.tree_cache.finish.assert_called_once_with(
            req.cache_request_handle, CacheRequestOutcome.ABORT
        )
        release.assert_called_once_with(req, processor.tree_cache, checkpoint=False)
        checkpoint.assert_not_called()

    def test_resolve_output_ids_prefill_rejection_propagates_to_retire(self):
        req, result, processor, release, checkpoint = self._run_prefill(
            _TerminateOnFirstToken(reject=True), pre_resolve=True
        )

        self.assertEqual(result.output_ids, [[]])
        self.assertEqual(result.grammar_rejected_rows, [True])
        self.assertEqual(list(req.output_ids), [])
        self.assertIsInstance(req.finished_reason, FINISH_ABORT)
        self.assertTrue(req.grammar.finished)
        processor.tree_cache.finish.assert_called_once_with(
            req.cache_request_handle, CacheRequestOutcome.ABORT
        )
        release.assert_called_once_with(req, processor.tree_cache, checkpoint=False)
        checkpoint.assert_not_called()


class TestDecodeHiddenStateRetention(CustomTestCase):
    def test_last_mode_multi_step_storage_stays_bounded(self):
        processor = _make_processor(self)
        req = _DecodeReq()
        batch = SimpleNamespace(
            reqs=[req],
            return_logprob=False,
            spec_algorithm=SimpleNamespace(is_none=lambda: False),
            batch_size=lambda: 1,
        )
        first_step = torch.arange(8, dtype=torch.float32).view(4, 2)
        second_step = torch.arange(16, dtype=torch.float32).view(8, 2)[4:]

        def result(hidden_states):
            return GenerationBatchResult(
                logits_output=SimpleNamespace(
                    hidden_states=hidden_states,
                    customized_info=None,
                    sampling_mask_output=None,
                ),
                speculative_num_draft_tokens=4,
            )

        with (
            patch.object(
                SchedulerBatchResultProcessor,
                "_normalize_decode_outputs",
                side_effect=[
                    ([[1, 2, 3]], None),
                    ([[4, 5, 6]], None),
                ],
            ),
            patch.object(
                SchedulerBatchResultProcessor,
                "_maybe_update_reasoning_tokens",
            ),
            patch.object(
                SchedulerBatchResultProcessor,
                "_handle_finish_state_updated_req",
            ),
            patch(
                "sglang.srt.managers.scheduler_components."
                "batch_result_processor.get_observability",
                return_value=SimpleNamespace(enable_metrics=False),
            ),
        ):
            processor.process_batch_result_decode(batch, result(first_step))

            self.assertEqual(req.hidden_states, [first_step[2].tolist()])
            self.assertEqual(len(req.hidden_states), 1)

            # Only the first two accepted tokens are valid because the request
            # stops inside this speculative verify step.
            processor.process_batch_result_decode(batch, result(second_step))

        self.assertEqual(req.hidden_states, [second_step[1].tolist()])
        self.assertEqual(len(req.hidden_states), 1)


if __name__ == "__main__":
    unittest.main()
