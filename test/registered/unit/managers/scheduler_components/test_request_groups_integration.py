"""Scheduler, output-streamer, decode-result, and tokenizer
integration invariants for request-group epoch fences."""

import unittest
from array import array
from concurrent.futures import Future
from contextlib import nullcontext
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import msgspec
import torch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.io_struct import (
    AdvanceEpochReqInput,
    FinishReasonDict,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_LENGTH
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.output_streamer import (
    OutputSink,
    _GenerationStreamAccumulator,
)
from sglang.srt.managers.scheduler_components.request_groups import (
    RequestGroupParams,
)
from sglang.srt.managers.scheduler_components.request_list import (
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestOutcome
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import (
    empty_request_lists,
    release_only_retirer,
)
from sglang.test.test_utils import CustomTestCase, enter_scope, published_topology

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


def _make_req(
    rid: str,
    *,
    group_id: str | None = None,
    epoch: int | None = None,
    ordinal: int | None = None,
    prompt_len: int = 10,
    output_ids: list[int] | None = None,
    return_logprob: bool = False,
    return_sampling_mask: bool = False,
    return_hidden_states: bool = False,
    stream: bool = True,
) -> Req:
    sp = SamplingParams(max_new_tokens=64, temperature=0)
    sp.normalize(None)
    req = Req(
        rid,
        "prompt",
        array("q", list(range(1, prompt_len + 1))),
        sp,
        return_logprob=return_logprob,
        return_sampling_mask=return_sampling_mask,
        return_hidden_states=return_hidden_states,
        stream=stream,
    )
    if output_ids:
        req.output_ids.extend(output_ids)
    req.request_group_id = group_id
    req.request_group_epoch = epoch
    req.request_group_ordinal = ordinal
    return req


class _IntakeScheduler(Scheduler):
    """Run scheduler intake with CPU queues and no model worker."""

    def __init__(self, server_args):
        self.server_args = server_args
        empty_request_lists(self)
        self.request_groups = None
        self.model_config = SimpleNamespace(
            hf_eos_token_id={0}, token_id_vocab_size=128
        )
        self.tokenizer = None
        self.metrics_reporter = SimpleNamespace(enable_metrics=False)
        self.kv_events_publisher = SimpleNamespace(
            enable_kv_cache_events=False, storage_publishes_kv_events=False
        )
        self.invariant_checker = Mock()
        self.max_req_input_len = 8
        self._embedding_preserve_last_token_id = None
        self.init_req_max_new_tokens = Mock()
        self.enable_priority_scheduling = False
        self.abort_on_priority_when_disabled = True
        self.max_queued_requests = None
        self.processed_tokens_counter = 0
        self.enable_unified_cache_external_linker = False
        self.enable_hicache_storage = False
        self.enable_lmcache = False
        self.tree_cache = Mock(cache_controller=None)
        self.spec_algorithm = SpeculativeAlgorithm.NONE
        self._pending_chunked_abort_req = None
        self.mm_receiver = None
        self.ipc_channels = Mock()
        self.dp_tp_group = SimpleNamespace(
            world_size=1, first_rank=0, is_first_rank=True
        )
        self.dp_tp_cpu_group = self.pp_group = None
        self.init_grammar_manager()
        self.is_generation = True
        self.skip_tokenizer_init = server_args.skip_tokenizer_init
        self.init_output_streamer()
        self.request_retirer = release_only_retirer(tree_cache=self.tree_cache)
        self.request_retirer.send_abort_output = Mock()
        self.request_retirer.stream_output = Mock()
        self.init_deferred_responses()

    def collect_inflight_reqs(self):
        return set(self.running_reqs)


def _make_tokenized_req(
    rid: str, group_id: str, epoch: int, tick: float, ts_ns: int
) -> TokenizedGenerateReqInput:
    return TokenizedGenerateReqInput(
        rid=rid,
        input_text="p",
        input_ids=array("q", [1, 2]),
        input_embeds=None,
        mm_inputs=None,
        token_type_ids=None,
        sampling_params=SamplingParams(),
        return_logprob=False,
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=True,
        request_group=RequestGroupParams(id=group_id, epoch=epoch),
        group_tick=tick,
        group_timestamp_ns=ts_ns,
    )


class TestSchedulerRequestGroupIntegration(CustomTestCase):
    def setUp(self):
        self.server_args = enter_scope(
            self, published_topology(weight_version="v1", skip_tokenizer_init=True)
        )

    def _open_group(self, *, max_inflight: int = 1) -> Scheduler:
        scheduler = _IntakeScheduler(self.server_args)

        created = scheduler.handle_advance_epoch(
            AdvanceEpochReqInput(
                rid="ctrl-create",
                group_id="grp-live",
                epoch=1,
                max_inflight=max_inflight,
                create=True,
                close=False,
                group_tick=10.0,
                group_timestamp_ns=1000,
            )
        )
        self.assertIsNotNone(created)
        self.assertIsNone(created.error)
        self.assertTrue(created.created)
        self.assertEqual(created.floor_epoch, 1)
        self.assertEqual(created.max_inflight, max_inflight)
        return scheduler

    def test_rejected_request_preserves_live_lane_and_epoch(self):
        """A refused request must leave the current stream and its replacement order intact."""
        for case, epoch, status in (
            ("media", 2, HTTPStatus.INTERNAL_SERVER_ERROR),
            ("length", 1, HTTPStatus.BAD_REQUEST),
            ("logprob", 1, HTTPStatus.BAD_REQUEST),
            ("kv_budget", 2, HTTPStatus.BAD_REQUEST),
            ("grammar", 2, HTTPStatus.BAD_REQUEST),
            ("grammar_priority", 2, HTTPStatus.SERVICE_UNAVAILABLE),
            ("queue", 2, HTTPStatus.SERVICE_UNAVAILABLE),
        ):
            with self.subTest(case=case):
                scheduler = self._open_group()
                retired = []
                scheduler.request_retirer.release_observer = retired.append
                scheduler.handle_generate_request(
                    _make_tokenized_req("live", "grp-live", 1, 11.0, 1100)
                )
                (live,) = scheduler.waiting_queue
                move([live], scheduler.running_reqs)

                incoming = _make_tokenized_req("bad", "grp-live", epoch, 12.0, 1200)
                if case == "length":
                    incoming.input_ids = array("q", [1]) * (
                        scheduler.max_req_input_len + 1
                    )
                elif case == "logprob":
                    incoming.return_logprob = True
                    incoming.logprob_start_len = len(incoming.input_ids) + 1
                elif case == "kv_budget":
                    scheduler.init_req_max_new_tokens.side_effect = lambda req: (
                        req.set_finish_with_abort("KV budget exceeded")
                    )
                elif case == "grammar":
                    incoming.sampling_params.regex = "a"
                elif case == "grammar_priority":
                    incoming.priority = 1
                    incoming.sampling_params.regex = "a"
                    backend = scheduler.grammar_manager.grammar_backend = Mock()
                    backend.get_cached_or_future_value.return_value = (Future(), False)
                elif case == "queue":
                    scheduler.max_queued_requests = 1
                    move([_make_req("unrelated")], scheduler.waiting_queue)
                scheduler.handle_generate_request(
                    incoming,
                    mm_input_error="invalid media" if case == "media" else None,
                )
                self.assertIsNone(live.to_finish)
                self.assertFalse(live.suppress_unsent_output)
                (refused,) = retired
                self.assertEqual(refused.rid, "bad")
                self.assertIsNone(refused.owner_list)
                self.assertEqual(refused.finished_reason.status_code, status)

                scheduler.init_req_max_new_tokens.reset_mock(side_effect=True)
                scheduler.max_queued_requests = None
                scheduler.handle_generate_request(
                    _make_tokenized_req("next", "grp-live", 1, 13.0, 1300)
                )
                successor = scheduler.waiting_queue[-1]
                self.assertEqual(successor.rid, "next")
                self.assertEqual(successor.request_group_ordinal, 1)
                self.assertTrue(live.to_finish.is_superseded())

    def test_full_queue_allows_replacement_of_a_waiting_lane(self):
        """The waiting lane being superseded can supply the incoming request's slot."""
        scheduler = self._open_group()
        scheduler.max_queued_requests = 1
        scheduler.handle_generate_request(
            _make_tokenized_req("old", "grp-live", 1, 11.0, 1100)
        )
        (old,) = scheduler.waiting_queue
        scheduler.handle_generate_request(
            _make_tokenized_req("new", "grp-live", 2, 12.0, 1200)
        )
        (new,) = scheduler.waiting_queue
        self.assertEqual(new.rid, "new")
        self.assertTrue(old.finished_reason.is_superseded())
        self.assertEqual(old.finished_reason.superseded_by_epoch, 2)

    def test_advance_admit_pending_abort_grammar_and_deferred_isolation(self):
        scheduler = self._open_group(max_inflight=2)
        scheduler.handle_generate_request(
            _make_tokenized_req("r0", "grp-live", 1, 11.0, 1100)
        )
        scheduler.handle_generate_request(
            _make_tokenized_req("r1", "grp-live", 1, 12.0, 1200)
        )
        r0, r1 = scheduler.waiting_queue
        move([r0, r1], scheduler.running_reqs)
        r0.output_ids.append(11)
        r1.output_ids.append(12)

        gram_future = Future()
        backend = scheduler.grammar_manager.grammar_backend = Mock()
        backend.get_cached_or_future_value.return_value = (gram_future, False)
        incoming = _make_tokenized_req("r2", "grp-live", 1, 13.0, 1300)
        incoming.sampling_params.regex = "a"
        scheduler.handle_generate_request(incoming)
        (r2,) = scheduler.grammar_manager.grammar_queue
        self.assertEqual(r2.request_group_ordinal, 2)
        self.assertIsInstance(r0.to_finish, FINISH_ABORT)
        self.assertTrue(r0.to_finish.is_superseded())
        self.assertEqual(r0.to_finish.superseded_by_epoch, 1)
        self.assertEqual(r0.to_finish.abort_timestamp_ns, 1300)
        self.assertTrue(r0.suppress_unsent_output)
        self.assertIs(r0.discard_output_reason, r0.to_finish)
        self.assertIsNone(r1.to_finish)

        orig_ids = list(r2.origin_input_ids)
        r_def = _make_req(
            "r-def", group_id="grp-live", epoch=1, ordinal=99, output_ids=[9]
        )
        r_def.finished_reason = FINISH_LENGTH(1)
        def_future: Future = Future()
        scheduler.defer_response(r_def, def_future)

        # Mark r1 with a pending ordinary abort before advancing epoch.
        ordinary_abort = FINISH_ABORT("Client disconnected")
        r1.request_finish(ordinary_abort)
        self.assertFalse(r1.suppress_unsent_output)

        # Snapshot must exclude finished/deferred rows and keep pending ordinary aborts
        # out of live lane count while tracking them for output fencing.
        active, members, pending_unfenced = scheduler._request_group_snapshot(
            "grp-live"
        )
        self.assertEqual(active, {"grp-live"})
        self.assertEqual([m.rid for m in members], ["r2"])
        self.assertEqual([r.rid for r in pending_unfenced], ["r1"])

        # Advance epoch to 2: r2 retires cleanly from grammar queue without [0] rewrite,
        # r1 preserves its first cause while gaining suppress_unsent_output + discard,
        # and rank-local r_def is cancelled without inflating replicated num_aborted.
        advanced = scheduler.handle_advance_epoch(
            AdvanceEpochReqInput(
                rid="ctrl-adv",
                group_id="grp-live",
                epoch=2,
                max_inflight=1,
                create=False,
                close=False,
                group_tick=14.0,
                group_timestamp_ns=1400,
            )
        )
        self.assertIsNone(advanced.error)
        self.assertTrue(advanced.advanced)
        self.assertEqual(advanced.floor_epoch, 2)
        self.assertEqual(advanced.max_inflight, 2)
        self.assertEqual(advanced.aborted_rids, ["r2"])
        self.assertEqual(advanced.num_aborted, 1)

        # Grammar future cancelled directly; prompt preserved (no [0] error stub).
        self.assertTrue(gram_future.cancelled())
        self.assertIsNone(r2.grammar)
        self.assertEqual(list(r2.origin_input_ids), orig_ids)
        self.assertIsNone(r2.owner_list)
        self.assertIsInstance(r2.finished_reason, FINISH_ABORT)
        self.assertEqual(r2.finished_reason.err_type, "superseded")
        self.assertEqual(r2.finished_reason.superseded_by_epoch, 2)

        # Pending ordinary abort kept first cause AND fenced unsent output.
        self.assertIs(r1.to_finish, ordinary_abort)
        self.assertTrue(r1.suppress_unsent_output)
        self.assertIs(r1.discard_output_reason, ordinary_abort)

        # Rank-local deferred output was cancelled after the replicated decision.
        self.assertTrue(def_future.cancelled())
        self.assertFalse(r_def.defer_output)
        self.assertFalse(scheduler.deferred_responses.has_pending())


class TestFencedOutputStreamerAndDecodeDiscard(CustomTestCase):
    def test_fenced_terminal_trims_outputs_without_shrinking_finished_len(self):
        req = _make_req(
            "r-fenced",
            group_id="g1",
            epoch=1,
            ordinal=0,
            prompt_len=10,
            output_ids=[101, 102, 103, 104],
            return_logprob=True,
            return_sampling_mask=True,
            return_hidden_states=True,
            stream=True,
        )
        # Two tokens already streamed; two buffered tokens must not leak.
        req.send_token_offset = 2
        req.send_output_token_logprobs_offset = 2
        req.input_logprob_sent = True
        req.reasoning_tokens = 4
        req.logprob.output_token_logprobs_val = [-0.1, -0.2, -0.3, -0.4]
        req.logprob.output_token_logprobs_idx = [101, 102, 103, 104]
        req.logprob.output_top_logprobs_val = [None, None, None, None]
        req.logprob.output_top_logprobs_idx = [None, None, None, None]
        req.logprob.output_token_ids_logprobs_val = [None, None, None, None]
        req.logprob.output_token_ids_logprobs_idx = [None, None, None, None]
        req.sampling_mask_rows = Mock()
        req.sampling_mask_rows.take.return_value = MagicMock()
        req.hidden_states = [[1.0], [2.0], [3.0], [4.0]]

        req.finished_reason = FINISH_ABORT(
            "Request superseded",
            None,
            "superseded",
            superseded_by_epoch=2,
            abort_timestamp_ns=2000,
        )
        req.suppress_unsent_output = True

        acc = _GenerationStreamAccumulator(
            return_logprob=True,
            return_hidden_states=True,
            return_routed_experts=False,
            return_indexer_topk=False,
            return_sampling_mask=True,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            disaggregation_mode=DisaggregationMode.NULL,
            default_stream_interval=1,
            default_force_stream_interval=40,
            build_request_stats=lambda r: SimpleNamespace(),
            is_request_level_customized_info_key=lambda k: False,
            current_weight_version="v1",
            output_sink=OutputSink.DETOKENIZER,
        )
        with published_topology(
            enable_return_hidden_states=True, return_hidden_states_mode="full"
        ):
            acc.accept(req=req)

        # finished_len stays at real output_ids length (4), preserving owned_kv_len().
        self.assertEqual(req.finished_len, 4)
        self.assertEqual(list(acc.output_ids_flat), [])
        self.assertEqual(req.send_token_offset, 2)
        self.assertEqual(acc.reasoning_tokens, [2])
        self.assertEqual(acc.output_token_logprobs_val, [[]])
        self.assertEqual(acc.output_token_logprobs_idx, [[]])
        # Sampling mask queue drained and replaced with typed None sentinel.
        req.sampling_mask_rows.take.assert_called_once()
        self.assertEqual(acc.output_token_sampling_mask, [None])
        # Hidden states trimmed to visible prefix (2), not full 4.
        self.assertEqual(acc.output_hidden_states, [[[1.0], [2.0]]])
        self.assertEqual(acc.finished_reasons[0]["err_type"], "superseded")
        self.assertEqual(acc.finished_reasons[0]["superseded_by_epoch"], 2)

    def test_decode_batch_result_discards_newly_sampled_token_when_superseded(self):
        tree_cache = SimpleNamespace(
            lease_checkpoint_state_slots=lambda reqs: nullcontext(),
            supports_swa=lambda: False,
            supports_prefix_sharing=lambda: False,
            supports_mamba=lambda: False,
            finish=Mock(),
        )
        metrics_reporter = Mock()
        metrics_reporter.num_generated_tokens = 0
        metrics_reporter.forward_ct_decode = 0
        processor = SchedulerBatchResultProcessor(
            is_generation=True,
            model_config=SimpleNamespace(
                think_end_ids=None,
                think_end_lookahead_id=None,
                self_opened_think_start_ids=None,
                think_start_ids=None,
                think_implicit_end_ids=None,
                request_selectable_think_end_id_sequences=None,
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

        req = _make_req(
            "r-dec",
            group_id="g1",
            epoch=1,
            ordinal=0,
            prompt_len=4,
            output_ids=[11, 12],
        )
        reason = FINISH_ABORT(
            "Request superseded",
            None,
            "superseded",
            superseded_by_epoch=2,
            abort_timestamp_ns=3000,
        )
        req.request_finish(reason)
        req.request_discard(reason)
        req.suppress_unsent_output = True

        batch = SimpleNamespace(
            reqs=[req],
            forward_mode=ForwardMode.DECODE,
            return_logprob=False,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            batch_size=lambda: 1,
            forward_iter=1,
        )
        result = GenerationBatchResult(
            logits_output=LogitsProcessorOutput(next_token_logits=None),
            next_token_ids=torch.tensor([999], dtype=torch.int64),
        )

        with published_topology():
            processor.process_batch_result_decode(batch, result)

        # Freshly sampled token 999 was NOT committed; request aborted without checkpoint.
        self.assertEqual(list(req.output_ids), [11, 12])
        self.assertTrue(req.finished())
        self.assertIs(req.finished_reason, reason)
        self.assertEqual(metrics_reporter.num_generated_tokens, 0)
        tree_cache.finish.assert_called_once_with(
            req.cache_request_handle, CacheRequestOutcome.ABORT
        )


class TestRequestGroupErrorStatus(CustomTestCase):
    def test_msgpack_finish_reason_status_code_roundtrip_restores_http_status(self):
        for code in (HTTPStatus.CONFLICT, HTTPStatus.NOT_FOUND):
            raw: FinishReasonDict = {
                "type": "abort",
                "message": "stale",
                "status_code": code,
                "err_type": "stale_epoch",
            }
            decoded = msgspec.msgpack.decode(
                msgspec.msgpack.encode(raw), type=FinishReasonDict
            )
            # MsgPack decodes HTTPStatus to plain int.
            self.assertIs(type(decoded["status_code"]), int)
            TokenizerManager._normalize_abort_status_code(decoded)
            self.assertIs(decoded["status_code"], code)

        none_reason = {
            "type": "abort",
            "message": "Request superseded",
            "status_code": None,
            "err_type": "superseded",
        }
        TokenizerManager._normalize_abort_status_code(none_reason)
        self.assertIsNone(none_reason["status_code"])


if __name__ == "__main__":
    unittest.main()
