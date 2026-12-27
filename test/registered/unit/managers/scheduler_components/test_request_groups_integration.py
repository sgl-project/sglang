"""Scheduler, output-streamer, decode-result, DP-controller, and tokenizer
integration invariants for request-group epoch fences."""

import unittest
from array import array
from concurrent.futures import Future
from contextlib import nullcontext
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import msgspec
import torch

from sglang.srt.constrained.grammar_manager import GrammarManager
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.data_parallel_controller import DataParallelController
from sglang.srt.managers.io_struct import (
    AdvanceEpochReqInput,
    AdvanceEpochReqOutput,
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
    SchedulerOutputStreamer,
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
    leaving_retirer,
    release_only_retirer,
)
from sglang.test.test_utils import CustomTestCase, published_topology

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


def _make_scheduler() -> Scheduler:
    scheduler = object.__new__(Scheduler)
    empty_request_lists(scheduler)
    scheduler.request_groups = None
    scheduler.dllm_config = None
    scheduler.spec_algorithm = SpeculativeAlgorithm.NONE
    scheduler._pending_chunked_abort_req = None
    scheduler._pending_chunked_abort_reason = None
    scheduler.mm_receiver = None
    scheduler.rust_server = None
    scheduler.ipc_channels = Mock()
    grammar_queue = scheduler.grammar_manager.grammar_queue
    scheduler.grammar_manager = object.__new__(GrammarManager)
    scheduler.grammar_manager._resolved_futures = {}
    scheduler.grammar_manager.grammar_queue = grammar_queue
    streamer = object.__new__(SchedulerOutputStreamer)
    streamer.is_generation = True
    streamer.defer_outputs = False
    scheduler.output_streamer = streamer
    scheduler.request_retirer = leaving_retirer()
    scheduler.init_deferred_responses()
    scheduler.collect_inflight_reqs = lambda: set(scheduler.running_reqs)
    return scheduler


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
        self._topo = published_topology(weight_version="v1")
        self._topo.__enter__()
        self.addCleanup(self._topo.__exit__, None, None, None)

    def test_advance_admit_pending_abort_grammar_and_deferred_isolation(self):
        scheduler = _make_scheduler()

        created = scheduler.handle_advance_epoch(
            AdvanceEpochReqInput(
                rid="ctrl-create",
                group_id="grp-live",
                epoch=1,
                max_inflight=2,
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
        self.assertEqual(created.max_inflight, 2)

        # Admit two concurrent same-epoch lanes into running_reqs.
        r0 = _make_req("r0", group_id="grp-live", epoch=1, ordinal=0, output_ids=[11])
        r1 = _make_req("r1", group_id="grp-live", epoch=1, ordinal=1, output_ids=[12])
        # Populate table ordinals through real admission.
        ord0 = scheduler._admit_request_group(
            _make_tokenized_req("r0", "grp-live", 1, 11.0, 1100)
        )
        r0.request_group_ordinal = ord0
        move([r0], scheduler.running_reqs)

        ord1 = scheduler._admit_request_group(
            _make_tokenized_req("r1", "grp-live", 1, 12.0, 1200)
        )
        r1.request_group_ordinal = ord1
        move([r1], scheduler.running_reqs)

        # Third same-epoch admission evicts oldest live ordinal (r0) and fences its output.
        ord2 = scheduler._admit_request_group(
            _make_tokenized_req("r2", "grp-live", 1, 13.0, 1300)
        )
        self.assertEqual(ord2, 2)
        self.assertIsInstance(r0.to_finish, FINISH_ABORT)
        self.assertTrue(r0.to_finish.is_superseded())
        self.assertEqual(r0.to_finish.superseded_by_epoch, 1)
        self.assertEqual(r0.to_finish.abort_timestamp_ns, 1300)
        self.assertTrue(r0.suppress_unsent_output)
        self.assertIs(r0.discard_output_reason, r0.to_finish)
        self.assertIsNone(r1.to_finish)

        # Put a grammar-queued lane (r2) and a rank-local deferred finished row (r_def).
        r2 = _make_req("r2", group_id="grp-live", epoch=1, ordinal=ord2, prompt_len=5)
        orig_ids = list(r2.origin_input_ids)
        gram_future: Future = Future()
        r2.grammar = gram_future
        move([r2], scheduler.grammar_manager.grammar_queue)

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
        scheduler.request_retirer.abort.assert_called_once()
        abort_args, abort_kwargs = scheduler.request_retirer.abort.call_args
        self.assertIs(abort_args[0], r2)
        self.assertIsInstance(abort_kwargs["reason"], FINISH_ABORT)
        self.assertEqual(abort_kwargs["reason"].err_type, "superseded")
        self.assertEqual(abort_kwargs["reason"].superseded_by_epoch, 2)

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


class TestControlPlaneAndDPRouting(CustomTestCase):
    def test_dp_controller_routes_pinned_advance_and_rejects_unpinned_or_draining(self):
        ctl = DataParallelController.__new__(DataParallelController)
        ctl.workers = [MagicMock(name="w0"), MagicMock(name="w1")]
        ctl.max_dp_size = 2
        ctl.launch_dp_size = 2
        ctl.dp_active = [True, True]
        ctl.status = [True, True]
        ctl._active_workers = [0, 1]
        ctl._active_count_cache = 2
        ctl._draining_slots = set()
        ctl.send_to_tokenizer = MagicMock()

        pinned = AdvanceEpochReqInput(
            rid="c1",
            group_id="g1",
            epoch=1,
            max_inflight=2,
            create=True,
            routed_dp_rank=1,
        )
        with patch(
            "sglang.srt.managers.data_parallel_controller.sock_send"
        ) as mock_send:
            ctl._dispatch_advance_epoch(pinned)
            mock_send.assert_called_once_with(ctl.workers[1], pinned)

        unpinned = AdvanceEpochReqInput(
            rid="c2",
            group_id="g1",
            epoch=2,
            routed_dp_rank=None,
        )
        with patch(
            "sglang.srt.managers.data_parallel_controller.sock_send"
        ) as mock_send:
            ctl._dispatch_advance_epoch(unpinned)
            mock_send.assert_called_once()
            reply = mock_send.call_args.args[1]
            self.assertIsInstance(reply, AdvanceEpochReqOutput)
            self.assertEqual(reply.rid, "c2")
            self.assertEqual(reply.status_code, int(HTTPStatus.BAD_REQUEST))

        ctl._draining_slots.add(1)
        draining = AdvanceEpochReqInput(
            rid="c3",
            group_id="g1",
            epoch=2,
            routed_dp_rank=1,
        )
        with patch(
            "sglang.srt.managers.data_parallel_controller.sock_send"
        ) as mock_send:
            ctl._dispatch_advance_epoch(draining)
            mock_send.assert_called_once()
            reply = mock_send.call_args.args[1]
            self.assertIsInstance(reply, AdvanceEpochReqOutput)
            self.assertEqual(reply.rid, "c3")
            self.assertEqual(reply.status_code, int(HTTPStatus.SERVICE_UNAVAILABLE))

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
