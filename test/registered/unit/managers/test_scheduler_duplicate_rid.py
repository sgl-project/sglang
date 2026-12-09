"""A second live request with a rid is refused at the scheduler (#49903).

A tokenizer worker checks a caller-supplied rid only against its own requests,
so with `--tokenizer-worker-num > 1` two clients' requests with one rid both
reached the scheduler and both ran. The detokenizer keys its state by rid: the
second request's first output replaced the first one's state, and the first
request's tokens were decoded into, and streamed to, the second client.

The scheduler refuses a second live request on its rank with the same 400 a
single tokenizer gives, sending an abort straight to the duplicate's tokenizer
worker without touching the detokenizer or the retirer. In multi-worker mode,
each tokenized request is also stamped once with a unique `detokenize_id` in
the tokenizer worker so all TP/PP ranks agree and cross-rank duplicates stay
isolated at the detokenizer.
"""

import gc
import unittest
import weakref
from array import array
from functools import partial
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import msgspec

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.io_struct import (
    AbortReq,
    BatchTokenIDOutput,
    BatchTokenizedGenerateReqInput,
    DetokenizeReleaseReq,
    EmbeddingReqInput,
    GenerateReqInput,
    TokenizedEmbeddingReqInput,
    TokenizedGenerateReqInput,
    msgpack_decode,
    msgpack_encode,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.live_rids import (
    MIN_SWEEP_SIZE,
    LiveRids,
)
from sglang.srt.managers.scheduler_components.output_sender import SenderWrapper
from sglang.srt.managers.scheduler_components.output_streamer import (
    SchedulerOutputStreamer,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.tokenizer_manager import stamp_http_worker_ipc
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.test.scheduler_test_utils import (
    FakeReq,
    empty_request_lists,
    leaving_retirer,
)

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

_SENDER = "sglang.srt.managers.scheduler_components.output_sender.sock_send"


def _generate(rid, worker, input_ids=(5, 6, 7), detokenize_id=None):
    """A tokenized generate request from the tokenizer worker `worker`."""
    return TokenizedGenerateReqInput(
        rid=rid,
        http_worker_ipc=worker,
        detokenize_id=detokenize_id,
        input_text="",
        input_ids=array("q", input_ids),
        input_embeds=None,
        mm_inputs=None,
        token_type_ids=None,
        sampling_params=SamplingParams(max_new_tokens=8),
        return_logprob=False,
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=True,
    )


def _embedding(rid, worker, detokenize_id=None):
    return TokenizedEmbeddingReqInput(
        rid=rid,
        http_worker_ipc=worker,
        detokenize_id=detokenize_id,
        input_text="",
        input_ids=array("q", [5, 6, 7]),
        mm_inputs=None,
        token_type_ids=None,
        sampling_params=SamplingParams(max_new_tokens=0),
    )


def _scheduler(*, grammar=False):
    """A scheduler running production request intake and queueing, up to the
    waiting queue (or the grammar queue, with `grammar`)."""
    s = Scheduler.__new__(Scheduler)
    empty_request_lists(s)
    s.enable_session_radix_cache = False
    s.enable_unified_cache_external_linker = False
    s.enable_priority_scheduling = False
    s.abort_on_priority_when_disabled = False
    s.model_config = SimpleNamespace(
        hf_eos_token_id={1}, vocab_size=128, token_id_vocab_size=128
    )
    s.metrics_reporter = SimpleNamespace(enable_metrics=False)
    s.tokenizer = None
    s._embedding_preserve_last_token_id = None
    s.max_req_input_len = 1 << 14
    s.spec_algorithm = SimpleNamespace(
        is_dflash_family=lambda: False,
        uses_block_verify=lambda: False,
        is_uno=lambda: False,
    )
    s.tree_cache = MagicMock(cache_controller=None)
    s._maybe_namespace_elastic_radix_cache = lambda req: None
    s._record_kv_event_lora_name = lambda req, name: None
    # The memory clamps are not under test.
    s.init_req_max_new_tokens = lambda req: None
    s.invariant_checker = SimpleNamespace(expect_output=lambda req: None)
    s._abort_on_queued_limit = lambda req: False
    s._prefetch_kvcache = lambda req: None
    s.processed_tokens_counter = 0
    s.request_retirer = leaving_retirer()

    def process_req_with_grammar(req):
        if grammar:
            move([req], s.grammar_manager.grammar_queue)
        return grammar

    s.grammar_manager.process_req_with_grammar = process_req_with_grammar
    # Outputs to the tokenizer workers go through the real sender, and the
    # detokenizer release through the real streamer method.
    s.detokenizer_socket = MagicMock()
    s.output_streamer = SimpleNamespace(
        release_detokenize_state=partial(
            SchedulerOutputStreamer.release_detokenize_state,
            SimpleNamespace(send_to_detokenizer=s.detokenizer_socket),
        )
    )
    s.ipc_channels = SimpleNamespace(send_to_tokenizer=SenderWrapper(object()))
    return s


class _Case(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        self.sent = []
        p = patch(_SENDER, side_effect=lambda socket, out: self.sent.append(out))
        p.start()
        self.addCleanup(p.stop)

    def assertRefused(self, rid, worker):
        """One abort was sent, a 400 for `rid` routed to `worker`."""
        self.assertEqual(len(self.sent), 1, self.sent)
        (abort,) = self.sent
        self.assertIsInstance(abort, AbortReq)
        self.assertEqual(abort.rid, rid)
        self.assertEqual(abort.http_worker_ipc, worker)
        self.assertEqual(abort.finished_reason["type"], "abort")
        self.assertEqual(abort.finished_reason["status_code"], HTTPStatus.BAD_REQUEST)
        self.assertEqual(
            abort.finished_reason["message"], f"Duplicate request ID detected: {rid}"
        )


class TestDuplicateRidRefused(_Case):
    def test_second_live_request_with_a_rid_is_refused_with_400(self):
        s = _scheduler()
        s.handle_generate_request(_generate("shared", "worker-a", detokenize_id="d-a"))
        (live,) = list(s.waiting_queue)

        s.handle_generate_request(
            _generate("shared", "worker-b", input_ids=(9,), detokenize_id="d-b")
        )

        # The refusal reaches only the duplicate's worker.
        self.assertRefused("shared", "worker-b")
        # Nothing of the live request is touched: it is still queued and
        # unfinished, its detokenize_id is preserved, its detokenizer state is
        # not released, and nothing is retired (a retirer release would end
        # cache work keyed by the rid).
        self.assertEqual(list(s.waiting_queue), [live])
        self.assertFalse(live.finished())
        self.assertEqual(live.http_worker_ipc, "worker-a")
        self.assertEqual(live.detokenize_id, "d-a")
        s.detokenizer_socket.send_output.assert_not_called()
        self.assertEqual(s.request_retirer.method_calls, [])
        s.tree_cache.finish.assert_not_called()

    def test_requests_with_distinct_rids_are_both_queued(self):
        s = _scheduler()
        s.handle_generate_request(_generate("a", "worker-a"))
        s.handle_generate_request(_generate("b", "worker-b"))
        self.assertEqual([req.rid for req in s.waiting_queue], ["a", "b"])
        self.assertEqual(self.sent, [])

    def test_a_running_request_still_holds_its_rid(self):
        s = _scheduler()
        s.handle_generate_request(_generate("shared", "worker-a"))
        (live,) = list(s.waiting_queue)
        move([live], s.running_reqs)

        s.handle_generate_request(_generate("shared", "worker-b"))

        self.assertRefused("shared", "worker-b")
        self.assertEqual(list(s.running_reqs), [live])
        self.assertEqual(list(s.waiting_queue), [])

    def test_a_request_waiting_for_its_grammar_holds_its_rid(self):
        s = _scheduler(grammar=True)
        s.handle_generate_request(_generate("shared", "worker-a"))
        (live,) = list(s.grammar_manager.grammar_queue)

        s.handle_generate_request(_generate("shared", "worker-b"))

        self.assertRefused("shared", "worker-b")
        self.assertEqual(list(s.grammar_manager.grammar_queue), [live])

    def test_embedding_request_reusing_a_live_rid_is_refused(self):
        s = _scheduler()
        s.handle_generate_request(_generate("shared", "worker-a"))
        s.handle_embedding_request(_embedding("shared", "worker-b"))
        self.assertRefused("shared", "worker-b")
        self.assertEqual(len(s.waiting_queue), 1)

    def test_duplicate_rid_against_pending_linker_ingress_is_refused(self):
        """A PP0 request buffered in `_linker_ingress_pending` is flushed before
        the duplicate check so a same-round duplicate is still refused."""
        s = _scheduler()
        s.tree_cache.linker = SimpleNamespace(
            finish_ingress_matches=MagicMock(),
            hit_markers={},
        )
        first_in = _generate("shared", "worker-a", detokenize_id="d-a")
        first = s._create_generation_req(
            first_in,
            first_in.rid,
            first_in.input_text,
            first_in.input_ids,
            first_in.sampling_params,
            http_worker_ipc=first_in.http_worker_ipc,
            detokenize_id=first_in.detokenize_id,
        )
        first.external_cache_hit_length = 0
        first.external_cache_store_start = None
        s._linker_ingress_pending = [(first, first_in, "plan-1")]

        s.handle_generate_request(_generate("shared", "worker-b", detokenize_id="d-b"))

        self.assertRefused("shared", "worker-b")
        s.tree_cache.linker.finish_ingress_matches.assert_called_once_with(["plan-1"])
        self.assertEqual(s._linker_ingress_pending, [])
        self.assertEqual(list(s.waiting_queue), [first])


class TestRidReuse(_Case):
    def test_a_rid_is_free_once_its_request_finishes(self):
        s = _scheduler()
        s.handle_generate_request(_generate("shared", "worker-a"))
        (first,) = list(s.waiting_queue)
        move([first], s.running_reqs)
        # Finishing releases the request, which takes it out of its list.
        s.request_retirer.release(first, checkpoint=False)

        s.handle_generate_request(_generate("shared", "worker-b"))

        self.assertEqual(self.sent, [])
        (second,) = list(s.waiting_queue)
        self.assertIsNot(second, first)
        self.assertEqual(second.http_worker_ipc, "worker-b")

    def test_a_rid_is_free_once_its_request_is_cancelled(self):
        s = _scheduler()
        s.handle_generate_request(_generate("shared", "worker-a"))
        # The client cancels: its tokenizer sends an abort for the rid.
        s.waiting_queue.abort(AbortReq(rid="shared"))
        self.assertEqual(list(s.waiting_queue), [])

        s.handle_generate_request(_generate("shared", "worker-b"))

        self.assertEqual(self.sent, [])
        self.assertEqual([req.rid for req in s.waiting_queue], ["shared"])

    def test_a_request_refused_at_the_queue_door_holds_no_rid(self):
        s = _scheduler()
        s._abort_on_queued_limit = lambda req: True
        s.handle_generate_request(_generate("shared", "worker-a"))
        self.assertEqual(list(s.waiting_queue), [])

        s._abort_on_queued_limit = lambda req: False
        s.handle_generate_request(_generate("shared", "worker-b"))

        self.assertEqual(self.sent, [])
        self.assertEqual(len(s.waiting_queue), 1)

    def test_a_refused_duplicate_leaves_nothing_behind(self):
        """Once the live request finishes, the rid is free again: the refused
        duplicate never held it."""
        s = _scheduler()
        s.handle_generate_request(_generate("shared", "worker-a"))
        (first,) = list(s.waiting_queue)
        s.handle_generate_request(_generate("shared", "worker-b"))
        self.sent.clear()
        s.request_retirer.release(first, checkpoint=False)

        s.handle_generate_request(_generate("shared", "worker-c"))

        self.assertEqual(self.sent, [])
        (third,) = list(s.waiting_queue)
        self.assertEqual(third.http_worker_ipc, "worker-c")

    def test_a_rid_is_free_while_previous_request_is_in_post_output_pd_lists(self):
        """PD_RELEASING and PD_OFFLOADING hold requests after their final output
        has already gone out, so an immediate retry or reuse of the rid succeeds."""
        for kind in (ListKind.PD_RELEASING, ListKind.PD_OFFLOADING):
            with self.subTest(kind=kind):
                self.sent.clear()
                s = _scheduler()
                s.handle_generate_request(_generate("shared", "worker-a"))
                (first,) = list(s.waiting_queue)
                held = (
                    IndexedReqList(kind, req_of=lambda entry: entry[0].req)
                    if kind is ListKind.PD_RELEASING
                    else IndexedReqList(kind)
                )
                item = (
                    (SimpleNamespace(req=first),)
                    if kind is ListKind.PD_RELEASING
                    else first
                )
                move([item], held)

                s.handle_generate_request(_generate("shared", "worker-b"))

                self.assertEqual(self.sent, [])
                (second,) = list(s.waiting_queue)
                self.assertIsNot(second, first)
                self.assertEqual(second.http_worker_ipc, "worker-b")


def _queued(rid, queue):
    req = FakeReq(rid=rid)
    move([req], queue)
    return req


class TestLiveRids(CustomTestCase):
    def test_a_rid_is_live_only_while_a_list_holds_its_request(self):
        rids, queue, retirer = (
            LiveRids(),
            IndexedReqList(ListKind.WAITING),
            leaving_retirer(),
        )
        req = FakeReq(rid="r")
        rids.add(req)
        self.assertIsNone(rids.get("r"), "not yet in a list")
        move([req], queue)
        self.assertIs(rids.get("r"), req)
        retirer.release(req)
        self.assertIsNone(rids.get("r"))

    def test_post_output_lists_hold_no_rid(self):
        """DEFERRED (output rank only), PD_RELEASING, and PD_OFFLOADING hold
        requests whose final response already went out, so none keeps a rid live."""
        for kind in (ListKind.DEFERRED, ListKind.PD_RELEASING, ListKind.PD_OFFLOADING):
            with self.subTest(kind=kind):
                rids, held = LiveRids(), IndexedReqList(kind)
                req = _queued("r", held)
                rids.add(req)
                self.assertIsNone(rids.get("r"))

    def test_no_rid_is_never_live(self):
        rids = LiveRids()
        rids.add(FakeReq(rid=None))
        self.assertIsNone(rids.get(None))
        self.assertEqual(len(rids), 0)

    def test_the_map_keeps_no_ended_request_alive(self):
        rids, queue, retirer = (
            LiveRids(),
            IndexedReqList(ListKind.WAITING),
            leaving_retirer(),
        )
        req = _queued("r", queue)
        rids.add(req)
        retirer.release(req)
        # Compact the lazy IndexedReqList so only LiveRids holds a ref.
        self.assertEqual(list(queue), [])
        probe = weakref.ref(req)
        # Drop the mock retirer too so its recorded call args do not retain req.
        del req, retirer
        gc.collect()
        self.assertIsNone(probe())
        self.assertIsNone(rids.get("r"))

    def test_a_sweep_keeps_the_request_about_to_be_queued(self):
        """The scheduler records a request before it queues it, so a sweep on
        that call must not drop it (it is in no list yet)."""
        rids, queue = LiveRids(), IndexedReqList(ListKind.WAITING)
        for i in range(MIN_SWEEP_SIZE):
            rids.add(FakeReq(rid=f"ended-{i}"))
        req = FakeReq(rid="new")
        rids.add(req)
        move([req], queue)
        self.assertIs(rids.get("new"), req)
        self.assertEqual(len(rids), 1)

    def test_the_map_stays_within_twice_the_live_requests(self):
        rids, queue, retirer = (
            LiveRids(),
            IndexedReqList(ListKind.WAITING),
            leaving_retirer(),
        )
        live = [_queued(f"live-{i}", queue) for i in range(MIN_SWEEP_SIZE)]
        for req in live:
            rids.add(req)
        for i in range(10 * MIN_SWEEP_SIZE):
            done = _queued(f"done-{i}", queue)
            rids.add(done)
            retirer.release(done)
            self.assertLessEqual(len(rids), 2 * len(live))
        for req in live:
            self.assertIs(rids.get(req.rid), req)


class TestWorkerDetokenizeIdAndCallerRid(CustomTestCase):
    def test_stamp_http_worker_ipc_assigns_unique_detokenize_id_once(self):
        single = _generate("shared", None)
        stamp_http_worker_ipc(single, "ipc://worker-0")
        self.assertEqual(single.http_worker_ipc, "ipc://worker-0")
        self.assertIsNotNone(single.detokenize_id)
        first_id = single.detokenize_id
        # Re-stamping preserves the original worker-assigned detokenize_id.
        stamp_http_worker_ipc(single, "ipc://worker-0")
        self.assertEqual(single.detokenize_id, first_id)

        batch = BatchTokenizedGenerateReqInput(
            batch=[_generate("a", None), _generate("b", None)]
        )
        stamp_http_worker_ipc(batch, "ipc://worker-1")
        self.assertEqual(
            [req.http_worker_ipc for req in batch], ["ipc://worker-1", "ipc://worker-1"]
        )
        ids = [req.detokenize_id for req in batch]
        self.assertTrue(all(ids))
        self.assertEqual(len(set(ids)), 2)

    def test_generate_and_embedding_inputs_track_user_provided_rid(self):
        caller_gen = GenerateReqInput(text="hi", rid="custom-1")
        caller_gen.normalize_batch_and_arguments()
        self.assertTrue(caller_gen.user_provided_rid)

        auto_gen = GenerateReqInput(text="hi")
        auto_gen.normalize_batch_and_arguments()
        self.assertFalse(auto_gen.user_provided_rid)

        batch_gen = GenerateReqInput(text=["a", "b"], rid=["r0", "r1"])
        batch_gen.normalize_batch_and_arguments()
        self.assertTrue(batch_gen[0].user_provided_rid)
        self.assertTrue(batch_gen[1].user_provided_rid)
        batch_gen[0].regenerate_rid()
        self.assertFalse(batch_gen[0].user_provided_rid)

        caller_emb = EmbeddingReqInput(text="hi", rid="emb-1")
        caller_emb.normalize_batch_and_arguments()
        self.assertTrue(caller_emb.user_provided_rid)

        auto_emb = EmbeddingReqInput(text=["a", "b"])
        auto_emb.normalize_batch_and_arguments()
        self.assertFalse(auto_emb.user_provided_rid)
        self.assertFalse(auto_emb[0].user_provided_rid)

    def test_new_ipc_fields_round_trip_through_msgpack(self):
        def double_hop(obj):
            return msgpack_decode(msgpack_encode(msgpack_decode(msgpack_encode(obj))))

        gen = _generate("g-1", "ipc://w0", detokenize_id="detok-g")
        gen.caller_provided_rid = False
        gen_rt = double_hop(gen)
        self.assertEqual(gen_rt.detokenize_id, "detok-g")
        self.assertFalse(gen_rt.caller_provided_rid)

        emb = _embedding("e-1", "ipc://w1", detokenize_id="detok-e")
        emb.caller_provided_rid = False
        emb_rt = double_hop(emb)
        self.assertEqual(emb_rt.detokenize_id, "detok-e")
        self.assertFalse(emb_rt.caller_provided_rid)

        rel = DetokenizeReleaseReq(rid="g-1", detokenize_id="detok-g")
        self.assertEqual(double_hop(rel), rel)

        empty = {
            f.name: [] for f in msgspec.structs.fields(BatchTokenIDOutput) if f.required
        }
        out = BatchTokenIDOutput(
            **{
                **empty,
                "rids": ["g-1"],
                "detokenize_ids": ["detok-g"],
                "finished_reasons": [None],
                "output_ids_flat": array("q", [7]),
                "output_ids_offsets": [0, 1],
                "reasoning_tokens": [0],
                "completion_tokens": [1],
                "request_stats": [None],
            }
        )
        self.assertEqual(double_hop(out).detokenize_ids, ["detok-g"])


if __name__ == "__main__":
    unittest.main()
