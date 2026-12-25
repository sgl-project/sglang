"""Waiting-queue admission and priority eviction limits."""

import unittest
from array import array
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_scope, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.queue_admission import select_queue_evictions
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_LENGTH
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_components.request_retirer import RequestRetirer
from sglang.srt.models.unlimited_ocr_v2_support.document_prefetch import KEY_AFTER
from sglang.srt.models.unlimited_ocr_v2_support.document_reuse import (
    PromptSnapshot,
    req_state,
)
from sglang.srt.models.unlimited_ocr_v2_support.scheduler_runtime import (
    UocrSchedulerRuntime,
)
from sglang.srt.models.unlimited_ocr_v2_support.window_params import KEY_KEEP
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.scheduler_test_utils import idle_sampling_params_pool

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _req(rid, *, tokens=1, priority=0, wait_entry=1.0, custom_params=None):
    req = Req(
        rid=rid,
        origin_input_text="",
        origin_input_ids=array("q", [0]) * tokens,
        sampling_params=SamplingParams(custom_params=custom_params),
        priority=priority,
    )
    req.time_stats.set_wait_queue_entry_time(wait_entry)
    return req


class TestQueuedLimitAbort(CustomTestCase):
    def setUp(self):
        enter_scope(self, get_context().override_server_args(max_queued_tokens=10))

    def test_queue_limits(self):
        queued = _req("queued", tokens=6)
        queued.prefix_len = 6
        queued.output_ids = array("q", [0]) * 100
        for queue, tokens, slots, budget, expected in (
            ([queued], 4, 2, 10, []),
            ([queued], 5, 2, 10, None),
            ([queued], 4, 1, 10, None),
            ([], 1, None, 0, None),
            ([], 0, None, 0, []),
            ([], 0, 0, None, None),
        ):
            with self.subTest(tokens=tokens, slots=slots, budget=budget):
                result = select_queue_evictions(
                    waiting_queue=queue,
                    incoming=_req("incoming", tokens=tokens),
                    max_requests=slots,
                    max_tokens=budget,
                    enable_priority=True,
                    low_priority_values_first=False,
                )
                self.assertEqual(result, expected)

    def test_priority_evicts_multiple_requests_in_preference_order(self):
        for sign in (-1, 1):
            old = _req("old", tokens=3, priority=2 * sign, wait_entry=1)
            new = _req("new", tokens=3, priority=2 * sign, wait_entry=2)
            better = _req("better", tokens=3, priority=sign)
            select = partial(
                select_queue_evictions,
                waiting_queue=[old, better, new],
                incoming=_req("incoming", tokens=7),
                max_requests=3,
                enable_priority=True,
                low_priority_values_first=sign == 1,
            )
            self.assertIsNone(select(max_tokens=10, enable_priority=False))
            self.assertEqual(select(max_tokens=None), [new])
            self.assertEqual(select(max_tokens=10), [new, old])

    def _queue(self, *queued, with_uocr=False):
        uocr_runtime = None
        if with_uocr:
            uocr_runtime = UocrSchedulerRuntime(
                tree_cache=SimpleNamespace(enable_uocr_doc_reuse=lambda reuse: None),
                attn_backend=object(),
                early_embeddings=None,
                device=torch.device("cpu"),
                forward_stream=None,
                tp_size=1,
                decode_graph_io=lambda: None,
                crop_transfer=None,
                abort_windows=lambda *args, **kwargs: None,
            )
        s = SimpleNamespace(
            waiting_queue=IndexedReqList(ListKind.WAITING),
            disaggregation_mode=DisaggregationMode.NULL,
            max_queued_requests=None,
            enable_priority_scheduling=True,
            schedule_low_priority_values_first=False,
            abort_on_priority_when_disabled=False,
            processed_tokens_counter=0,
            uocr_runtime=uocr_runtime,
            invariant_checker=SimpleNamespace(expect_output=lambda req: None),
            request_retirer=RequestRetirer(
                tree_cache=Mock(),
                beam_coordinator=Mock(),
                hisparse_coordinator=None,
                uocr_runtime=uocr_runtime,
                sampling_params_pool=idle_sampling_params_pool(),
                send_abort_output=Mock(),
                stream_output=Mock(),
            ),
        )
        move(queued, s.waiting_queue)
        s._flush_linker_ingress_batch = lambda: None
        s._uses_pp_linker_boundary = lambda: False
        s._set_or_validate_priority = partial(Scheduler._set_or_validate_priority, s)
        s._abort_unavailable = partial(Scheduler._abort_unavailable, s)
        s._abort_on_queued_limit = partial(Scheduler._abort_on_queued_limit, s)
        s._prefetch_kvcache = lambda req: None
        return s

    def test_priority_admission_is_atomic(self):
        equal = _req("equal", tokens=4)
        queued = [
            _req("a", tokens=3, priority=-1),
            _req("b", tokens=3, priority=-2),
            equal,
        ]
        s = self._queue(*queued)
        for tokens in (8, 11):
            incoming = _req("incoming", tokens=tokens)
            self.assertTrue(Scheduler._abort_on_queued_limit(s, incoming))
            self.assertEqual(list(s.waiting_queue), queued)
            output = s.request_retirer.send_abort_output.call_args.args[0]
            self.assertEqual(output.finished_reason["status_code"], 503)

        self.assertFalse(Scheduler._abort_on_queued_limit(s, _req("fits", tokens=6)))
        self.assertEqual(list(s.waiting_queue), [equal])

    def test_invalid_request_cannot_evict_valid_work(self):
        """Queue pressure must preserve a pending validation error and valid work."""
        queued = _req("queued", tokens=10, priority=-1)
        incoming = _req("invalid")
        incoming.request_finish(FINISH_ABORT("invalid logprob_start_len", 400))
        s = self._queue(queued)
        self.assertTrue(Scheduler._abort_on_queued_limit(s, incoming))
        self.assertEqual(list(s.waiting_queue), [queued])
        self.assertEqual(incoming.finished_reason.status_code, 400)

    def test_rid_conflict_preserves_unrelated_eviction_candidates(self):
        """A conflicting request ID must not cost other requests their queue slots."""
        other = _req("other", tokens=4, priority=-2)
        conflict = _req("same", tokens=4, priority=-1)
        incoming = _req("same", tokens=7)
        s = self._queue(other, conflict)
        self.assertTrue(Scheduler._abort_on_queued_limit(s, incoming))
        self.assertEqual(list(s.waiting_queue), [other])
        self.assertTrue(conflict.finished() and incoming.finished())

    def test_uocr_parked_followup_defers_queue_admission_until_released(self):
        """A parked OCR follow-up must not evict waiting work before release."""
        queued = _req("queued", tokens=6, priority=-1)
        pred = _req("win-1", tokens=4, custom_params={KEY_KEEP: True})
        followup = _req(
            "win-2", tokens=6, priority=0, custom_params={KEY_AFTER: "win-1"}
        )
        s = self._queue(queued, with_uocr=True)

        Scheduler._add_request_to_queue(s, followup)
        self.assertEqual(list(s.waiting_queue), [queued])
        self.assertEqual(
            list(s.uocr_runtime.request_lists()[ListKind.UOCR_PARKED]), [followup]
        )

        pred.finish_outside_step(FINISH_LENGTH(1))
        s.uocr_runtime._prefetch.on_window_finished(pred)
        self.assertEqual(list(s.uocr_runtime.released), [followup])

        Scheduler._add_request_to_queue(s, followup)
        self.assertEqual(list(s.waiting_queue), [followup])
        self.assertTrue(queued.finished())
        self.assertEqual(queued.finished_reason.status_code, 503)

    def test_uocr_retracted_window_restores_prompt_before_admission(self):
        """Retracted OCR windows must be charged their restored full prompt length."""
        queued = _req("queued", tokens=4, priority=0)
        s = self._queue(queued, with_uocr=True)

        over_budget = _req("win-over", tokens=6, priority=0)
        full_ids = array("q", [1]) * 8
        req_state(over_budget).orig_prompt = PromptSnapshot(
            input_ids=full_ids,
            input_ids_unpadded=full_ids,
            fill_ids=full_ids,
            items=[],
            offsets=[],
        )
        Scheduler._add_request_to_queue(s, over_budget, is_retracted=True)
        self.assertEqual(len(over_budget.origin_input_ids), 8)
        self.assertTrue(over_budget.finished())
        self.assertEqual(over_budget.finished_reason.status_code, 503)
        self.assertEqual(list(s.waiting_queue), [queued])

        at_boundary = _req("win-fit", tokens=4, priority=0)
        exact_ids = array("q", [2]) * 6
        req_state(at_boundary).orig_prompt = PromptSnapshot(
            input_ids=exact_ids,
            input_ids_unpadded=exact_ids,
            fill_ids=exact_ids,
            items=[],
            offsets=[],
        )
        Scheduler._add_request_to_queue(s, at_boundary, is_retracted=True)
        self.assertEqual(len(at_boundary.origin_input_ids), 6)
        self.assertFalse(at_boundary.finished())
        self.assertEqual(list(s.waiting_queue), [queued, at_boundary])


if __name__ == "__main__":
    unittest.main()
