"""The scheduler must not schedule a request while its KV cache is released.

With --tokenizer-worker-num > 1 the pause reaches the other workers late and
the continue refusal is per worker, so a request or a continue still reaches
a scheduler whose KV cache is released (#45773).
"""

import unittest
from array import array
from unittest.mock import MagicMock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_scope,
    maybe_stub_sgl_kernel,
    published_topology,
)

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

maybe_stub_sgl_kernel()

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE, HEALTH_CHECK_RID_PREFIX
from sglang.srt.managers.io_struct import (
    AbortReq,
    BatchTokenizedGenerateReqInput,
    ContinueGenerationReqInput,
    FlushCacheReqInput,
    PauseGenerationReqInput,
    ReleaseMemoryOccupationReqInput,
    ResumeMemoryOccupationReqInput,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.kv_release_gate import KVReleaseGate
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.sampling.sampling_params import SamplingParams


def _generate(rid: str) -> TokenizedGenerateReqInput:
    return TokenizedGenerateReqInput(
        rid=rid,
        input_text="",
        input_ids=array("q", [1, 2, 3]),
        input_embeds=None,
        mm_inputs=None,
        token_type_ids=None,
        sampling_params=SamplingParams(max_new_tokens=1),
        return_logprob=False,
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
    )


def _scheduler(offload_tags: set) -> Scheduler:
    """A scheduler whose receiver and per-request dispatcher are the test's,
    over a real pause state and a real gate on `offload_tags`."""
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.pause_state = PauseState()
    scheduler.kv_release_gate = KVReleaseGate(offload_tags=offload_tags)
    scheduler.mm_feature_receive_budget = None
    scheduler.uocr_runtime = None
    scheduler.request_receiver = MagicMock()
    scheduler.metrics_reporter = MagicMock()
    scheduler._poll_timeout_aborts = MagicMock(return_value=[])
    scheduler.session_controller = MagicMock()
    scheduler.enable_unified_cache_external_linker = False
    scheduler._flush_linker_ingress_batch = MagicMock()
    scheduler.flush_wrapper = MagicMock()
    scheduler.checkpoint_manager = MagicMock()
    scheduler.external_corpus_manager = None
    scheduler.scheduler_stage_metrics = None
    scheduler._process_input_request = MagicMock()
    return scheduler


def _dispatched(scheduler: Scheduler) -> list:
    return [req for (req,), _ in scheduler._process_input_request.call_args_list]


class TestKVReleaseGate(CustomTestCase):
    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology())

    def test_requests_received_while_the_kv_cache_is_released_wait_for_the_resume(
        self,
    ):
        """A request dispatched over the released KV cache kills the scheduler;
        it must wait, in order, while control requests still get through."""
        offload_tags = set()
        scheduler = _scheduler(offload_tags)
        release = ReleaseMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])
        resume = ResumeMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])

        def dispatch(req):
            # The release and the resume take effect as they are dispatched.
            if req is release:
                offload_tags.add(GPU_MEMORY_TYPE_KV_CACHE)
            elif req is resume:
                offload_tags.clear()

        scheduler._process_input_request.side_effect = dispatch
        late = _generate("late")
        batch = BatchTokenizedGenerateReqInput(batch=[_generate("b0"), _generate("b1")])
        flush = FlushCacheReqInput()
        # A request received in the same poll as the release must wait too.
        scheduler.request_receiver.recv_requests.return_value = [release, late]
        scheduler.ingest_requests()
        scheduler.request_receiver.recv_requests.return_value = [flush, batch]
        scheduler.ingest_requests()
        self.assertEqual(_dispatched(scheduler), [release, flush])

        after = _generate("after")
        scheduler.request_receiver.recv_requests.return_value = [resume, after]
        scheduler.ingest_requests()
        self.assertEqual(
            _dispatched(scheduler), [release, flush, resume, late, batch, after]
        )

    def test_a_held_request_can_still_be_aborted(self):
        """An abort applies now to the live requests and again behind the held
        request it names, so a request given up on does not run after the resume."""
        offload_tags = {GPU_MEMORY_TYPE_KV_CACHE}
        gate = KVReleaseGate(offload_tags=offload_tags)
        held = _generate("held")
        abort = AbortReq(rid="held")
        unrelated = AbortReq(rid="other")

        self.assertEqual(list(gate.admit([unrelated])), [unrelated])
        self.assertEqual(list(gate.admit([held, abort])), [abort])

        offload_tags.clear()
        self.assertEqual(list(gate.admit([])), [held, abort])
        self.assertFalse(gate.holds_inputs())

    def test_a_health_check_is_not_held(self):
        """A canary is dropped, not held: replayed after the resume it would
        answer a check that already timed out."""
        gate = KVReleaseGate(offload_tags={GPU_MEMORY_TYPE_KV_CACHE})

        canary = _generate(f"{HEALTH_CHECK_RID_PREFIX}_1")
        self.assertEqual(list(gate.admit([canary])), [])
        self.assertFalse(gate.holds_inputs())

    def test_a_pause_or_continue_received_while_released_waits_for_the_resume(self):
        """A continue from a tokenizer worker that did not run the prepare is not
        refused there. Applied now it would schedule the requests a retract pause
        left waiting, without KV; dropped, it would leave the scheduler paused
        after the resume. So it waits, in order with a pause after it."""
        offload_tags = {GPU_MEMORY_TYPE_KV_CACHE}
        scheduler = _scheduler(offload_tags)
        scheduler.pause_state.pause()
        cont = ContinueGenerationReqInput()
        pause = PauseGenerationReqInput(mode="in_place")
        held = _generate("held")

        scheduler.request_receiver.recv_requests.return_value = [cont, held, pause]
        scheduler.ingest_requests()
        self.assertEqual(_dispatched(scheduler), [])

        offload_tags.clear()
        scheduler.request_receiver.recv_requests.return_value = []
        scheduler.ingest_requests()
        self.assertEqual(_dispatched(scheduler), [cont, held, pause])


if __name__ == "__main__":
    unittest.main()
