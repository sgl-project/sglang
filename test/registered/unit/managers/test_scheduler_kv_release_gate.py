"""The scheduler must not schedule a request while its KV cache is released.

/pause_generation holds requests back only in the tokenizer process that
received it. With --tokenizer-worker-num > 1 a request from another worker,
or one let through by a /continue_generation that worker did not refuse,
still reaches the scheduler after /release_memory_occupation or
/checkpoint/prepare unmapped the KV cache, and in abort mode the scheduler
is not paused.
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
        """A request dispatched over the released KV cache runs over unmapped
        memory and kills the scheduler. It must wait, in order, and a control
        request such as the resume must still get through."""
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
        """A client that gives up on a held request must not have it run after
        the resume: the abort applies now to the live requests and again behind
        the held request it names, in arrival order."""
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
        """A canary replayed after the resume answers a check that already timed
        out, and one run over the released KV cache crashes. It is dropped, so
        the check times out and reports the server unhealthy."""
        gate = KVReleaseGate(offload_tags={GPU_MEMORY_TYPE_KV_CACHE})

        canary = _generate(f"{HEALTH_CHECK_RID_PREFIX}_1")
        self.assertEqual(list(gate.admit([canary])), [])
        self.assertFalse(gate.holds_inputs())

    def test_continue_generation_is_ignored_while_the_kv_cache_is_released(self):
        """The tokenizer refuses a continue mid-checkpoint only in the process
        that ran the prepare. One from another tokenizer worker would resume the
        waiting requests over the released KV cache."""
        offload_tags = {GPU_MEMORY_TYPE_KV_CACHE}
        scheduler = _scheduler(offload_tags)
        scheduler.pause_state.pause()

        scheduler.continue_generation(ContinueGenerationReqInput())
        self.assertTrue(scheduler.pause_state.paused)

        offload_tags.clear()
        scheduler.continue_generation(ContinueGenerationReqInput())
        self.assertFalse(scheduler.pause_state.paused)


if __name__ == "__main__":
    unittest.main()
