"""Exercise checkpoint and resume under real UniBoost KV pressure."""

import unittest

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.scripted_runtime.context import ScriptedContext
from sglang.test.scripted_runtime.test_case import ScriptedTestCase
from sglang.test.scripted_runtime_chunked_helpers import (
    advance_to_decode_step,
    base_engine_kwargs,
    run_until_finished,
)

register_cuda_ci(est_time=80, stage="extra-a", runner_config="1-gpu-small")


class TestUniboostDecodePreemption(ScriptedTestCase):
    ENGINE_KWARGS = base_engine_kwargs(
        max_total_tokens=512,
        page_size=16,
        context_length=512,
        attention_backend="triton",
        sampling_backend="pytorch",
        disable_overlap_schedule=True,
        disable_decode_cuda_graph=True,
        disable_prefill_cuda_graph=True,
        schedule_policy="uniboost",
        uniboost_preempt_wait_s=0.001,
        uniboost_preempt_quantum_tokens=4,
        uniboost_preempt_max_per_req=1,
    )

    def test_victim_resumes_with_the_same_tokens(self):
        self.server.execute_script(self._release_and_resume)

    @staticmethod
    def _release_and_resume(t: ScriptedContext):
        request = dict(
            prompt_len=224,
            prompt_token=123,
            max_new_tokens=64,
            ignore_eos=True,
            temperature=0,
        )
        baseline = t.start_req(**request)
        yield from advance_to_decode_step(baseline, 63)
        expected_tokens = list(baseline.req.output_ids)
        assert baseline.req.retraction_count == 0
        yield from run_until_finished(baseline)
        t.flush_cache()
        yield

        victim = t.start_req(**request)
        yield from advance_to_decode_step(victim, 8)
        # Each request fits alone, but the waiter's prompt cannot fit while
        # the victim still owns its KV and holds its remaining decode reserve.
        waiter = t.start_req(
            prompt_len=304,
            prompt_token=124,
            max_new_tokens=4,
            ignore_eos=True,
            temperature=0,
        )
        yield from run_until_finished(waiter)
        assert not victim.finished, "The waiter did not finish ahead of the victim"
        yield from advance_to_decode_step(victim, 63)
        assert victim.req.num_preemptions == 1, "Expected a UniBoost KV release"
        assert victim.req.retraction_count == 1
        assert list(victim.req.output_ids) == expected_tokens
        yield from run_until_finished(victim)


if __name__ == "__main__":
    unittest.main()
