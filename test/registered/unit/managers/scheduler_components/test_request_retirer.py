import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.environ import envs
from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_LENGTH
from sglang.srt.managers.scheduler_components import request_retirer
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.sampling import sampling_params_pool
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.sampling.sampling_params_pool import SamplingParamsPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq, release_only_retirer
from sglang.test.test_utils import CustomTestCase, enter_scope

register_cpu_ci(est_time=13, suite="base-a-test-cpu")

# mem_cache defines the steps; the retirer is where they belong.

# The functions outside `RequestRetirer` that still run a release step
# themselves. It only shrinks: a new exit goes through `RequestRetirer`.


def _req(finished_reason, calls):
    return FakeReq(
        finished_reason=finished_reason,
        cache_request_handle=object(),
        session=SimpleNamespace(
            streaming=True, abort_req=lambda: calls.append("session")
        ),
        get_mm_token_counts=lambda: calls.append("counts"),
        release_mm_inputs_on_abort=lambda: calls.append("mm"),
        kv=SimpleNamespace(holds_kv=True, holds_mamba=False, retraction_backup=None),
    )


class TestRelease(CustomTestCase):
    def test_release_calls_both_completion_observers(self):
        calls = []
        retirer = release_only_retirer(MagicMock())
        retirer.observe_finished = lambda req: calls.append(("budget", req))
        retirer.release_observer = lambda req: calls.append(("latency", req))
        req = _req(FINISH_LENGTH(1), [])
        req.kv.holds_kv = False
        with patch.object(request_retirer, "discard_kv_cache_backup"):
            retirer.release(req, checkpoint=False)
        self.assertEqual(calls, [("budget", req), ("latency", req)])

    def test_release_observes_completed_output_but_not_aborts(self):
        from sglang.srt.managers.scheduler_components.reasoning_effort_budget import (
            ReasoningEffortBudget,
        )

        policy = ReasoningEffortBudget("adaptive", initial=0.7, minimum=0.098)
        retirer = release_only_retirer(MagicMock())
        retirer.observe_finished = policy.observe
        for reason in (FINISH_LENGTH(100), FINISH_ABORT()):
            req = _req(reason, [])
            req.reasoning_effort_hint = "low"
            req.reasoning_budget_observed = False
            req.reasoning_budget_weight_version = "v1"
            req.lora_id = None
            req.output_ids = [1] * 100
            req.sampling_params = SimpleNamespace(ignore_eos=False)
            with patch.object(request_retirer, "release_kv_cache"):
                retirer.release(req, checkpoint=False)
        history = next(iter(policy.histories.values()))
        self.assertEqual(list(history.lengths), [100])

    def _release(self, req, calls, checkpoint=False, verb="release"):
        tree_cache = MagicMock()
        tree_cache.finish.side_effect = lambda handle, outcome: calls.append(outcome)
        retirer = release_only_retirer(
            tree_cache,
            beam_coordinator=SimpleNamespace(
                retire_group=lambda req: calls.append("beam")
            ),
        )
        retirer.send_abort_output = lambda abort_req, req: calls.append("output")
        with (
            patch.object(
                request_retirer,
                "release_kv_cache",
                side_effect=lambda req, cache, *, checkpoint: calls.append(checkpoint),
            ),
            patch.object(request_retirer, "make_abort_req"),
        ):
            getattr(retirer, verb)(req, checkpoint=checkpoint)

    def test_takes_the_request_out_of_its_list(self):
        # A PD transfer or bootstrap failure ends a request still in its queue.
        calls = []
        req, other = _req(FINISH_ABORT(), calls), _req(None, calls)
        queue = IndexedReqList(ListKind.PD_SENDING)
        move([req, other], queue)

        self._release(req, calls)

        self.assertEqual(list(queue), [other])
        self.assertIsNone(req.owner_list)


class TestPenaltyIndexExit(CustomTestCase):
    def _penalized(self, finished_reason):
        retirer = release_only_retirer(MagicMock())
        retirer.send_abort_output = lambda abort_req, req: None
        with patch.object(sampling_params_pool, "num_watermark_fields", return_value=0):
            pool = SamplingParamsPool(num_rows=1, vocab_size=1, device="cpu")
        retirer.sampling_params_pool = pool
        req = _req(finished_reason, [])
        req.penalty_index = None
        req.sampling_params = SamplingParams(presence_penalty=1.0)
        req.output_ids = []
        pool.penalty_state_pool.alloc([req])
        return retirer, req, pool.penalty_state_pool

    def test_release_frees_the_index(self):
        retirer, req, penalties = self._penalized(FINISH_LENGTH(length=0))
        with patch.object(request_retirer, "release_kv_cache"):
            retirer.release(req, checkpoint=False)
        self.assertIsNone(req.penalty_index)
        self.assertEqual(penalties.num_indices, 0)


class TestTakeOutWithoutRelease(CustomTestCase):
    def setUp(self):
        super().setUp()
        enter_scope(self, envs.SGLANG_ENABLE_RUNNING_REQS_CHECK.override(True))
        enter_scope(self, envs.SGLANG_IS_IN_CI.override(False))
        self.retirer = release_only_retirer()

    def test_abandon_takes_a_listed_request_out_as_its_exit(self):
        req = FakeReq(rid="r", bootstrap_room=7)
        queue = IndexedReqList(ListKind.PD_RELEASING)
        move([req], queue)

        self.retirer.abandon(req, RuntimeError("release failed"))

        self.assertIsNone(req.owner_list)
        self.assertEqual(req.exit_via, "abandon")

    def test_abandon_after_the_release_took_it_out_does_nothing(self):
        req = FakeReq(rid="r", bootstrap_room=7, exit_via="release")

        self.retirer.abandon(req, RuntimeError("release failed"))

        self.assertEqual(req.exit_via, "release")

    def test_abandon_raises_in_ci(self):
        req = FakeReq(rid="r", bootstrap_room=7)
        with (
            envs.SGLANG_IS_IN_CI.override(True),
            self.assertRaisesRegex(RuntimeError, "release failed"),
        ):
            self.retirer.abandon(req, RuntimeError("release failed"))

    def test_settle_output_takes_a_released_request_out_without_an_exit(self):
        req = FakeReq(rid="r", bootstrap_room=7, exit_via="release")
        deferred = IndexedReqList(ListKind.DEFERRED)
        move([req], deferred)

        self.retirer.settle_output(req)

        self.assertIsNone(req.owner_list)
        self.assertEqual(req.exit_via, "release")


class TestStreamThenRelease(CustomTestCase):
    def _run(self, reqs, log):
        def send():
            log.append("send")
            for req in reqs:
                if req.finished_len is None:
                    req.finished_len = 4

        def release(req):
            log.append((req.rid, req.finished_len))

        ops = [partial(release, req) for req in reqs]
        request_retirer.stream_then_release(stream=send, reqs=reqs, release_ops=ops)
        self.assertEqual(ops, [])

    def test_releases_see_the_finished_len_from_before_the_send(self):
        log = []
        filled, preset = FakeReq(rid="a"), FakeReq(rid="b", finished_len=2)
        self._run([filled, preset], log)
        self.assertEqual(log, ["send", ("a", None), ("b", 2)])
        self.assertEqual((filled.finished_len, preset.finished_len), (4, 2))


if __name__ == "__main__":
    unittest.main()
