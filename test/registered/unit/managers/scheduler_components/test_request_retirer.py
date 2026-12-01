import unittest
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

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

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

    def test_plugin_write_finishes_before_release_or_retract_reuses_kv(self):
        # A deferred plugin write after release corrupts the next owner's KV.
        for verb in ("release", "retract"):
            with self.subTest(verb=verb):
                slot = {"value": "old request", "pending": True}
                req = _req(FINISH_LENGTH(length=0), [])
                req.resumable_by_reprefill = True
                retirer = release_only_retirer(MagicMock())

                def finish_write():
                    slot.update(value="plugin write", pending=False)

                def reuse_slot(*args, **kwargs):
                    self.assertFalse(slot["pending"])
                    self.assertEqual(slot["value"], "plugin write")
                    slot["value"] = "next request"

                retirer.before_kv_release = finish_write
                with (
                    patch.object(request_retirer, "release_kv_cache", reuse_slot),
                    patch.object(
                        request_retirer,
                        "get_disagg",
                        return_value=SimpleNamespace(disaggregation_mode="null"),
                    ),
                ):
                    if verb == "release":
                        retirer.release(req, checkpoint=False)
                    else:
                        retirer.retract(req, offload_kv=False)
                self.assertEqual(slot["value"], "next request")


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
        pool.penalty_status_pool.alloc([req])
        return retirer, req, pool.penalty_status_pool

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


if __name__ == "__main__":
    unittest.main()
