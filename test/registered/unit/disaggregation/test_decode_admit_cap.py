import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.arg_groups.pd_disaggregation_hook import handle_pd_disaggregation
from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX
from sglang.srt.disaggregation.admit_cap import (
    DecodeAdmitCap,
    maybe_create_decode_admit_cap,
)
from sglang.srt.disaggregation.decode import SchedulerDisaggregationDecodeMixin
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _req(rid: str, *, finished: bool = False, resumed: bool = False) -> FakeReq:
    return FakeReq(
        rid=rid,
        finished=lambda: finished,
        retracted_stain=resumed,
        kv=SimpleNamespace(restore_done_event=None, kv_committed_len=None),
        last_node=None,
        init_next_round_input=lambda tree_cache: None,
    )


def _cap(*, k, max_wait_s=float("inf"), sync_groups=(), clock=None):
    return DecodeAdmitCap(
        k=k,
        max_wait_s=max_wait_s,
        sync_groups=sync_groups,
        log_stats=False,
        clock=clock or _Clock(),
    )


class TestDecodeAdmitCap(CustomTestCase):
    def test_admits_up_to_k_unfinished_runners_within_free_slots(self):
        cap = _cap(k=2)
        waiting = [_req("a"), _req("b"), _req("c")]
        # A finished request still in the batch does not count toward k.
        running = [_req("r0"), _req("r1", finished=True)]

        self.assertEqual(
            cap.allowance(waiting_queue=waiting, running_reqs=running, free_slots=6),
            1,
        )
        self.assertEqual(
            cap.allowance(waiting_queue=waiting, running_reqs=[], free_slots=1), 1
        )
        # A queue the cap would admit whole keeps the usual allowance.
        self.assertEqual(
            cap.allowance(waiting_queue=waiting[:1], running_reqs=[], free_slots=6),
            6,
        )

    def test_max_wait_admits_only_leading_expired_requests(self):
        clock = _Clock()
        cap = _cap(k=1, max_wait_s=1.5, clock=clock)
        running = [_req("r0")]
        waiting = [_req("a"), _req("b")]

        self.assertEqual(
            cap.allowance(waiting_queue=waiting, running_reqs=running, free_slots=6),
            0,
        )
        clock.now = 1.0
        waiting.append(_req("c"))
        self.assertEqual(
            cap.allowance(waiting_queue=waiting, running_reqs=running, free_slots=6),
            0,
        )
        # a and b have waited 1.5 s; c, seen at 1.0 s, has not.
        clock.now = 1.5
        self.assertEqual(
            cap.allowance(waiting_queue=waiting, running_reqs=running, free_slots=6),
            2,
        )

    def test_health_check_is_never_held(self):
        cap = _cap(k=1)
        waiting = [_req(f"{HEALTH_CHECK_RID_PREFIX}0"), _req("a")]

        self.assertEqual(
            cap.allowance(
                waiting_queue=waiting, running_reqs=[_req("r0")], free_slots=6
            ),
            1,
        )

    def test_resumed_request_moves_ahead_and_is_never_held(self):
        """A request resumed after a retraction has streamed tokens already, so
        a wait would add to its inter-token latency."""
        cap = _cap(k=1)
        new, resumed = _req("new"), _req("resumed", resumed=True)
        waiting_queue = IndexedReqList(ListKind.WAITING)
        move([new, resumed], waiting_queue)

        cap.front_resumed(waiting_queue)

        self.assertEqual([req.rid for req in waiting_queue], ["resumed", "new"])
        self.assertEqual(
            cap.allowance(
                waiting_queue=waiting_queue, running_reqs=[_req("r0")], free_slots=6
            ),
            1,
        )

    def test_stats_stay_bounded_on_ranks_that_do_not_log(self):
        clock = _Clock()
        cap = _cap(k=1, max_wait_s=1.0, clock=clock)
        running = [_req("r0")]
        for i in range(100):
            waiting = [_req(f"q{i}")]
            self.assertEqual(
                cap.allowance(
                    waiting_queue=waiting, running_reqs=running, free_slots=6
                ),
                0,
            )
            clock.now += 1.5
            self.assertEqual(
                cap.allowance(
                    waiting_queue=waiting, running_reqs=running, free_slots=6
                ),
                1,
            )
            cap.on_admitted(waiting)
        # 150 s of held requests; only the current 30 s stats window is kept.
        self.assertLessEqual(len(cap._stats.waits_s), 21)

    def test_expired_count_follows_the_slowest_rank(self):
        """Ranks see different clocks; all must admit as many as the rank that
        sees the most expired requests, or their batches diverge."""
        group = object()
        cap = _cap(k=1, max_wait_s=1.0, sync_groups=[group])
        waiting = [_req("a"), _req("b"), _req("c")]

        def other_rank_saw_two_expired(flag, op, group):
            flag[0] = max(int(flag[0]), 2)

        with patch(
            "sglang.srt.disaggregation.admit_cap.dist.all_reduce",
            side_effect=other_rank_saw_two_expired,
        ) as all_reduce:
            allowed = cap.allowance(
                waiting_queue=waiting, running_reqs=[_req("r0")], free_slots=6
            )
            self.assertEqual(allowed, 2)
            self.assertEqual(all_reduce.call_args.kwargs["group"], group)

            # Nothing held back: no collective on this iteration.
            all_reduce.reset_mock()
            cap.allowance(waiting_queue=waiting[:1], running_reqs=[], free_slots=6)
            all_reduce.assert_not_called()


class TestMaybeCreateDecodeAdmitCap(CustomTestCase):
    def test_off_when_cap_is_zero(self):
        self.assertIsNone(
            maybe_create_decode_admit_cap(
                k=0, max_wait_ms=None, sync_groups=[], log_stats=False
            )
        )

    def test_reads_cap_and_max_wait_in_ms(self):
        cap = maybe_create_decode_admit_cap(
            k=1, max_wait_ms=1500, sync_groups=[None], log_stats=False
        )
        self.assertEqual(cap.k, 1)
        self.assertAlmostEqual(cap.max_wait_s, 1.5)

        cap = maybe_create_decode_admit_cap(
            k=1, max_wait_ms=None, sync_groups=[], log_stats=False
        )
        self.assertEqual(cap.max_wait_s, float("inf"))


class TestDecodeAdmissionCapServerArgs(CustomTestCase):
    def _validate(self, **kwargs):
        kwargs.setdefault("disaggregation_mode", "decode")
        server_args = ServerArgs(
            model_path="dummy", disaggregation_transfer_backend="nixl", **kwargs
        )
        handle_pd_disaggregation(server_args)

    def test_accepts_cap_on_a_decode_server(self):
        self._validate(disaggregation_decode_admission_cap=1)
        self._validate(
            disaggregation_decode_admission_cap=1,
            disaggregation_decode_admission_max_wait_ms=1500,
        )
        self._validate(
            disaggregation_mode="prefill",
            enable_pd_role_switch=True,
            moe_a2a_backend="none",
            disaggregation_decode_admission_cap=1,
        )

    def test_rejects_invalid_values(self):
        cases = [
            (dict(disaggregation_decode_admission_cap=-1), "must be >= 0"),
            (
                dict(disaggregation_decode_admission_max_wait_ms=1500),
                "requires --disaggregation-decode-admission-cap > 0",
            ),
            (
                dict(
                    disaggregation_decode_admission_cap=1,
                    disaggregation_decode_admission_max_wait_ms=-1,
                ),
                "must be >= 0",
            ),
        ]
        for kwargs, msg in cases:
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, msg):
                self._validate(**kwargs)

    def test_rejects_cap_outside_decode_and_under_pp(self):
        for mode in ("prefill", "null"):
            with (
                self.subTest(mode=mode),
                self.assertRaisesRegex(ValueError, "requires --disaggregation-mode"),
            ):
                self._validate(
                    disaggregation_mode=mode, disaggregation_decode_admission_cap=1
                )
        with self.assertRaisesRegex(ValueError, "pipeline parallelism"):
            self._validate(disaggregation_decode_admission_cap=1, pp_size=2)

    def test_rejects_cap_with_decode_host_receive(self):
        with self.assertRaisesRegex(ValueError, "decode host receive"):
            self._validate(
                disaggregation_decode_admission_cap=1,
                disaggregation_decode_host_receive_threshold=0.5,
            )

    def test_rejects_prealloc_bypass_outside_a_decode_server(self):
        cases = [
            (dict(disaggregation_decode_prealloc_bypass_limit=-1), "must be >= 0"),
            (
                dict(disaggregation_decode_prealloc_bypass_limit=1, pp_size=2),
                "pipeline parallelism",
            ),
            (
                dict(
                    disaggregation_decode_prealloc_bypass_limit=1,
                    enable_priority_scheduling=True,
                ),
                "priority",
            ),
        ]
        for kwargs, msg in cases:
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, msg):
                self._validate(**kwargs)
        for mode in ("prefill", "null"):
            with (
                self.subTest(mode=mode),
                self.assertRaisesRegex(ValueError, "requires --disaggregation-mode"),
            ):
                self._validate(
                    disaggregation_mode=mode,
                    disaggregation_decode_prealloc_bypass_limit=1,
                )
        self._validate(
            disaggregation_mode="prefill",
            enable_pd_role_switch=True,
            moe_a2a_backend="none",
            disaggregation_decode_prealloc_bypass_limit=1,
        )


class TestPrebuiltBatchHonoursCap(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def _prebuilt_batch(self, waiting_queue):
        scheduler = SimpleNamespace(
            grammar_manager=SimpleNamespace(has_waiting_grammars=lambda: False),
            waiting_queue=waiting_queue,
            running_reqs=KeyedReqList(ListKind.DECODING),
            enable_priority_scheduling=False,
            req_to_token_pool=SimpleNamespace(size=8),
            max_running_requests=8,
            get_max_running_requests=lambda: 8,
            token_to_kv_pool_allocator=None,
            tree_cache=None,
            model_config=None,
            enable_overlap=False,
            spec_algorithm=None,
            device="cpu",
            sampling_params_pool=SimpleNamespace(admit=lambda reqs: None),
            disagg_decode_admit_cap=_cap(k=1),
        )
        with (
            patch(
                "sglang.srt.disaggregation.decode.ScheduleBatch.init_new",
                side_effect=lambda reqs, *args, **kwargs: MagicMock(reqs=reqs),
            ),
            patch("sglang.srt.disaggregation.decode.set_time_batch"),
        ):
            return SchedulerDisaggregationDecodeMixin._get_new_prebuilt_batch(
                scheduler, SimpleNamespace(batch_size=lambda: 0, reqs=[])
            )

    def test_prebuilt_batch_admits_only_up_to_the_cap(self):
        waiting_queue = IndexedReqList(ListKind.WAITING)
        move([_req("a"), _req("b"), _req("c")], waiting_queue)
        batch = self._prebuilt_batch(waiting_queue)

        self.assertEqual([req.rid for req in batch.reqs], ["a"])
        self.assertEqual([req.rid for req in waiting_queue], ["b", "c"])

    def test_prebuilt_batch_admits_a_resumed_request_first(self):
        waiting_queue = IndexedReqList(ListKind.WAITING)
        move([_req("a"), _req("b"), _req("c", resumed=True)], waiting_queue)
        batch = self._prebuilt_batch(waiting_queue)

        self.assertEqual([req.rid for req in batch.reqs], ["c"])
        self.assertEqual([req.rid for req in waiting_queue], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
