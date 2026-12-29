"""The prefill bootstrap queue counts requests decode has reserved KV for that
are still waiting for a metadata buffer, and reports them in /v1/loads. It also
gives each request a sender with a bootstrap address that fits into a URL."""

import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.fake.conn import FakeKVSender
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.prefill import PrefillBootstrapQueue
from sglang.srt.disaggregation.utils import TransferBackend
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def bootstrap_queue(polls, free_buffers):
    """A bootstrap queue holding one request per poll, with `free_buffers`
    metadata buffers; returns the queue and its requests.

    The queue is a stand-in with the state `move_bootstrapped` reads; the
    production methods the pass reaches are bound to it."""
    queue = SimpleNamespace()
    queue.scheduler_stage_metrics = None
    queue.pp_size = 1
    queue.room_waiters = IndexedReqList(ListKind.PD_ROOM_WAITERS)
    queue.scheduler = SimpleNamespace(
        attn_cp_cpu_group=None, attn_tp_cpu_group=None, processed_tokens_counter=0
    )
    buffers = [free_buffers]

    def finalize(req):
        if buffers[0] == 0:
            return False
        buffers[0] -= 1
        return True

    queue.finalize_bootstrap = MagicMock(side_effect=finalize)
    queue.admit_room_waiters = MethodType(
        PrefillBootstrapQueue.admit_room_waiters, queue
    )
    queue.can_prefill_before_bootstrap = MethodType(
        PrefillBootstrapQueue.can_prefill_before_bootstrap, queue
    )
    reqs = [
        FakeReq(
            rid=f"r{i}",
            disagg_kv_sender=object(),
            prefill_attempt_count=0,
            is_retracted=False,
            swa_branching_seqlen=None,
            kv=SimpleNamespace(cache_protected_len=0),
            time_stats=MagicMock(),
        )
        for i in range(len(polls))
    ]
    queue.queue = IndexedReqList(ListKind.PD_BOOTSTRAP)
    move(list(reqs), queue.queue)
    queue.num_reserved_reqs = 0
    return queue, reqs


def run(queue, polls):
    with (
        patch(
            "sglang.srt.disaggregation.prefill.poll_and_all_reduce_attn_cp_tp_group",
            return_value=polls,
        ),
        patch(
            "sglang.srt.disaggregation.prefill.get_disagg",
            return_value=SimpleNamespace(
                optimistic_prefill_attempts=0,
                disaggregation_decode_allocation_policy="bootstrap",
            ),
        ),
    ):
        return PrefillBootstrapQueue.move_bootstrapped(
            queue, IndexedReqList(ListKind.WAITING)
        )


class TestPrefillBootstrapReservedReqs(unittest.TestCase):
    def test_optimistic_prefill_at_protected_window_boundary(self):
        """Only a branch beyond the protected prefix needs the write-through
        handoff to wait for bootstrap. A protected branch can proceed."""
        queue, (req,) = bootstrap_queue([KVPoll.Bootstrapping], 1)
        queue.scheduler.tree_cache = object()
        policy = SimpleNamespace(
            optimistic_prefill_attempts=1,
            disaggregation_decode_allocation_policy="bootstrap",
        )
        req.kv.cache_protected_len = 16
        with (
            patch("sglang.srt.disaggregation.prefill.get_disagg", return_value=policy),
            patch(
                "sglang.srt.disaggregation.prefill._uses_write_through_cache"
            ) as write_through,
        ):
            for enabled in (False, True):
                write_through.return_value = enabled
                for branch in (None, 15, 16, 17):
                    with self.subTest(write_through=enabled, branch=branch):
                        req.swa_branching_seqlen = branch
                        self.assertEqual(
                            queue.can_prefill_before_bootstrap(req),
                            not (enabled and branch == 17),
                        )
            req.swa_branching_seqlen = None
            req.prefill_attempt_count = 1
            self.assertFalse(queue.can_prefill_before_bootstrap(req))

    def test_counts_only_reserved_requests_left_without_a_buffer(self):
        """Two requests decode reserved for wait on the one free buffer; one
        decode has not answered for is not prefill's backlog."""
        polls = [KVPoll.WaitingForInput] * 3 + [KVPoll.Bootstrapping]
        queue, reqs = bootstrap_queue(polls, free_buffers=1)

        moved = run(queue, polls)

        self.assertEqual(moved, reqs[:1])
        self.assertEqual(queue.num_reserved_reqs, 2)

    def test_waiting_on_decode_counts_nothing(self):
        polls = [KVPoll.Bootstrapping] * 3
        queue, _ = bootstrap_queue(polls, free_buffers=0)

        self.assertEqual(run(queue, polls), [])
        self.assertEqual(queue.num_reserved_reqs, 0)

    def test_count_clears_when_the_queue_drains(self):
        polls = [KVPoll.WaitingForInput] * 2
        queue, reqs = bootstrap_queue(polls, free_buffers=0)
        run(queue, polls)
        self.assertEqual(queue.num_reserved_reqs, 2)

        queue.queue = IndexedReqList(ListKind.PD_BOOTSTRAP)
        self.assertEqual(run(queue, []), [])
        self.assertEqual(queue.num_reserved_reqs, 0)


def create_sender(bootstrap_host):
    """The sender that a prefill server on a real transfer backend gives a
    request with this bootstrap host."""
    queue = SimpleNamespace(
        scheduler=SimpleNamespace(disaggregation_mode=DisaggregationMode.PREFILL),
        transfer_backend=TransferBackend.MOONCAKE,
        bootstrap_port=8998,
        kv_manager=SimpleNamespace(
            sender_trace_module=None,
            deferred_bootstrap=None,
            is_dummy_cp_rank=True,  # contacts no bootstrap server
            update_status=lambda room, status: None,
        ),
    )
    req = FakeReq(
        bootstrap_host=bootstrap_host,
        bootstrap_room=7,
        disagg_prefill_dp_rank=None,
        sampling_params=SimpleNamespace(max_new_tokens=1),
    )
    PrefillBootstrapQueue.create_sender(queue, req, num_kv_heads=1)
    return req.disagg_kv_sender


class TestPrefillSenderAddress(CustomTestCase):
    def test_ipv6_host_gets_brackets(self):
        """The sender builds http:// URLs from the address, so an IPv6 host needs
        brackets to be told apart from the port."""
        sender = create_sender("2001:db8::1")
        self.assertEqual(sender.bootstrap_server_url, "[2001:db8::1]:8998")

    def test_request_without_a_host_gets_a_fake_sender(self):
        """The prefill server answers such a request itself; having no address to
        format must not raise in the scheduler."""
        self.assertIsInstance(create_sender(None), FakeKVSender)


if __name__ == "__main__":
    unittest.main()
