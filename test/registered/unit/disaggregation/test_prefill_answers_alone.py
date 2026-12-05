"""A prefill server answers a request without handoff information by itself.

The transfer-queue release path finishes such a request through
``update_finish_state``, so the response carries the real finish reason;
a request with a bootstrap host or room, the fake-bootstrap sentinel, or any
request on the fake transfer backend still takes the handoff finish.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation import utils  # noqa: E402
from sglang.srt.disaggregation.base import KVPoll  # noqa: E402
from sglang.srt.disaggregation.common.conn import CommonKVManager  # noqa: E402
from sglang.srt.disaggregation.mode import (  # noqa: E402
    FAKE_BOOTSTRAP_HOST,
    DisaggregationMode,
)
from sglang.srt.disaggregation.prefill import (  # noqa: E402
    PrefillBootstrapQueue,
    SchedulerDisaggregationPrefillMixin,
)
from sglang.srt.disaggregation.utils import (  # noqa: E402
    ReqToMetadataIdxAllocator,
    TransferBackend,
    answered_by_prefill,
    lacks_decode_peer,
)
from sglang.srt.managers.req_types import FINISH_LENGTH  # noqa: E402
from sglang.srt.managers.scheduler_components.request_list import (  # noqa: E402
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.runtime_context import get_parallel  # noqa: E402
from sglang.test.ci.ci_register import register_cpu_ci  # noqa: E402
from sglang.test.scheduler_test_utils import FakeReq, leaving_retirer  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PREFILL = DisaggregationMode.PREFILL


def _req(host, max_new_tokens=1, *, room=None):
    return SimpleNamespace(
        rid="r",
        bootstrap_host=host,
        bootstrap_room=room,
        disagg_prefill_dp_rank=None,
        sampling_params=SimpleNamespace(max_new_tokens=max_new_tokens),
    )


class TestAnsweredByPrefill(CustomTestCase):
    def test_only_a_request_without_a_host_or_room_is_standalone(self):
        cases = [
            (PREFILL, TransferBackend.NIXL, None, None, True),
            (PREFILL, TransferBackend.MOONCAKE, None, None, True),
            (PREFILL, TransferBackend.NIXL, None, 0, False),
            (PREFILL, TransferBackend.NIXL, "10.0.0.1", 7, False),
            (PREFILL, TransferBackend.NIXL, FAKE_BOOTSTRAP_HOST, None, False),
            (PREFILL, TransferBackend.FAKE, None, None, False),
            (DisaggregationMode.DECODE, TransferBackend.NIXL, None, None, False),
            (DisaggregationMode.NULL, TransferBackend.MOONCAKE, None, None, False),
        ]
        for mode, backend, host, room, expected in cases:
            with self.subTest(mode=mode, backend=backend, host=host, room=room):
                kwargs = dict(disaggregation_mode=mode, transfer_backend=backend)
                req = _req(host, room=room)
                self.assertEqual(lacks_decode_peer(req, **kwargs), expected)
                self.assertEqual(answered_by_prefill(req, **kwargs), expected)

    def test_admitted_request_asks_for_at_most_one_token(self):
        kwargs = dict(
            disaggregation_mode=PREFILL, transfer_backend=TransferBackend.NIXL
        )
        for asked in (0, 1):
            self.assertTrue(answered_by_prefill(_req(None, asked), **kwargs))
        # Intake rejects these before admission; reaching here is a bug.
        for asked in (2, 128, None):
            with self.assertRaises(AssertionError):
                answered_by_prefill(_req(None, asked), **kwargs)


class TestPrefillBootstrapAddress(CustomTestCase):
    def test_create_sender_for_coordinated_and_standalone_requests(self):
        queue = PrefillBootstrapQueue.__new__(PrefillBootstrapQueue)
        queue.scheduler = SimpleNamespace(disaggregation_mode=PREFILL)
        queue.transfer_backend = TransferBackend.ASCEND
        queue.bootstrap_port = 8998
        manager = CommonKVManager.__new__(CommonKVManager)
        manager.bootstrap_port = 8999
        manager.attn_dp_size = 1
        manager.attn_dp_rank = 0
        queue.kv_manager = manager

        cases = [
            (None, 0, "0.0.0.0", None, TransferBackend.ASCEND, "127.0.0.1:8999"),
            (None, 7, "::", None, TransferBackend.ASCEND, "[::1]:8999"),
            (None, 7, "192.0.2.1", None, TransferBackend.ASCEND, "192.0.2.1:8999"),
            (
                None,
                7,
                "::",
                "[2001:db8::1]:1234",
                TransferBackend.ASCEND,
                "[2001:db8::1]:8999",
            ),
            (
                "2001:db8::2",
                7,
                "::",
                None,
                TransferBackend.ASCEND,
                "[2001:db8::2]:8998",
            ),
            (
                None,
                None,
                "0.0.0.0",
                None,
                TransferBackend.FAKE,
                f"{FAKE_BOOTSTRAP_HOST}:8998",
            ),
        ]
        for host, room, bind, leader, backend, address in cases:
            with self.subTest(host=host, room=room, bind=bind, leader=leader):
                manager.bootstrap_host = bind
                manager.dist_init_addr = leader
                manager.bootstrap_server_address = (
                    manager._resolve_bootstrap_server_address()
                )
                req = _req(host, room=room)
                with patch(
                    "sglang.srt.disaggregation.prefill.get_kv_class"
                ) as get_class:
                    queue.create_sender(req, num_kv_heads=1)
                self.assertEqual(get_class.call_args.args[0], backend)
                self.assertEqual(
                    get_class.return_value.call_args.kwargs["bootstrap_addr"], address
                )

    def test_hostless_request_uses_its_rust_attention_dp_registry(self):
        queue = PrefillBootstrapQueue.__new__(PrefillBootstrapQueue)
        queue.scheduler = SimpleNamespace(
            disaggregation_mode=PREFILL,
            rust_server_endpoints=[
                {"dp_rank": 0, "endpoint": "http://127.0.0.1:8998"},
                {"dp_rank": 1, "endpoint": "http://127.0.0.1:8999"},
            ],
        )
        queue.transfer_backend = TransferBackend.ASCEND
        manager = CommonKVManager.__new__(CommonKVManager)
        manager.attn_dp_size = 2
        manager.attn_dp_rank = 1
        manager.bootstrap_port = 8998
        manager.bootstrap_host = "0.0.0.0"
        manager.dist_init_addr = None
        manager.bootstrap_server_address = manager._resolve_bootstrap_server_address()
        queue.kv_manager = manager

        with patch("sglang.srt.disaggregation.prefill.get_kv_class") as get_class:
            queue.create_sender(_req(None, room=7), num_kv_heads=1)
        self.assertEqual(
            get_class.return_value.call_args.kwargs["bootstrap_addr"], "127.0.0.1:8999"
        )


class _Stage(SchedulerDisaggregationPrefillMixin):
    """Single-rank prefill scheduler running the real transfer-queue path."""

    def __init__(self, transfer_backend):
        self.disaggregation_mode = PREFILL
        self.transfer_backend = transfer_backend
        self.attn_cp_cpu_group = self.attn_tp_cpu_group = None
        self.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
        self.req_to_metadata_buffer_idx_allocator = ReqToMetadataIdxAllocator(4)
        self.request_retirer = leaving_retirer()
        self.metrics_reporter = SimpleNamespace(enable_metrics=True)
        self.metrics_collector = Mock()
        self.batch_result_processor = Mock()
        self.scheduler_stage_metrics = None
        self.streamed = []
        self.output_streamer = SimpleNamespace(
            stream_output=lambda reqs, *args: self.streamed.extend(reqs)
        )
        self._release_mm_inputs = lambda req: None

    def transfer(self, host, max_new_tokens=1, *, room=None):
        """Queue a request whose transfer concludes at the next poll, recording
        which finish path the release takes."""
        calls = []
        req = FakeReq(
            rid="r",
            bootstrap_room=room,
            bootstrap_host=host,
            metadata_buffer_index=self.req_to_metadata_buffer_idx_allocator.alloc(),
            pending_bootstrap=False,
            finished_reason=None,
            return_logprob=False,
            return_routed_experts=False,
            sampling_params=SimpleNamespace(max_new_tokens=max_new_tokens),
            calls=calls,
            disagg_kv_sender=SimpleNamespace(
                poll=lambda: KVPoll.Success,
                clear=lambda: None,
                get_transfer_metric=lambda: None,
                kv_mgr=None,
            ),
            time_stats=SimpleNamespace(
                set_prefill_kv_transfer_finish_time=lambda: None,
                set_completion_time=lambda: None,
                compute_and_observe_kv_transfer_metrics=lambda metric: None,
                trace_ctx=SimpleNamespace(abort=lambda **kw: None),
            ),
        )

        def finish_outside_step(reason):
            calls.append(("outside", reason))
            req.finished_reason = reason

        def update_finish_state(new_accepted_len=1):
            calls.append(("update", None))
            req.finished_reason = "the sampled token's own finish"

        req.finish_outside_step = finish_outside_step
        req.update_finish_state = update_finish_state
        req.finished = lambda: req.finished_reason is not None
        move([req], self.disagg_prefill_transfer_queue)
        return req

    def release(self):
        with get_parallel().override(pp_rank=0, pp_size=1, tp_rank=0):
            return self.process_disagg_prefill_transfer_queue()


class TestTransferQueueFinish(CustomTestCase):
    def setUp(self):
        self._patch = patch.object(
            utils, "_all_reduce_polls", lambda polls, group: polls
        )
        self._patch.start()

    def tearDown(self):
        self._patch.stop()

    def _finish(self, backend, host, max_new_tokens=1, *, room=None):
        stage = _Stage(backend)
        req = stage.transfer(host, max_new_tokens, room=room)
        done = stage.release()
        self.assertEqual(done, [req])
        self.assertEqual(stage.streamed, [req])
        self.assertEqual(len(req.calls), 1)
        return req.calls[0]

    def test_hostless_request_finishes_with_its_real_reason(self):
        for asked in (0, 1):
            with self.subTest(max_new_tokens=asked):
                kind, _ = self._finish(
                    TransferBackend.NIXL, host=None, max_new_tokens=asked
                )
                self.assertEqual(kind, "update")

    def test_hosted_request_still_hands_off(self):
        self._assert_handoff(host="10.0.0.1", room=7)

    def test_hostless_request_with_room_hands_off(self):
        self._assert_handoff(host=None, room=7)

    def _assert_handoff(self, host, room):
        kind, reason = self._finish(TransferBackend.NIXL, host=host, room=room)
        self.assertEqual(kind, "outside")
        self.assertIsInstance(reason, FINISH_LENGTH)
        self.assertEqual(reason.length, 0)


if __name__ == "__main__":
    unittest.main()
