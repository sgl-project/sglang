"""Tests for deferred chunked-prefill aborts."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_scope,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

import threading  # noqa: E402

from sglang.srt.disaggregation.base.conn import KVPoll  # noqa: E402
from sglang.srt.disaggregation.common.conn import (  # noqa: E402
    CommonKVManager,
    CommonKVSender,
)
from sglang.srt.disaggregation.common.messages import AckTarget  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.managers.io_struct import AbortReq  # noqa: E402
from sglang.srt.managers.req import Req  # noqa: E402
from sglang.srt.managers.req_types import FINISH_ABORT  # noqa: E402
from sglang.srt.managers.scheduler import Scheduler  # noqa: E402
from sglang.srt.managers.scheduler_components import (  # noqa: E402
    request_retirer as retirer_mod,
)
from sglang.srt.managers.scheduler_components.inflight_steps import (  # noqa: E402
    InflightSteps,
)
from sglang.srt.managers.scheduler_components.request_list import move  # noqa: E402
from sglang.test.scheduler_test_utils import (  # noqa: E402
    FakeReq,
    empty_request_lists,
    idle_sampling_params_pool,
)

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _FakeReq(FakeReq):
    """Minimal stand-in for Req: only the fields the abort paths touch."""

    request_finish = Req.request_finish
    clear_requested_finish = Req.clear_requested_finish
    finish_outside_step = Req.finish_outside_step

    def __init__(self, rid: str):
        self.rid = rid
        # Mirrors Req.kv; the abort paths read only these fields.
        self.kv = SimpleNamespace(
            holds_kv=True, holds_mamba=False, retraction_backup=None
        )
        self.to_finish = None
        self.finished_reason = None
        self._finished = False
        self.discard_output_reason = None
        self.pp_linker_verdict_pending = False
        self.return_logprob = False
        self.output_ids = []
        self.weight_version_events = []
        self.prefill_weight_versions = None
        self.time_stats = Mock()
        self.cache_request_handle = None

    def finished(self):
        return self._finished


def _make_scheduler(pending_req, *, chunked_req, running_reqs) -> Scheduler:
    sched = Scheduler.__new__(Scheduler)
    sched.enable_unified_cache_external_linker = False
    empty_request_lists(sched)
    sched.enable_continuous_input_polling = False
    sched.inflight_steps = InflightSteps()
    if chunked_req is not None:
        move([chunked_req], sched.chunked_reqs)
    sched._pending_chunked_abort_req = pending_req
    sched.enable_hicache_storage = False
    sched.mm_receiver = None
    sched.rust_server = None
    sched.running_batch = SimpleNamespace(reqs=running_reqs)
    sched.last_batch = None
    sched.beam_coordinator = Mock()
    sched.output_streamer = Mock()
    sched.metrics_reporter = SimpleNamespace(enable_metrics=False)
    sched.enable_hisparse = False
    sched.tree_cache = Mock()
    sched.hisparse_coordinator = None
    sched.uocr_runtime = None
    sched.ipc_channels = Mock()
    sched.sampling_params_pool = idle_sampling_params_pool()
    sched.init_request_retirer()
    return sched


_TIMEOUT_MESSAGE = "Request running timeout reached."


def _timeout_abort(rid: str) -> AbortReq:
    """The abort `Scheduler._poll_timeout_aborts` emits for a request."""
    return AbortReq(
        rid=rid,
        abort_message=_TIMEOUT_MESSAGE,
        finished_reason={
            "type": "abort",
            "status_code": 503,
            "message": _TIMEOUT_MESSAGE,
        },
    )


class TestPendingChunkedAbortRace(CustomTestCase):
    def setUp(self):
        enter_scope(self, published_topology())

    def test_req_left_chunked_slot_is_aborted(self):
        req = _FakeReq("zombie_rid")
        sibling = _FakeReq("zombie_rid-1")
        sched = _make_scheduler(req, chunked_req=None, running_reqs=[req, sibling])
        sched._pending_chunked_abort_reason = FINISH_ABORT(
            message=_TIMEOUT_MESSAGE, status_code=503
        )

        sched.process_pending_chunked_abort()

        self.assertIsNone(sibling.to_finish)
        self.assertIsNotNone(req.to_finish, "recorded abort was never applied")
        self.assertEqual(req.to_finish.status_code, 503)
        self.assertEqual(req.to_finish.message, _TIMEOUT_MESSAGE)
        self.assertIsNone(sched._pending_chunked_abort_req)

    def test_discarded_chunk_keeps_its_abort_reason(self):
        req = _FakeReq("failed_load")
        req.discard_output_reason = FINISH_ABORT("External KV cache load failed", 503)
        sched = _make_scheduler(req, chunked_req=req, running_reqs=[])

        with (
            patch.object(sched.request_retirer, "_detach"),
            patch.object(retirer_mod, "release_kv_cache"),
        ):
            sched.process_pending_chunked_abort()

        self.assertEqual(req.finished_reason.status_code, 503)
        (abort_req, _), _ = sched.ipc_channels.send_to_tokenizer.send_output.call_args
        self.assertEqual(abort_req.finished_reason, req.discard_output_reason.to_json())

    def test_timeout_abort_of_chunked_req_keeps_its_reason(self):
        """REGRESSION: a timeout abort of a request in the chunked slot reaches
        the tokenizer with its 503, as it does for a waiting or a running one."""
        req = _FakeReq("long_prompt")
        sched = _make_scheduler(None, chunked_req=req, running_reqs=[])

        sched.abort_request(_timeout_abort(req.rid))
        with (
            patch.object(sched.request_retirer, "_detach"),
            patch.object(retirer_mod, "release_kv_cache"),
        ):
            sched.process_pending_chunked_abort()

        self.assertEqual(req.finished_reason.status_code, 503)
        (abort_req, _), _ = sched.ipc_channels.send_to_tokenizer.send_output.call_args
        self.assertEqual(abort_req.finished_reason, req.finished_reason.to_json())
        self.assertEqual(abort_req.finished_reason["message"], _TIMEOUT_MESSAGE)

    def test_timeout_abort_of_a_prefix_rid_sends_no_reason(self):
        """A timeout of `job_1` also matches `job_10` by prefix; `job_10` must not
        be told it timed out."""
        req = _FakeReq("job_10")
        sched = _make_scheduler(None, chunked_req=req, running_reqs=[])

        sched.abort_request(_timeout_abort("job_1"))
        with (
            patch.object(sched.request_retirer, "_detach"),
            patch.object(retirer_mod, "release_kv_cache"),
        ):
            sched.process_pending_chunked_abort()

        (abort_req, _), _ = sched.ipc_channels.send_to_tokenizer.send_output.call_args
        self.assertIsNone(abort_req.finished_reason)

    def test_prefix_match_keeps_the_chunked_reqs_own_timeout(self):
        """`job_10` and `job_1` time out together: `job_10` keeps its own 503
        whichever abort is handled first."""
        for order in (("job_10", "job_1"), ("job_1", "job_10")):
            with self.subTest(order=order):
                req = _FakeReq("job_10")
                sched = _make_scheduler(None, chunked_req=req, running_reqs=[])

                for rid in order:
                    sched.abort_request(_timeout_abort(rid))
                with (
                    patch.object(sched.request_retirer, "_detach"),
                    patch.object(retirer_mod, "release_kv_cache"),
                ):
                    sched.process_pending_chunked_abort()

                self.assertEqual(req.finished_reason.status_code, 503)
                (abort_req, _), _ = (
                    sched.ipc_channels.send_to_tokenizer.send_output.call_args
                )
                self.assertEqual(
                    abort_req.finished_reason, req.finished_reason.to_json()
                )

    def test_retracted_chunked_req_in_waiting_queue_is_not_dropped(self):
        """REGRESSION: a pending chunked abort whose request was retracted into
        waiting_queue (holds_kv=False, still owned by waiting_queue) must still
        be aborted instead of silently dropped."""
        req = _FakeReq("retracted_chunk")
        req.kv.holds_kv = False
        sched = _make_scheduler(req, chunked_req=None, running_reqs=[])
        move([req], sched.waiting_queue)
        sched._pending_chunked_abort_reason = FINISH_ABORT(
            message=_TIMEOUT_MESSAGE, status_code=503
        )

        with (
            patch.object(sched.request_retirer, "_detach"),
            patch.object(retirer_mod, "release_kv_cache"),
        ):
            sched.process_pending_chunked_abort()

        self.assertNotIn(req, sched.waiting_queue)
        self.assertIsNone(sched._pending_chunked_abort_req)
        self.assertIsNotNone(req.finished_reason)
        (abort_req, _), _ = sched.ipc_channels.send_to_tokenizer.send_output.call_args
        self.assertEqual(abort_req.finished_reason["status_code"], 503)
        self.assertEqual(abort_req.finished_reason["message"], _TIMEOUT_MESSAGE)

    def test_retract_batches_drains_pending_chunked_abort(self):
        """REGRESSION: pause_generation(mode='retract') after a deferred abort
        of chunked_req must abort the request instead of retracting it back
        into waiting_queue."""
        req = _FakeReq("paused_aborted_chunk")
        sched = _make_scheduler(None, chunked_req=req, running_reqs=[])
        sched.dllm_config = None
        sched.decode_offload_manager = None
        sched.running_batch = SimpleNamespace(
            reqs=[], filter_batch=Mock(), batch_is_full=False
        )
        sched._add_request_to_queue = lambda r: move([r], sched.waiting_queue)

        def _fake_retract_all(reqs, request_retirer):
            for r in reqs:
                r.kv.holds_kv = False
            return []

        sched.abort_request(_timeout_abort(req.rid))
        with (
            patch.object(sched.request_retirer, "_detach"),
            patch.object(retirer_mod, "release_kv_cache"),
            patch(
                "sglang.srt.managers.scheduler.retract_all",
                side_effect=_fake_retract_all,
            ),
        ):
            sched._retract_batches([(sched.running_batch, None)])

        self.assertIsNone(sched.chunked_req)
        self.assertNotIn(req, sched.waiting_queue)
        self.assertIsNone(sched._pending_chunked_abort_req)
        self.assertIsNotNone(req.finished_reason)
        self.assertEqual(req.finished_reason.status_code, 503)
        (abort_req, _), _ = sched.ipc_channels.send_to_tokenizer.send_output.call_args
        self.assertEqual(abort_req.finished_reason["status_code"], 503)
        self.assertEqual(abort_req.finished_reason["message"], _TIMEOUT_MESSAGE)


class _SendBookkeeping(CommonKVManager):
    """A connection's room status and send bookkeeping, without sockets."""

    def __init__(self):
        self.request_status = {}
        self.deferred_bootstrap = None
        self._deferred_ack_targets = {}
        self._deferred_ack_poisoned_rooms = set()
        self._staging_outstanding = {}
        self.failure_lock = threading.Lock()
        self.failure_records = {}
        self.req_to_decode_prefix_len = {}
        self.transfer_infos = {}
        self._staging_ctx = None


class TestPrefillAbortRetiresSendRecord(CustomTestCase):
    """REGRESSION: abort paths that never clear the sender still drop the
    room's send record after its first chunk was sent."""

    ROOM = 42

    def setUp(self):
        enter_scope(self, published_topology())
        # Leave the chunk outstanding to inspect ACK ownership after the wait.
        enter_scope(
            self, envs.SGLANG_DISAGGREGATION_PREFILL_RELEASE_DRAIN_TIMEOUT.override(0)
        )

    def _sender_after_first_chunk(self):
        manager = _SendBookkeeping()
        manager.update_status(self.ROOM, KVPoll.Bootstrapping)
        manager.update_status(self.ROOM, KVPoll.Transferring)
        sender = CommonKVSender.__new__(CommonKVSender)
        sender.kv_mgr = manager
        sender.bootstrap_room = self.ROOM
        sender.conclude_state = None
        sender._owns_bootstrap_room = True
        sender.trace_ctx = Mock()
        # The first chunk, queued for the transfer worker and finished by it.
        record = manager.send_record(self.ROOM)
        manager.note_send_enqueued(self.ROOM)
        manager.note_send_finished(self.ROOM, record)
        self.assertEqual(manager.send_counts(self.ROOM), (1, 1))
        # Decode aborted too and waits for this rank's drain acknowledgement,
        # owed once a chunk still in flight drains: the abort leaves it owed.
        manager._staging_outstanding[self.ROOM] = 1
        manager.register_deferred_ack_target(
            self.ROOM, AckTarget("10.0.0.2", 7000, generation=1)
        )
        return manager, sender

    def _req(self, rid, sender):
        req = _FakeReq(rid)
        req.disagg_kv_sender = sender
        req.metadata_buffer_index = -1
        req.pending_bootstrap = False
        req.cache_request_handle = Mock()
        req.finished_reason = None
        return req

    def _assert_retired(self, manager, sender):
        # The abort concluded the room failed and cleared it; the drain
        # acknowledgement stays owed while a chunk is still in flight.
        self.assertEqual(manager._send_records, {})
        self.assertEqual(sender.conclude_state, KVPoll.Failed)
        self.assertNotIn(self.ROOM, manager.request_status)
        self.assertIn(self.ROOM, manager._deferred_ack_targets)

    def test_aborted_prefill_result(self):
        manager, sender = self._sender_after_first_chunk()
        req = self._req("aborted-result", sender)
        sched = _make_scheduler(None, chunked_req=None, running_reqs=[])
        sched.req_to_metadata_buffer_idx_allocator = Mock()

        with (
            patch.object(sched.request_retirer, "_detach"),
            patch.object(retirer_mod, "release_kv_cache"),
            self.assertLogs("sglang.srt.disaggregation.prefill", "WARNING"),
        ):
            self.assertTrue(sched._retire_aborted_prefill_result(req))

        self._assert_retired(manager, sender)


if __name__ == "__main__":
    unittest.main(verbosity=2)
