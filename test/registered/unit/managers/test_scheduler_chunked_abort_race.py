"""Tests for deferred chunked-prefill aborts."""

import unittest
from datetime import timedelta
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
from sglang.srt.distributed.pp_sync_window import (  # noqa: E402
    RECEIVE_AHEAD_IDLE_TIMEOUT,
)
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.managers import scheduler_pp_mixin as pp_mixin  # noqa: E402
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
from sglang.srt.managers.scheduler_components.pause_state import (  # noqa: E402
    PauseState,
)
from sglang.srt.managers.scheduler_components.request_list import move  # noqa: E402
from sglang.srt.runtime_context import (  # noqa: E402
    get_context,
    get_disagg,
    get_memory,
    get_parallel,
)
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
        sched = _make_scheduler(req, chunked_req=None, running_reqs=[req])
        sched._pending_chunked_abort_reason = FINISH_ABORT(
            message=_TIMEOUT_MESSAGE, status_code=503
        )

        sched.process_pending_chunked_abort()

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

    def test_client_abort_of_chunked_req_sends_no_reason(self):
        """A client abort has no reason; the tokenizer writes its own message."""
        req = _FakeReq("client_gone")
        sched = _make_scheduler(None, chunked_req=req, running_reqs=[])

        sched.abort_request(AbortReq(rid=req.rid))
        with (
            patch.object(sched.request_retirer, "_detach"),
            patch.object(retirer_mod, "release_kv_cache"),
        ):
            sched.process_pending_chunked_abort()

        (abort_req, _), _ = sched.ipc_channels.send_to_tokenizer.send_output.call_args
        self.assertIsNone(abort_req.finished_reason)

    def test_aborted_chunked_req_releases_hisparse_before_kv(self):
        # Each chunk's extend allocates HiSparse spec scratch for the row.
        req = _FakeReq("hisparse_chunked")
        sched = _make_scheduler(req, chunked_req=req, running_reqs=[])
        calls = []
        hisparse_coordinator = Mock()
        hisparse_coordinator.release_request.side_effect = lambda req: calls.append(
            ("hisparse", req)
        )
        sched.request_retirer.hisparse_coordinator = hisparse_coordinator

        with (
            patch.object(sched.request_retirer, "_detach"),
            patch.object(
                retirer_mod,
                "release_kv_cache",
                side_effect=lambda req, *a, **kw: calls.append(("kv", req)),
            ),
        ):
            sched.process_pending_chunked_abort()

        self.assertEqual(calls, [("hisparse", req), ("kv", req)])


class TestPPPrefillLoopAppliesChunkedAbort(CustomTestCase):
    def setUp(self):
        enter_scope(self, published_topology(pp_size=2))

    def test_abort_clears_chunked_slot_before_admission(self):
        req = _FakeReq("chunked")
        req.disagg_kv_sender = None
        req.metadata_buffer_index = -1
        sched = _make_scheduler(None, chunked_req=req, running_reqs=[])
        get_context().override("test", disaggregation_mode="prefill")
        sched.req_to_metadata_buffer_idx_allocator = Mock()
        sched.init_pp_loop_state = Mock()
        sched.pp_loop_size = 1
        sched.launch_event = None
        sched.pause_state = PauseState()
        sched.pp_group = SimpleNamespace(
            is_first_rank=False, is_last_rank=True, cpu_group=object()
        )
        sched.mbs = [None]
        sched.running_mbs = [SimpleNamespace(reqs=[])]
        sched.last_mbs = [None]
        sched.process_bootstrapped_queue = Mock()
        sched._pp_commit_comm_work = Mock()
        sched.process_prefill_chunk = Mock()
        sched._process_hicache_events = Mock()

        def ingest(stop_at_pause):
            sched.abort_request(AbortReq(rid=req.rid))
            return []

        sched.ingest_requests = ingest
        chunked_at_admission = []

        def admit(running_batch):
            chunked_at_admission.append(sched.chunked_req)
            # Stop the infinite loop at admission.
            raise StopIteration

        sched.get_new_batch_prefill = admit

        with (
            patch.object(sched.request_retirer, "_detach"),
            patch.object(retirer_mod, "release_kv_cache"),
            envs.SGLANG_ENABLE_PP_PD_PREFILL_EARLY_SEND.override(False),
            patch(
                "torch.distributed.all_gather_object",
                side_effect=lambda votes, vote, **kw: votes.__setitem__(
                    slice(None), [vote, vote]
                ),
            ),
            self.assertRaises(StopIteration),
        ):
            Scheduler.event_loop_pp_disagg_prefill(sched)

        self.assertEqual(chunked_at_admission, [None])
        self.assertIsInstance(req.finished_reason, FINISH_ABORT)
        self.assertIsNone(sched._pending_chunked_abort_req)

    def test_startup_vote_runs_on_every_stage_even_with_the_kill_switch_off(self):
        for votes in ((False, True), (True, True), (False, False)):
            for local_vote in votes:
                with self.subTest(votes=votes, local_vote=local_vote):
                    sched = Scheduler.__new__(Scheduler)
                    sched.init_pp_loop_state = Mock()
                    sched.pp_loop_size = 1
                    sched.pp_group = SimpleNamespace(
                        cpu_group=object(), is_last_rank=False
                    )
                    sched.increment_scheduler_iterations = Mock(
                        side_effect=StopIteration
                    )
                    sched._pp_pd_early_send_enabled = (
                        envs.SGLANG_ENABLE_PP_PD_PREFILL_EARLY_SEND.get
                    )
                    # The same collective carries the local-result votes, here
                    # each stage's opposite of its early-send vote.
                    sched._pp_pd_local_result_enabled = lambda: not local_vote

                    def gather(gathered, vote, *, group):
                        # Third: the decoupled host loop, not asked for here.
                        self.assertEqual(vote, (local_vote, not local_vote, False))
                        self.assertIs(group, sched.pp_group.cpu_group)
                        self.assertEqual(gathered, [None, None])
                        gathered[:] = [(early, not early, False) for early in votes]

                    with (
                        envs.SGLANG_ENABLE_PP_PD_PREFILL_EARLY_SEND.override(
                            local_vote
                        ),
                        patch(
                            "torch.distributed.all_gather_object", side_effect=gather
                        ) as all_gather,
                        self.assertRaises(StopIteration),
                    ):
                        sched.event_loop_pp_disagg_prefill()

                    all_gather.assert_called_once()
                    self.assertEqual(sched.disagg_prefill_early_send_on, all(votes))
                    self.assertEqual(sched._pp_pd_local_result_on, not any(votes))
                    # An earlier stage then leaves decode's aux to the last one.
                    self.assertEqual(
                        sched.disagg_prefill_leaves_aux_to_last_stage, not any(votes)
                    )
                    # No send window and no receive thread: the loop is main's.
                    self.assertIsNone(sched._pp_host_send_window)
                    self.assertIsNone(sched._pp_dict_receiver)
                    self.assertIsNone(sched._pp_relay_receiver)

    @staticmethod
    def _stage_for_decouple_vote(**features):
        sched = Scheduler.__new__(Scheduler)
        sched._pp_pd_local_result_enabled = lambda: True
        sched.enable_unified_cache_external_linker = False
        sched.enable_hierarchical_cache = False
        sched.enable_lmcache = False
        sched.__dict__.update(features)
        return sched

    def test_decoupled_host_loop_vote_is_no_with_what_needs_lockstep(self):
        make = self._stage_for_decouple_vote
        unsupported = {
            "SGLANG_ENABLE_PP_PD_LOCAL_RESULT off or unsupported on this stage": dict(
                _pp_pd_local_result_enabled=lambda: False
            ),
            "the external linker": dict(enable_unified_cache_external_linker=True),
            "the hierarchical cache": dict(enable_hierarchical_cache=True),
            "LMCache": dict(enable_lmcache=True),
        }
        with envs.SGLANG_ENABLE_PP_PD_DECOUPLE_HOST.override(True):
            self.assertTrue(make()._pp_decouple_host_enabled())
            with (
                get_disagg().override(
                    disaggregation_decode_allocation_policy="prefill_complete"
                ),
                self.assertLogs(pp_mixin.logger, "WARNING") as logs,
            ):
                self.assertFalse(make()._pp_decouple_host_enabled())
            self.assertIn(
                "not supported with the prefill_complete decode allocation policy.",
                logs.output[0],
            )
            for what, feature in unsupported.items():
                with self.subTest(what=what):
                    with self.assertLogs(pp_mixin.logger, "WARNING") as logs:
                        self.assertFalse(make(**feature)._pp_decouple_host_enabled())
                    self.assertIn(f"not supported with {what}.", logs.output[0])
            with (
                get_memory().override(enable_flexkv=True),
                self.assertLogs(pp_mixin.logger, "WARNING") as logs,
            ):
                self.assertFalse(make(enable_lmcache=True)._pp_decouple_host_enabled())
            self.assertIn("not supported with FlexKV, LMCache.", logs.output[0])
        # Not asked for: no, and nothing to warn about.
        with self.assertNoLogs(pp_mixin.logger, "WARNING"):
            self.assertFalse(make(enable_lmcache=True)._pp_decouple_host_enabled())

    def test_decoupled_host_loop_starts_only_when_every_stage_votes_for_it(self):
        for other_stage, attn_tp_rank in ((True, 0), (True, 1), (False, 0)):
            with (
                self.subTest(other_stage=other_stage, attn_tp_rank=attn_tp_rank),
                get_parallel().override(
                    tp_size=2,
                    attn_tp_size=2,
                    attn_dp_size=1,
                    attn_cp_size=1,
                    tp_rank=attn_tp_rank,
                    attn_tp_rank=attn_tp_rank,
                    attn_dp_rank=0,
                    attn_cp_rank=0,
                    moe_ep_size=1,
                    moe_dp_size=1,
                    moe_tp_size=2,
                ),
            ):
                sched = Scheduler.__new__(Scheduler)
                sched.init_pp_loop_state = Mock()
                sched.pp_loop_size = 3
                sched.pp_group = SimpleNamespace(
                    cpu_group=object(),
                    cpu_group_timeout=timedelta(seconds=7),
                    is_first_rank=False,
                    is_last_rank=False,
                    recv_tensor_dict_host_part=Mock(),
                )
                sched.world_group = SimpleNamespace(
                    cpu_group_timeout=timedelta(seconds=9)
                )
                sched.attn_tp_group = object()
                sched.increment_scheduler_iterations = Mock(side_effect=StopIteration)
                sched._pp_pd_early_send_enabled = lambda: False
                sched._pp_pd_local_result_enabled = lambda: True
                sched._pp_decouple_host_enabled = lambda: True
                receivers = []

                def receive_ahead(**kwargs):
                    receivers.append(kwargs)
                    return Mock()

                def gather(gathered, vote, *, group):
                    self.assertEqual(vote, (False, True, True))
                    gathered[:] = [vote, (False, True, other_stage)]

                with (
                    patch("torch.distributed.all_gather_object", side_effect=gather),
                    patch.object(pp_mixin, "PPReceiveAhead", side_effect=receive_ahead),
                    self.assertLogs(pp_mixin.logger, "INFO") as logs,
                    self.assertRaises(StopIteration),
                ):
                    sched.event_loop_pp_disagg_prefill()

                said_no = [line for line in logs.output if "voted against" in line]
                if not other_stage:
                    self.assertIsNone(sched._pp_host_send_window)
                    self.assertEqual(receivers, [])
                    # This stage voted yes: its log says why it is in lockstep.
                    self.assertEqual(len(said_no), 1)
                    continue
                self.assertEqual(said_no, [])
                # The relay is waited `pp_loop_size` iterations late, and each
                # thread receives that many messages ahead. A pop waits as long
                # as the blocking receive it replaces: its group's timeout.
                self.assertEqual(sched._pp_host_send_window.rounds, 3)
                dicts, *relays = receivers
                self.assertEqual(dicts["depth"], 3)
                self.assertEqual(dicts["pop_timeout"], timedelta(seconds=7))
                # Tensor dicts stop between batches: the thread's receive must
                # not fail at the group's timeout.
                dicts["recv_one"]()
                sched.pp_group.recv_tensor_dict_host_part.assert_called_once_with(
                    all_gather_group=sched.attn_tp_group,
                    idle_timeout=RECEIVE_AHEAD_IDLE_TIMEOUT,
                )
                if attn_tp_rank:
                    # Only a stage's leader rank owns the request relay channel.
                    self.assertEqual(relays, [])
                    self.assertIsNone(sched._pp_relay_receiver)
                    continue
                (relay,) = relays
                self.assertEqual(relay["depth"], 3)
                self.assertEqual(relay["pop_timeout"], timedelta(seconds=9))
                self.assertEqual(
                    relay["recv_one"], sched._pp_recv_pyobj_from_prev_leader
                )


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

    def test_pending_chunked_abort(self):
        manager, sender = self._sender_after_first_chunk()
        req = self._req("chunked", sender)
        sched = _make_scheduler(req, chunked_req=req, running_reqs=[])
        get_context().override("test", disaggregation_mode="prefill")
        sched.req_to_metadata_buffer_idx_allocator = Mock()

        with (
            patch.object(sched.request_retirer, "_detach"),
            patch.object(retirer_mod, "release_kv_cache"),
        ):
            sched.process_pending_chunked_abort()

        self._assert_retired(manager, sender)

    def test_aborted_prefill_result(self):
        manager, sender = self._sender_after_first_chunk()
        req = self._req("aborted-result", sender)
        sched = _make_scheduler(None, chunked_req=None, running_reqs=[])
        sched.req_to_metadata_buffer_idx_allocator = Mock()

        with (
            patch.object(sched.request_retirer, "_detach"),
            patch.object(retirer_mod, "release_kv_cache"),
        ):
            self.assertTrue(sched._retire_aborted_prefill_result(req))

        self._assert_retired(manager, sender)


if __name__ == "__main__":
    unittest.main(verbosity=2)
