"""Prefill-first regression: fence one in-flight EAGLE result, never full drain.

Real request ownership, ScheduleBatch and EAGLE sidecar survive P reuse. GPU
streams are the only mocked boundary; this is not inference certification.
"""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.role_switch.local import (
    role_switch_paused_decode as paused,
)
from sglang.srt.disaggregation.role_switch.local.request_list import LocalListKind
from sglang.srt.disaggregation.role_switch.local.role_switch_coordinator import (
    RoleSwitchControllerConfig,
)
from sglang.srt.disaggregation.role_switch.local.role_switch_pending import (
    paused_decode_reserve,
)
from sglang.srt.disaggregation.role_switch.local.role_switch_policy import (
    PrefillFirstPolicy,
)
from sglang.srt.disaggregation.role_switch.local.scheduler_hooks import decode_batch
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.inflight_steps import InflightStep
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_components.request_retirer import _leave_owner_list
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.eagle_info import EagleDraftInput
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import make_inflight_steps
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def scheduler():
    running = KeyedReqList(ListKind.DECODING)
    waiting = IndexedReqList(ListKind.WAITING)
    parked = IndexedReqList(LocalListKind.PAUSED_DECODE)
    s = SimpleNamespace(
        disaggregation_mode=SimpleNamespace(value="decode"),
        pause_state=PauseState(),
        inflight_steps=make_inflight_steps(),
        last_batch=None,
        running_reqs=running,
        waiting_queue=waiting,
        paused_decode_queue=parked,
        page_size=256,
        forward_stream=Mock(),
        schedule_stream=Mock(),
        future_map=SimpleNamespace(flush_deferred_relay=lambda: None),
        running_batch=ScheduleBatch(reqs=[]),
        request_lists=lambda: {
            ListKind.DECODING: running,
            ListKind.WAITING: waiting,
            LocalListKind.PAUSED_DECODE: parked,
        },
    )
    return s


def req(rid, slot):
    r = Req(rid, None, array("q", [1] * 512), SamplingParams(max_new_tokens=512))
    r.output_ids = [2, 3, 4]
    r.kv.req_pool_idx = slot
    r.kv.kv_committed_len = 514
    r._pd_decode_owner = 0
    return r


class PausedDecodeTests(CustomTestCase):
    def test_arrival_preempts_busy_decode_without_dwell_or_full_drain(self):
        cfg = RoleSwitchControllerConfig(2)
        status = dict(
            role="decode",
            safe_to_switch=False,
            role_dwell_s=0,
            pending_prefill_count=1,
            unhealthy=False,
        )
        self.assertEqual(PrefillFirstPolicy().choose_target(status, cfg), "prefill")
        self.assertEqual(
            PrefillFirstPolicy().choose_target(
                dict(
                    role="prefill",
                    ready_carry_count=0,
                    prefill_capacity_blocked=False,
                    role_dwell_s=0,
                    queues={"paused_decode": 1, "waiting": 0},
                ),
                cfg,
            ),
            "decode",
        )

    def test_fence_allows_native_result_drain_but_no_next_launch(self):
        s = scheduler()
        r = req("active", 1)
        move([r], s.running_reqs)
        s.running_batch = ScheduleBatch(reqs=[r])
        r.inflight_steps = 1
        s.last_batch = s.running_batch
        s.inflight_steps.push(InflightStep(s.last_batch, object()))
        with patch.object(paused, "launch_fenced", return_value=True):
            with patch(
                "sglang.srt.disaggregation.role_switch.local.role_switch_control.prefill_quiesced",
                return_value=True,
            ):
                plan = decode_batch(
                    lambda *args: self.fail("must not allocate another decode"),
                    s,
                    s.running_batch,
                )
            self.assertIsNone(plan.batch_to_run)
            paused.progress(s)
            self.assertEqual(len(s.paused_decode_queue), 0)
            # Native overlap processes the outstanding result and clears last.
            s.inflight_steps.popleft()
            s.last_batch = None
            r.inflight_steps = 0
            paused.progress(s)
            self.assertEqual(list(s.paused_decode_queue), [r])
            self.assertTrue(s.running_batch.is_empty())
            self.assertTrue(r.kv.holds_kv)
            self.assertEqual(r.output_ids, [2, 3, 4])

    def test_parked_sidecar_survives_prefill_buffer_reuse_and_lease_abort(self):
        s = scheduler()
        r, w = req("running", 1), req("prebuilt-waiting", 2)
        move([r], s.running_reqs)
        move([w], s.waiting_queue)
        tensor = torch.tensor([[0.5]])
        info = EagleDraftInput(
            topk_p=tensor,
            topk_index=torch.tensor([[7]]),
            hidden_states=torch.ones((1, 8)),
            bonus_tokens=torch.tensor([4]),
        )
        s.running_batch = ScheduleBatch(
            reqs=[r],
            spec_info=info,
            seq_lens=torch.tensor([514]),
            req_pool_indices=torch.tensor([1]),
        )
        with patch.object(paused, "launch_fenced", return_value=True):
            paused.progress(s)
        self.assertEqual(
            [x.rid for x in s.paused_decode_queue], ["running", "prebuilt-waiting"]
        )
        tensor.zero_()
        info.hidden_states.zero_()
        s.disaggregation_mode.value = "prefill"
        paused.progress(s)
        self.assertTrue(s.running_batch.is_empty())
        s.disaggregation_mode.value = "decode"
        with patch.object(paused, "launch_fenced", return_value=False):
            paused.progress(s)
        self.assertEqual(list(s.running_reqs), [r])
        self.assertEqual(list(s.waiting_queue), [w])
        self.assertEqual(s.running_batch.spec_info.topk_p.item(), 0.5)
        self.assertEqual(s.running_batch.spec_info.hidden_states.sum().item(), 8)
        self.assertEqual(s.running_batch.seq_lens.item(), 514)
        self.assertEqual(len(s.paused_decode_queue), 0)
        self.assertEqual((r.kv.req_pool_idx, w.kv.req_pool_idx), (1, 2))
        self.assertEqual(r.output_ids, [2, 3, 4])

    def test_parked_growth_reserves_only_unallocated_owner_tail(self):
        s = scheduler()
        r = req("owner", 1)
        move([r], s.paused_decode_queue)
        self.assertEqual(paused_decode_reserve(s, extra_tokens=4), 512)
        r.kv.kv_committed_len = 1028
        self.assertEqual(paused_decode_reserve(s, extra_tokens=4), 0)

    def test_live_nonowner_replica_is_not_released_or_reinjected(self):
        from sglang.srt.disaggregation.role_switch.local import (
            role_switch_dsv4 as adapter,
        )

        s = scheduler()
        live, dead = req("live-owner", 1), req("completed-owner", 2)
        s.disagg_carry_queue = IndexedReqList(LocalListKind.CARRY)
        move([live, dead], s.disagg_carry_queue)
        released = []

        def release(r, **kwargs):
            released.append(r.rid)
            _leave_owner_list(r)

        s.request_retirer = SimpleNamespace(release=release)

        def gather(output, local, **kwargs):
            output[:] = [["live-owner"], [], [], []]

        with (
            get_parallel().override(
                tp_group=SimpleNamespace(world_size=4, cpu_group=object())
            ),
            patch("torch.distributed.all_gather_object", side_effect=gather),
            patch.object(adapter, "dsv4_role_switch_enabled", return_value=True),
        ):
            adapter.release_drained_carry(s, "prefill")
            adapter.release_drained_carry(s, "prefill")
        self.assertEqual(released, ["completed-owner"])
        self.assertEqual(list(s.disagg_carry_queue), [live])
        self.assertFalse(live.finished())
        self.assertTrue(live.kv.holds_kv)

    def test_capacity_refusal_runs_decode_until_space_or_new_input_changes(self):
        s = scheduler()
        sizes = [0, 16, 4]
        s.req_to_token_pool = SimpleNamespace(available_size=lambda: sizes[0])
        s.token_to_kv_pool_allocator = SimpleNamespace(
            available_size=lambda: sizes[1], swa_available_size=lambda: sizes[2]
        )
        pending = req("pending", 9)
        s.pending_prefill_queue = [pending]
        s.prefill_admission_no_token = True
        s.disaggregation_mode.value = "prefill"
        paused.remember_capacity_refusal(s, "decode")
        s.disaggregation_mode.value = "decode"
        self.assertFalse(paused.prefill_retry_ready(s))
        # One owner completing is enough; no all-owner drain requirement.
        sizes[0] = 1
        self.assertTrue(paused.prefill_retry_ready(s))
        sizes[0] = 0
        s.pending_prefill_queue.append(req("new-short-input", 10))
        self.assertTrue(paused.prefill_retry_ready(s))

    def test_deferred_relay_commits_before_prefill_overwrites_graph_payload(self):
        from sglang.srt.managers.overlap_utils import FutureMap, RelayPayload
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        s = scheduler()
        r = req("relay-owner", 1)
        move([r], s.running_reqs)
        info = EagleDraftInput(
            future_indices=torch.tensor([1]),
            topk_p=torch.tensor([[0.75]]),
            topk_index=torch.tensor([[7]]),
            hidden_states=torch.ones((1, 8)),
            bonus_tokens=torch.tensor([4]),
        )
        # Materialized CPU relay buffers avoid the CUDA stream constructor;
        # defer_relay/flush_deferred_relay/_stash themselves are real core code.
        relay = FutureMap.__new__(FutureMap)
        relay.spec_algo = SpeculativeAlgorithm.EAGLE
        relay._deferred_relay = None
        relay._relay = None
        relay.need_topk = relay.need_hidden_states = True
        relay.output_tokens_buf = torch.zeros(4, dtype=torch.int64)
        relay.topk_p_buf = torch.zeros((4, 1))
        relay.topk_index_buf = torch.zeros((4, 1), dtype=torch.int64)
        relay.hidden_states_buf = torch.zeros((4, 8))
        relay.draft_probs_buf = relay.dsa_topk_indices_buf = None
        relay.defer_relay(
            info.future_indices, RelayPayload.from_draft_input(info), info
        )
        s.future_map = relay
        s.running_batch = ScheduleBatch(reqs=[r], spec_info=info)
        with patch.object(paused, "launch_fenced", return_value=True):
            paused.park(s, "prefill")
        self.assertIsNone(relay._deferred_relay)
        info.topk_p.zero_()
        info.topk_index.zero_()
        info.hidden_states.zero_()
        info.bonus_tokens.zero_()
        self.assertEqual(relay.topk_p_buf[1].item(), 0.75)
        self.assertEqual(relay.topk_index_buf[1].item(), 7)
        self.assertEqual(relay.output_tokens_buf[1].item(), 4)
        self.assertEqual(relay.hidden_states_buf[1].sum().item(), 8)


def finished_scheduler():
    s = scheduler()
    s.disaggregation_mode = DisaggregationMode.DECODE
    r = req("last-owner", 1)
    move([r], s.running_reqs)
    s.running_batch = ScheduleBatch(reqs=[r])
    r.finished_reason = FINISH_LENGTH(128)
    _leave_owner_list(r)
    r.kv.req_pool_idx = None
    s._pp_microbatches_drained = lambda: True
    s._pending_results = lambda ignore: len(s.inflight_steps)
    s.receiver_pending = False
    s.request_receiver = SimpleNamespace(has_pending=lambda: s.receiver_pending)
    s.uocr_runtime = s.decode_offload_manager = None
    s.enable_hierarchical_cache = s.enable_lmcache = False
    s.enable_unified_cache_external_linker = False
    return s


class FinishedBoundaryTests(CustomTestCase):
    """A final result retired under the lease must not wait for lease expiry."""

    def test_completed_batch_is_cleaned_after_forward_and_relay_drain(self):
        s = finished_scheduler()
        order = []
        s.forward_stream.synchronize.side_effect = lambda: order.append("forward")
        s.future_map.flush_deferred_relay = lambda: order.append("relay")
        s.schedule_stream.synchronize.side_effect = lambda: order.append("schedule")
        original_filter = s.running_batch.filter_batch

        def filter_batch():
            order.append("filter")
            original_filter()

        s.running_batch.filter_batch = filter_batch
        with (
            get_context().override_server_args(model_path="dummy"),
            patch.object(paused, "launch_fenced", return_value=True),
        ):
            self.assertTrue(paused.ready(s))
            self.assertFalse(Scheduler.is_fully_idle(s))
            paused.progress(s)
            self.assertTrue(Scheduler.is_fully_idle(s))
            self.assertIsNone(getattr(s, "_pd_paused_decode_batch", None))
        self.assertEqual(order, ["forward", "relay", "schedule", "filter", "schedule"])

    def test_fence_and_outstanding_results_are_not_bypassed(self):
        for state in ("unfenced", "last_batch", "inflight_steps"):
            with self.subTest(state=state):
                s = finished_scheduler()
                if state == "last_batch":
                    s.last_batch = s.running_batch
                if state == "inflight_steps":
                    s.inflight_steps.push(InflightStep(s.running_batch, object()))
                with patch.object(
                    paused, "launch_fenced", return_value=state != "unfenced"
                ):
                    paused.progress(s)
                self.assertFalse(s.running_batch.is_empty())
                self.assertEqual(s.forward_stream.synchronize.call_count, 0)

    def test_receiver_safety_still_blocks_switch_after_cleanup(self):
        s = finished_scheduler()
        s.receiver_pending = True
        with (
            get_context().override_server_args(model_path="dummy"),
            patch.object(paused, "launch_fenced", return_value=True),
        ):
            paused.progress(s)
            self.assertTrue(s.running_batch.is_empty())
            self.assertFalse(Scheduler.is_fully_idle(s))
            s.receiver_pending = False
            self.assertTrue(Scheduler.is_fully_idle(s))

    def test_live_unowned_batch_is_not_discarded_as_finished(self):
        s = finished_scheduler()
        s.running_batch.reqs[0].finished_reason = None
        with patch.object(paused, "launch_fenced", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "live.*owner"):
                paused.progress(s)
        self.assertFalse(s.running_batch.is_empty())


if __name__ == "__main__":
    unittest.main(verbosity=3)
