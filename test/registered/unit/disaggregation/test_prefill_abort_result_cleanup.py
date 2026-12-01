from array import array
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.disaggregation.fake.conn import FakeKVSender
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.disaggregation.utils import MetadataBuffers
from sglang.srt.environ import envs
from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq, release_only_retirer
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


class _Req(FakeReq):
    def __init__(self, *, allocated: bool = True):
        self.rid = "aborted-prefill"
        self.cache_request_handle = CacheRequestHandle(self.rid, 0)
        self.kv = ReqKvInfo(
            req_pool_idx=1 if allocated else None,
            kv_allocated_len=1 if allocated else 0,
            mamba_pool_idx=object() if allocated else None,
        )
        self.metadata_buffer_index = 7 if allocated else -1
        self.pending_bootstrap = allocated
        self.last_kv_send_issued = False
        self.disagg_kv_sender = Mock()
        self.to_finish = FINISH_ABORT() if allocated else None
        self.finished_reason = None if allocated else FINISH_ABORT()
        self.discard_output_reason = None
        self.session = None
        self.get_mm_token_counts = Mock()
        self.release_mm_inputs_on_abort = Mock()
        self.return_logprob = False
        self.return_sampling_mask = False
        self.grammar = None
        self.output_ids = []
        self.origin_input_ids = list(range(100))
        self.extend_end = None
        self.time_stats = SimpleNamespace(
            set_prefill_finished_time=Mock(),
            set_last_chunked_prefill_finish_time=Mock(),
            set_completion_time=Mock(),
        )

    def finished(self):
        return self.finished_reason is not None

    def update_finish_state(self):
        self.finished_reason = self.to_finish
        self.to_finish = None


class _Scheduler(SchedulerDisaggregationPrefillMixin):
    def __init__(self):
        self.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        self.batch_result_processor = SimpleNamespace(
            snapshot_auxiliary_output_starts=Mock(return_value=[]),
            move_logprobs_to_cpu=Mock(),
            consume_auxiliary_output=Mock(),
            _maybe_collect_customized_info=Mock(),
        )
        self.spec_algorithm = SimpleNamespace(is_eagle=lambda: False)
        self.tree_cache = Mock()
        self.request_retirer = release_only_retirer(self.tree_cache)
        self.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
        self.send_kv = Mock()
        self.disagg_prefill_bootstrap_queue = Mock()
        self.output_streamer = Mock()
        self.metrics_reporter = SimpleNamespace(report_prefill_stats=Mock())
        self.maybe_send_health_check_signal = Mock()
        self.req_to_metadata_buffer_idx_allocator = Mock()
        self.enable_hicache_storage = True
        self.chunked_req = None


def _batch(req):
    return SimpleNamespace(
        reqs=[req],
        chunked_req=None,
        spec_info=None,
        prefill_stats=None,
        dp_cooperation_info=None,
    )


def _result():
    return GenerationBatchResult(next_token_ids=torch.tensor([11]))


def _free_req(req, _tree_cache, *, checkpoint):
    assert checkpoint is False
    req.kv.req_pool_idx = None
    req.kv.mark_kv_released()
    req.kv.mamba_pool_idx = None


@pytest.mark.parametrize(
    "capacity,customized_info,error",
    [
        (4096, {1: ["x" * 8192]}, "exceeds"),
        (4096, {"scores": [lambda: None]}, "Invalid customized_info"),
        (4096, {1: [0.5]}, "Expected `str`"),
        (4096, {"scores": 1}, "Expected `array`"),
        (0, {"scores": [0.5]}, "SGLANG_DISAGG_CUSTOMIZED_INFO_MAX_BYTES"),
    ],
    ids=["overflow", "encoding", "non-string-key", "non-list-value", "disabled"],
)
def test_customized_info_failure_is_request_local(capacity, customized_info, error):
    scheduler = SchedulerDisaggregationPrefillMixin()
    scheduler.enable_staging = False
    scheduler.token_to_kv_pool_allocator = SimpleNamespace(
        page_size=1,
        translate_kv_indices_for_transfer=lambda indices: indices,
        storage=None,
    )
    scheduler.req_to_token_pool = SimpleNamespace(req_to_token=torch.tensor([[0]]))
    scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(
        kv_manager=SimpleNamespace(
            kv_args=SimpleNamespace(state_types=[], state_sub_pools=[])
        )
    )
    with envs.SGLANG_DISAGG_CUSTOMIZED_INFO_MAX_BYTES.override(capacity):
        scheduler.disagg_metadata_buffers = MetadataBuffers(
            size=1,
            hidden_size=1,
            hidden_states_dtype=torch.float32,
            max_sampling_mask_tokens=1,
        )
    valid_info = {"scores": [0.5]} if capacity else None
    for index, payload in enumerate((customized_info, valid_info)):
        req = Req(f"customized-info-{index}", "", array("q", [1]), SamplingParams())
        req.kv = ReqKvInfo(req_pool_idx=0, kv_allocated_len=1)
        req.metadata_buffer_index = 0
        req.extend_end = 1
        req.output_ids.append(2)
        req.customized_info = payload
        req.disagg_kv_sender = Mock()
        req.disagg_kv_sender.supports_host_tensor_indices = False
        req.disagg_kv_sender.get_max_transfer_tokens.return_value = None

        scheduler._send_kv(req, 1)

        if index == 0:
            assert isinstance(req.finished_reason, FINISH_ABORT)
            assert req.finished_reason.status_code == 500
            assert error in req.finished_reason.message
            req.disagg_kv_sender.abort.assert_called_once_with()
            req.disagg_kv_sender.send.assert_not_called()
            assert req.customized_info is None
        else:
            assert not req.finished()
            req.disagg_kv_sender.abort.assert_not_called()
            req.disagg_kv_sender.send.assert_called_once()
            assert (
                scheduler.disagg_metadata_buffers.get_customized_info(0)
                == req.customized_info
            )

    with (
        patch.object(
            scheduler.disagg_metadata_buffers,
            "set_buf",
            side_effect=RuntimeError("device failure"),
        ),
        pytest.raises(RuntimeError, match="device failure"),
    ):
        scheduler._send_kv(req, 1)


class TestPrefillCompleteResult(CustomTestCase):
    def setUp(self):
        super().setUp()
        override = get_context().override_server_args(
            disaggregation_decode_allocation_policy="prefill_complete"
        )
        override.install()
        self.addCleanup(override.restore)

    @patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache")
    def test_ready_observes_accepted_token_and_speculative_sidecars(self, cache):
        scheduler = _Scheduler()
        scheduler.spec_algorithm = SimpleNamespace(is_eagle=lambda: True)
        req = _Req()
        req.to_finish = None
        req.time_stats.set_prefill_transfer_queue_entry_time = Mock()
        draft = SimpleNamespace(
            hidden_states=torch.tensor([[1.0, 2.0]]),
            topk_p=torch.tensor([[0.75, 0.25]]),
            topk_index=torch.tensor([[3, 4]]),
            dsa_topk_indices=torch.tensor([[5, 6]]),
        )
        batch = _batch(req)
        batch.spec_info = draft
        result = GenerationBatchResult(
            next_token_ids=torch.tensor([11]), next_draft_input=draft
        )
        observed = []

        def ready():
            observed.append(
                (
                    list(req.output_ids),
                    req.hidden_states_tensor.tolist(),
                    req.output_dsa_topk_indices.tolist(),
                    req in scheduler.disagg_prefill_transfer_queue,
                )
            )

        req.disagg_kv_sender.mark_prefill_complete.side_effect = ready
        move([req], scheduler.prefill_launched_reqs)
        scheduler.process_batch_result_disagg_prefill(batch, result)
        self.assertEqual(observed, [([11], [1.0, 2.0], [5, 6], True)])
        self.assertTrue(req.pending_bootstrap)

    def parked_result(self, supports_held_sends=True):
        """Process a parked request's last result; return the scheduler, the
        request, and how many sends had started when decode was told."""
        scheduler = _Scheduler()
        req = _Req()
        req.disagg_kv_sender.supports_held_sends = supports_held_sends
        req.to_finish = None
        req.time_stats.set_prefill_transfer_queue_entry_time = Mock()
        sends_when_ready = []
        req.disagg_kv_sender.mark_prefill_complete.side_effect = lambda: (
            sends_when_ready.append(scheduler.send_kv.call_count)
        )
        move([req], scheduler.prefill_launched_reqs)
        with patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache"):
            scheduler.process_batch_result_disagg_prefill(_batch(req), _result())
        return scheduler, req, sends_when_ready

    def test_parked_result_issues_its_last_send_before_decode_is_told(self):
        scheduler, req, sends_when_ready = self.parked_result()
        self.assertEqual(sends_when_ready, [1])
        scheduler.disagg_prefill_bootstrap_queue.init_sender.assert_called_once_with(
            req, decode_prefix_len=0
        )
        scheduler.send_kv.assert_called_once_with(req)
        self.assertTrue(req.last_kv_send_issued)
        # Decode has not answered: the transfer poll finishes the bootstrap.
        self.assertTrue(req.pending_bootstrap)

    def test_fake_sender_never_holds_a_parked_send(self):
        # Fake-bootstrap and prefill-answered requests get a FakeKVSender even
        # on a Mooncake manager.
        req = SimpleNamespace(disagg_kv_sender=FakeKVSender.__new__(FakeKVSender))
        self.assertFalse(_Scheduler()._can_hold_parked_kv_send(req))

    def test_parked_result_waits_for_the_poll_when_its_sender_cannot_hold(self):
        scheduler, req, sends_when_ready = self.parked_result(supports_held_sends=False)
        self.assertEqual(sends_when_ready, [0])
        req.disagg_kv_sender.hold_sends_until_transfer_info.assert_not_called()
        self.assertFalse(req.last_kv_send_issued)
        self.assertTrue(req.pending_bootstrap)

    @patch(
        "sglang.srt.managers.scheduler_components.request_retirer.release_kv_cache",
        side_effect=_free_req,
    )
    def test_aborted_final_result_never_publishes_ready(self, release):
        scheduler = _Scheduler()
        req = _Req()
        scheduler.process_batch_result_disagg_prefill(_batch(req), _result())
        self.assertTrue(req.finished())
        self.assertFalse(req.kv.holds_kv)
        self.assertEqual(list(scheduler.disagg_prefill_transfer_queue), [])
        release.assert_called_once_with(req, scheduler.tree_cache, checkpoint=False)
        req.disagg_kv_sender.mark_prefill_complete.assert_not_called()

    @patch("sglang.srt.disaggregation.prefill.should_force_retry", return_value=True)
    def test_discarded_attempt_never_publishes_ready(self, force_retry):
        scheduler = _Scheduler()
        req = _Req()
        req.to_finish = None
        retried = []
        scheduler.optimistic_release_and_requeue = lambda r: retried.append(r)
        scheduler.process_batch_result_disagg_prefill(_batch(req), _result())
        self.assertEqual(retried, [req])
        self.assertEqual(req.output_ids, [])
        self.assertEqual(list(scheduler.disagg_prefill_transfer_queue), [])
        req.disagg_kv_sender.mark_prefill_complete.assert_not_called()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
