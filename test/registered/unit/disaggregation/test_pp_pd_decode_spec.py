import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.decode import (
    DecodeTransferQueue,
    SchedulerDisaggregationDecodeMixin,
)
from sglang.srt.disaggregation.decode_schedule_batch_mixin import (
    ScheduleBatchDisaggregationDecodeMixin,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_pp_mixin import PPBatchMetadata, SchedulerPPMixin
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestPPPDDecodeSpec(CustomTestCase):
    def test_prebuilt_seeds_relay_and_skips_metadata_tensors(self):
        q = DecodeTransferQueue.__new__(DecodeTransferQueue)
        q.spec_algorithm = SpeculativeAlgorithm.EAGLE
        q.scheduler = SimpleNamespace(_pp_spec_relay=True)
        self.assertFalse(q._spec_uses_metadata_tensors())
        q.scheduler._pp_spec_relay = False
        self.assertTrue(q._spec_uses_metadata_tensors())

        table = MagicMock()
        batch = MagicMock(
            reqs=[SimpleNamespace(output_ids=[42]), SimpleNamespace(output_ids=[99])],
            device=torch.device("cpu"),
            req_pool_indices=torch.tensor([3, 7], dtype=torch.int64),
        )
        with patch(
            "sglang.srt.disaggregation.decode_schedule_batch_mixin.checkpoint_prebuilt_kv_cache"
        ):
            ScheduleBatchDisaggregationDecodeMixin.process_prebuilt(
                batch, MagicMock(), seed_relay=table.stash_degenerate
            )
        batch.spec_algorithm.build_disagg_draft_input.assert_not_called()
        self.assertEqual(table.stash_degenerate.call_args.args[1].tolist(), [42, 99])
        self.assertIsNone(batch.input_ids)

    def test_prepare_tensor_dict_skips_draft_tensors_under_pp_spec_relay(self):
        result = MagicMock(
            next_token_ids=torch.tensor([11]),
            pp_failed_load_rids=(),
            accept_lens=torch.tensor([2]),
            new_seq_lens=torch.tensor([5]),
            accept_index=None,
            next_verify_chain=None,
            logits_output=None,
            routed_experts_output=None,
        )
        result.next_draft_input.bonus_tokens = torch.tensor([11])
        batch = SimpleNamespace(
            spec_algorithm=SpeculativeAlgorithm.EAGLE, return_logprob=False
        )
        td = SchedulerPPMixin._pp_prepare_tensor_dict(
            SimpleNamespace(_pp_spec_relay=True), result, batch
        )
        self.assertIn("spec_accept_lens", td)
        self.assertNotIn("draft_hidden_states", td)

    def test_prebuilt_admission_clamps_to_pp_max_micro_batch_size(self):
        wq = IndexedReqList(ListKind.WAITING)
        move(
            [
                FakeReq(
                    rid=f"r{i}",
                    kv=SimpleNamespace(restore_done_event=None, kv_committed_len=None),
                    init_next_round_input=lambda _tc: None,
                )
                for i in range(4)
            ],
            wq,
        )
        sched = MagicMock(
            waiting_queue=wq,
            running_reqs=KeyedReqList(ListKind.DECODING),
            enable_priority_scheduling=False,
            req_to_token_pool=SimpleNamespace(size=16),
            disagg_decode_admit_cap=None,
        )
        sched.grammar_manager.has_waiting_grammars.return_value = False
        sched.get_max_running_requests.return_value = 16
        with (
            get_context().override_server_args(pp_max_micro_batch_size=2),
            patch(
                "sglang.srt.disaggregation.decode.ScheduleBatch.init_new",
                side_effect=lambda rs, *a, **kw: MagicMock(reqs=rs),
            ),
            patch("sglang.srt.disaggregation.decode.set_time_batch"),
        ):
            b = SchedulerDisaggregationDecodeMixin._get_new_prebuilt_batch(
                sched, SimpleNamespace(batch_size=lambda: 0, reqs=[])
            )
        self.assertEqual([r.rid for r in b.reqs], ["r0", "r1"])

    def test_get_rids_gates_decode_success_with_metadata_buffers(self):
        mb = object()
        dreq = SimpleNamespace(req=SimpleNamespace(rid="r0"), kv_receiver=object())
        sched = MagicMock()
        sched.disagg_decode_transfer_queue.metadata_buffers = mb
        with (
            patch(
                "sglang.srt.disaggregation.utils.poll_and_all_reduce",
                return_value=[int(KVPoll.Success)],
            ) as mock_poll,
            patch(
                "sglang.srt.disaggregation.utils._all_reduce_polls",
                side_effect=lambda polls, _g: polls,
            ),
        ):
            ok, fail = SchedulerPPMixin.get_rids(
                sched, [dreq], False, [KVPoll.Success], [KVPoll.Failed]
            )
        self.assertEqual((ok, fail), (["r0"], []))
        self.assertIs(mock_poll.call_args.kwargs["metadata_buffers"], mb)
        self.assertEqual(mock_poll.call_args.kwargs["decode_reqs"], [dreq])

    def test_event_loop_pp_disagg_decode_exchange_order_and_fwd_batch(self):
        order, processed = [], []
        fwd_snap, live, cur = MagicMock(), MagicMock(), MagicMock()
        live.forward_mode.is_prebuilt.return_value = False
        cur.forward_mode = ForwardMode.DECODE
        cur.is_extend_in_batch = False
        stage = MagicMock(
            pp_loop_size=2,
            running_mbs=[MagicMock(), MagicMock()],
            last_mbs=[None, None],
            mbs=[None, live],
            mb_metadata=[
                None,
                PPBatchMetadata(can_run_cuda_graph=False, fwd_batch=fwd_snap),
            ],
            pp_outputs=None,
        )
        stage._pp_spec_relay = True
        stage._pp_should_exchange_outputs_before_forward = (
            SchedulerPPMixin._pp_should_exchange_outputs_before_forward.__get__(stage)
        )
        stage.pp_group.is_last_rank = False
        stage._consume_canary_late_shared_read.return_value = False
        stage._pp_pd_get_retract_ids.return_value = None
        stage._pp_pd_get_prealloc_ids.return_value = None
        stage._pp_pd_get_decode_transferred_ids.return_value = None
        stage._pp_pd_send_consensus_bootstrapped_ids.return_value = ([], None)
        stage._pp_pd_send_consensus_release_ids.return_value = ([], None)
        stage.get_next_disagg_decode_batch_to_run.return_value = SimpleNamespace(
            running_batch=MagicMock(), batch_to_run=cur
        )
        stage._pp_commit_send_output_work_and_preprocess_output_tensors.side_effect = (
            lambda *_: (order.append("exchange"), (None, "res", MagicMock()))[1]
        )
        stage._pp_launch_batch.side_effect = lambda *_: (
            order.append("launch"),
            (MagicMock(), None),
        )[1]
        stage._pp_process_batch_result.side_effect = lambda b, r: processed.append(
            (b, r)
        )
        with get_context().override_server_args(pp_size=2):
            SchedulerPPMixin.event_loop_pp_disagg_decode(stage)
        self.assertEqual(order, ["exchange", "launch"])
        self.assertEqual(processed, [(fwd_snap, "res")])


if __name__ == "__main__":
    unittest.main()
