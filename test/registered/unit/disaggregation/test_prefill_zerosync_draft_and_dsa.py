"""Unit tests for PD prefill async draft D2H and DSA/Mamba state indices."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
from numpy.testing import assert_array_equal

from sglang.srt.disaggregation import prefill as pf
from sglang.srt.environ import envs
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
)
from sglang.srt.managers.utils import (
    GenerationBatchResult,
    PrefillDraftHostRows,
    copy_pp_prefill_result_to_host,
)
from sglang.srt.mem_cache.kv.alloc.id_space import UnitIds
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.eagle_info import EagleDraftInput
from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm as SA
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")
_DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TestPrefillZeroSyncDraftAndDsa(CustomTestCase):
    def test_prefill_draft_host_copy_and_gating(self):
        t = torch.ones((1, 4), device=_DEV)
        d = EagleDraftInput(hidden_states=t, topk_p=t, topk_index=t.long())
        d.dsa_topk_indices = t.int()
        host_rows = PrefillDraftHostRows.from_draft_input(d)
        pp_res = GenerationBatchResult(
            next_token_ids=torch.tensor([11], device=_DEV), next_draft_input=d
        )
        copy_pp_prefill_result_to_host(pp_res)
        if _DEV.type == "cuda":
            torch.cuda.synchronize()
        for rows in (host_rows, pp_res.prefill_draft_host):
            for k in ("hidden_states", "topk_p", "topk_index", "dsa_topk_indices"):
                self.assertTrue(torch.equal(getattr(rows, k), getattr(d, k).cpu()))
        ew = "sglang.srt.speculative.eagle_worker_v2"
        self.assertFalse(EAGLEWorkerV2._async_copy_disagg_draft_to_cpu)
        r1, r2 = object(), object()
        for mode, spec, pp_size, pinned, pool, is_npu, reqs, chunked, want in (
            ("prefill", SA.EAGLE, 1, True, None, False, [r1], None, 1),
            ("decode", SA.EAGLE, 1, True, None, False, [r1], None, 0),
            ("prefill", SA.STANDALONE, 1, True, None, False, [r1], None, 0),
            ("prefill", SA.EAGLE, 2, True, None, False, [r1], None, 0),
            ("prefill", SA.EAGLE, 1, False, None, False, [r1], None, 0),
            ("prefill", SA.EAGLE, 1, True, "INTRA_NODE_NVLINK", False, [r1], None, 0),
            ("prefill", SA.EAGLE, 1, True, None, True, [r1], None, 0),
            ("prefill", SA.EAGLE, 1, True, None, False, [r1], r1, 0),
            ("prefill", SA.EAGLE, 1, True, None, False, [r1, r2], r2, 1),
        ):
            w, stub = Mock(speculative_algorithm=spec, device=_DEV), Mock()
            batch_output = GenerationBatchResult(logits_output=Mock())
            w.target_worker.forward_batch_generation.return_value = batch_output
            w._draft_worker = w.draft_worker
            w.draft_worker._draft_extend_for_prefill.return_value = stub
            sentinel = object()
            with (
                envs.SGLANG_MOONCAKE_CUSTOM_MEM_POOL.override(pool),
                patch(f"{ew}._is_npu", is_npu),
                patch(f"{ew}.get_disagg", return_value=NS(disaggregation_mode=mode)),
                patch(f"{ew}.get_parallel", return_value=NS(pp_size=pp_size)),
                patch(f"{ew}.is_pin_memory_available", return_value=pinned),
                patch(f"{ew}.draft_tp_context"),
                patch(f"{ew}.spec_stage_span"),
                patch.object(
                    PrefillDraftHostRows, "from_draft_input", return_value=sentinel
                ) as copy_mock,
            ):
                w._async_copy_disagg_draft_to_cpu = (
                    EAGLEWorkerV2._should_async_copy_disagg_draft_to_cpu(w)
                )
                out = EAGLEWorkerV2._forward_prefill_batch(
                    w, NS(seq_lens=None, reqs=reqs, chunked_req=chunked)
                )
            self.assertEqual(copy_mock.call_count, want)
            self.assertIs(out.prefill_draft_host, sentinel if want else None)

    def test_process_batch_result_skips_chunked_only_and_keeps_device_metadata(self):
        def _make_scheduler(metadata_device: str):
            sched = pf.SchedulerDisaggregationPrefillMixin()
            sched.spec_algorithm = SA.EAGLE
            sched.chunked_req = None
            sched.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
            sched.batch_result_processor = NS(
                snapshot_auxiliary_output_starts=Mock(return_value=[]),
                move_logprobs_to_cpu=Mock(),
                consume_auxiliary_output=Mock(),
                _maybe_collect_customized_info=Mock(),
            )
            sched.checkpoint_disagg_prefill = Mock()
            sched.send_kv = Mock()
            sched.output_streamer = Mock()
            sched.metrics_reporter = NS(report_prefill_stats=Mock())
            sched.maybe_send_health_check_signal = Mock()
            sched.disagg_metadata_buffers = NS(
                output_topk_p=torch.empty((1, 4), device=metadata_device)
            )
            return sched

        def _make_req():
            return NS(
                rid="r0",
                discard_output_reason=None,
                finished_reason=None,
                finished=lambda: False,
                to_finish=None,
                pending_bootstrap=True,
                return_sampling_mask=False,
                return_logprob=False,
                grammar=None,
                output_ids=[],
                inflight_steps=2,
                disagg_kv_sender=Mock(),
                time_stats=NS(
                    set_prefill_finished_time=Mock(),
                    set_prefill_transfer_queue_entry_time=Mock(),
                    set_last_chunked_prefill_finish_time=Mock(),
                ),
            )

        # 1. Chunked-only batch: skips fallback .to("cpu") completely.
        sched = _make_scheduler("cpu")
        chunked_req = _make_req()
        sched.chunked_req = chunked_req
        no_d2h = Mock()
        no_d2h.to.side_effect = AssertionError("unexpected D2H on chunked-only batch")
        draft = NS(
            hidden_states=no_d2h,
            topk_p=no_d2h,
            topk_index=no_d2h,
            dsa_topk_indices=no_d2h,
        )
        batch = NS(
            reqs=[chunked_req],
            chunked_req=chunked_req,
            spec_info=draft,
            prefill_stats=None,
            dp_cooperation_info=None,
            is_prefill_only=False,
        )
        result = GenerationBatchResult(
            next_token_ids=torch.tensor([11]), next_draft_input=draft
        )
        with (
            get_context().override_server_args(),
            patch(f"{pf.__name__}.move"),
        ):
            sched.process_batch_result_disagg_prefill(batch, result)
        no_d2h.to.assert_not_called()

        # 2. Device-resident metadata buffers (e.g. INTRA_NODE_NVLINK): keep device rows.
        dev = "cuda" if torch.cuda.is_available() else "meta"
        sched = _make_scheduler(dev)
        req = _make_req()
        dev_draft = EagleDraftInput(
            hidden_states=torch.empty((1, 4), device=dev),
            topk_p=torch.empty((1, 2), device=dev),
            topk_index=torch.empty((1, 2), dtype=torch.int64, device=dev),
            dsa_topk_indices=torch.empty((1, 3), dtype=torch.int32, device=dev),
        )
        host_mirror = PrefillDraftHostRows(
            hidden_states=torch.zeros((1, 4)),
            topk_p=torch.zeros((1, 2)),
            topk_index=torch.zeros((1, 2), dtype=torch.int64),
            dsa_topk_indices=torch.zeros((1, 3), dtype=torch.int32),
        )
        batch = NS(
            reqs=[req],
            chunked_req=None,
            spec_info=dev_draft,
            prefill_stats=None,
            dp_cooperation_info=None,
            is_prefill_only=False,
        )
        result = GenerationBatchResult(
            next_token_ids=torch.tensor([11]),
            next_draft_input=dev_draft,
            prefill_draft_host=host_mirror,
        )
        with (
            get_context().override_server_args(),
            patch(f"{pf.__name__}.move"),
        ):
            sched.process_batch_result_disagg_prefill(batch, result)
        for attr in (
            "output_topk_p",
            "output_topk_index",
            "hidden_states_tensor",
            "output_dsa_topk_indices",
        ):
            self.assertEqual(getattr(req, attr).device.type, dev)

        # 3. Host metadata buffers: prefer prefill_draft_host on CPU without re-scanning batch.reqs.
        class _CountingReqs(list):
            def __init__(self, items):
                super().__init__(items)
                self.iter_calls = 0

            def __iter__(self):
                self.iter_calls += 1
                return super().__iter__()

        sched = _make_scheduler("cpu")
        req = _make_req()
        cpu_draft = EagleDraftInput(
            hidden_states=torch.zeros((1, 4)),
            topk_p=torch.zeros((1, 2)),
            topk_index=torch.zeros((1, 2), dtype=torch.int64),
            dsa_topk_indices=torch.zeros((1, 3), dtype=torch.int32),
        )
        host_rows = PrefillDraftHostRows(
            hidden_states=torch.ones((1, 4)),
            topk_p=torch.full((1, 2), 0.5),
            topk_index=torch.full((1, 2), 7, dtype=torch.int64),
            dsa_topk_indices=torch.full((1, 3), 9, dtype=torch.int32),
        )
        reqs = _CountingReqs([req])
        batch = NS(
            reqs=reqs,
            chunked_req=None,
            spec_info=cpu_draft,
            prefill_stats=None,
            dp_cooperation_info=None,
            is_prefill_only=False,
        )
        result = GenerationBatchResult(
            next_token_ids=torch.tensor([11]),
            next_draft_input=cpu_draft,
            prefill_draft_host=host_rows,
        )
        with (
            get_context().override_server_args(),
            patch(f"{pf.__name__}.move"),
        ):
            sched.process_batch_result_disagg_prefill(batch, result)
        self.assertEqual(reqs.iter_calls, 1)
        self.assertTrue(torch.equal(req.hidden_states_tensor, torch.ones(4)))
        self.assertTrue(torch.equal(req.output_topk_p, torch.full((2,), 0.5)))
        self.assertTrue(
            torch.equal(req.output_topk_index, torch.full((2,), 7, dtype=torch.int64))
        )
        self.assertTrue(
            torch.equal(
                req.output_dsa_topk_indices, torch.full((3,), 9, dtype=torch.int32)
            )
        )

        # 4. Speculation off: skips both batch.reqs scan and metadata buffer lookup.
        class _NoTouchBuffers:
            def __getattr__(self, name):
                raise AssertionError(f"unexpected metadata buffer lookup: {name}")

        sched = _make_scheduler("cpu")
        sched.spec_algorithm = SA.NONE
        sched.disagg_metadata_buffers = _NoTouchBuffers()
        req = _make_req()
        reqs = _CountingReqs([req])
        batch = NS(
            reqs=reqs,
            chunked_req=None,
            spec_info=None,
            prefill_stats=None,
            dp_cooperation_info=None,
            is_prefill_only=False,
        )
        result = GenerationBatchResult(
            next_token_ids=torch.tensor([11]), next_draft_input=None
        )
        with (
            get_context().override_server_args(),
            patch(f"{pf.__name__}.move"),
        ):
            sched.process_batch_result_disagg_prefill(batch, result)
        self.assertEqual(reqs.iter_calls, 1)
        self.assertIsNone(req.hidden_states_tensor)
        self.assertIsNone(req.output_dsa_topk_indices)

    def test_send_kv_dsa_and_mamba(self):
        st = pf.StateType
        r2t = (torch.arange(256, dtype=torch.int32, device=_DEV) + 64).view(1, 256)
        unit_ids = UnitIds(
            num_virtual_ids=16,
            num_physical_units=128,
            unit_tokens=1,
            shards_under_dcp=False,
            device=_DEV,
        )
        unit_ids.virtual_to_physical[7] = 107
        slot_space = unit_ids.slot_space("mamba")
        for stype, host in ((st.DSA, True), (st.MAMBA, True), (st.MAMBA, False)):
            s = Mock(enable_staging=False, kv_checksum_computer=None)
            if _DEV.type == "cuda":
                s.device_module = torch.cuda
            a = s.token_to_kv_pool_allocator
            a.page_size, a.translate_kv_indices_for_transfer = 64, lambda x: x
            a.storage.wire_entries.return_value = []
            seen_slots = []

            def _translate_slots(slots, _space=slot_space, _seen=seen_slots):
                _seen.append(slots)
                return _space.ids(slots)

            a.state_ids.return_value.ids = _translate_slots
            s.req_to_token_pool.req_to_token = r2t
            s.req_to_token_pool.req_index_to_mamba_index_mapping = torch.tensor(
                [7], dtype=torch.int32, device=_DEV
            )
            kv_args = s.disagg_prefill_bootstrap_queue.kv_manager.kv_args
            kv_args.state_types, kv_args.state_sub_pools = [stype], [None]
            sender = Mock(supports_host_tensor_indices=host)
            sender.kv_mgr = NS(kv_shard_size=1, enable_all_cp_ranks_for_transfer=False)
            sender.get_max_transfer_tokens.return_value = None
            r = Mock(origin_input_ids=range(256), extend_end=256, start_send_idx=128)
            r.disagg_decode_prefix_len, r.disagg_kv_sender = 128, sender
            r.kv.req_pool_idx = 0
            pf.SchedulerDisaggregationPrefillMixin._send_kv(s, r, end_idx=256)
            args, kw = sender.send.call_args
            self.assertEqual(kw.get("indices_event") is not None, host)
            if host:
                kw["indices_event"].synchronize()
            if stype == st.MAMBA:
                self.assertEqual(len(seen_slots), 1)
                self.assertEqual(seen_slots[0].shape, (1,))
                self.assertEqual(args[1][0].shape, (1,))
            assert_array_equal(args[1][0], [3, 4] if stype == st.DSA else [107])


if __name__ == "__main__":
    unittest.main()
