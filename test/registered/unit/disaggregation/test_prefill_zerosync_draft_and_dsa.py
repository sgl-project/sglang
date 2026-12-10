"""Unit tests for PD prefill async draft D2H and DSA/Mamba state indices."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
from numpy.testing import assert_array_equal

from sglang.srt.disaggregation import prefill as pf
from sglang.srt.mem_cache.kv.alloc.id_space import UnitIds
from sglang.srt.speculative.eagle_info import EagleDraftInput
from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm as SA
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")
_DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TestPrefillZeroSyncDraftAndDsa(CustomTestCase):
    def test_copy_disagg_to_cpu_and_gating(self):
        t = torch.ones((1, 4), device=_DEV)
        d = EagleDraftInput(hidden_states=t, topk_p=t, topk_index=t.long())
        d.dsa_topk_indices = t.int()
        d.copy_disagg_to_cpu()
        if _DEV.type == "cuda":
            torch.cuda.synchronize()
        for k in ("hidden_states", "topk_p", "topk_index", "dsa_topk_indices"):
            self.assertTrue(torch.equal(getattr(d.disagg_cpu, k), getattr(d, k).cpu()))
        ew = "sglang.srt.speculative.eagle_worker_v2"
        self.assertFalse(object.__new__(EAGLEWorkerV2)._async_copy_disagg_draft_to_cpu)
        for mode, spec, pp_size, pinned, want in (
            ("prefill", SA.EAGLE, 1, True, 1),
            ("decode", SA.EAGLE, 1, True, 0),
            ("prefill", SA.STANDALONE, 1, True, 0),
            ("prefill", SA.EAGLE, 2, True, 0),
            ("prefill", SA.EAGLE, 1, False, 0),
        ):
            w, stub = Mock(speculative_algorithm=spec, device=_DEV), Mock()
            w._draft_worker = w.draft_worker
            w.draft_worker._draft_extend_for_prefill.return_value = stub
            with (
                patch(f"{ew}.get_disagg", return_value=NS(disaggregation_mode=mode)),
                patch(f"{ew}.get_parallel", return_value=NS(pp_size=pp_size)),
                patch(f"{ew}.is_pin_memory_available", return_value=pinned),
                patch(f"{ew}.draft_tp_context"),
                patch(f"{ew}.spec_stage_span"),
            ):
                w._async_copy_disagg_draft_to_cpu = (
                    EAGLEWorkerV2._should_async_copy_disagg_draft_to_cpu(w)
                )
                EAGLEWorkerV2._forward_prefill_batch(w, NS(seq_lens=None))
            self.assertEqual(stub.copy_disagg_to_cpu.call_count, want)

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
            s = Mock(enable_staging=False)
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
