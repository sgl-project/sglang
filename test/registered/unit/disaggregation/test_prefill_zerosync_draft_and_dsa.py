"""Unit tests for PD prefill async draft D2H and DSA/Mamba state indices."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
from numpy.testing import assert_array_equal

from sglang.srt.disaggregation import prefill as pf
from sglang.srt.disaggregation.utils import MetadataBuffers, metadata_buffer_device
from sglang.srt.environ import envs
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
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
    def test_draft_host_copy_and_gating(self):
        t = torch.ones((1, 4), device=_DEV)
        d = EagleDraftInput(hidden_states=t, topk_p=t, topk_index=t.long())
        d.dsa_topk_indices = t.int()
        pp_res = GenerationBatchResult(
            next_token_ids=torch.tensor([11], device=_DEV), next_draft_input=d
        )
        pp_no_draft = GenerationBatchResult(
            next_token_ids=torch.tensor([11], device=_DEV), next_draft_input=d
        )
        copy_pp_prefill_result_to_host(pp_res, copy_draft=True)
        copy_pp_prefill_result_to_host(pp_no_draft, copy_draft=False)
        if _DEV.type == "cuda":
            torch.cuda.synchronize()
        for k in ("hidden_states", "topk_p", "topk_index", "dsa_topk_indices"):
            self.assertTrue(
                torch.equal(getattr(pp_res.prefill_draft_host, k), getattr(d, k).cpu())
            )
        self.assertEqual(pp_no_draft.next_token_ids.device.type, "cpu")
        self.assertIsNone(pp_no_draft.prefill_draft_host)

        with envs.SGLANG_CUSTOM_MEM_POOL.override("INTRA_NODE_NVLINK"):
            self.assertEqual(metadata_buffer_device(), "cuda")
            self.assertEqual(metadata_buffer_device(custom_mem_pool=object()), "cpu")

        # PP mixin caches draft copy eligibility from MetadataBuffers.on_device.
        for spec, on_dev, want in (
            (SA.EAGLE, False, True),
            (SA.EAGLE, True, False),
            (SA.NONE, False, False),
        ):
            s = SchedulerPPMixin()
            s.spec_algorithm, s.device, s.token_to_kv_pool_allocator = (
                spec,
                "cuda",
                None,
            )
            s.disagg_metadata_buffers = Mock(spec=MetadataBuffers, on_device=on_dev)
            with get_context().override_server_args(
                pp_size=2, disaggregation_mode="prefill"
            ):
                s.init_pp_loop_state()
            self.assertEqual(s._pp_prefill_draft_async_d2h, want)

        # EAGLEWorkerV2 gating (pp_size == 1) and chunked-only suppression.
        ew, r1, r2 = "sglang.srt.speculative.eagle_worker_v2", object(), object()
        self.assertFalse(EAGLEWorkerV2._async_copy_disagg_draft_to_cpu)
        for enabled, reqs, ch, want in (
            (True, [r1], None, True),
            (True, [r1], r1, False),
            (True, [r1, r2], r2, True),
            (False, [r1], None, False),
        ):
            w = Mock(
                speculative_algorithm=SA.EAGLE,
                _async_copy_disagg_draft_to_cpu=enabled,
                draft_runner=object(),
                draft_parallel_layout=None,
            )
            w.target_worker.forward_batch_generation.return_value = (
                GenerationBatchResult(logits_output=Mock())
            )
            w._draft_extend_for_prefill.return_value = d
            with patch(f"{ew}.draft_scope"), patch(f"{ew}.spec_stage_span"):
                out = EAGLEWorkerV2._forward_prefill_batch(
                    w, NS(seq_lens=None, reqs=reqs, chunked_req=ch)
                )
            self.assertEqual(out.prefill_draft_host is not None, want)

    def test_process_batch_result_draft_host(self):
        def _run(spec, on_dev, draft, host=None, chunked=False):
            req = Mock(
                discard_output_reason=None,
                finished_reason=None,
                return_sampling_mask=False,
                return_logprob=False,
                grammar=None,
                output_ids=[],
                pending_bootstrap=True,
            )
            sched = pf.SchedulerDisaggregationPrefillMixin()
            sched.spec_algorithm, sched.chunked_req = spec, req if chunked else None
            sched.disagg_prefill_bootstrap_queue = NS(
                can_send_kv_on_transfer_info=False
            )
            sched.disagg_prefill_transfer_queue = Mock()
            sched.batch_result_processor = Mock()
            sched.batch_result_processor.snapshot_auxiliary_output_starts.return_value = []
            sched.checkpoint_disagg_prefill = sched.metrics_reporter = Mock()
            sched.maybe_send_health_check_signal = Mock()
            sched.disagg_metadata_buffers = Mock(spec=MetadataBuffers, on_device=on_dev)
            batch = NS(
                reqs=[req],
                chunked_req=sched.chunked_req,
                spec_info=draft,
                prefill_stats=None,
                dp_cooperation_info=None,
            )
            res = GenerationBatchResult(
                next_token_ids=torch.tensor([11]),
                next_draft_input=draft,
                prefill_draft_host=host,
            )
            with get_context().override_server_args(), patch(f"{pf.__name__}.move"):
                sched.process_batch_result_disagg_prefill(batch, res)
            return req

        no_d2h = Mock(to=Mock(side_effect=AssertionError("unexpected D2H")))
        _run(
            SA.EAGLE,
            False,
            NS(
                hidden_states=no_d2h,
                topk_p=no_d2h,
                topk_index=no_d2h,
                dsa_topk_indices=no_d2h,
            ),
            chunked=True,
        )
        dev = "cuda" if torch.cuda.is_available() else "meta"
        dev_draft = EagleDraftInput(
            hidden_states=torch.empty((1, 4), device=dev),
            topk_p=torch.empty((1, 2), device=dev),
            topk_index=torch.empty((1, 2), dtype=torch.int64, device=dev),
            dsa_topk_indices=torch.empty((1, 3), dtype=torch.int32, device=dev),
        )
        host_rows = PrefillDraftHostRows(
            hidden_states=torch.ones((1, 4)),
            topk_p=torch.full((1, 2), 0.5),
            topk_index=torch.full((1, 2), 7, dtype=torch.int64),
            dsa_topk_indices=torch.full((1, 3), 9, dtype=torch.int32),
        )
        req = _run(SA.EAGLE, True, dev_draft, host_rows)
        self.assertEqual(req.hidden_states_tensor.device.type, dev)
        req = _run(SA.EAGLE, False, no_d2h, host_rows)
        self.assertTrue(torch.equal(req.hidden_states_tensor, torch.ones(4)))
        self.assertIsNone(_run(SA.NONE, False, None).hidden_states_tensor)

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
        for stype, host in (
            (st.DSA, True),
            (st.DSA, False),
            (st.MAMBA, True),
            (st.MAMBA, False),
        ):
            s = Mock(enable_staging=False, kv_checksum_computer=None)
            if _DEV.type == "cuda":
                s.device_module = torch.cuda
            a = s.token_to_kv_pool_allocator
            a.page_size, a.translate_kv_indices_for_transfer = 64, lambda x: x
            a.storage.wire_entries.return_value = []
            seen = []
            a.state_ids.return_value.ids = lambda x, _sp=slot_space, _s=seen: (
                _s.append(x) or _sp.ids(x)
            )
            s.req_to_token_pool.req_to_token = r2t
            s.req_to_token_pool.req_index_to_mamba_index_mapping = torch.tensor(
                [7], dtype=torch.int32, device=_DEV
            )
            kv_args = s.disagg_prefill_bootstrap_queue.kv_manager.kv_args
            kv_args.state_types, kv_args.state_sub_pools = [stype], [None]
            sender = Mock(supports_host_tensor_indices=host)
            sender.kv_mgr = NS(kv_shard_size=1, enable_all_cp_ranks_for_transfer=False)
            r = Mock(
                origin_input_ids=range(256),
                extend_end=256,
                start_send_idx=128,
                disagg_decode_prefix_len=128,
                disagg_kv_sender=sender,
                kv=NS(req_pool_idx=0),
            )
            with patch.object(pf, "async_d2h", wraps=pf.async_d2h) as d2h_spy:
                pf.SchedulerDisaggregationPrefillMixin._send_kv(s, r, end_idx=256)
            args, kw = sender.send.call_args
            self.assertEqual(kw.get("indices_event") is not None, host)
            self.assertEqual(d2h_spy.call_count, 2 if host else 0)
            if host:
                kw["indices_event"].synchronize()
            if stype == st.MAMBA:
                self.assertEqual(seen[0].shape, (1,))
                self.assertEqual(args[1][0].shape, (1,))
            assert_array_equal(args[1][0], [3, 4] if stype == st.DSA else [107])

    def test_pp_local_result_async_draft_copy(self):
        t = torch.ones((1, 4), device=_DEV)
        draft = EagleDraftInput(
            hidden_states=t, topk_p=t, topk_index=t.long(), dsa_topk_indices=t.int()
        )
        r1, r2 = object(), object()
        for enabled, reqs, ch, want in (
            (True, [r1], None, True),
            (True, [r1], r1, False),
            (True, [r1, r2], r2, True),
            (False, [r1], None, False),
        ):
            s = SchedulerPPMixin()
            s.pp_group = NS(is_last_rank=True)
            s._pp_prefill_draft_async_d2h = enabled
            s.copy_stream_ctx, s.copy_stream, s.schedule_stream = (
                nullcontext(),
                Mock(),
                object(),
            )
            s._pp_local_outputs = {0: (object(), object())}
            s._pp_prep_batch_result = lambda *_a: GenerationBatchResult(
                next_token_ids=torch.tensor([7], device=_DEV), next_draft_input=draft
            )
            s._pp_result_done_event = lambda _m: "done"
            _, res, ev = s._pp_make_local_result(NS(reqs=reqs, chunked_req=ch), None, 0)
            if _DEV.type == "cuda":
                torch.cuda.synchronize()
            self.assertEqual((ev, res.next_token_ids.tolist()), ("done", [7]))
            self.assertEqual(res.prefill_draft_host is not None, want)


if __name__ == "__main__":
    unittest.main()
