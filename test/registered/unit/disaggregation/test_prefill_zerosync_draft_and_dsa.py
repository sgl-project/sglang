"""Unit tests for PD prefill async draft D2H and DSA/Mamba state indices."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import torch
from numpy.testing import assert_array_equal

from sglang.srt.disaggregation import prefill as pf
from sglang.srt.disaggregation.common import staging_buffer as sb
from sglang.srt.disaggregation.common.conn import CommonKVSender
from sglang.srt.disaggregation.mooncake import draft_head_packer, tp_up_gather
from sglang.srt.disaggregation.nixl.conn import NixlKVSender
from sglang.srt.disaggregation.nixl.packed import PackedKVSender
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
            s.disagg_prefill_bootstrap_queue.kv_manager.kv_args = NS(
                state_types=[stype],
                state_sub_pools=[None],
                state_page_scopes=[None],
                state_page_sub_pools=[None],
            )
            sender = Mock(supports_host_tensor_indices=host)
            sender.kv_mgr = NS(kv_shard_size=1, enable_all_cp_ranks_for_transfer=False)
            r = Mock(
                origin_input_ids=range(256),
                extend_end=256,
                start_send_idx=128,
                disagg_decode_prefix_len=128,
                disagg_kv_sender=sender,
                disagg_send_prefetch=None,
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

    def test_send_kv_minimax_index_k_zerosync(self):
        st = pf.StateType
        r2t = (torch.arange(256, dtype=torch.int32, device=_DEV) + 64).view(1, 256)
        for host in (True, False):
            s = Mock(enable_staging=False, kv_checksum_computer=None)
            if _DEV.type == "cuda":
                s.device_module = torch.cuda
            a = s.token_to_kv_pool_allocator
            a.page_size, a.translate_kv_indices_for_transfer = 64, lambda x: x
            a.storage.wire_entries.return_value = []
            s.req_to_token_pool.req_to_token = r2t
            kv_args = s.disagg_prefill_bootstrap_queue.kv_manager.kv_args
            kv_args.state_types, kv_args.state_sub_pools = [st.MINIMAX_INDEX_K], [None]
            sender = Mock(supports_host_tensor_indices=host)
            sender.kv_mgr = NS(kv_shard_size=1, enable_all_cp_ranks_for_transfer=False)
            r = Mock(
                origin_input_ids=range(256),
                extend_end=256,
                start_send_idx=128,
                disagg_decode_prefix_len=128,
                disagg_kv_sender=sender,
                disagg_send_prefetch=None,
                kv=NS(req_pool_idx=0),
            )
            with (
                patch.object(pf, "async_d2h", wraps=pf.async_d2h) as d2h_spy,
                patch.object(
                    pf, "record_network_transfer", wraps=pf.record_network_transfer
                ) as ledger_spy,
            ):
                pf.SchedulerDisaggregationPrefillMixin._send_kv(s, r, end_idx=256)
            args, kw = sender.send.call_args
            self.assertEqual(kw.get("indices_event") is not None, host)
            self.assertEqual(d2h_spy.call_count, 2 if host else 0)
            ledger_state = ledger_spy.call_args.kwargs["state_indices"][0]
            if host:
                self.assertIsInstance(ledger_state, torch.Tensor)
                self.assertEqual(ledger_state.device, r2t.device)
                kw["indices_event"].synchronize()
            else:
                self.assertIsInstance(ledger_state, np.ndarray)
            assert_array_equal(args[1][0], [3, 4])

            # Invalid prefix alignment must fail even on the zero-sync _DeviceRows path.
            r.disagg_decode_prefix_len = 100
            with self.assertRaisesRegex(ValueError, "page-aligned"):
                pf._send_state_indices(s, r, host)

    def test_cp_and_nixl_host_tensor_indices_gating(self):
        kv_mgr = NS(
            sender_trace_module=None,
            deferred_bootstrap=None,
            update_status=Mock(),
            enable_unified_memory=False,
            kv_shard_size=1,
            enable_all_cp_ranks_for_transfer=True,
            attn_cp_size=2,
            attn_cp_rank=1,
            is_dummy_cp_rank=False,
            prepare_send_state_indices=lambda s: s,
            add_transfer_request=Mock(),
            kv_item_lens_sum=64,
            get_kv_replica_factor=lambda: 1,
            kv_args=NS(state_types=[], state_item_lens=[]),
        )
        with get_context().override_server_args():
            nixl_sender = NixlKVSender(kv_mgr, "127.0.0.1:8998", 77)
            self.assertTrue(nixl_sender.supports_host_tensor_indices)
            self.assertTrue(pf._send_takes_host_indices(nixl_sender))
            self.assertTrue(pf._sender_takes_host_indices(nixl_sender))

            nixl_sender.kv_mgr.kv_shard_size = 2
            self.assertFalse(pf._send_takes_host_indices(nixl_sender))
            self.assertFalse(pf._sender_takes_host_indices(nixl_sender))
            nixl_sender.kv_mgr.kv_shard_size = 1

            # CommonKVSender.send under CP slices the 1D host tensor without numpy sync.
            nixl_sender.aux_index = 3
            nixl_sender.num_kv_indices = 4
            host_pages = torch.tensor([10, 11, 12, 13], dtype=torch.int32)
            ev = object()
            CommonKVSender.send(
                nixl_sender, host_pages, num_kv_tokens=16, indices_event=ev
            )
            queued_args = nixl_sender.kv_mgr.add_transfer_request.call_args
            sliced_pages = queued_args.args[1]
            self.assertIsInstance(sliced_pages, torch.Tensor)
            self.assertEqual(sliced_pages.tolist(), [12, 13])
            self.assertEqual(queued_args.args[2], slice(2, 4))
            self.assertIs(queued_args.kwargs["indices_event"], ev)

    def test_gather_and_pack_stream_scoped_h2d_and_ptr_table_cache(self):
        # 1. staging_buffer._gather_all_layers_torch & _gather_all_layers_triton
        k0 = torch.arange(8 * 4 * 2, dtype=torch.float16).view(8, 4, 2)
        v0 = (torch.arange(8 * 4 * 2, dtype=torch.float16) + 100).view(8, 4, 2)
        raw_buf = torch.zeros(256, dtype=torch.uint8)
        gather_stream = Mock()
        fake_staging = NS(
            buffer=raw_buf,
            device=torch.device("cpu"),
            device_module=NS(set_device=Mock()),
            get_gather_stream=lambda: gather_stream,
            producer_stream=lambda: Mock(),
            get_ptr=lambda: raw_buf.data_ptr(),
            get_size=lambda: raw_buf.numel(),
        )
        in_stream = False
        events = []

        class _StreamCtx:
            def __enter__(self):
                nonlocal in_stream
                in_stream = True
                events.append("enter")

            def __exit__(self, *exc):
                nonlocal in_stream
                in_stream = False
                events.append("exit")

        def _checked_h2d(t, dev):
            self.assertTrue(in_stream, "async_h2d_tensor ran outside gather stream")
            events.append("h2d")
            return (
                sb.async_h2d_tensor.__wrapped__(t, dev)
                if hasattr(sb.async_h2d_tensor, "__wrapped__")
                else t.to(dev)
            )

        with (
            patch.object(sb, "device_stream_context", lambda _s: _StreamCtx()),
            patch.object(sb, "async_h2d_tensor", side_effect=_checked_h2d),
        ):
            written = sb._gather_all_layers_torch(
                [k0], [v0], np.array([1, 3], dtype=np.int32), fake_staging, 1, 2, 2
            )
        self.assertEqual(events, ["enter", "h2d", "exit"])
        per_layer = 4 * 2 * 2 * 2
        self.assertEqual(written, 2 * per_layer)
        gathered_k = raw_buf[:per_layer].view(torch.float16).view(4, 2, 2)
        self.assertTrue(torch.equal(gathered_k, k0[[2, 3, 6, 7], 1:3, :]))

        events.clear()
        ptr_calls = []

        def _checked_ptr_table(rows, device):
            self.assertTrue(in_stream, "make_ptr_table ran outside gather stream")
            ptr_calls.append(tuple(rows))
            return torch.tensor(rows, dtype=torch.uint64, device=device).view(
                torch.int64
            )

        kernel_mock = MagicMock()
        with (
            patch.object(sb, "device_stream_context", lambda _s: _StreamCtx()),
            patch.object(sb, "async_h2d_tensor", side_effect=_checked_h2d),
            patch.object(sb, "make_ptr_table", side_effect=_checked_ptr_table),
            patch.object(sb, "_fused_gather_to_staging_kernel", kernel_mock),
        ):
            sb._gather_all_layers_triton(
                [k0], [v0], np.array([1], dtype=np.int32), fake_staging, 0, 2, 2
            )
            sb._gather_all_layers_triton(
                [k0], [v0], np.array([2], dtype=np.int32), fake_staging, 0, 2, 2
            )
        self.assertEqual(len(ptr_calls), 1)

        # 2. PackedKVSender._gather & tp_up_gather._gather cache make_ptr_table
        with (
            patch(
                "sglang.srt.disaggregation.nixl.packed.StagingBuffer",
                return_value=fake_staging,
            ),
            patch(
                "sglang.srt.disaggregation.nixl.packed.get_device",
                return_value=NS(device="cpu"),
            ),
        ):
            packer = PackedKVSender(
                transport=Mock(),
                layout="test",
                gpu_id=0,
                size_bytes=256,
                register_memory=lambda _ptr, _size: "buf_key",
            )
        ptr_calls.clear()
        with (
            patch(
                "sglang.srt.disaggregation.nixl.packed.device_stream_context",
                lambda _s: _StreamCtx(),
            ),
            patch(
                "sglang.srt.disaggregation.nixl.packed.async_h2d_tensor",
                side_effect=_checked_h2d,
            ),
            patch.object(sb, "async_h2d_tensor", side_effect=_checked_h2d),
            patch.object(sb, "make_ptr_table", side_effect=_checked_ptr_table),
            patch(
                "sglang.srt.disaggregation.nixl.packed._fused_gather_to_staging_kernel",
                kernel_mock,
            ),
        ):
            for pages in ([0, 1], [2, 3]):
                packer._gather(
                    src_ptrs=[0x1000, 0x2000],
                    pages=pages,
                    page_size=2,
                    src_token_bytes=16,
                    dst_token_bytes=8,
                    head_offset_bytes=0,
                )
        self.assertEqual(len(ptr_calls), 1)

        tp_scratch = NS(
            buffer=raw_buf,
            device=torch.device("cpu"),
            device_module=NS(),
            get_gather_stream=lambda: gather_stream,
            producer_stream=lambda: Mock(),
        )
        ptr_calls.clear()
        with (
            patch.object(
                tp_up_gather, "device_stream_context", lambda _s: _StreamCtx()
            ),
            patch.object(tp_up_gather, "async_h2d_tensor", side_effect=_checked_h2d),
            patch.object(sb, "async_h2d_tensor", side_effect=_checked_h2d),
            patch.object(sb, "make_ptr_table", side_effect=_checked_ptr_table),
            patch.object(tp_up_gather, "_launch_gather") as launch_mock,
        ):
            tp_up_gather._gather(
                tp_scratch,
                src_ptrs=[0x3000, 0x4000],
                src_items=np.array([1, 2], dtype=np.int32),
                tokens_per_item=2,
                src_token_bytes=16,
                head_offset_bytes=0,
                token_bytes=8,
            )
            tp_up_gather._gather(
                tp_scratch,
                src_ptrs=[0x3000, 0x4000],
                src_items=np.array([0], dtype=np.int32),
                tokens_per_item=2,
                src_token_bytes=16,
                head_offset_bytes=0,
                token_bytes=8,
            )
        self.assertEqual(len(ptr_calls), 1)
        self.assertEqual(launch_mock.call_count, 2)

        # 3. DraftHeadPacker._pack uploads pages via async_h2d_tensor inside stream
        draft_tensor = torch.arange(8 * 4 * 2, dtype=torch.uint8).view(8, 4, 2)
        with patch.object(
            draft_head_packer.torch.cuda, "Stream", return_value=gather_stream
        ):
            dp = draft_head_packer.DraftHeadPacker(
                tensors=[draft_tensor],
                page_size=2,
                window_pages=0,
                register=lambda regs: ["src_key"] * len(regs),
            )
        dp_buf = NS(
            data=torch.zeros(64, dtype=torch.uint8),
            stream=gather_stream,
            key="src_key",
        )
        job = draft_head_packer.DraftEntryJob(
            entry=0, dst_key="dst_key", head_start=1, num_heads=2
        )
        events.clear()
        with (
            patch.object(
                draft_head_packer, "device_stream_context", lambda _s: _StreamCtx()
            ),
            patch.object(
                draft_head_packer, "async_h2d_tensor", side_effect=_checked_h2d
            ),
        ):
            copies = dp._pack(
                buffer=dp_buf,
                src_pages=np.array([2, 0], dtype=np.int32),
                dst_pages=np.array([5, 7], dtype=np.int32),
                jobs=[job],
            )
        self.assertEqual(events, ["enter", "h2d", "exit"])
        self.assertEqual(len(copies), 1)
        expected_draft = torch.cat(
            [draft_tensor[4:6, 1:3, :], draft_tensor[0:2, 1:3, :]], dim=0
        ).reshape(-1)
        self.assertTrue(
            torch.equal(dp_buf.data[: expected_draft.numel()], expected_draft)
        )


if __name__ == "__main__":
    unittest.main()
