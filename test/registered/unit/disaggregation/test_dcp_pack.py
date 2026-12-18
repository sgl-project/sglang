import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import KVArgs, StateType
from sglang.srt.disaggregation.common.utils import (
    build_dcp_token_transfer_plan,
    dcp_pack_windows,
)
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.srt.disaggregation.nixl.conn import NixlKVManager
from sglang.srt.disaggregation.prefill import (
    SchedulerDisaggregationPrefillMixin,
    _drop_send_prefetch,
    _prefetch_last_send_indices,
)
from sglang.srt.disaggregation.utils import TransferBackend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _plan(*, src, dst, page_size, dcp_size, dcp_rank, **kwargs):
    return build_dcp_token_transfer_plan(
        np.asarray(src, dtype=np.int32),
        np.asarray(dst, dtype=np.int32),
        physical_page_size=page_size,
        dcp_size=dcp_size,
        dcp_rank=dcp_rank,
        **kwargs,
    )


class TestDcpCollapsedDraftPlan(CustomTestCase):
    def test_collapsed_draft_takes_the_target_rows(self):
        plan = _plan(
            src=[5, 2, 11, 4],
            dst=[7],
            page_size=2,
            dcp_size=4,
            dcp_rank=2,
            num_kv_tokens=8,
            draft_rows_collapsed=True,
        )
        self.assertEqual(plan.target_src_token_indices.tolist(), [4, 8])
        self.assertEqual(plan.target_dst_token_indices.tolist(), [14, 15])
        self.assertEqual(plan.draft_src_token_indices.tolist(), [4, 8])
        self.assertEqual(plan.draft_dst_token_indices.tolist(), [14, 15])


class TestHostTensorIndicesEvent(CustomTestCase):
    def test_sharded_sender_gets_completed_indices_before_filtering(self):
        # CP-TP sharing does not set enable_all_cp_ranks_for_transfer. Shard
        # filtering still runs in send(), before a worker could wait for D2H.
        page_size, total = 64, 5
        manager = SimpleNamespace(
            enable_all_cp_ranks_for_transfer=False,
            kv_shard_size=4,
            kv_args=SimpleNamespace(state_types=[], state_sub_pools=[]),
        )
        sender = SimpleNamespace(
            supports_host_tensor_indices=True,
            kv_mgr=manager,
            send=Mock(),
        )
        req = SimpleNamespace(
            rid="sharded-host-indices",
            bootstrap_host="10.0.0.1",
            kv=SimpleNamespace(req_pool_idx=0),
            origin_input_ids=[0] * total,
            extend_end=total,
            start_send_idx=0,
            disagg_kv_sender=sender,
        )
        scheduler = SimpleNamespace(
            enable_staging=False,
            token_to_kv_pool_allocator=SimpleNamespace(
                page_size=page_size,
                translate_kv_indices_for_transfer=lambda x: x,
                storage=None,
            ),
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.arange(5 * page_size, 5 * page_size + total).reshape(
                    1, -1
                )
            ),
            disagg_metadata_buffers=Mock(),
            disagg_prefill_bootstrap_queue=SimpleNamespace(kv_manager=manager),
            disagg_prefill_pending_chunk_rids=set(),
            disaggregation_mode=DisaggregationMode.PREFILL,
            transfer_backend=TransferBackend.NIXL,
            kv_checksum_computer=None,
        )
        with patch(
            "sglang.srt.disaggregation.prefill.async_d2h",
            side_effect=AssertionError("shard filtering cannot read an async copy"),
        ):
            SchedulerDisaggregationPrefillMixin._send_kv(scheduler, req, total)
        self.assertIsInstance(sender.send.call_args.args[0], np.ndarray)
        np.testing.assert_array_equal(sender.send.call_args.args[0], [5])
        self.assertNotIn("indices_event", sender.send.call_args.kwargs)

    def test_last_send_takes_indices_queued_before_its_forward(self):
        # Queued at launch from start_send_idx 0; an earlier send then moved the
        # start a page on, so the last send takes their tail and their event.
        page_size, total = 4, 10
        manager = SimpleNamespace(
            enable_all_cp_ranks_for_transfer=False,
            kv_shard_size=1,
            kv_args=SimpleNamespace(state_types=[], state_sub_pools=[]),
        )
        sender = SimpleNamespace(
            supports_host_tensor_indices=True,
            kv_mgr=manager,
            send=Mock(),
            prefetch_send_indices=Mock(),
            drop_prefetched_send_indices=Mock(),
        )
        req = SimpleNamespace(
            rid="prefetched",
            bootstrap_host="10.0.0.1",
            kv=SimpleNamespace(req_pool_idx=0),
            origin_input_ids=[0] * total,
            extend_end=total,
            start_send_idx=0,
            disagg_decode_prefix_len=0,
            disagg_kv_sender=sender,
        )
        events = []
        scheduler = SimpleNamespace(
            enable_staging=False,
            token_to_kv_pool_allocator=SimpleNamespace(
                page_size=page_size,
                translate_kv_indices_for_transfer=lambda x: x,
                storage=None,
            ),
            # KV slots 8..17: pages 2, 3, 4.
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.arange(8, 8 + total).reshape(1, -1)
            ),
            disagg_metadata_buffers=Mock(),
            disagg_prefill_bootstrap_queue=SimpleNamespace(kv_manager=manager),
            disagg_prefill_pending_chunk_rids=set(),
            disaggregation_mode=DisaggregationMode.PREFILL,
            transfer_backend=TransferBackend.NIXL,
            kv_checksum_computer=None,
            device_module=SimpleNamespace(
                Event=lambda: events.append(Mock()) or events[-1],
                current_stream=Mock(),
            ),
        )
        with patch(
            "sglang.srt.disaggregation.prefill.get_memory",
            return_value=SimpleNamespace(enable_unified_memory=False),
        ):
            _prefetch_last_send_indices(scheduler, SimpleNamespace(reqs=[req]))
        req.start_send_idx = page_size
        SchedulerDisaggregationPrefillMixin._send_kv(scheduler, req, total)
        np.testing.assert_array_equal(np.asarray(sender.send.call_args.args[0]), [3, 4])
        self.assertEqual(len(events), 1)
        self.assertIs(sender.send.call_args.kwargs["indices_event"], events[0])
        sender.prefetch_send_indices.assert_called_once_with(total)

        # A decode prefix set after the forward (optimistic bootstrap) voids them.
        req.start_send_idx = 0
        with patch(
            "sglang.srt.disaggregation.prefill.get_memory",
            return_value=SimpleNamespace(enable_unified_memory=False),
        ):
            _prefetch_last_send_indices(scheduler, SimpleNamespace(reqs=[req]))
        req.start_send_idx = req.disagg_decode_prefix_len = page_size
        SchedulerDisaggregationPrefillMixin._send_kv(scheduler, req, total)
        self.assertEqual(len(events), 3)
        self.assertIs(sender.send.call_args.kwargs["indices_event"], events[2])
        sender.drop_prefetched_send_indices.assert_not_called()

        # The checkpoint's drop forgets them and tells the sender.
        with patch(
            "sglang.srt.disaggregation.prefill.get_memory",
            return_value=SimpleNamespace(enable_unified_memory=False),
        ):
            _prefetch_last_send_indices(scheduler, SimpleNamespace(reqs=[req]))
        self.assertIsNotNone(req.disagg_send_prefetch)
        _drop_send_prefetch(req)
        self.assertIsNone(req.disagg_send_prefetch)
        sender.drop_prefetched_send_indices.assert_called_once_with()


def _manager(case, rank, *, tp=2, hybrid=True, mooncake=False):
    """Initialize a DCP rank with no live transport or background listeners."""
    args = KVArgs()
    args.engine_rank = rank
    args.system_dp_rank = args.pp_rank = args.gpu_id = 0
    args.kv_cache_dtype_str = "auto"
    args.kv_item_lens = []
    args.kv_data_ptrs = []
    args.aux_data_ptrs = []
    args.state_data_ptrs = []
    args.state_item_lens = []
    args.is_hybrid_mla_backend = hybrid
    args.page_size = 4
    cls = MooncakeKVManager if mooncake else NixlKVManager
    with (
        published_topology(
            ranks=dict(world_rank=rank),
            tp_size=tp,
            dcp_size=2,
            disaggregation_transfer_backend="mooncake" if mooncake else "nixl",
        ) as server_args,
        patch(
            "sglang.srt.disaggregation.common.conn.get_local_ip_auto",
            return_value="127.0.0.1",
        ),
        patch(
            "sglang.srt.disaggregation.common.conn.get_zmq_socket_on_host",
            return_value=(0, None),
        ),
        patch.object(cls, "register_buffer_to_engine"),
        patch("sglang.srt.disaggregation.mooncake.conn.get_mooncake_transfer_engine"),
        patch.object(MooncakeKVManager, "start_decode_thread"),
        patch.object(NixlKVManager, "init_engine"),
        patch.object(NixlKVManager, "_start_decode_listener_thread"),
        patch.object(NixlKVManager, "_start_heartbeat_checker_thread"),
    ):
        mgr = cls(
            args, DisaggregationMode.DECODE, server_args, is_mla_backend=not hybrid
        )
    case.addCleanup(mgr._zmq_ctx.term)
    return mgr


class TestTryDcpPack(CustomTestCase):
    def test_try_pack_uses_requested_region_and_dense_indices(self):
        """A gather must fit its rank region even when the total buffer has space."""
        dim = 4
        kv = torch.arange(16 * dim, dtype=torch.float32).view(16, 1, dim)
        item_len = int(kv[0].nbytes)
        pack = torch.zeros(8 * item_len, dtype=torch.uint8)
        gather_stream = Mock()
        buf = type(
            "Buf",
            (),
            {
                "buffer": pack,
                "fits": lambda self, n: n <= pack.numel(),
                "get_ptr": lambda self: 0x1000,
                "get_size": lambda self: pack.numel(),
                "get_gather_stream": lambda self: gather_stream,
                "producer_stream": lambda self: Mock(),
            },
        )()
        src = np.array([1, 5, 9, 13], dtype=np.int64)
        pack_offset = 4 * item_len
        mgr = _manager(self, 1)
        mgr.kv_args.kv_data_ptrs = [kv.data_ptr()]
        # Source rank 1 sends to decode ranks 1 and 3. Rank 3 uses the
        # second half of the pack, even though its global DCP rank is 3.
        dst = SimpleNamespace(
            dst_dcp_rank=3, dst_dcp_size=4, dcp_token_item_lens=[item_len]
        )
        with (
            patch(
                "sglang.srt.disaggregation.common.dcp_pack.device_stream_context",
                return_value=nullcontext(),
            ),
            patch(
                "sglang.srt.disaggregation.common.dcp_pack.copy_mla_rows_into_pack"
            ) as copy_mock,
        ):
            packed = mgr._pack_dcp_rank_once(buf, dst, src, {})
            dst.dst_dcp_size = 8
            overflow = mgr._pack_dcp_rank_once(buf, dst, src, {})

        self.assertIsNone(overflow)
        gather_stream.synchronize.assert_called_once_with()
        self.assertIsNotNone(packed)
        ptrs, indices = packed
        self.assertEqual(ptrs, [0x1000 + pack_offset])
        np.testing.assert_array_equal(indices, np.arange(4))
        pack_view = copy_mock.call_args.args[2]
        self.assertEqual(pack_view.storage_offset(), pack_offset)
        self.assertEqual(pack_view.numel(), src.size * item_len)


class TestDcpMToNRelayout(CustomTestCase):
    """Core invariants for DCP-M -> DCP-N topology, planning, and state routing."""

    def test_topology_invariants_across_m_to_n(self):
        from sglang.srt.disaggregation.common.dcp_topology import DcpTopology
        from sglang.srt.disaggregation.utils import (
            compute_mamba_state_slice_byte_blocks,
        )

        # Covers fan-in hybrid merge, fan-out hybrid split (with KV-only /
        # state-only peers), and pure MLA with attn_tp > dcp.
        for src_tp, src_dcp, dst_tp, dst_dcp, is_hybrid in (
            (2, 2, 1, 1, True),
            (2, 2, 8, 8, True),
            (8, 2, 2, 2, False),
            (8, 2, 2, 2, True),
        ):
            with self.subTest(
                src=(src_tp, src_dcp), dst=(dst_tp, dst_dcp), is_hybrid=is_hybrid
            ):
                topo = DcpTopology(
                    src_tp, src_dcp, dst_tp, dst_dcp, is_hybrid_mla=is_hybrid
                )
                mappings = [topo.decode_mapping(d) for d in range(dst_tp)]
                edges = {p: 0 for p in range(src_tp)}
                for d, m in enumerate(mappings):
                    for p in m.target_tp_ranks:
                        if not is_hybrid and src_dcp == dst_dcp:
                            # Dummy peers must also pass registration.
                            self.assertEqual(p % src_dcp, d % dst_dcp)
                        edges[p] += 1
                self.assertTrue(all(edges.values()))
                for m in mappings:
                    for p, count in m.required_dst_info_num_by_tp.items():
                        self.assertEqual(count, edges[p])

                outer, heads, eb = 2, 8, 4
                s_dim, d_dim = heads // src_tp, heads // dst_tp
                full = np.arange(outer * heads * eb, dtype=np.uint8).reshape(
                    outer, heads, eb
                )
                s_bufs = [
                    full[:, p * s_dim : (p + 1) * s_dim, :].reshape(-1)
                    for p in range(src_tp)
                ]
                for d, m in enumerate(mappings):
                    roles = {p: topo.roles(p, d) for p in m.real_tp_ranks}
                    self.assertEqual(
                        sum(r.sends_replicated_kv for r in roles.values()), 1
                    )
                    self.assertEqual(
                        sum(r.sends_replicated_state for r in roles.values()), 1
                    )
                    kv_p = [p for p, r in roles.items() if r.sends_kv]
                    exp_parities = (
                        {d % src_dcp}
                        if src_dcp <= dst_dcp
                        else set(range(d % dst_dcp, src_dcp, dst_dcp))
                    )
                    self.assertEqual({p % src_dcp for p in kv_p}, exp_parities)
                    self.assertEqual(len(kv_p), len(exp_parities))
                    if is_hybrid:
                        d_buf = np.zeros(outer * d_dim * eb, dtype=np.uint8)
                        writes = np.zeros(outer * d_dim * eb, dtype=np.int32)
                        for p, r in roles.items():
                            blocks = compute_mamba_state_slice_byte_blocks(
                                src_item_len=outer * s_dim * eb,
                                dst_item_len=outer * d_dim * eb,
                                src_dim=s_dim,
                                dst_dim=d_dim,
                                outer_count=outer,
                                src_attn_tp_size=src_tp,
                                dst_attn_tp_size=dst_tp,
                                dst_tp_rank_in_group=d,
                                local_tp_rank_in_group=p,
                            )
                            self.assertEqual(bool(blocks), r.sends_state)
                            for so, do, nb in blocks:
                                d_buf[do : do + nb] = s_bufs[p][so : so + nb]
                                writes[do : do + nb] += 1
                        np.testing.assert_array_equal(
                            d_buf, full[:, d * d_dim : (d + 1) * d_dim, :].reshape(-1)
                        )
                        np.testing.assert_array_equal(writes, 1)

        with self.assertRaisesRegex(RuntimeError, "Unsupported PD DCP topology"):
            DcpTopology(2, 2, 3, 3).validate()
        with self.assertRaisesRegex(RuntimeError, "divisible"):
            DcpTopology(2, 2, 3, 1).validate()

    def test_plan_and_pack_windows_roundtrip(self):
        from sglang.srt.disaggregation.common.dcp_topology import DcpTopology

        self.assertEqual(
            dcp_pack_windows(3, 700, page_size=64, max_tokens=None),
            [(slice(None), 3, 700)],
        )
        for src_dcp, dst_dcp, page_size, prefix_len, total_len, win_pages in (
            (1, 4, 4, 16, 45, 2),
            (2, 1, 4, 8, 35, 1),
            (2, 8, 4, 32, 83, 2),
            (4, 2, 4, 16, 57, 1),
        ):
            with self.subTest(src_dcp=src_dcp, dst_dcp=dst_dcp, prefix_len=prefix_len):
                topo = DcpTopology(src_dcp, src_dcp, dst_dcp, dst_dcp)
                sv, dv = page_size * src_dcp, page_size * dst_dcp
                delta = total_len - prefix_len
                sp = np.array(
                    [10 + 3 * i for i in range((delta + sv - 1) // sv)], dtype=np.int32
                )
                dp = np.array(
                    [5 + 2 * i for i in range((delta + dv - 1) // dv)], dtype=np.int32
                )
                sn, dn = int(sp.max()) + 1, int(dp.max()) + 1
                s_kv = [np.full(sn * page_size, -1) for _ in range(src_dcp)]
                d_kv = [np.full(dn * page_size, -1) for _ in range(dst_dcp)]
                d_kw = [np.zeros(dn * page_size, int) for _ in range(dst_dcp)]
                s_dr = np.full(sn * sv, -1)
                d_dr = [np.full(dn * dv, -1) for _ in range(dst_dcp)]
                d_dw = [np.zeros(dn * dv, int) for _ in range(dst_dcp)]

                for off in range(delta):
                    pos = prefix_len + off
                    loc = off // src_dcp
                    s_kv[pos % src_dcp][
                        sp[loc // page_size] * page_size + loc % page_size
                    ] = pos
                    s_dr[sp[off // sv] * sv + off % sv] = pos

                for pages, page_off, seg_tokens in dcp_pack_windows(
                    0, delta, page_size=sv, max_tokens=win_pages * sv
                ):
                    for rs in range(src_dcp):
                        for rd in range(dst_dcp):
                            roles = topo.roles(rs, rd)
                            plan = build_dcp_token_transfer_plan(
                                sp[pages],
                                dp,
                                physical_page_size=page_size,
                                dcp_size=dst_dcp,
                                dcp_rank=rd,
                                src_page_offset=page_off,
                                decode_prefix_len=prefix_len,
                                num_kv_tokens=seg_tokens,
                                src_dcp_size=src_dcp,
                                src_dcp_rank=rs,
                                send_target_kv=roles.sends_kv,
                                send_replicated_draft=roles.sends_replicated_kv,
                            )
                            d_kv[rd][plan.target_dst_token_indices] = s_kv[rs][
                                plan.target_src_token_indices
                            ]
                            np.add.at(d_kw[rd], plan.target_dst_token_indices, 1)
                            d_dr[rd][plan.draft_dst_token_indices] = s_dr[
                                plan.draft_src_token_indices
                            ]
                            np.add.at(d_dw[rd], plan.draft_dst_token_indices, 1)

                for off in range(delta):
                    pos = prefix_len + off
                    rd, loc = pos % dst_dcp, off // dst_dcp
                    row = dp[loc // page_size] * page_size + loc % page_size
                    self.assertEqual((d_kv[rd][row], d_kw[rd][row]), (pos, 1))
                    d_row = dp[off // dv] * dv + off % dv
                    for r in range(dst_dcp):
                        self.assertEqual((d_dr[r][d_row], d_dw[r][d_row]), (pos, 1))

    def test_same_dcp_state_peer_cannot_duplicate_whole_pages(self):
        # Decode rank 0 needs heads from prefill 0..3, but only rank 0
        # owns its target KV. Even rank 2 has the same DCP rank as 0.
        peer = dict(dst_dcp_size=2, dst_dcp_rank=0, dst_tp_rank=0, dst_attn_tp_size=2)
        for rank in range(4):
            mgr = _manager(self, rank, tp=8)
            self.assertEqual(mgr.requires_dcp_relayout(**peer), rank != 0)
            if rank:
                self.assertTrue(mgr._build_dcp_plan([1], [3], **peer).empty())

    def test_draft_width_uses_each_pools_physical_rows(self):
        mgr = _manager(self, 0)
        mgr.kv_args.num_draft_entries = 1
        mgr.kv_args.kv_item_lens = [32, 128]
        self.assertEqual(mgr.prepare_dcp_token_item_lens([32, 512], 8), [8, 16])
        with self.assertRaisesRegex(RuntimeError, "geometry"):
            mgr.prepare_dcp_token_item_lens([32, 513], 8)
        mgr.kv_args.draft_rows_dcp_collapsed = True
        self.assertEqual(mgr.prepare_dcp_token_item_lens([32, 128], 1), [8, 32])
        with self.assertRaisesRegex(RuntimeError, "replicated draft"):
            mgr.prepare_dcp_token_item_lens([32, 1024], 8)

    def test_aux_and_ring_have_distinct_owners(self):
        peer = dict(dst_tp_rank=1, dst_attn_tp_size=8, dst_dcp_size=8)
        for is_hybrid, p_rank, exp_aux, exp_ring in (
            (False, 1, True, True),
            (True, 0, True, False),
            (True, 1, False, True),
        ):
            mgr = _manager(self, p_rank, hybrid=is_hybrid)
            self.assertEqual(mgr._is_aux_writer(**peer), exp_aux)
            for state, expected in (
                (StateType.CORRECTOR_RING, exp_aux),
                (StateType.DRAFT_RING, exp_ring),
            ):
                self.assertEqual(
                    mgr._should_send_dcp_replicated_state(state, **peer), expected
                )

    def test_mooncake_draft_head_and_replica_have_different_owners(self):
        from sglang.srt.disaggregation.mooncake.buffers import MooncakeBufferKey

        # Decode rank 1 takes sliced draft heads from rank 0 and whole rows from rank 1.
        key = MooncakeBufferKey(0, 0)
        for p_rank, exp_sliced, exp_rep in ((0, 1, 0), (1, 0, 1)):
            mc = _manager(self, p_rank, mooncake=True)
            mc.kv_args.page_size = 2
            mc.kv_args.num_draft_entries = 1
            peer = dict(
                dst_dcp_size=8, dst_dcp_rank=1, dst_tp_rank=1, dst_attn_tp_size=8
            )
            plan = mc._build_dcp_plan([0], [0], include_head_sliced_draft=True, **peer)
            self.assertEqual(plan.draft_src_token_indices.tolist(), [0, 1, 2, 3])
            kw = dict(
                **peer,
                plan=plan,
                draft_entries=[0],
                token_bytes=[64],
                draft_rows_collapsed=False,
                src_keys=[key],
                dst_keys=[key],
            )
            c_sl, s_sl = mc._dcp_draft_plan(dst_kv_item_lens=[2 * 8 * 16], **kw)
            c_rp, s_rp = mc._dcp_draft_plan(dst_kv_item_lens=[2 * 8 * 64], **kw)
            self.assertEqual((len(c_sl), len(s_sl)), (0, exp_sliced))
            self.assertEqual((len(c_rp), len(s_rp)), (exp_rep, 0))

    def test_nixl_kv_only_peer_posts_no_mamba_transfer(self):
        nixl = _manager(self, 1)
        nixl._transfer_copies = Mock()
        self.assertEqual(
            nixl._send_mamba_state_slice(
                peer_name="d1",
                prefill_state_indices=[0],
                src_state_data_ptrs=[0x1000],
                src_state_item_lens=[32],
                src_state_dim_per_tensor=[8],
                dst_state_data_ptrs=[0x2000],
                dst_state_indices=[0],
                dst_state_item_lens=[8],
                dst_state_dim_per_tensor=[2],
                decode_tp_size=8,
                decode_tp_rank=1,
                src_keys=[Mock()],
                dst_keys=[Mock()],
            ),
            [],
        )
        nixl._transfer_copies.assert_not_called()


if __name__ == "__main__":
    unittest.main()
