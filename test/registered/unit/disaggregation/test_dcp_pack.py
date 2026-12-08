import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from sglang.srt.disaggregation.common.utils import (
    build_dcp_token_transfer_plan,
    dcp_pack_windows,
)
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.nixl.conn import NixlKVManager
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.disaggregation.utils import TransferBackend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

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


class TestDcpPackWindows(CustomTestCase):
    def test_windows_split_the_chunk_from_its_first_token(self):
        page_size, dcp_size, max_tokens, prefix = 64, 4, 256, 256
        # Not the first send: tokens [prefix + 128, prefix + 828), last page partial.
        src_page_offset, num_kv_tokens = 2, 700
        src = np.arange(100, 111)
        dst = np.arange(500, 504)
        windows = dcp_pack_windows(
            src_page_offset,
            num_kv_tokens,
            page_size=page_size,
            max_tokens=max_tokens,
        )
        self.assertEqual(
            windows,
            [
                (slice(0, 4), 2, 256),
                (slice(4, 8), 6, 256),
                (slice(8, 11), 10, 188),
            ],
        )
        for dcp_rank in range(dcp_size):
            with self.subTest(dcp_rank=dcp_rank):
                kwargs = dict(
                    dst=dst,
                    page_size=page_size,
                    dcp_size=dcp_size,
                    dcp_rank=dcp_rank,
                    decode_prefix_len=prefix,
                )
                whole = _plan(
                    src=src,
                    src_page_offset=src_page_offset,
                    num_kv_tokens=num_kv_tokens,
                    **kwargs,
                )
                parts = [
                    _plan(
                        src=src[pages],
                        src_page_offset=offset,
                        num_kv_tokens=tokens,
                        **kwargs,
                    )
                    for pages, offset, tokens in windows
                ]
                for field in (
                    "target_src_token_indices",
                    "target_dst_token_indices",
                    "draft_src_token_indices",
                    "draft_dst_token_indices",
                ):
                    np.testing.assert_array_equal(
                        np.concatenate([getattr(p, field) for p in parts]),
                        getattr(whole, field),
                    )

    def test_no_limit_is_one_window(self):
        self.assertEqual(
            dcp_pack_windows(3, 700, page_size=64, max_tokens=None),
            [(slice(None), 3, 700)],
        )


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
        )
        with patch(
            "sglang.srt.disaggregation.prefill.async_d2h",
            side_effect=AssertionError("shard filtering cannot read an async copy"),
        ):
            SchedulerDisaggregationPrefillMixin._send_kv(scheduler, req, total)
        self.assertIsInstance(sender.send.call_args.args[0], np.ndarray)
        np.testing.assert_array_equal(sender.send.call_args.args[0], [5])
        self.assertNotIn("indices_event", sender.send.call_args.kwargs)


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
        mgr = object.__new__(NixlKVManager)
        mgr.kv_args = SimpleNamespace(kv_data_ptrs=[kv.data_ptr()], num_draft_entries=0)
        dst = SimpleNamespace(
            dst_dcp_rank=1, dst_dcp_size=2, dcp_token_item_lens=[item_len]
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
            dst.dst_dcp_size = 4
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
    """Invariants for DCP-M -> DCP-N topology, planning, state ownership, and prefix alignment."""

    def test_topology_invariants_across_m_to_n(self):
        from sglang.srt.disaggregation.common.dcp_topology import DcpTopology
        from sglang.srt.disaggregation.utils import (
            compute_mamba_state_slice_byte_blocks,
        )

        cases = (
            (2, 2, 1, 1, False),
            (2, 2, 1, 1, True),
            (2, 2, 8, 8, False),
            (2, 2, 8, 8, True),
            (4, 4, 2, 1, True),
            (4, 4, 4, 2, True),
            (4, 2, 2, 2, True),
            (4, 2, 1, 1, False),
            (4, 2, 1, 1, True),
            (4, 2, 8, 2, False),
            (4, 2, 8, 2, True),
        )
        for src_tp, src_dcp, dst_tp, dst_dcp, is_hybrid in cases:
            with self.subTest(
                src_tp=src_tp,
                src_dcp=src_dcp,
                dst_tp=dst_tp,
                dst_dcp=dst_dcp,
                is_hybrid=is_hybrid,
            ):
                topo = DcpTopology(
                    src_attn_tp=src_tp,
                    src_dcp=src_dcp,
                    dst_attn_tp=dst_tp,
                    dst_dcp=dst_dcp,
                    is_hybrid_mla=is_hybrid,
                )
                mappings = [topo.decode_mapping(d) for d in range(dst_tp)]
                # Every prefill rank is contacted the exact count advertised.
                edge_counts = {p: 0 for p in range(src_tp)}
                for m in mappings:
                    for p in m.target_tp_ranks:
                        edge_counts[p] += 1
                for m in mappings:
                    for p, count in m.required_dst_info_num_by_tp.items():
                        self.assertEqual(count, edge_counts[p])

                # Every decode rank gets exact single writers for replicated KV/state
                # and exact full coverage of its DCP parities and TP state heads.
                total_heads, elem_bytes, outer = 16, 4, 3
                src_dim, dst_dim = total_heads // src_tp, total_heads // dst_tp
                src_item_len = outer * src_dim * elem_bytes
                dst_item_len = outer * dst_dim * elem_bytes
                full_state = np.arange(
                    outer * total_heads * elem_bytes, dtype=np.uint8
                ).reshape(outer, total_heads, elem_bytes)
                src_bufs = [
                    full_state[:, p * src_dim : (p + 1) * src_dim, :].reshape(-1).copy()
                    for p in range(src_tp)
                ]

                for d, m in enumerate(mappings):
                    roles_by_p = {p: topo.roles(p, d) for p in m.real_tp_ranks}
                    self.assertEqual(
                        sum(r.sends_replicated_kv for r in roles_by_p.values()), 1
                    )
                    self.assertEqual(
                        sum(r.sends_replicated_state for r in roles_by_p.values()), 1
                    )
                    kv_senders = [p for p, r in roles_by_p.items() if r.sends_kv]
                    expected_parities = (
                        {d % src_dcp}
                        if src_dcp <= dst_dcp
                        else set(range(d % dst_dcp, src_dcp, dst_dcp))
                    )
                    self.assertEqual(
                        {p % src_dcp for p in kv_senders}, expected_parities
                    )
                    self.assertEqual(len(kv_senders), len(expected_parities))

                    if is_hybrid:
                        dst_buf = np.zeros(dst_item_len, dtype=np.uint8)
                        dst_writes = np.zeros(dst_item_len, dtype=np.int32)
                        for p, r in roles_by_p.items():
                            blocks = compute_mamba_state_slice_byte_blocks(
                                src_item_len=src_item_len,
                                dst_item_len=dst_item_len,
                                src_dim=src_dim,
                                dst_dim=dst_dim,
                                outer_count=outer,
                                src_attn_tp_size=src_tp,
                                dst_attn_tp_size=dst_tp,
                                dst_tp_rank_in_group=d,
                                local_tp_rank_in_group=p,
                            )
                            self.assertEqual(bool(blocks), r.sends_state)
                            for s_off, d_off, nbytes in blocks:
                                dst_buf[d_off : d_off + nbytes] = src_bufs[p][
                                    s_off : s_off + nbytes
                                ]
                                dst_writes[d_off : d_off + nbytes] += 1
                        expected = full_state[
                            :, d * dst_dim : (d + 1) * dst_dim, :
                        ].reshape(-1)
                        np.testing.assert_array_equal(dst_buf, expected)
                        np.testing.assert_array_equal(
                            dst_writes, np.ones(dst_item_len, dtype=np.int32)
                        )

        with self.assertRaisesRegex(RuntimeError, "Unsupported PD DCP topology"):
            DcpTopology(2, 2, 3, 3).validate()
        with self.assertRaisesRegex(RuntimeError, "divisible"):
            DcpTopology(2, 2, 3, 1).validate()

    def test_plan_and_pack_windows_roundtrip_fan_in_and_fan_out(self):
        from sglang.srt.disaggregation.common.dcp_topology import DcpTopology

        for src_dcp, dst_dcp, page_size, prefix_len, total_len, win_pages in (
            (2, 1, 4, 0, 29, 2),
            (2, 1, 4, 8, 35, 1),
            (2, 8, 4, 0, 51, 3),
            (2, 8, 4, 32, 83, 2),
            (4, 2, 2, 0, 27, 2),
            (8, 2, 2, 16, 45, 1),
        ):
            with self.subTest(
                src_dcp=src_dcp,
                dst_dcp=dst_dcp,
                page_size=page_size,
                prefix_len=prefix_len,
                total_len=total_len,
            ):
                topo = DcpTopology(
                    src_attn_tp=src_dcp,
                    src_dcp=src_dcp,
                    dst_attn_tp=dst_dcp,
                    dst_dcp=dst_dcp,
                )
                src_vpage = page_size * src_dcp
                dst_vpage = page_size * dst_dcp
                delta = total_len - prefix_len
                num_src_pages = (delta + src_vpage - 1) // src_vpage
                num_dst_pages = (delta + dst_vpage - 1) // dst_vpage
                src_pages = np.array(
                    [10 + 3 * i for i in range(num_src_pages)], dtype=np.int32
                )
                dst_pages = np.array(
                    [5 + 2 * i for i in range(num_dst_pages)], dtype=np.int32
                )
                src_slots = (int(src_pages.max()) + 1) * page_size
                dst_slots = (int(dst_pages.max()) + 1) * page_size

                src_pools = [
                    np.full(src_slots, -1, dtype=np.int64) for _ in range(src_dcp)
                ]
                dst_pools = [
                    np.full(dst_slots, -1, dtype=np.int64) for _ in range(dst_dcp)
                ]
                dst_writes = [
                    np.zeros(dst_slots, dtype=np.int64) for _ in range(dst_dcp)
                ]
                src_draft = [
                    np.full((int(src_pages.max()) + 1) * src_vpage, -1, dtype=np.int64)
                    for _ in range(src_dcp)
                ]
                dst_draft = [
                    np.full((int(dst_pages.max()) + 1) * dst_vpage, -1, dtype=np.int64)
                    for _ in range(dst_dcp)
                ]
                dst_draft_writes = [
                    np.zeros((int(dst_pages.max()) + 1) * dst_vpage, dtype=np.int64)
                    for _ in range(dst_dcp)
                ]
                for off in range(delta):
                    pos = prefix_len + off
                    r_s, local = pos % src_dcp, off // src_dcp
                    src_pools[r_s][
                        src_pages[local // page_size] * page_size + local % page_size
                    ] = pos
                    d_row = src_pages[off // src_vpage] * src_vpage + off % src_vpage
                    for r in range(src_dcp):
                        src_draft[r][d_row] = pos

                windows = dcp_pack_windows(
                    0,
                    delta,
                    page_size=src_vpage,
                    max_tokens=win_pages * src_vpage,
                )
                for pages, page_off, seg_tokens in windows:
                    seg_pages = src_pages[pages]
                    for r_s in range(src_dcp):
                        for r_d in range(dst_dcp):
                            roles = topo.roles(r_s, r_d)
                            plan = build_dcp_token_transfer_plan(
                                seg_pages,
                                dst_pages,
                                physical_page_size=page_size,
                                dcp_size=dst_dcp,
                                dcp_rank=r_d,
                                src_page_offset=page_off,
                                decode_prefix_len=prefix_len,
                                num_kv_tokens=seg_tokens,
                                src_dcp_size=src_dcp,
                                src_dcp_rank=r_s,
                                send_target_kv=roles.sends_kv,
                                send_replicated_draft=roles.sends_replicated_kv,
                            )
                            for s_row, d_row in zip(
                                plan.target_src_token_indices,
                                plan.target_dst_token_indices,
                            ):
                                dst_pools[r_d][d_row] = src_pools[r_s][s_row]
                                dst_writes[r_d][d_row] += 1
                            for s_row, d_row in zip(
                                plan.draft_src_token_indices,
                                plan.draft_dst_token_indices,
                            ):
                                dst_draft[r_d][d_row] = src_draft[r_s][s_row]
                                dst_draft_writes[r_d][d_row] += 1

                for off in range(delta):
                    pos = prefix_len + off
                    r_d, local = pos % dst_dcp, off // dst_dcp
                    row = dst_pages[local // page_size] * page_size + local % page_size
                    self.assertEqual(dst_pools[r_d][row], pos)
                    self.assertEqual(dst_writes[r_d][row], 1)
                    d_row = dst_pages[off // dst_vpage] * dst_vpage + off % dst_vpage
                    for r_all in range(dst_dcp):
                        self.assertEqual(dst_draft[r_all][d_row], pos)
                        self.assertEqual(dst_draft_writes[r_all][d_row], 1)

    def test_aux_replicated_state_and_backend_wiring(self):
        from sglang.srt.disaggregation.base.conn import StateType
        from sglang.srt.disaggregation.common.conn import CommonKVManager
        from sglang.srt.disaggregation.mooncake.buffers import MooncakeBufferKey
        from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager

        # Pure MLA vs hybrid-MLA DCP2 -> DCP8: _is_aux_writer and replicated-state routing.
        for is_hybrid, p_rank, d_rank, expect_aux, expect_draft_ring in (
            (False, 1, 1, True, True),
            (True, 0, 1, True, False),
            (True, 1, 1, False, True),
        ):
            mgr = object.__new__(CommonKVManager)
            mgr.attn_tp_size = mgr.dcp_size = 2
            mgr.dcp_rank = p_rank
            mgr.is_mla_backend = not is_hybrid
            mgr.is_hybrid_mla_backend = is_hybrid
            mgr.aux_writer_tp = (2, p_rank)
            mgr.kv_args = SimpleNamespace(engine_rank=p_rank, draft_kv_ring_paged=False)
            self.assertEqual(
                mgr._is_aux_writer(
                    dst_tp_rank=d_rank, dst_attn_tp_size=8, dst_dcp_size=8
                ),
                expect_aux,
            )
            self.assertEqual(
                mgr._should_send_dcp_replicated_state(
                    StateType.CORRECTOR_RING,
                    dst_tp_rank=d_rank,
                    dst_attn_tp_size=8,
                    dst_dcp_size=8,
                ),
                expect_aux,
            )
            self.assertEqual(
                mgr._should_send_dcp_replicated_state(
                    StateType.DRAFT_RING,
                    dst_tp_rank=d_rank,
                    dst_attn_tp_size=8,
                    dst_dcp_size=8,
                ),
                expect_draft_ring,
            )

        # Backends that opt out (e.g. MoriKVManager) reject prefill dcp_size > 1 relayout.
        no_relayout = object.__new__(CommonKVManager)
        no_relayout.supports_prefill_dcp_relayout = False
        no_relayout.dcp_size, no_relayout.dcp_rank = 2, 0
        no_relayout.is_mla_backend, no_relayout.is_hybrid_mla_backend = True, False
        with self.assertRaisesRegex(RuntimeError, "does not support PD DCP relayout"):
            no_relayout.requires_dcp_relayout(8, 0)

        # Mooncake _dcp_draft_plan: for d=1 in (2/2 -> 8/8), head-sliced from p0, replicated from p1.
        plan = _plan(
            src=[0],
            dst=[0],
            page_size=2,
            dcp_size=8,
            dcp_rank=1,
            src_dcp_size=2,
            src_dcp_rank=0,
            num_kv_tokens=4,
        )
        dummy_key = MooncakeBufferKey(0, 0)
        for p_rank, expect_sliced, expect_replicated in ((0, 1, 0), (1, 0, 1)):
            mc = object.__new__(MooncakeKVManager)
            mc.attn_tp_size = mc.dcp_size = 2
            mc.dcp_rank = p_rank
            mc.is_mla_backend, mc.is_hybrid_mla_backend = False, True
            mc.kv_args = SimpleNamespace(
                engine_rank=p_rank, page_size=2, draft_rows_dcp_collapsed=False
            )
            copies, slices = mc._dcp_draft_plan(
                plan=plan,
                draft_entries=[0],
                token_bytes=[64],
                dst_kv_item_lens=[2 * 8 * 16],
                dst_dcp_size=8,
                dst_dcp_rank=1,
                dst_tp_rank=1,
                dst_attn_tp_size=8,
                draft_rows_collapsed=False,
                src_keys=[dummy_key],
                dst_keys=[dummy_key],
            )
            self.assertEqual((len(copies), len(slices)), (0, expect_sliced))
            copies_rep, slices_rep = mc._dcp_draft_plan(
                plan=plan,
                draft_entries=[0],
                token_bytes=[64],
                dst_kv_item_lens=[2 * 8 * 64],
                dst_dcp_size=8,
                dst_dcp_rank=1,
                dst_tp_rank=1,
                dst_attn_tp_size=8,
                draft_rows_collapsed=False,
                src_keys=[dummy_key],
                dst_keys=[dummy_key],
            )
            self.assertEqual((len(copies_rep), len(slices_rep)), (expect_replicated, 0))

        # NIXL _send_mamba_state_slice returns [] (no transfer) for KV-only rank p1 -> d1.
        nixl = object.__new__(NixlKVManager)
        nixl.state_tp_size, nixl.pp_size = 2, 1
        nixl.kv_args = SimpleNamespace(engine_rank=1)
        nixl._transfer_copies = Mock()
        handles = nixl._send_mamba_state_slice(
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
        )
        self.assertEqual(handles, [])
        nixl._transfer_copies.assert_not_called()

    def test_decode_prefix_floors_to_wider_prefill_dcp_virtual_page(self):
        from sglang.srt.disaggregation.decode_hicache_mixin import (
            DecodeHiCachePreallocMixin,
        )

        for l1, l2, l3, exp_l1, exp_l2, exp_l3 in (
            (192, 0, 0, 128, 0, 0),
            (64, 128, 64, 64, 64, 0),
            (128, 0, 192, 128, 0, 128),
        ):
            with self.subTest(l1=l1, l2=l2, l3=l3):
                queue = object.__new__(DecodeHiCachePreallocMixin)
                queue.scheduler = SimpleNamespace(enable_decode_hicache=l3 > 0)
                queue.tree_cache = SimpleNamespace(
                    prefix_device_indices=lambda _req: torch.arange(
                        l1, dtype=torch.int64
                    ),
                    enable_storage=l3 > 0,
                    is_backuped=lambda _node: True,
                    is_root=lambda _node: False,
                    get_last_hash_value=lambda _node: 0,
                    hicache_storage_pass_prefix_keys=False,
                    forwards_kv_hint_actions=lambda _hints: False,
                    query_storage_hit_length=lambda *args, **kwargs: l3,
                )
                req = SimpleNamespace(
                    origin_input_ids=list(range(512)),
                    extra_key=None,
                    cache_salt=None,
                    kv_hints=None,
                )
                result = SimpleNamespace(
                    host_hit_length=l2,
                    last_device_node="dev",
                    last_host_node="host",
                )
                pm = queue._build_decode_prefix_match(req, result, prefix_align=128)
                self.assertEqual(
                    (pm.l1_prefix_len, pm.l2_host_hit_length, pm.l3_storage_hit_length),
                    (exp_l1, exp_l2, exp_l3),
                )
                self.assertEqual(pm.decode_prefix_len % 128, 0)


if __name__ == "__main__":
    unittest.main()
