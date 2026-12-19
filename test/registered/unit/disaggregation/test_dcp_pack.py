import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import KVArgs, StateType
from sglang.srt.disaggregation.common.dcp_pack import (
    dcp_pack_buffer_bytes,
    try_pack_dcp_src,
)
from sglang.srt.disaggregation.common.dcp_topology import DcpTopology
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

    def test_dcp_pack_skips_elided_zero_entries(self):
        self.assertEqual(
            dcp_pack_buffer_bytes(
                [256, 0, 256], page_size=64, max_tokens=16, dcp_size=2
            ),
            2 * 8 * (4 + 4),
        )
        pack = torch.zeros(64, dtype=torch.uint8)
        gather_stream = Mock()
        buf = type(
            "Buf",
            (),
            {
                "buffer": pack,
                "fits": lambda self, n: n <= pack.numel(),
                "get_ptr": lambda self: 0x2000,
                "get_size": lambda self: pack.numel(),
                "get_gather_stream": lambda self: gather_stream,
                "producer_stream": lambda self: Mock(),
            },
        )()
        with (
            patch(
                "sglang.srt.disaggregation.common.dcp_pack.device_stream_context",
                return_value=nullcontext(),
            ),
            patch(
                "sglang.srt.disaggregation.common.dcp_pack.copy_mla_rows_into_pack"
            ) as copy_mock,
        ):
            packed = try_pack_dcp_src(
                pack_buffer=buf,
                kv_data_ptrs=[0xA000, 0xB000, 0xC000],
                src_token_indices=np.array([1, 3], dtype=np.int64),
                token_item_lens=[8, 0, 12],
            )
        self.assertIsNotNone(packed)
        ptrs, indices = packed
        self.assertEqual(ptrs, [0x2000, 0x2000 + 16, 0x2000 + 16])
        np.testing.assert_array_equal(indices, [0, 1])
        self.assertEqual(copy_mock.call_args.args[0], [0xA000, 0xC000])
        self.assertEqual(copy_mock.call_args.args[3], [8, 12])


class TestDcpMToNRelayout(CustomTestCase):
    """Core invariants for DCP-M -> DCP-N topology, planning, and state routing."""

    def test_owners_and_registration_counts(self):
        for tp, m, dtp, n, hybrid in (
            (2, 2, 1, 1, True),
            (2, 2, 8, 8, True),
            (8, 2, 2, 2, False),
            (8, 2, 2, 2, True),
        ):
            topo = DcpTopology(tp, m, dtp, n, hybrid)
            mappings = [topo.decode_mapping(d) for d in range(dtp)]
            for p in range(tp):
                peers = [x for x in mappings if p in x.target_tp_ranks]
                self.assertTrue(peers)
                for peer in peers:
                    self.assertEqual(peer.required_dst_info_num_by_tp[p], len(peers))
            for d, mapping in enumerate(mappings):
                roles = [topo.roles(p, d) for p in mapping.real_tp_ranks]
                self.assertEqual(sum(r.sends_replicated_state for r in roles), 1)
                self.assertEqual(sum(r.sends_replicated_kv for r in roles), 1)
                self.assertEqual(sum(r.sends_kv for r in roles), max(1, m // n))
                self.assertEqual(
                    sum(r.sends_state for r in roles),
                    max(1, tp // dtp) if hybrid else 0,
                )
        with self.assertRaisesRegex(RuntimeError, "Unsupported PD DCP topology"):
            DcpTopology(2, 2, 3, 3).validate()

    def test_noncontiguous_pages_and_partial_windows(self):
        for m, n in ((2, 8), (2, 1), (4, 2)):
            # Each logical token has exactly one writer, including the tail.
            total = 51
            src = np.arange(21, 1, -2)
            page_number = {page: i for i, page in enumerate(src)}
            dst = np.arange(1, 41, 2)
            seen = []
            for pages, offset, count in dcp_pack_windows(
                0, total, page_size=4 * m, max_tokens=8 * m
            ):
                for d in range(n):
                    for p in DcpTopology(m, m, n, n).kv_owners(d):
                        plan = _plan(
                            src=src[pages],
                            dst=dst,
                            page_size=4,
                            src_dcp_size=m,
                            src_dcp_rank=p,
                            dcp_size=n,
                            dcp_rank=d,
                            src_page_offset=offset,
                            decode_prefix_len=32,
                            num_kv_tokens=count,
                        )
                        for i, j in zip(
                            plan.target_src_token_indices, plan.target_dst_token_indices
                        ):
                            t = (page_number[i // 4] * 4 + i % 4) * m + p
                            self.assertEqual(
                                (j, d), (dst[t // (4 * n)] * 4 + t // n % 4, t % n)
                            )
                            seen.append(t)
            self.assertEqual(sorted(seen), list(range(total)))

    def test_packed_fanout_keeps_peer_offsets_and_index_planes(self):
        from sglang.srt.disaggregation.mooncake.conn import _DcpIndexK

        mgr = _manager(self, 0, mooncake=True)
        mgr.kv_args.dsa_index_k_token_bytes = (8, 2)
        mgr._staging_keys = {1000: 42}
        buf = Mock()
        buf.get_ptr.return_value = 1000
        plans = [
            _plan(
                src=[2, 1],
                dst=[page],
                page_size=4,
                src_dcp_size=2,
                dcp_size=4,
                dcp_rank=d,
                num_kv_tokens=11,
            )
            for d, page in [(2, 7), (0, 3)]
        ]
        indices = [_DcpIndexK((4,), (k,), (200,), 40) for k in (5, 6)]

        def pack(**kw):
            return [1000 + kw["pack_offset_bytes"]], np.arange(
                len(kw["src_token_indices"])
            )

        with patch(
            "sglang.srt.disaggregation.common.dcp_pack.try_pack_dcp_src",
            side_effect=pack,
        ) as gather:
            left, right = mgr._dcp_kv_copies(
                plans, [100], [1], [16], [[2], [3]], indices, buf
            )
        self.assertEqual(gather.call_count, 3)
        np.testing.assert_array_equal(
            gather.call_args_list[0].kwargs["src_token_indices"], [9, 11, 5, 8, 10, 4]
        )
        self.assertEqual([c.dst for c in left], [2, 5, 5])
        self.assertEqual([c.dst for c in right], [3, 6, 6])
        for c, expected in zip(right, [[48, 192, 48], [120, 120, 24], [150, 152, 6]]):
            np.testing.assert_array_equal(c.to_copy().ranges, [expected])

    def test_same_dcp_state_peer_cannot_duplicate_whole_pages(self):
        # Decode rank 0 needs heads from prefill 0..3, but only rank 0
        # owns its target KV. Even rank 2 has the same DCP rank as 0.
        peer = dict(dst_dcp_size=2, dst_dcp_rank=0, dst_tp_rank=0, dst_attn_tp_size=2)
        for rank in range(4):
            mgr = _manager(self, rank, tp=8)
            info = SimpleNamespace(**peer)
            mgr._register_dcp_peer(info, 0, 2)
            self.assertEqual(info.requires_dcp_relayout, rank != 0)
            if rank:
                self.assertTrue(
                    mgr._build_dcp_plan(
                        [1], [3], dst_dcp_size=2, dst_dcp_rank=0, roles=info.dcp_roles
                    ).empty()
                )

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
            info = SimpleNamespace(**peer, dst_dcp_rank=1)
            mgr._register_dcp_peer(info, 1, 8)
            self.assertEqual(
                mgr._is_aux_writer(
                    dst_tp_rank=1, dst_attn_tp_size=8, roles=info.dcp_roles
                ),
                exp_aux,
            )
            for state, expected in (
                (StateType.CORRECTOR_RING, exp_aux),
                (StateType.DRAFT_RING, exp_ring),
            ):
                self.assertEqual(
                    mgr._should_send_dcp_replicated_state(state, info.dcp_roles),
                    expected,
                )

    def test_mooncake_draft_head_and_replica_have_different_owners(self):
        from sglang.srt.disaggregation.mooncake.buffers import MooncakeBufferKey

        # D1 gets its TP head from P0 for TP8 and P1 for TP2. A full
        # replica follows the elected KV writer regardless of head layout.
        key = MooncakeBufferKey(0, 0)
        for src_tp, tp, dcp, heads, width, writers in (
            (2, 8, 8, 4, 16, [0]),
            (2, 8, 8, 0, 64, [1]),
            (2, 2, 1, 1, 64, [1]),
            (2, 2, 1, 0, 64, [0]),
            (8, 2, 1, 1, 128, [4, 6]),
        ):
            for rank in range(src_tp):
                mc = _manager(self, rank, tp=src_tp, mooncake=True)
                mc.kv_args.num_draft_entries = 1
                mc.kv_args.draft_kv_head_num = heads
                info = SimpleNamespace(dst_dcp_size=dcp, dst_dcp_rank=1 % dcp)
                mc._register_dcp_peer(info, 1, tp)
                plan = mc._build_dcp_plan(
                    [0],
                    [0, 1],
                    dst_dcp_size=dcp,
                    dst_dcp_rank=1 % dcp,
                    roles=info.dcp_roles,
                    slice_draft_heads=True,
                )
                if not plan.draft_src_token_indices.size:
                    self.assertNotIn(rank, writers)
                    continue
                copies, slices = mc._dcp_draft_plan(
                    plan=plan,
                    draft_entries=[0],
                    token_bytes=[64],
                    dst_tp_rank=1,
                    dst_attn_tp_size=tp,
                    dst_dcp_size=dcp,
                    roles=info.dcp_roles,
                    draft_rows_collapsed=False,
                    src_keys=[key],
                    dst_keys=[key],
                    dst_kv_item_lens=[4 * dcp * width],
                )
                self.assertEqual(len(copies) + len(slices), int(rank in writers))
                if width == 128 and slices:
                    self.assertEqual(slices[0].dst_offset, writers.index(rank) * 64)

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
