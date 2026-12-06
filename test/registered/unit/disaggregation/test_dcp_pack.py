import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.common.utils import build_dcp_token_transfer_plan
from sglang.srt.disaggregation.nixl.conn import NixlKVManager, NixlKVSender
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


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


class TestDcpCachedPrefixSend(CustomTestCase):
    def test_cached_prefix_fits_pack_capacity_and_preserves_pages_and_state(self):
        """Bound DCP sends by the allocation without splitting TP sends on the same worker."""
        total, page_size, token_bytes = 2055, 64, 16
        mgr = object.__new__(NixlKVManager)
        mgr.kv_args = SimpleNamespace(
            kv_item_lens=[page_size * token_bytes],
            num_draft_entries=0,
            page_size=page_size,
            gpu_id=0,
            state_types=[StateType.MAMBA],
            dsa_index_k_token_bytes=None,
            state_sub_pools=[None],
        )
        mgr._dcp_pack_buffers = None
        mgr._dcp_pack_max_tokens = None
        mgr.transfer_queues = [None]
        mgr._register_staging_memory = Mock()
        mgr.request_status = {}
        mgr._deferred_ack_targets = {}
        mgr._deferred_ack_poisoned_rooms = set()
        mgr._staging_outstanding = {}
        mgr.is_dummy_cp_rank = False
        mgr.enable_all_cp_ranks_for_transfer = False
        mgr.decode_kv_args_table = {
            peer: SimpleNamespace(requires_dcp_relayout=relayout)
            for peer, relayout in (("dcp", True), ("tp", False))
        }

        def allocate(size, *args, **kwargs):
            return SimpleNamespace(get_ptr=lambda: 0x1000, get_size=lambda: size)

        with (
            get_context().override_server_args(chunked_prefill_size=250, device="cuda"),
            patch(
                "sglang.srt.disaggregation.common.staging_handler._get_custom_mem_pool",
                return_value=(None, None),
            ),
            patch(
                "sglang.srt.disaggregation.common.dcp_pack.StagingBuffer",
                side_effect=allocate,
            ),
        ):
            mgr._init_dcp_pack_buffers_once(dcp_size=4)
        limit = mgr._dcp_pack_buffers[0].get_size() // token_bytes

        for peer, prefix in (("dcp", 0), ("dcp", 256), ("tp", 0), ("tp", 256)):
            with self.subTest(peer=peer, decode_prefix=prefix):
                mgr.transfer_infos = {
                    1: {
                        "dummy": SimpleNamespace(is_dummy=True),
                        peer: SimpleNamespace(is_dummy=False),
                    }
                }
                mgr.add_transfer_request = Mock()
                with get_context().override_server_args(dp_size=1):
                    sender = NixlKVSender(mgr, "unused", 1)
                sender.init((total - prefix + page_size - 1) // page_size, 3)
                req = SimpleNamespace(
                    rid="cached-prefix",
                    kv=SimpleNamespace(req_pool_idx=0),
                    origin_input_ids=[0] * total,
                    extend_end=total,
                    start_send_idx=prefix,
                    disagg_decode_prefix_len=prefix,
                    disagg_kv_sender=sender,
                )
                scheduler = SimpleNamespace(
                    enable_staging=False,
                    token_to_kv_pool_allocator=SimpleNamespace(
                        page_size=page_size,
                        translate_kv_indices_for_transfer=lambda x: x,
                        state_ids=lambda sub_pool: IdSpace(key=(sub_pool, None)),
                        storage=None,
                    ),
                    req_to_token_pool=SimpleNamespace(
                        req_to_token=torch.arange(total).reshape(1, -1),
                        req_index_to_mamba_index_mapping=torch.tensor([17]),
                        state_sub_pool="mamba",
                    ),
                    disagg_metadata_buffers=Mock(),
                    disagg_prefill_bootstrap_queue=SimpleNamespace(kv_manager=mgr),
                )
                SchedulerDisaggregationPrefillMixin._send_kv(scheduler, req, total)
                calls = mgr.add_transfer_request.call_args_list
                token_counts = [c.kwargs["num_kv_tokens"] for c in calls]
                if peer == "dcp":
                    self.assertLessEqual(max(token_counts), limit)
                else:
                    self.assertEqual(len(calls), 1)
                self.assertEqual(sum(token_counts), total - prefix)
                np.testing.assert_array_equal(
                    np.concatenate([c.args[1] for c in calls]),
                    np.arange(prefix // 64, 33),
                )
                page_offset = 0
                for call in calls:
                    pages = len(call.args[1])
                    self.assertEqual(
                        call.args[2], slice(page_offset, page_offset + pages)
                    )
                    page_offset += pages
                self.assertEqual(
                    [c.args[3] for c in calls], [False] * (len(calls) - 1) + [True]
                )
                self.assertTrue(
                    all(c.kwargs["state_indices"] is None for c in calls[:-1])
                )
                self.assertEqual(int(calls[-1].kwargs["state_indices"][0][0]), 17)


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
            get_max_transfer_tokens=lambda: None,
            send=Mock(),
        )
        req = SimpleNamespace(
            rid="sharded-host-indices",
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


class TestDcpTransferPlanPartitionsAcrossDecodeRanks(CustomTestCase):
    """PD + DCP, without a transport: does every prefill token reach the one
    decode rank that will later read it?

    The transfer plan and decode-side attention derive ownership independently --
    the plan from (dcp_rank - chunk_start) % dcp_size, attention from
    maybe_dcp_kernel_indices' slot % dcp_size == dcp_rank, row = slot //
    dcp_size. If those ever disagree, KV lands on a rank that never reads it and
    decode is silently wrong rather than failing, so the agreement is asserted
    here rather than left to an end-to-end transfer.
    """

    @staticmethod
    def _collect(num_tokens, dcp_size, *, page_size=1, offset=0):
        """{global position: (owning rank, decode row)} as the plan assigns it."""
        owned = {}
        src = np.arange(offset, offset + num_tokens, dtype=np.int32)
        # Wide enough that a destination page index is never the constraint.
        dst = np.arange(offset + num_tokens + dcp_size, dtype=np.int32)
        for rank in range(dcp_size):
            plan = _plan(
                src=src,
                dst=dst,
                page_size=page_size,
                dcp_size=dcp_size,
                dcp_rank=rank,
                src_page_offset=offset,
                num_kv_tokens=num_tokens,
            )
            for s, d in zip(
                plan.target_src_token_indices.tolist(),
                plan.target_dst_token_indices.tolist(),
            ):
                assert s not in owned, f"token {s} claimed by two ranks"
                owned[s] = (rank, d)
        return owned

    def test_every_token_reaches_exactly_one_rank_at_the_owner_rule_row(self):
        for dcp_size in (2, 4, 8):
            with self.subTest(dcp_size=dcp_size):
                num_tokens = 8 * dcp_size + 3  # deliberately not a whole number
                owned = self._collect(num_tokens, dcp_size)
                # Complete, so no token is silently left behind.
                self.assertEqual(sorted(owned), list(range(num_tokens)))
                for pos, (rank, row) in owned.items():
                    self.assertEqual(rank, pos % dcp_size)
                    self.assertEqual(row, pos // dcp_size)

    def test_a_chunk_boundary_does_not_break_the_global_partition(self):
        """Chunked prefill sends a chunk at a time; ownership stays global.

        An odd chunk size is the case that matters: the stride start has to shift
        per chunk, or chunk two repeats chunk one's ranks and drops its own.
        """
        dcp_size, chunk = 2, 3
        combined = {}
        for offset in (0, chunk, 2 * chunk):
            for pos, owner in self._collect(chunk, dcp_size, offset=offset).items():
                self.assertNotIn(pos, combined)
                combined[pos] = owner
        self.assertEqual(sorted(combined), list(range(3 * chunk)))
        for pos, (rank, row) in combined.items():
            self.assertEqual((rank, row), (pos % dcp_size, pos // dcp_size))

    def test_the_plan_agrees_with_the_attention_side_owner_rule(self):
        """Cross-check against the helper decode actually localizes with."""
        from sglang.srt.layers.dcp.layout import maybe_dcp_kernel_indices

        dcp_size, num_tokens = 4, 32
        owned = self._collect(num_tokens, dcp_size)
        slots = torch.arange(num_tokens, dtype=torch.int64)
        for rank in range(dcp_size):
            with self.subTest(dcp_rank=rank):
                rows = maybe_dcp_kernel_indices(slots, dcp_size, rank).tolist()
                from_plan = sorted(row for _, (r, row) in owned.items() if r == rank)
                self.assertEqual(sorted(rows), from_plan)


class TestDcpPackPlatformGate(CustomTestCase):
    """The pack gather runs on cuda and xpu; other devices take per-token RDMA.

    XPU was gated out while copy_mla_rows_into_pack carried kv_data_ptrs as
    int64, which cannot hold a USM address with bit 63 set. It now builds the
    table through uint64, so the gate admits XPU. Returning no buffers is what
    routes the sender to the per-token path, so it is the whole contract for the
    devices still excluded.
    """

    KV_ARGS = SimpleNamespace(
        kv_item_lens=[64 * 16],
        num_draft_entries=0,
        page_size=64,
        gpu_id=0,
        dsa_index_k_token_bytes=None,
    )

    def test_gate_admits_cuda_and_xpu_whatever_the_index(self):
        from sglang.srt.disaggregation.common.dcp_pack import dcp_pack_supported

        # "xpu:0" is what get_device().device hands the caller; the index must
        # change no decision either way.
        for device_type in ("cuda", "cuda:3", "xpu", "xpu:0"):
            with self.subTest(device_type=device_type):
                self.assertTrue(dcp_pack_supported(device_type))
        for device_type in ("cpu", "hpu", "hpu:1"):
            with self.subTest(device_type=device_type):
                self.assertFalse(dcp_pack_supported(device_type))

    def test_excluded_device_allocates_no_pack_buffer(self):
        from sglang.srt.disaggregation.common.dcp_pack import init_dcp_pack_buffers

        for device_type in ("cpu", "hpu"):
            with self.subTest(device_type=device_type):
                register_fn = Mock()
                buffers = init_dcp_pack_buffers(
                    register_fn, self.KV_ARGS, 2, 2, 512, device_type=device_type
                )
                self.assertEqual(buffers, [])
                register_fn.assert_not_called()

    def test_the_geometry_itself_is_packable(self):
        """So the empty return above is the platform gate, not a sizing failure."""
        from sglang.srt.disaggregation.common.dcp_pack import dcp_pack_buffer_bytes

        self.assertGreater(
            dcp_pack_buffer_bytes(self.KV_ARGS.kv_item_lens, 64, 512, 2), 0
        )


if __name__ == "__main__":
    unittest.main()
