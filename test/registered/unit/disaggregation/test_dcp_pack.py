import asyncio
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from sglang.srt.disaggregation.common.dcp.pack import (
    dcp_pack_buffer_bytes,
    try_pack_dcp_src,
)
from sglang.srt.disaggregation.common.dcp.plan import (
    build_dcp_token_transfer_plan,
    dcp_pack_windows,
)
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.nixl.conn import NixlKVManager
from sglang.srt.disaggregation.prefill import (
    SchedulerDisaggregationPrefillMixin,
    _drop_send_prefetch,
    _prefetch_last_send_indices,
)
from sglang.srt.disaggregation.utils import (
    MetadataBuffers,
    TransferBackend,
    filter_kv_indices_for_cp_rank,
    filter_kv_indices_for_shard_rank,
)
from sglang.srt.disaggregation.warmup import warmup
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.nixl_utils import nixl_peer_layout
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


class TestMooncakeWarmupDcpCoverage(CustomTestCase):
    def test_warmup_prompt_reaches_each_decode_rank(self):
        module = "sglang.srt.disaggregation.warmup"
        cases = ((1, 1, 4, 4), (2, 2, 4, 8), (256, 4, 1, 1024))
        for page_size, cp_size, dcp_size, expected_tokens in cases:
            with self.subTest(page_size=page_size, cp_size=cp_size, dcp_size=dcp_size):
                prefill = {
                    "page_size": page_size,
                    "attn_cp_size": cp_size,
                    "disaggregation_bootstrap_port": 8998,
                }
                with (
                    patch(
                        f"{module}._worker_info",
                        side_effect=[prefill, {"dcp_size": dcp_size}],
                    ),
                    patch(f"{module}._generate") as generate,
                ):
                    asyncio.run(
                        warmup("http://127.0.0.1:30000", "http://127.0.0.1:30001", 2)
                    )
                (prefill_call, decode_call) = generate.await_args_list
                tokens = len(prefill_call.args[3]["input_ids"])
                self.assertEqual(tokens, len(decode_call.args[3]["input_ids"]))

                src = np.arange(tokens // page_size, dtype=np.int32)
                virtual_page_size = page_size * dcp_size
                dst = np.arange(
                    (tokens + virtual_page_size - 1) // virtual_page_size,
                    dtype=np.int32,
                )
                for cp_rank in range(cp_size):
                    manager = SimpleNamespace(
                        attn_cp_rank=cp_rank, attn_cp_size=cp_size
                    )
                    pages, positions = filter_kv_indices_for_cp_rank(
                        manager, src, slice(0, src.size)
                    )
                    for dcp_rank in range(dcp_size):
                        plan = _plan(
                            src=pages,
                            dst=dst,
                            page_size=page_size,
                            dcp_size=dcp_size,
                            dcp_rank=dcp_rank,
                            src_page_offset=positions.start,
                        )
                        self.assertTrue(
                            plan.target_src_token_indices.size,
                            f"prefill CP rank {cp_rank} did not write to decode DCP rank {dcp_rank}",
                        )
                self.assertEqual(tokens, expected_tokens)

    def test_warmup_prompt_reaches_each_plain_tp_mla_shard(self):
        module = "sglang.srt.disaggregation.warmup"
        prefill = {
            "page_size": 64,
            "attn_cp_size": 1,
            "attn_dp_size": 1,
            "tp_size": 4,
            "attention_backend": "trtllm_mla",
            "enable_kv_cache_sharding": True,
            "disaggregation_bootstrap_port": 8998,
        }
        with (
            patch(f"{module}._worker_info", side_effect=[prefill, {"dcp_size": 1}]),
            patch(f"{module}._generate") as generate,
        ):
            asyncio.run(warmup("http://127.0.0.1:30000", "http://127.0.0.1:30001", 2))
        tokens = len(generate.await_args_list[0].args[3]["input_ids"])
        self.assertEqual(tokens, 256)
        pages = np.arange(tokens // 64, dtype=np.int32)
        for shard_rank in range(4):
            owned, _ = filter_kv_indices_for_shard_rank(
                kv_indices=pages,
                index_slice=slice(0, pages.size),
                shard_rank=shard_rank,
                shard_size=4,
            )
            self.assertEqual(
                owned.size,
                1,
                f"prefill shard {shard_rank} has no page to write",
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

        # A metadata row on the GPU is written after the early copies: the transfer
        # must wait for that write too, or decode waits forever for the row's room.
        order = []
        scheduler.device_module.Event = lambda: Mock(
            record=lambda _: order.append("event")
        )
        scheduler.disagg_metadata_buffers = Mock(
            spec=MetadataBuffers,
            on_device=True,
            set_buf=lambda *_: order.append("row"),
        )
        with patch(
            "sglang.srt.disaggregation.prefill.get_memory",
            return_value=SimpleNamespace(enable_unified_memory=False),
        ):
            _prefetch_last_send_indices(scheduler, SimpleNamespace(reqs=[req]))
        sender.send.side_effect = lambda *_, **__: order.append("send")
        SchedulerDisaggregationPrefillMixin._send_kv(scheduler, req, total)
        self.assertEqual(order, ["event", "row", "event", "send"])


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
            layout=nixl_peer_layout(dcp_rank=1, dcp_size=2),
            dcp_token_item_lens=[item_len],
        )
        with (
            patch(
                "sglang.srt.disaggregation.common.dcp.pack.device_stream_context",
                return_value=nullcontext(),
            ),
            patch(
                "sglang.srt.disaggregation.common.dcp.pack.copy_mla_rows_into_pack"
            ) as copy_mock,
        ):
            packed = mgr._pack_dcp_rank_once(buf, dst, src, {})
            dst.layout = nixl_peer_layout(dcp_rank=1, dcp_size=4)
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
                "sglang.srt.disaggregation.common.dcp.pack.device_stream_context",
                return_value=nullcontext(),
            ),
            patch(
                "sglang.srt.disaggregation.common.dcp.pack.copy_mla_rows_into_pack"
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
        from sglang.srt.disaggregation.common.dcp.pack import dcp_pack_supported

        # "xpu:0" is what get_device().device hands the caller; the index must
        # change no decision either way.
        for device_type in ("cuda", "cuda:3", "xpu", "xpu:0"):
            with self.subTest(device_type=device_type):
                self.assertTrue(dcp_pack_supported(device_type))
        for device_type in ("cpu", "hpu", "hpu:1"):
            with self.subTest(device_type=device_type):
                self.assertFalse(dcp_pack_supported(device_type))

    def test_excluded_device_allocates_no_pack_buffer(self):
        from sglang.srt.disaggregation.common.dcp.pack import init_dcp_pack_buffers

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
        from sglang.srt.disaggregation.common.dcp.pack import dcp_pack_buffer_bytes

        self.assertGreater(
            dcp_pack_buffer_bytes(self.KV_ARGS.kv_item_lens, 64, 512, 2), 0
        )


if __name__ == "__main__":
    unittest.main()
