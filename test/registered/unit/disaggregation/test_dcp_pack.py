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
    def test_windowed_collapsed_draft_writes_each_owned_row_once(self):
        # One source page was already sent. The 6 + 6 + 1 token windows
        # start on ranks 2, 0, 2, and only rank 2 owns the final token.
        page_size, dcp_size, row_bytes = 2, 4, 8
        offset, count = 1, 13
        src_pages = np.array([5, 2, 6, 1, 7, 3, 4])
        dst_pages = [3, 1]
        src = np.arange(8 * page_size * row_bytes, dtype=np.uint8).reshape(
            -1, row_bytes
        )
        windows = dcp_pack_windows(offset, count, page_size=page_size, max_tokens=6)
        self.assertEqual([n for _, _, n in windows], [6, 6, 1])

        # Build the reference in logical token order, independently of both
        # the target plan and the window boundaries. Unwritten rows stay 0xff.
        span = page_size * dcp_size
        logical = np.full((len(dst_pages) * span, row_bytes), 0xFF, dtype=np.uint8)
        start = offset * page_size
        payload = src.reshape(-1, page_size, row_bytes)[src_pages]
        logical[start : start + count] = payload.reshape(-1, row_bytes)[:count]
        for rank in range(dcp_size):
            with self.subTest(rank=rank):
                expected = np.full((4 * page_size, row_bytes), 0xFF, dtype=np.uint8)
                expected_pages = expected.reshape(-1, page_size, row_bytes)
                expected_pages[dst_pages] = logical[rank::dcp_size].reshape(
                    -1, page_size, row_bytes
                )
                actual = np.full_like(expected, 0xFF)
                writes = np.zeros(len(actual), dtype=np.int32)
                for pages, page_offset, tokens in windows:
                    plan = _plan(
                        src=src_pages[pages],
                        dst=dst_pages,
                        page_size=page_size,
                        dcp_size=dcp_size,
                        dcp_rank=rank,
                        src_page_offset=page_offset,
                        decode_prefix_len=span,
                        num_kv_tokens=tokens,
                        draft_rows_collapsed=True,
                    )
                    dst = plan.draft_dst_token_indices
                    actual[dst] = src[plan.draft_src_token_indices]
                    np.add.at(writes, dst, 1)
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(writes, expected[:, 0] != 0xFF)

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

    def test_draft_only_transfer_is_not_empty(self):
        # Single-token tail window: absolute token 8 + 7 * 2 = 22 belongs to rank 2.
        # Non-owner ranks still send replicated draft rows and must not be empty().
        common = dict(
            src=[4],
            dst=[3, 1],
            page_size=2,
            dcp_size=4,
            src_page_offset=7,
            decode_prefix_len=8,
        )
        cases = [
            # (dcp_rank, collapsed, num_tokens, target_rows, draft_rows, is_empty)
            (0, False, 1, 0, 1, False),
            (0, True, 1, 0, 0, True),
            (2, True, 1, 1, 1, False),
            (0, False, 0, 0, 0, True),
        ]
        for (
            dcp_rank,
            collapsed,
            num_tokens,
            target_rows,
            draft_rows,
            is_empty,
        ) in cases:
            with self.subTest(
                dcp_rank=dcp_rank,
                draft_rows_collapsed=collapsed,
                num_kv_tokens=num_tokens,
            ):
                plan = _plan(
                    dcp_rank=dcp_rank,
                    num_kv_tokens=num_tokens,
                    draft_rows_collapsed=collapsed,
                    **common,
                )
                self.assertEqual(plan.target_src_token_indices.size, target_rows)
                self.assertEqual(plan.draft_src_token_indices.size, draft_rows)
                self.assertIs(plan.empty(), is_empty)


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
                "sglang.srt.disaggregation.common.dcp.pack.device_stream_context",
                return_value=nullcontext(),
            ),
            patch(
                "sglang.srt.disaggregation.common.dcp.pack.copy_mla_rows_into_pack"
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


if __name__ == "__main__":
    unittest.main()
