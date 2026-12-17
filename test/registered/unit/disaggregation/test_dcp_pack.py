import asyncio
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
from sglang.srt.disaggregation.utils import (
    TransferBackend,
    filter_kv_indices_for_cp_rank,
    filter_kv_indices_for_shard_rank,
)
from sglang.srt.disaggregation.warmup import warmup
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


if __name__ == "__main__":
    unittest.main()
