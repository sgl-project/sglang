import threading
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.common.conn import CommonKVManager, PrefillServerInfo
from sglang.srt.disaggregation.common.utils import build_dcp_token_transfer_plan
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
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
        mgr.dcp_size = 1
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


class TestDcpDualPeerRelayout(CustomTestCase):
    def test_plan_from_a_dcp_prefill_matches_the_global_relayout(self):
        """Each decode rank of DCP n gets every token it owns from its prefill
        DCP-s peer exactly once, at its own local slot."""
        page_size, src_dcp, dst_dcp = 2, 2, 4
        prefix = page_size * dst_dcp  # global tokens decode already holds
        num_tokens = 21  # transferred; the last local page is partial
        src_pages = {0: [5, 2, 11, 4, 9, 7], 1: [3, 8, 1, 6, 10, 0]}
        dst_pages = {0: [4, 1, 7], 1: [2, 6, 0], 2: [5, 3, 8], 3: [9, 1, 2]}
        local_pages_per_chunk = 3
        chunk_tokens = local_pages_per_chunk * page_size * src_dcp

        for dst_rank in range(dst_dcp):
            src_rank = dst_rank % src_dcp
            expected = set()
            for t in range(prefix, prefix + num_tokens):
                if t % dst_dcp != dst_rank:
                    continue
                local = (t - prefix) // src_dcp
                slot = (t - prefix) // dst_dcp
                expected.add(
                    (
                        src_pages[src_rank][local // page_size] * page_size
                        + local % page_size,
                        dst_pages[dst_rank][slot // page_size] * page_size
                        + slot % page_size,
                    )
                )

            pairs = []
            for chunk_start in range(0, num_tokens, chunk_tokens):
                page_offset = chunk_start // (page_size * src_dcp)
                plan = _plan(
                    src=src_pages[src_rank][
                        page_offset : page_offset + local_pages_per_chunk
                    ],
                    dst=dst_pages[dst_rank],
                    page_size=page_size,
                    dcp_size=dst_dcp,
                    dcp_rank=dst_rank,
                    src_page_offset=page_offset,
                    decode_prefix_len=prefix,
                    num_kv_tokens=min(chunk_tokens, num_tokens - chunk_start),
                    draft_rows_collapsed=True,
                    src_dcp_size=src_dcp,
                    src_dcp_rank=src_rank,
                )
                pairs += zip(
                    plan.target_src_token_indices.tolist(),
                    plan.target_dst_token_indices.tolist(),
                )
            self.assertEqual(len(pairs), len(expected), dst_rank)
            self.assertEqual(set(pairs), expected, dst_rank)

    def test_tp8_dcp8_prefill_pairs_with_tp16_dcp16_decode(self):
        """Every decode rank gets its KV and its state from exactly one prefill
        rank each, and each prefill rank waits for the decode ranks that do
        register with it; a wrong count leaves the request bootstrapping."""
        src_tp, dst_tp = 8, 16
        registered = {p: [] for p in range(src_tp)}
        claimed = {p: set() for p in range(src_tp)}
        for dst_rank in range(dst_tp):
            decode = object.__new__(CommonKVManager)
            decode.supports_dcp_dual_peer = True
            decode.attn_tp_size = decode.dcp_size = dst_tp
            decode.dcp_rank = dst_rank
            decode.attn_cp_size, decode.attn_cp_rank = 1, 0
            decode.pp_size, decode.pp_rank = 1, 0
            decode.kv_args = SimpleNamespace(engine_rank=dst_rank)
            info = PrefillServerInfo(
                attn_tp_size=src_tp,
                attn_cp_size=1,
                dp_size=1,
                pp_size=1,
                page_size=64,
                kv_cache_dtype="fp8_e4m3",
                follow_bootstrap_room=True,
                attn_dcp_size=src_tp,
            )
            decode._resolve_rank_mapping(info)

            self.assertEqual(
                info.required_prefill_response_num, len(info.target_tp_ranks)
            )
            kv_from, state_from = [], []
            for peer in info.target_tp_ranks:
                registered[peer].append(dst_rank)
                claimed[peer].add(info.required_dst_info_nums[peer])
                prefill = object.__new__(CommonKVManager)
                prefill.attn_tp_size = prefill.dcp_size = src_tp
                prefill.kv_args = SimpleNamespace(engine_rank=peer)
                sends_kv, sends_state = prefill._dcp_dual_peer_roles(
                    dst_attn_tp_size=dst_tp,
                    dst_dcp_size=dst_tp,
                    dst_tp_rank=dst_rank,
                    dst_dcp_rank=dst_rank,
                )
                self.assertTrue(sends_kv or sends_state, (peer, dst_rank))
                if sends_kv:
                    kv_from.append(peer)
                if sends_state:
                    state_from.append(peer)
            self.assertEqual(kv_from, [dst_rank % src_tp])
            self.assertEqual(state_from, [dst_rank // (dst_tp // src_tp)])

        for peer in range(src_tp):
            self.assertEqual(claimed[peer], {len(registered[peer])}, peer)

    def test_prefill_rejects_a_decode_that_skips_its_kv_peer(self):
        """A TP16/DCP16 decode that registers only with its state peer (it
        predates the relayout, or its bootstrap server dropped the prefill's
        DCP size) fails its requests instead of decoding without its KV."""
        prefill = object.__new__(MooncakeKVManager)
        prefill.attn_tp_size = prefill.dcp_size = 8
        prefill.kv_args = SimpleNamespace(engine_rank=1, num_draft_entries=0)
        prefill.session_lock = threading.Lock()
        prefill.state_layout_rejections = {}
        # Decode rank 2 takes its state, not its KV, from prefill rank 1.
        info = SimpleNamespace(
            dst_attn_tp_size=16,
            dst_dcp_size=16,
            dst_tp_rank=2,
            dst_dcp_rank=2,
            dst_draft_rows_dcp_collapsed=True,
        )
        prefill._assign_dcp_dual_peer_roles(info)
        self.assertEqual((info.dcp_sends_kv, info.dcp_sends_state), (False, True))
        prefill.decode_kv_args_table = {"paired": info, "unpaired": info}

        prefill._reject_decode_without_dcp_dual_peer("paired", 4)
        # A TP16 decode without the relayout pairs two ranks with each TP8 one.
        prefill._reject_decode_without_dcp_dual_peer("unpaired", 2)

        self.assertEqual(list(prefill.state_layout_rejections), ["unpaired"])


if __name__ == "__main__":
    unittest.main()
