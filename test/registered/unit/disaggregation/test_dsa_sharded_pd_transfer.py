"""CPU byte-exact tests of page-sharded and layer-split DSA PD transfer.

Exercise the production owner filter and Mooncake and NIXL descriptor builders with a
memory-copy transport. No GPU, RDMA engine or model weights are required.
"""

import ctypes
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from sglang.srt.disaggregation.base.conn import (
    KVArgs,
    KVPoll,
    KVTransferMetric,
    StateType,
)
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mooncake.conn import (
    MooncakeKVBootstrapServer,
    MooncakeKVManager,
    MooncakeKVReceiver,
    MooncakeKVSender,
)
from sglang.srt.disaggregation.nixl.buffers import BufferKeys
from sglang.srt.disaggregation.nixl.conn import NixlKVManager
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mooncake_utils import (
    attach_mooncake_transport,
    engine_writes,
    peer_layout,
)
from sglang.test.nixl_utils import nixl_peer, nixl_peer_layout
from sglang.test.test_utils import CustomTestCase, enter_scope, find_available_port

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

_ROOM = 7
_INDEX_PAGE_BYTES = 64 * (128 + 4)


def _fragmented_indexer_pages():
    logical_pages = np.array(
        [15, 3, 24, 9, 18, 7, 28, 12, 22, 1, 8, 30, 4],
        dtype=np.int32,
    )
    dst_pages = np.array(
        [29, 5, 16, 8, 1, 27, 3, 20, 7, 15, 10, 31, 0],
        dtype=np.int32,
    )
    rng = np.random.default_rng(92)
    canonical = rng.integers(0, 256, (4, 32, _INDEX_PAGE_BYTES), dtype=np.uint8)
    return logical_pages, dst_pages, canonical


def _manager(rank, size, sources, destinations):
    mgr = MooncakeKVManager.__new__(MooncakeKVManager)
    mgr.attn_cp_rank, mgr.attn_cp_size = rank, size
    mgr.kv_shard_rank, mgr.kv_shard_size = rank, size
    mgr.attn_tp_size = mgr.pp_size = 1
    mgr.is_mla_backend = True
    mgr.is_hybrid_mla_backend = False
    mgr.enable_custom_mem_pool = False
    mgr.max_transfer_batch_indices = 0
    mgr.request_status = {_ROOM: KVPoll.Transferring}
    mgr.kv_args = SimpleNamespace(
        state_types=[StateType.DSA],
        state_data_ptrs=[[x.ctypes.data for x in sources]],
        state_item_lens=[[_INDEX_PAGE_BYTES if len(x) else 0 for x in sources]],
        state_dim_per_tensor=[[]],
        state_layer_ids=[[]],
        prefill_start_layer=0,
    )
    mgr.blocks = []

    def copy_blocks(session, blocks):
        mgr.blocks.extend(blocks)
        for src, dst, length in blocks:
            ctypes.memmove(dst, src, length)
        return 0

    layout = peer_layout(
        state_item_lens=[[_INDEX_PAGE_BYTES if len(x) else 0 for x in destinations]],
        state_dim_per_tensor=[[]],
        state_layer_ids=[[]],
    )
    peers = attach_mooncake_transport(
        mgr,
        engine_writes(copy_blocks),
        state=mgr.kv_args.state_data_ptrs,
        peer_state=[[x.ctypes.data for x in destinations]],
        sessions=("cpu",),
        layout=layout,
    )
    return mgr, peers["cpu"]


def _send_state(mgr, peer, src_pages, dst_pages):
    with patch(
        "sglang.srt.disaggregation.mooncake.conn.get_memory",
        return_value=SimpleNamespace(enable_unified_memory=False),
    ):
        return mgr.maybe_send_extra(
            SimpleNamespace(
                room=_ROOM,
                mooncake_session_id="cpu",
                dst_state_indices=[dst_pages],
            ),
            [src_pages],
            executor=None,
            peer=peer,
        )


class _FragmentedPagesTestMixin:
    def test_fragmented_pages_preserve_every_target_and_draft_byte(self):
        # Three target layers and one draft layer, including packed keys and scales.
        logical, dst_pages, canonical = _fragmented_indexer_pages()
        for size in (4, 8):  # At CP size 8, rank 5 owns no requested pages.
            dst = np.full_like(canonical, 0xA5)
            expected = dst.copy()
            for rank in range(size):
                with self.subTest(cp_size=size, rank=rank):
                    src = np.ascontiguousarray(canonical[:, rank::size])
                    written = self._send_pages(rank, size, src, dst, logical, dst_pages)
                    owned = logical % size == rank
                    expected[:, dst_pages[owned]] = canonical[:, logical[owned]]
                    np.testing.assert_array_equal(dst, expected)
                    self.assertEqual(
                        written, owned.sum() * len(src) * _INDEX_PAGE_BYTES
                    )


class TestDSAShardedPDTransfer(_FragmentedPagesTestMixin, CustomTestCase):
    def setUp(self):
        super().setUp()
        override = patch(
            "sglang.srt.disaggregation.mooncake.conn.get_parallel",
            return_value=SimpleNamespace(enable_kv_cache_sharding=True),
        )
        override.start()
        self.addCleanup(override.stop)

    def _send_pages(self, rank, size, src, dst, logical, dst_pages):
        mgr, peer = _manager(rank, size, src, dst)
        with patch(
            "sglang.srt.disaggregation.common.conn.get_parallel",
            return_value=SimpleNamespace(
                enable_dsa_cache_layer_split=False,
                enable_cp_tp_group_sharing=False,
            ),
        ):
            self.assertEqual(
                mgr._get_dsa_cache_transfer_skip_flags(peer.layout), (False, False)
            )
        self.assertEqual(_send_state(mgr, peer, logical, dst_pages), 0)
        return sum(length for _, _, length in mgr.blocks)

    def test_mismatch_is_rejected_before_any_write(self):
        src = [np.zeros((8, _INDEX_PAGE_BYTES), dtype=np.uint8)]
        dst = [np.full((32, _INDEX_PAGE_BYTES), 0xA5, dtype=np.uint8)]
        for src_pages, dst_pages in (([4, 8], [0]), ([4], [0, 1]), ([], [0])):
            with self.subTest(src=src_pages, dst=dst_pages):
                mgr, peer = _manager(0, 4, src, dst)
                with self.assertRaisesRegex(RuntimeError, "state page count mismatch"):
                    _send_state(mgr, peer, src_pages, dst_pages)
                self.assertEqual(mgr.blocks, [])
                self.assertTrue(np.all(dst[0] == 0xA5))

    def test_chunked_kv_delta_does_not_filter_away_full_prefix_indexer_state(self):
        # Decode cached two prefix pages. Latent transfer contains only the
        # suffix; DSA state still addresses the full sequence. Rank 3 owns one
        # prefix indexer page but no suffix KV page. Its empty final KV chunk
        # must retain that state, with independently filtered state metrics.
        src = [np.full((8, _INDEX_PAGE_BYTES), 0x19, dtype=np.uint8)]
        dst = [np.full((32, _INDEX_PAGE_BYTES), 0xA5, dtype=np.uint8)]
        mgr, peer = _manager(3, 4, src, dst)
        mgr.add_transfer_request = Mock()
        sender = MooncakeKVSender.__new__(MooncakeKVSender)
        sender.kv_mgr = mgr
        sender.bootstrap_room = _ROOM
        sender.aux_index = 0
        sender.curr_idx = 0
        sender.num_kv_indices = 3
        sender.trace_ctx = Mock()
        sender.conclude_state = None
        sender._transfer_start_time = None
        sender._next_send_wait_event = None
        sender._transfer_metric = KVTransferMetric()
        sender._transfer_num_kv_indices = 0
        sender._transfer_state_bytes = 0
        full_pages = np.array([3, 6, 4, 9, 12], dtype=np.int32)
        with patch(
            "sglang.srt.disaggregation.common.conn.get_parallel",
            return_value=SimpleNamespace(
                enable_dsa_cache_layer_split=False, enable_cp_tp_group_sharing=False
            ),
        ):
            sender.send(full_pages[2:4])
            sender.send(full_pages[4:], [full_pages])
        calls = mgr.add_transfer_request.call_args_list
        # The prerequisite skips empty non-final chunks but keeps the final
        # notification and the independently owner-filtered indexer state.
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0].args[3])
        self.assertEqual(len(calls[0].args[1]), 0)
        self.assertEqual(sender._transfer_num_kv_indices, 0)
        self.assertEqual(sender._transfer_state_bytes, _INDEX_PAGE_BYTES)
        np.testing.assert_array_equal(calls[0].kwargs["state_indices"][0], full_pages)
        self.assertEqual(_send_state(mgr, peer, full_pages, [7, 2, 4, 8, 11]), 0)
        expected = np.full_like(dst[0], 0xA5)
        expected[7] = src[0][0]  # logical page 3 on rank 3 is local page 0
        np.testing.assert_array_equal(dst[0], expected)


class TestDSALayerSplitPDTransfer(CustomTestCase):
    """Each prefill CP rank owns the latent KV and index-K of its own layers, so
    a decode rank needs both from every CP rank."""

    KV_BYTES, INDEX_BYTES, PAGES, LAYERS = 64, 33, 8, 4

    def _rank(self, mode, engine_rank, first_layer, kv, index, *, attn_tp, attn_cp):
        aux = np.zeros((1, 8), np.uint8)
        # Runs after teardown(): the transfer threads hold raw pointers to these.
        self.addCleanup(lambda: (kv, index, aux))
        args = KVArgs()
        args.engine_rank = engine_rank
        args.kv_data_ptrs = [x.ctypes.data for x in kv]
        args.kv_data_lens = [x.nbytes for x in kv]
        args.kv_item_lens = [self.KV_BYTES] * len(kv)
        args.kv_layer_ids = []
        args.num_draft_entries = 0
        args.kv_cache_dtype_str = "fp8_e4m3"
        args.aux_data_ptrs = [aux.ctypes.data]
        args.aux_data_lens = args.aux_item_lens = [aux.nbytes]
        args.state_types = [StateType.DSA]
        args.state_sub_pools = args.state_wire_keys = args.state_window_tails = [None]
        args.state_data_ptrs = [[x.ctypes.data for x in index]]
        args.state_data_lens = [[x.nbytes for x in index]]
        args.state_item_lens = [[self.INDEX_BYTES] * len(index)]
        args.state_layer_ids = args.state_dim_per_tensor = [[]]
        args.state_slice_outer_counts = args.state_conv_shard_groups = [[]]
        args.is_hybrid_mla_backend = False
        args.swa_kv_cache_layout = None
        args.gpu_id = args.pp_rank = args.system_dp_rank = 0
        args.kv_head_num = args.total_kv_head_num = 1
        args.page_size = 1
        args.prefill_start_layer = args.prefill_swa_start_layer = first_layer
        args.prefill_end_layer = first_layer + len(kv)
        (tp_size, tp_rank), (cp_size, cp_rank) = attn_tp, attn_cp
        with get_parallel().override(
            tp_size=tp_size * cp_size,
            tp_rank=cp_rank * tp_size + tp_rank,
            moe_tp_size=tp_size * cp_size,
            attn_tp_size=tp_size,
            attn_tp_rank=tp_rank,
            attn_cp_size=cp_size,
            attn_cp_rank=cp_rank,
        ):
            # Role switching polls the control socket, so teardown() can stop it.
            server_args = SimpleNamespace(enable_pd_role_switch=True)
            manager = MooncakeKVManager(args, mode, server_args, is_mla_backend=True)
        self.addCleanup(manager.teardown)
        return manager

    def _wait(self, peers, status):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if all(peer.poll() == status for peer in peers):
                return
            time.sleep(0.01)
        self.assertEqual([peer.poll() for peer in peers], [status] * len(peers))

    def _transfer(self, *, cp_size, prefill_tp, decode_tp):
        def copy_blocks(session, blocks):
            for src, dst, length in blocks:
                ctypes.memmove(dst, src, length)
            return 0

        def make_engine():
            engine = engine_writes(copy_blocks)
            engine.get_session_id = lambda: f"cpu:{id(engine)}"
            engine.batch_deregister = lambda ptrs: 0
            return engine

        port = find_available_port(20000)
        addr = f"127.0.0.1:{port}"
        enter_scope(
            self,
            get_context().override_server_args(
                host="127.0.0.1",
                disaggregation_bootstrap_port=port,
                disaggregation_transfer_backend="mooncake",
            ),
        )
        enter_scope(
            self,
            get_parallel().override(
                attn_dp_size=1,
                attn_dp_rank=0,
                attn_dcp_size=1,
                attn_dcp_rank=0,
                pp_group=None,
                enable_dsa_cache_layer_split=True,
            ),
        )
        enter_scope(
            self,
            patch(
                "sglang.srt.disaggregation.mooncake.conn.get_mooncake_transfer_engine",
                side_effect=make_engine,
            ),
        )
        server = MooncakeKVBootstrapServer("127.0.0.1", port)
        self.addCleanup(server.close)

        rng = np.random.default_rng(92)
        shape = (self.LAYERS, self.PAGES)
        kv = rng.integers(1, 256, (*shape, self.KV_BYTES), dtype=np.uint8)
        index = rng.integers(1, 256, (*shape, self.INDEX_BYTES), dtype=np.uint8)
        per_rank = self.LAYERS // cp_size
        prefills = [
            self._rank(
                DisaggregationMode.PREFILL,
                cp * prefill_tp + tp,
                cp * per_rank,
                kv[cp * per_rank : (cp + 1) * per_rank],
                index[cp * per_rank : (cp + 1) * per_rank],
                attn_tp=(prefill_tp, tp),
                attn_cp=(cp_size, cp),
            )
            for cp in range(cp_size)
            for tp in range(prefill_tp)
        ]
        received = [(np.zeros_like(kv), np.zeros_like(index)) for _ in range(decode_tp)]
        decodes = [
            self._rank(
                DisaggregationMode.DECODE,
                tp,
                0,
                *received[tp],
                attn_tp=(decode_tp, tp),
                attn_cp=(1, 0),
            )
            for tp in range(decode_tp)
        ]

        src, dst = np.array([5, 6, 2], np.int32), np.array([1, 4, 3], np.int32)
        senders = [MooncakeKVSender(mgr, addr, _ROOM) for mgr in prefills]
        receivers = []
        for mgr in decodes:
            self.assertTrue(mgr.try_ensure_parallel_info(addr))
            receivers.append(MooncakeKVReceiver(mgr, addr, _ROOM))
            receivers[-1].init(0)
            receivers[-1].send_metadata(dst, 0, [dst])
        self._wait(senders, KVPoll.WaitingForInput)
        for sender in senders:
            sender.init(len(src), 0)
            sender.send(src, [src])
        self._wait(senders + receivers, KVPoll.Success)
        for dst_kv, dst_index in received:
            np.testing.assert_array_equal(dst_kv[:, dst], kv[:, src])
            np.testing.assert_array_equal(dst_index[:, dst], index[:, src])

    def test_wider_decode_receives_every_layer(self):
        self._transfer(cp_size=4, prefill_tp=1, decode_tp=4)

    def test_equal_attention_tp_receives_every_layer(self):
        # Each prefill rank hears from one decode rank, not from the whole TP group.
        self._transfer(cp_size=2, prefill_tp=2, decode_tp=2)


class TestDSANIXLShardedPDTransfer(_FragmentedPagesTestMixin, CustomTestCase):
    def _send_pages(self, rank, size, src, dst, logical, dst_pages):
        mgr = NixlKVManager.__new__(NixlKVManager)
        mgr.kv_shard_rank, mgr.kv_shard_size = rank, size
        mgr.is_mla_backend = True
        mgr._prepared_state_plans = {}
        mgr.kv_args = SimpleNamespace(
            gpu_id=0,
            kv_data_ptrs=[],
            state_types=[StateType.DSA],
            state_layer_ids=[[]],
            state_data_ptrs=[[x.ctypes.data for x in src]],
            state_item_lens=[[_INDEX_PAGE_BYTES] * len(src)],
        )
        mgr._local_keys = BufferKeys.for_buffers([], [], [list(range(len(src)))])
        peer = nixl_peer(
            None,
            "decode",
            state=[[x.ctypes.data for x in dst]],
            layout=nixl_peer_layout(
                state_item_lens=[[_INDEX_PAGE_BYTES] * len(dst)],
                state_dim_per_tensor=[[]],
                state_layer_ids=[[]],
            ),
        )
        mgr._peers = {"decode": peer}
        src_by_key = dict(zip(mgr._local_keys.state[0], src))
        dst_by_key = dict(zip(peer.keys.state[0], dst))
        byte_count = 0

        # Apply exactly the byte ranges submitted to the transport.
        def transfer_copies(got_peer, copies):
            nonlocal byte_count
            self.assertIs(got_peer, peer)
            for copy in copies:
                s_buf = src_by_key[copy.src].reshape(-1)
                d_buf = dst_by_key[copy.dst].reshape(-1)
                for s, d, n in copy.ranges.tolist():
                    self.assertTrue(0 <= s <= s_buf.size - n)
                    self.assertTrue(0 <= d <= d_buf.size - n)
                    d_buf[d : d + n] = s_buf[s : s + n]
                    byte_count += n
            return [SimpleNamespace(xfer=object(), result=None, error=None)]

        mgr._transfer_copies = transfer_copies
        handles = list(mgr.maybe_send_extra(peer, [logical], [dst_pages]))
        self.assertEqual(len(handles), int(np.any(logical % size == rank)))
        return byte_count


if __name__ == "__main__":
    unittest.main()
