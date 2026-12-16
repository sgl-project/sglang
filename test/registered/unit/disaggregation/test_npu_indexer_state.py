"""NPU Index-K stays replicated beside token-sharded attention KV."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import msgspec
import numpy as np

from sglang.srt.disaggregation.ascend.conn import AscendKVManager
from sglang.srt.disaggregation.base.conn import KVPoll, StateType
from sglang.srt.disaggregation.mooncake.buffers import BufferKeys, MooncakeExport
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.srt.disaggregation.mooncake.peer_info import KVArgsRegisterInfo
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mooncake_utils import (
    attach_mooncake_transport,
    engine_writes,
    peer_layout,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestNpuIndependentIndexerState(CustomTestCase):
    def setUp(self):
        super().setUp()
        for name, flags in (
            ("get_parallel", dict(enable_kv_cache_sharding=False)),
            ("get_memory", dict(enable_unified_memory=False)),
            ("get_spec", dict(speculative_algorithm=None)),
        ):
            self.enterContext(
                patch(
                    f"sglang.srt.disaggregation.mooncake.conn.{name}",
                    return_value=SimpleNamespace(**flags),
                )
            )

    def _manager(self, manager_class, replicated, rank=0, relayout=True):
        mgr = object.__new__(manager_class)
        mgr.kv_args = SimpleNamespace(
            dsa_index_k_replicated_on_decode=replicated,
            state_types=[StateType.DSA],
            state_data_ptrs=[[1_000_000 * (i + 1) for i in range(4)]],
            state_item_lens=[[32768, 32768, 512, 512]],
            state_layer_ids=[[1, 3, 1, 3]],
            state_window_tails=[],
            state_dim_per_tensor=[],
        )
        mgr.enable_custom_mem_pool = False
        mgr.max_transfer_batch_indices = 0
        mgr.is_mla_backend, mgr.is_hybrid_mla_backend = False, True
        mgr.pp_size, mgr.attn_tp_size = 2, 1
        mgr.request_status = {17: KVPoll.Transferring}
        dst_state_ptrs = [
            [100_000_000 * (i + 1) + rank * 1_000_000_000 for i in range(8)]
        ]
        writes = Mock(return_value=0)
        peers = attach_mooncake_transport(
            mgr,
            engine_writes(writes),
            state=mgr.kv_args.state_data_ptrs,
            peer_state=dst_state_ptrs,
            sessions=("decode",),
            layout=peer_layout(
                dst_state_item_lens=[[32768] * 4 + [512] * 4],
                dst_state_layer_ids=[[0, 1, 2, 3] * 2],
            ),
            # Only its presence matters here: it marks a DCP-relayout peer.
            dcp_token_item_lens=[1] if relayout else None,
        )
        # Registration cleared the state strides.
        peer = msgspec.structs.replace(peers["decode"], state_strides_validated=True)
        peers["decode"] = peer
        return mgr, peer, dst_state_ptrs, writes

    def test_indexer_pages_follow_replication_policy(self):
        source_pages = np.array([2, 3, 6, 7, 8], dtype=np.int32)
        destination_pages = np.array([5, 9, 10, 14, 17], dtype=np.int32)
        cases = (
            (MooncakeKVManager, True, True, 0),
            (MooncakeKVManager, True, True, 1),
            (AscendKVManager, True, True, 0),
            (MooncakeKVManager, False, True, 0),
            (MooncakeKVManager, False, False, 0),
        )
        for manager_class, replicated, relayout, rank in cases:
            with self.subTest(
                manager=manager_class.__name__,
                replicated=replicated,
                relayout=relayout,
                rank=rank,
            ):
                mgr, peer, dst_state_ptrs, writes = self._manager(
                    manager_class, replicated, rank, relayout
                )
                req = SimpleNamespace(
                    room=17,
                    mooncake_session_id="decode",
                    dst_state_indices=[destination_pages],
                )
                self.assertEqual(
                    mgr.maybe_send_extra(req, [source_pages], None, peer), 0
                )
                if not replicated and relayout:
                    writes.assert_not_called()
                    continue
                writes.assert_called_once()
                expected = []
                for i, j in enumerate((1, 3, 5, 7)):
                    width = mgr.kv_args.state_item_lens[0][i]
                    src = mgr.kv_args.state_data_ptrs[0][i]
                    dst = dst_state_ptrs[0][j]
                    expected += [
                        (src + int(s) * width, dst + int(d) * width, width)
                        for s, d in zip(source_pages, destination_pages)
                    ]
                self.assertCountEqual(writes.call_args.args[1], expected)
                if replicated:
                    self.assertIsNone(mgr.dsa_index_k_dcp_entries(peer))

    def _import(self, mgr, registration, is_npu):
        with patch(
            "sglang.srt.disaggregation.mooncake.conn.is_npu", return_value=is_npu
        ):
            return mgr._import_peer(registration)

    def test_registration_selects_npu_widths_without_changing_gpu(self):
        for is_npu, layer_ids in ((True, True), (True, False), (False, True)):
            with self.subTest(is_npu=is_npu, layer_ids=layer_ids):
                mgr, _, _, _ = self._manager(MooncakeKVManager, True)
                mgr.kv_args = SimpleNamespace(
                    kv_item_lens=[32, 16, 32, 16],
                    kv_layer_ids=[1, 1, 7, 7] if layer_ids else [],
                    num_draft_entries=2,
                )
                mgr.dcp_size, mgr.dcp_rank = 1, 0
                mgr.prepare_dcp_token_item_lens = Mock(return_value=[8, 4, 8, 4])
                mgr.get_mla_kv_ptrs_with_pp = Mock(
                    return_value=([], [32, 16, 64, 32], 4)
                )
                mgr._init_dcp_pack_buffers_once = Mock()
                dst_kv_ptrs = [0x1000 * (i + 1) for i in range(10)]
                registration = KVArgsRegisterInfo(
                    endpoint="127.0.0.1",
                    dst_port=1,
                    keys=BufferKeys.for_buffers(dst_kv_ptrs, [], []),
                    export=MooncakeExport(session_id="decode", bases=dst_kv_ptrs),
                    layout=peer_layout(
                        dst_dcp_size=2,
                        dst_dcp_rank=0,
                        dst_kv_layer_ids=(
                            [0, 1, 2, 3] * 2 + [7, 7] if layer_ids else []
                        ),
                        dst_kv_item_len=32,
                        dst_kv_item_lens=[32] * 4 + [16] * 4 + [64, 32],
                    ),
                )
                peer = self._import(mgr, registration, is_npu)
                mgr.prepare_dcp_token_item_lens.assert_called_once_with(
                    [32, 16, 64, 32] if is_npu else [32, 32, None, None],
                    2,
                    draft_rows_collapsed=False,
                )
                mgr._init_dcp_pack_buffers_once.assert_called_once_with(
                    2, include_draft=True
                )
                self.assertEqual(peer.dcp_token_item_lens, [8, 4, 8, 4])


if __name__ == "__main__":
    unittest.main()
