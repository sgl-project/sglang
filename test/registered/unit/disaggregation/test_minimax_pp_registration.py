"""Registration checks for a MiniMax PP4 x TP1 prefill feeding a TP4 decode:
NVFP4 page rows, their index rows and an FP8 draft ring."""

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.mooncake import conn
from sglang.srt.disaggregation.mooncake.peer_info import KVArgsRegisterInfo
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import published_topology

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _pair(stage=3, rank=0):
    # Nonuniform PP partition, one row per target layer. The ring and floor
    # have physical buffers only on the last stage, never in the target list.
    start, end = (0, 17, 33, 49, 60)[stage : stage + 2]
    layers = list(range(start, end))
    count = len(layers)
    owns = stage == 3
    manager = conn.MooncakeKVManager.__new__(conn.MooncakeKVManager)
    manager.pp_rank = stage
    manager.pp_size = 4
    manager.attn_tp_size = manager.attn_cp_size = manager.dcp_size = 1
    manager.attn_tp_rank = manager.attn_cp_rank = 0
    manager._gathers_tp_up_state = True
    manager._index_rows_follow_kv = True
    manager.kv_shard_state_peer_only = False
    manager.is_mla_backend = manager.is_hybrid_mla_backend = False
    manager.draft_kv_tensors = None
    manager.kv_args = SimpleNamespace(
        engine_rank=0,
        main_kv_page_row=True,
        page_size=128,
        main_kv_head_dim=128,
        total_kv_head_num=4,
        kv_data_ptrs=[100 + i for i in layers],
        kv_layer_ids=layers,
        kv_item_lens=[73728] * count,
        prefill_start_layer=start,
        prefill_end_layer=end,
        hidden_kv_layers=60,
        num_draft_entries=0,
        draft_kv_head_num=0,
        draft_kv_ring_paged=owns,
        draft_kv_ring_head_num=4 if owns else 0,
        draft_kv_ring_whole_heads=False,
        state_types=[
            StateType.MINIMAX_INDEX_K,
            StateType.DRAFT_RING,
            StateType.REQUEST_ROW,
        ],
        state_data_ptrs=[
            [200 + i for i in layers],
            list(range(300, 310)) if owns else [],
            [400] if owns else [],
        ],
        state_item_lens=[
            [9216] * count,
            [512] * 10 if owns else [],
            [4] if owns else [],
        ],
        state_layer_ids=[layers, [], []],
    )
    peer = KVArgsRegisterInfo(
        endpoint="localhost",
        dst_port=12345,
        mooncake_session_id="decode",
        dst_tp_rank=rank,
        dst_attn_tp_size=4,
        dst_kv_ptrs=list(range(500, 560)),
        dst_kv_item_len=18432,
        dst_kv_item_lens=[18432] * 60,
        dst_kv_layer_ids=list(range(60)),
        dst_aux_ptrs=[],
        dst_state_data_ptrs=[list(range(600, 660)), list(range(700, 710)), [800]],
        dst_state_item_lens=[[9216] * 60, [128] * 10, [4]],
        dst_state_layer_ids=[list(range(60)), [], []],
        dst_state_dim_per_tensor=[[], [], []],
    )
    return manager, peer


class TestMiniMaxPPRegistration(unittest.TestCase):
    def setUp(self):
        spec = patch.object(
            conn,
            "get_spec",
            return_value=SimpleNamespace(speculative_algorithm="DSPARK"),
        )
        spec.start()
        self.addCleanup(spec.stop)
        self.enterContext(published_topology(pp_size=4))

    def test_stage_local_rows_cover_decode_once_per_rank(self):
        for rank in range(4):
            covered = []
            for stage in range(4):
                manager, peer = _pair(stage, rank)
                self.assertIsNone(manager._kv_layout_mismatch(peer))
                self.assertEqual(
                    manager._validate_peer_state_layout(peer), (True, None)
                )
                covered.extend(manager.kv_args.kv_layer_ids)
            self.assertEqual(covered, list(range(60)))

    def test_matching_decode_pp_may_own_only_its_local_stage(self):
        for stage in range(4):
            manager, peer = _pair(stage)
            layers = manager.kv_args.kv_layer_ids
            peer.dst_kv_layer_ids = layers
            peer.dst_state_layer_ids[0] = layers
            peer.dst_kv_ptrs = [peer.dst_kv_ptrs[i] for i in layers]
            peer.dst_kv_item_lens = [18432] * len(layers)
            peer.dst_state_data_ptrs[0] = [600 + i for i in layers]
            peer.dst_state_item_lens[0] = [9216] * len(layers)
            if stage < 3:
                peer.dst_state_data_ptrs[1:] = [[], []]
                peer.dst_state_item_lens[1:] = [[], []]
            self.assertIsNone(manager._kv_layout_mismatch(peer))
            self.assertIsNone(manager._validate_peer_state_layout(peer)[1])

    def test_registration_rejects_bad_target_before_rail_binding(self):
        manager, peer = _pair()
        manager.check_peer_aux_buffer_count = Mock()
        manager.session_lock = threading.Lock()
        manager._unblacklist_session = Mock()
        manager._import_peer = Mock()
        manager.state_layout_rejections = {}
        manager.state_strides_validated = set()
        manager.decode_kv_args_table = {}
        manager._peers = {}
        manager.engine = Mock(spec=conn.MatchedRailTransferEngine)
        peer.dst_kv_item_lens[-1] *= 2
        mismatch = manager._publish_peer_registration("decode", peer)
        self.assertIn("page row width", mismatch)
        self.assertEqual(manager.state_layout_rejections["decode"], mismatch)
        manager.engine.bind_peer.assert_not_called()
        peer.dst_kv_item_lens[-1] = 18432
        self.assertIsNone(manager._publish_peer_registration("decode", peer))
        self.assertEqual(manager.state_layout_rejections, {})
        manager.engine.bind_peer.assert_called_once_with("decode", 0, 4)

    def test_full_decode_and_stage_metadata_are_required(self):
        for mutate in (
            lambda m, p: p.dst_kv_layer_ids.pop(),
            lambda m, p: p.dst_kv_layer_ids.__setitem__(0, 1),
            lambda m, p: p.dst_kv_ptrs.__setitem__(-1, 0),
            lambda m, p: p.dst_kv_item_lens.clear(),
            lambda m, p: m.kv_args.kv_layer_ids.__setitem__(0, 48),
            lambda m, p: m.kv_args.kv_item_lens.pop(),
        ):
            manager, peer = _pair()
            mutate(manager, peer)
            self.assertIsNotNone(manager._kv_layout_mismatch(peer))

    def test_bad_index_ring_or_floor_metadata(self):
        for component, entries, width in (
            (0, slice(49, 50), 0),
            (0, slice(59, 60), 9215),
            (1, slice(None), 256),  # BF16 draft decode against FP8 prefill
            (2, slice(None), 8),
        ):
            with self.subTest(component=component, width=width):
                manager, peer = _pair()
                lens = peer.dst_state_item_lens[component]
                lens[entries] = [width] * len(lens[entries])
                self.assertIsNotNone(manager._validate_peer_state_layout(peer)[1])
        manager, peer = _pair()
        manager.kv_args.state_item_lens[0][0] = 0
        self.assertIsNotNone(manager._validate_peer_state_layout(peer)[1])

    def test_packed_appended_draft_never_rounds_a_partial_head_down(self):
        manager, peer = _pair()
        args = manager.kv_args
        manager._index_rows_follow_kv = False
        args.draft_kv_head_num = 4
        args.num_draft_entries = 1
        args.kv_item_lens.append(4 * 128 * 128)
        args.kv_layer_ids.append(60)
        args.kv_data_ptrs.append(999)
        peer.dst_kv_item_lens.append(128 * 128)
        peer.dst_kv_layer_ids.append(60)
        peer.dst_kv_ptrs.append(1000)
        manager.draft_kv_tensors = [object()]
        self.assertIsNone(manager._kv_layout_mismatch(peer))
        args.kv_item_lens[-1] += 1
        self.assertIn("draft entry", manager._kv_layout_mismatch(peer))

    def test_index_matches_whole_suffix_and_main_matches_each_chunk(self):
        manager, _ = _pair(stage=1)
        chunk = SimpleNamespace(prefill_kv_indices=[1], is_last_chunk=False)
        req = SimpleNamespace(dst_kv_indices=[4, 5, 6], dst_state_indices=[[4, 5, 6]])
        check = manager._page_count_mismatch
        self.assertIsNone(check(chunk, req, [4]))
        self.assertIsNotNone(check(chunk, req, []))
        chunk.is_last_chunk = True
        chunk.state_indices = [[9, 10, 11]]
        self.assertIsNone(check(chunk, req, [6]))
        for pages in (None, [], [None], [[9, 10]], [[9, 10, 11, 12]]):
            chunk.state_indices = pages
            self.assertIsNotNone(check(chunk, req, [6]))
        chunk.prefill_kv_indices = []
        chunk.state_indices = [[]]
        req.dst_state_indices = [[]]
        self.assertIsNotNone(check(chunk, req, []))
        req.dst_kv_indices = []
        self.assertIsNone(check(chunk, req, []))


if __name__ == "__main__":
    unittest.main()
