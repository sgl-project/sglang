"""GLM Mooncake rejects incompatible speculative envelopes before RDMA."""

import copy
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.mooncake import mtp
from sglang.srt.disaggregation.mooncake.conn import (
    KVArgsRegisterInfo,
    MooncakeKVManager,
)
from sglang.srt.disaggregation.utils import setup_state_kv_args
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, HybridLinearKVPool
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def local_args():
    return SimpleNamespace(
        state_types=[StateType.MAMBA, StateType.DSA],
        state_data_ptrs=[[1000], [2000, 3000]],
        state_data_lens=[[1280], [2560, 2560]],
        state_item_lens=[[128], [256, 256]],
        state_dim_per_tensor=[[1], []],
        state_slice_outer_counts=[[1], []],
        state_layer_ids=[[3], [4, 48]],
        aux_data_ptrs=[4000, 5000],
        aux_item_lens=[8, 32],
        kv_data_ptrs=[6000, 7000],
        kv_layer_ids=[4, 48],
        kv_item_lens=[256, 256],
    )


class TestGLMMooncakeMTP(CustomTestCase):
    def setUp(self):
        from sglang.srt.runtime_context import get_context

        self.enterContext(
            get_context().override_server_args(enable_unified_memory=False)
        )
        self.local = local_args()
        self.spec = SimpleNamespace(
            speculative_algorithm="EAGLE",
            speculative_num_steps=5,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=6,
        )
        self.spec_patch = patch(
            "sglang.srt.runtime_context.get_spec", return_value=self.spec
        )
        self.spec_patch.start()
        self.addCleanup(self.spec_patch.stop)
        self.peer = SimpleNamespace(
            dst_mtp_metadata=mtp.build_metadata(self.local),
            requires_dcp_relayout=False,
            dst_aux_ptrs=[14000, 15000],
            dst_attn_tp_size=8,
            dst_kv_layer_ids=[4, 48],
            dst_kv_ptrs=[16000, 17000],
            mooncake_session_id="test",
            dst_kv_item_lens=[256, 256],
            dst_state_data_ptrs=[[11000], [12000, 13000]],
            dst_state_item_lens=[[128], [256, 256]],
            dst_state_dim_per_tensor=[[1], []],
            dst_state_layer_ids=[[3], [4, 48]],
        )

    def test_matching_native_mtp_and_alias(self):
        mtp.validate_peer_metadata(self.local, self.peer, 8)
        self.spec.speculative_algorithm = "NEXTN"
        mtp.validate_peer_metadata(self.local, self.peer, 8)

    def test_rejects_incompatible_peer(self):
        cases = [
            ("version", 2),
            ("algorithm", "NONE"),
            ("spec", [3, 1, 4]),
            ("aux_item_lens", [8, 64]),
            ("state_types", ["mamba"]),
            ("state_data_lens", []),
            ("schema", {"version": 99}),
        ]
        for key, value in cases:
            with self.subTest(key=key):
                peer = copy.deepcopy(self.peer)
                peer.dst_mtp_metadata[key] = value
                with self.assertRaises(ValueError):
                    mtp.validate_peer_metadata(self.local, peer, 8)

    def test_target_only_sender_cannot_seed_eagle(self):
        self.spec.speculative_algorithm = None
        with self.assertRaisesRegex(
            ValueError, "requires --disaggregation-native-mtp-bootstrap on both peers"
        ):
            mtp.validate_peer_metadata(self.local, self.peer, 8)

    def test_rejects_missing_metadata_or_draft_layer(self):
        for update in (
            dict(dst_mtp_metadata=None),
            dict(dst_kv_layer_ids=[4]),
            dict(dst_state_layer_ids=[[3], [4]]),
            dict(dst_state_dim_per_tensor=[[2], []]),
            dict(dst_attn_tp_size=4),
        ):
            with self.subTest(update=update):
                peer = copy.deepcopy(self.peer)
                peer.__dict__.update(update)
                with self.assertRaises(ValueError):
                    mtp.validate_peer_metadata(self.local, peer, 8)

    def test_bad_registration_is_rejected_before_data_transfer(self):
        manager = MooncakeKVManager.__new__(MooncakeKVManager)
        manager.exchange_aux_item_lens = True
        manager.customized_info_enabled = False
        manager.is_mla_backend = True
        manager.enable_kv_packing = False
        manager.kv_shard_state_peer_only = False
        manager.kv_args, manager.state_tp_size = self.local, 8
        manager.session_lock = threading.Lock()
        manager.state_layout_rejections = {}
        manager.state_strides_validated = set()
        manager.decode_kv_args_table = {}
        manager._unblacklist_session = MagicMock()
        manager.check_peer_aux_buffer_count = MagicMock()
        manager._transfer_data = MagicMock()
        self.peer.dst_mtp_metadata["algorithm"] = "NONE"
        error = manager._publish_peer_registration("bad-peer", self.peer)
        self.assertIn("same speculative algorithm", error)
        self.assertEqual(manager.state_layout_rejections["bad-peer"], error)
        self.assertNotIn("bad-peer", manager.state_strides_validated)
        self.assertIs(manager.decode_kv_args_table["bad-peer"], self.peer)
        manager._transfer_data.assert_not_called()

    def test_plain_non_glm_peer_is_unchanged(self):
        local = SimpleNamespace(state_types=[])
        mtp.validate_peer_metadata(local, SimpleNamespace(dst_mtp_metadata=None), 8)

    def _registration_message(self, local):
        manager = MooncakeKVManager.__new__(MooncakeKVManager)
        manager.exchange_aux_item_lens = True
        manager.customized_info_enabled = False
        manager.is_mla_backend = True
        manager.enable_kv_packing = False
        manager.kv_shard_state_peer_only = False
        manager.kv_args = local
        manager.kv_args.draft_rows_dcp_collapsed = False
        manager.kv_args.glm_mtp_schema = getattr(
            manager.kv_args, "glm_mtp_schema", None
        )
        local.draft_rows_dcp_collapsed = False
        local.glm_mtp_schema = getattr(local, "glm_mtp_schema", None)
        manager.kv_args.engine_rank = 2
        manager.get_session_id = lambda: "test-session"
        manager.local_ip = "127.0.0.1"
        manager.rank_port = 9000
        manager.attn_tp_size = 8
        manager.dcp_size = 1
        manager.dcp_rank = 0
        manager.enable_staging = False
        return manager.build_receiver_registration_message()

    def test_registration_roundtrip_and_legacy_packet(self):
        message = self._registration_message(self.local)
        peer = KVArgsRegisterInfo.from_zmq(message)
        self.assertEqual(peer.dst_mtp_metadata, mtp.build_metadata(self.local))
        mtp.validate_peer_metadata(self.local, peer, 8)
        legacy = KVArgsRegisterInfo.from_zmq(message[:20])
        self.assertIsNone(legacy.dst_mtp_metadata)
        with self.assertRaises(ValueError):
            mtp.validate_peer_metadata(self.local, legacy, 8)

    def test_pool_state_registration_roundtrip(self):
        """Real state assembly must survive Mooncake's GLM peer validation.

        DSA and KPool tail buffers previously carried no layer IDs even though
        the receiver contract required one per entry. Handwritten registration
        fixtures hid this failure for matching native-MTP images.
        """
        for target_compressed, draft_compressed in (
            (False, False),
            (True, True),
            (False, True),
            (True, False),
        ):
            with self.subTest(
                target_compressed=target_compressed,
                draft_compressed=draft_compressed,
            ):
                target = object.__new__(HybridLinearKVPool)
                target.use_dsa = target.use_mla = True
                target.full_attention_layer_id_mapping = {4: 0, 9: 1}
                target.full_kv_pool = object.__new__(DSATokenToKVPool)
                target.full_kv_pool.start_layer = 0
                target.full_kv_pool.index_kpool = 4
                target.get_state_buf_infos = lambda: ([1000], [1280], [128])
                target.get_state_dim_per_tensor = lambda: [1]
                target.get_state_conv_shard_groups = lambda: [None]
                target.get_state_slice_outer_counts = lambda: [1]
                target.get_state_layer_ids = lambda: [3]
                # Shared-index layers retain their zero-size positional entry.
                target.full_kv_pool.get_state_buf_infos = lambda: (
                    [2000, 0],
                    [2560, 0],
                    [256, 0],
                )
                target.full_kv_pool.get_compress_tail_buf_infos = lambda: (
                    ([3000, 0, 4000, 0], [640, 0, 320, 0], [64, 0, 32, 0])
                    if target_compressed
                    else ([], [], [])
                )
                draft = object.__new__(DSATokenToKVPool)
                draft.start_layer = 0
                draft.index_kpool = 4
                draft.layer_num = 2
                draft.end_layer = 2
                draft.get_state_buf_infos = lambda: (
                    [5000, 6000],
                    [2560, 2560],
                    [256, 256],
                )
                draft.get_compress_tail_buf_infos = lambda: (
                    ([7000, 8000, 9000, 10000], [640, 640, 320, 320], [64, 64, 32, 32])
                    if draft_compressed
                    else ([], [], [])
                )
                local = local_args()
                local.kv_data_ptrs = [11000, 12000, 13000, 14000]
                local.kv_layer_ids = [4, 9, 48, 49]
                local.kv_item_lens = [256] * 4
                storage = StaticKVStorage(
                    None,
                    SimpleNamespace(state=None, get_kvcache=lambda: target),
                    draft_token_to_kv_pool=draft,
                    num_hidden_layers=48,
                )
                setup_state_kv_args(local, storage, draft, total_kv_layers=48)
                # Includes the actual wire encoder, decoder, and peer validator.
                peer = KVArgsRegisterInfo.from_zmq(self._registration_message(local))
                mtp.validate_peer_metadata(local, peer, 8)
                self.assertEqual(local.state_layer_ids[1], [4, 9, 48, 49])
                tail_ids = ([4, 9, 4, 9] if target_compressed else []) + (
                    [48, 49, 48, 49] if draft_compressed else []
                )
                if tail_ids:
                    self.assertEqual(local.state_layer_ids[2], tail_ids)
                else:
                    self.assertEqual(len(local.state_types), 2)

    def test_target_only_bootstrap_registration_preserves_hidden_and_tail_ids(self):
        """No P draft: target embeddings and compressed tails keep their schema."""
        target = object.__new__(HybridLinearKVPool)
        target.use_dsa = target.use_mla = True
        target.full_attention_layer_id_mapping = {4: 0}
        target.full_kv_pool = object.__new__(DSATokenToKVPool)
        target.full_kv_pool.start_layer = 0
        target.full_kv_pool.index_kpool = 4
        target.full_kv_pool.dtype = torch.bfloat16
        target.full_kv_pool.kpool_use_compress = True
        target.full_kv_pool.index_kpool = 4
        target.full_kv_pool.tail_extra_slots = 0
        target.full_kv_pool.get_state_buf_infos = lambda: ([2000], [2560], [256])
        target.full_kv_pool.get_compress_tail_buf_infos = lambda: (
            [3000, 4000],
            [640, 320],
            [64, 32],
        )
        target.get_state_buf_infos = lambda: ([1000], [1280], [128])
        target.get_state_dim_per_tensor = lambda: [1]
        target.get_state_conv_shard_groups = lambda: [None]
        target.get_state_slice_outer_counts = lambda: [1]
        target.get_state_layer_ids = lambda: [3]
        tensor = torch.zeros(1, dtype=torch.bfloat16)
        target.mamba_pool = SimpleNamespace(
            mamba_cache=SimpleNamespace(conv=[tensor], temporal=tensor)
        )
        from sglang.srt.disaggregation.native_mtp import STATE_VERSION, HiddenLayout

        target.pd_mtp_hidden_pool = SimpleNamespace(
            pd_mtp_layout=HiddenLayout(64),
            kv_buffer=[tensor],
            get_contiguous_buf_infos=lambda: ([5000], [2560], [256]),
        )
        local = local_args()
        local.kv_data_ptrs, local.kv_layer_ids, local.kv_item_lens = [6000], [4], [256]
        local.page_size = 1
        storage = StaticKVStorage(
            None,
            SimpleNamespace(state=None, get_kvcache=lambda: target),
            draft_token_to_kv_pool=None,
            num_hidden_layers=48,
        )
        setup_state_kv_args(local, storage, None, total_kv_layers=48)
        from sglang.srt.disaggregation.native_mtp import configure_transfer

        configure_transfer(local, target)
        self.assertEqual(local.state_layer_ids, [[0], [3], [4], [4, 4]])
        self.assertEqual(local.state_types[0], StateType.PD_MTP_HIDDEN)
        self.assertEqual(mtp.build_metadata(local)["schema"]["version"], STATE_VERSION)
        # Decode keeps target state in the wire envelope; its draft is local.
        for decode_tp in (1, 2, 4, 8):
            with self.subTest(decode_tp=decode_tp):
                remote = copy.deepcopy(local)
                scale = 8 // decode_tp
                remote.state_data_lens[1] = [1280 * scale]
                remote.state_item_lens[1] = [128 * scale]
                remote.state_dim_per_tensor[1] = [scale]
                self.spec.speculative_algorithm = "EAGLE"
                peer = KVArgsRegisterInfo.from_zmq(self._registration_message(remote))
                peer.dst_attn_tp_size = decode_tp
                self.spec.speculative_algorithm = None
                mtp.validate_peer_metadata(local, peer, 8)


if __name__ == "__main__":
    unittest.main()
