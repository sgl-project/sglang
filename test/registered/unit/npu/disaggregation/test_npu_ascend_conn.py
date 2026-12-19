"""Unit tests for AscendKVManager disaggregation helpers."""

import concurrent.futures
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from sglang.srt.disaggregation.ascend import conn as mod
from sglang.srt.disaggregation.ascend.conn import AscendKVManager
from sglang.srt.disaggregation.base.conn import StateType
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.mooncake_utils import peer_layout
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")


def _manager(**attrs):
    manager = object.__new__(AscendKVManager)
    defaults = dict(
        kv_args=SimpleNamespace(kv_buf_groups=1, gpu_id=0),
        dcp_size=1,
        dcp_rank=0,
        is_mla_backend=False,
        is_hybrid_mla_backend=False,
        disaggregation_mode="decode",
    )
    defaults.update(attrs)
    for key, value in defaults.items():
        setattr(manager, key, value)
    return manager


class TestInit(CustomTestCase):
    def test_uses_common_constructor(self):
        args, server_args = object(), object()
        with patch.object(mod.MooncakeKVManager, "__init__", return_value=None) as base:
            AscendKVManager(args, "decode", server_args, True)
        base.assert_called_once_with(args, "decode", server_args, True)


class TestStateTypePredicates(CustomTestCase):
    def test_exact_match_covers_ascend_components(self):
        manager = _manager()

        self.assertTrue(
            manager._requires_exact_state_index_match(StateType.REQUEST_ROW)
        )
        self.assertTrue(manager._requires_exact_state_index_match(StateType.DSV4_C128))
        self.assertFalse(manager._requires_exact_state_index_match(StateType.MAMBA))

    def test_generic_path_covers_ascend_components(self):
        manager = _manager()

        self.assertTrue(manager._is_generic_kvcache_state_type(StateType.DSA))
        self.assertTrue(manager._is_generic_kvcache_state_type(StateType.DSV4_C128))
        self.assertTrue(
            manager._is_generic_kvcache_state_type(StateType.DSV4_REQUEST_STATE)
        )
        self.assertFalse(manager._is_generic_kvcache_state_type(StateType.MAMBA))


class TestDcpRelayout(CustomTestCase):
    def test_mla_prefill_to_decode_shards(self):
        manager = _manager(
            is_mla_backend=True, kv_args=SimpleNamespace(kv_buf_groups=2, gpu_id=0)
        )

        self.assertTrue(manager.requires_dcp_relayout(dst_dcp_size=2, dst_dcp_rank=0))

    def test_rejects_other_shard_moves(self):
        manager = _manager(is_mla_backend=True, dcp_size=2)

        with self.assertRaisesRegex(RuntimeError, "Unsupported PD DCP topology"):
            manager.requires_dcp_relayout(dst_dcp_size=4, dst_dcp_rank=0)

    def test_hybrid_mla_prefill_to_decode_shards(self):
        manager = _manager(is_hybrid_mla_backend=True)

        self.assertTrue(manager.requires_dcp_relayout(dst_dcp_size=2, dst_dcp_rank=0))

    def test_equal_shards_need_no_relayout(self):
        manager = _manager(dcp_size=2)

        self.assertFalse(manager.requires_dcp_relayout(dst_dcp_size=2, dst_dcp_rank=0))

    def test_delegates_mla_shard_growth_to_the_base_manager(self):
        manager = _manager(is_mla_backend=True)

        self.assertTrue(manager.requires_dcp_relayout(dst_dcp_size=2, dst_dcp_rank=0))

    def test_mismatched_ranks_raise(self):
        manager = _manager(dcp_size=2, dcp_rank=0)

        with self.assertRaisesRegex(RuntimeError, "matching DCP ranks"):
            manager.requires_dcp_relayout(dst_dcp_size=2, dst_dcp_rank=1)

    def test_token_pack_buffers_are_initialized_once(self):
        manager = _manager(
            kv_args=SimpleNamespace(kv_item_lens=[256, 32], page_size=128),
            transfer_queues=[None, None],
            _dcp_pack_buffers=None,
        )
        buffers = [object(), object()]
        with (
            patch(
                "sglang.srt.disaggregation.common.conn.max_prefill_buffer_tokens",
                return_value=512,
            ),
            patch(
                "sglang.srt.disaggregation.common.conn.get_device",
                return_value=SimpleNamespace(device="npu"),
            ),
            patch(
                "sglang.srt.disaggregation.common.dcp_pack.init_dcp_pack_buffers",
                return_value=buffers,
            ) as init,
        ):
            manager._init_dcp_pack_buffers_once(dcp_size=2, include_draft=True)
            manager._init_dcp_pack_buffers_once(dcp_size=2, include_draft=True)

        init.assert_called_once_with(
            manager._register_staging_memory,
            manager.kv_args,
            2,
            2,
            512,
            device_type="npu",
            include_draft=True,
        )
        self.assertIs(manager._dcp_pack_buffers, buffers)
        self.assertEqual(manager._dcp_pack_max_tokens, 512)


class TestInitEngine(CustomTestCase):
    def test_binds_local_ip_and_device(self):
        manager = _manager(kv_args=SimpleNamespace(kv_buf_groups=1, gpu_id=5))

        with (
            patch.object(mod, "get_local_ip_auto", return_value="10.0.0.9"),
            patch.object(mod, "AscendTransferEngine") as engine_cls,
        ):
            manager.init_engine()

        engine_cls.assert_called_once_with(
            hostname="10.0.0.9",
            npu_id=5,
            disaggregation_mode="decode",
        )
        self.assertIs(manager.engine, engine_cls.return_value)


class TestSendKvcache(CustomTestCase):
    """Drive ``send_kvcache`` so its three transfer closures execute."""

    def _manager(self, *, custom_mem_pool=False):
        peer = SimpleNamespace(
            session_id="sess",
            keys=SimpleNamespace(kv=["peer-0", "peer-1"]),
            layout=peer_layout(),
        )
        manager = _manager(
            is_hybrid_mla_backend=False,
            pp_size=1,
            is_mla_backend=False,
            enable_custom_mem_pool=custom_mem_pool,
            kv_args=SimpleNamespace(
                kv_data_ptrs=[0x1000, 0x2000], kv_item_lens=[16, 16]
            ),
            _local_keys=SimpleNamespace(kv=["local-0", "local-1"]),
            _peers={"sess": peer},
        )
        manager._validate_envelope_kv_layout = lambda *args, **kwargs: None
        return manager

    def _send(self, manager, executor=None):
        indices = np.array([0, 1, 2], dtype=np.int32)
        return manager.send_kvcache(
            peer=manager._peers["sess"],
            prefill_kv_indices=indices,
            dst_kv_indices=np.array([5, 6, 7], dtype=np.int32),
            executor=executor,
        )

    def test_batches_all_layers_into_one_transfer(self):
        manager = self._manager()

        with patch.object(manager, "_transfer_copies", return_value=0) as transfers:
            status = self._send(manager)

        self.assertEqual(status, 0)
        transfers.assert_called_once()
        peer, copies = transfers.call_args.args
        self.assertIs(peer, manager._peers["sess"])
        self.assertEqual([copy.src for copy in copies], ["local-0", "local-1"])
        self.assertEqual([copy.dst for copy in copies], ["peer-0", "peer-1"])
        # One contiguous group [start, start, len] scaled by the item length.
        self.assertEqual(copies[0].ranges.tolist(), [[0, 80, 48]])

    def test_custom_mem_pool_transfers_layer_by_layer(self):
        manager = self._manager(custom_mem_pool=True)

        with patch.object(manager, "_transfer_copies", return_value=0) as transfers:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                status = self._send(manager, executor=executor)

        self.assertEqual(status, 0)
        self.assertEqual(transfers.call_count, 2)
        for call in transfers.call_args_list:
            peer, copies = call.args
            self.assertIs(peer, manager._peers["sess"])
            self.assertEqual(len(copies), 1)

    def test_device_kv_indices_are_rejected(self):
        manager = self._manager()
        indices = np.array([0], dtype=np.int32)

        with self.assertRaisesRegex(NotImplementedError, "HiSparse"):
            manager.send_kvcache(
                peer=manager._peers["sess"],
                prefill_kv_indices=indices,
                dst_kv_indices=indices,
                executor=MagicMock(),
                dst_device_kv_indices=indices,
            )


if __name__ == "__main__":
    unittest.main()
