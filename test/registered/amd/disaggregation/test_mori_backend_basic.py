import struct
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np

from sglang.srt.disaggregation.base.conn import KVArgs, StateType
from sglang.srt.disaggregation.common.utils import pack_int_lists
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mori import conn as mori_conn
from sglang.srt.disaggregation.mori.buffers import BufferKeys
from sglang.srt.disaggregation.mori.peer_info import TransferInfo
from sglang.srt.disaggregation.mori.wire import legacy as mori_legacy
from sglang.srt.disaggregation.utils import filter_kv_indices_for_shard_rank
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=5, suite="base-a-test-1-gpu-small-amd")


class _EngineDesc:
    key = "peer"

    @classmethod
    def unpack(cls, value):
        return cls()


class _PrefillTransfer:
    """One waiting room with a non-DCP decode peer."""

    disaggregation_mode = DisaggregationMode.PREFILL

    def __init__(self, info: TransferInfo):
        self.request_status = {info.room: mori_conn.KVPoll.WaitingForInput}
        self.transfer_lock = threading.Lock()
        self.transfer_infos = {info.room: {info.engine_key: info}}
        self.decode_kv_args_table = {
            info.engine_key: SimpleNamespace(
                requires_dcp_relayout=False, aux_layout_error=None
            )
        }
        self.send_kvcache = Mock(return_value=[])

    def update_status(self, room: int, status: int) -> None:
        self.request_status[room] = status


class TestMoriDCP(unittest.TestCase):
    def test_registration_parses_dcp_metadata(self):
        payload = [
            b"None",
            b"127.0.0.1",
            b"1234",
            b"peer",
            b"",
            b"",
            b"",
            b"0",
            b"8",
            b"3",
            b"4096",
            b"",
            b"",
            b"8",
            b"3",
            pack_int_lists([[17, 23]], "I"),
            struct.pack("<3I", 11, 17, 23),
        ]

        with patch.object(mori_legacy, "EngineDesc", _EngineDesc):
            info = mori_legacy.parse_register(payload)

        self.assertEqual((info.dst_dcp_size, info.dst_dcp_rank), (8, 3))
        self.assertEqual(info.dst_state_layer_ids, [[17, 23]])
        self.assertEqual(info.dst_kv_layer_ids, [11, 17, 23])

    def test_dispatch_uses_full_destination_indices(self):
        manager = object.__new__(mori_conn.MoriKVManager)
        manager.disaggregation_mode = DisaggregationMode.PREFILL
        manager.request_status = {7: mori_conn.KVPoll.WaitingForInput}
        manager.transfer_lock = threading.Lock()
        dst_indices = np.array([100, 200, 300], dtype=np.int32)
        manager.transfer_infos = {
            7: {
                "peer": mori_conn.TransferInfo(
                    room=7,
                    endpoint="127.0.0.1",
                    dst_port=1,
                    engine_key="peer",
                    dst_kv_indices=dst_indices,
                    dst_aux_index=-1,
                    dst_state_indices=[],
                    required_dst_info_num=1,
                    is_dummy=False,
                )
            }
        }
        manager.decode_kv_args_table = {
            "peer": SimpleNamespace(
                requires_dcp_relayout=True,
                aux_layout_error=None,
            )
        }
        manager.update_status = Mock()
        manager.send_kvcache_dcp = Mock(return_value=[])

        manager._submit_kv_transfer(
            7,
            np.array([9], dtype=np.int32),
            slice(2, 3),
            False,
            num_kv_tokens=13,
        )

        args, kwargs = manager.send_kvcache_dcp.call_args
        self.assertIs(args[2], dst_indices)
        self.assertEqual(kwargs["src_page_offset"], 2)
        self.assertEqual(kwargs["num_kv_tokens"], 13)

    def test_sharded_send_uses_destinations_at_owned_positions(self):
        info = TransferInfo(
            room=7,
            endpoint="127.0.0.1",
            dst_port=1,
            engine_key="peer",
            dst_kv_indices=np.arange(100, 110, dtype=np.int32),
            dst_aux_index=-1,
            dst_state_indices=[],
            required_dst_info_num=1,
            is_dummy=False,
        )
        pages = np.array([11, 12, 13, 14, 15], dtype=np.int32)

        for rank, local_pages, dst_pages in (
            (0, [6, 7], [105, 107]),
            (1, [5, 6, 7], [104, 106, 108]),
        ):
            with self.subTest(rank=rank):
                kv_indices, index_slice = filter_kv_indices_for_shard_rank(
                    kv_indices=pages,
                    index_slice=slice(4, 9),
                    shard_rank=rank,
                    shard_size=2,
                )
                manager = _PrefillTransfer(info)
                mori_conn.MoriKVManager._submit_kv_transfer(
                    manager, info.room, kv_indices, index_slice, False
                )

                _, src, dst = manager.send_kvcache.call_args.args
                np.testing.assert_array_equal(src, local_pages)
                np.testing.assert_array_equal(dst, dst_pages)

    def test_pp_local_descriptors_map_by_layer(self):
        manager = object.__new__(mori_conn.MoriKVManager)
        manager._local_keys = SimpleNamespace(kv=["src-17", "src-23"])
        manager.kv_args = SimpleNamespace(kv_layer_ids=[17, 23])

        src, dst, count = manager._get_mla_kv_key_slices(
            ["dst-11", "dst-17", "dst-23"], [11, 17, 23]
        )

        self.assertEqual(src, ["src-17", "src-23"])
        self.assertEqual(dst, ["dst-17", "dst-23"])
        self.assertEqual(count, 2)

    def test_tp_mismatch_requires_matching_token_geometry(self):
        manager = object.__new__(mori_conn.MoriKVManager)
        manager.disaggregation_mode = DisaggregationMode.PREFILL
        manager.dcp_size = 1
        manager.dcp_rank = 0
        manager.is_mla_backend = True
        manager.is_hybrid_mla_backend = False
        manager.exchange_aux_item_lens = False
        manager.kv_args = SimpleNamespace(
            page_size=64, kv_item_lens=[4096], num_draft_entries=0, aux_data_ptrs=[]
        )
        manager.decode_kv_args_table = {}
        manager.transport = Mock()
        manager._peers = {}
        info = mori_conn.KVArgsRegisterInfo(
            endpoint="127.0.0.1",
            dst_port=1,
            engine_key="peer",
            engine_desc=b"",
            dst_kv_mem_descs=[],
            dst_aux_mem_descs=[],
            dst_state_mem_descs=[],
            gpu_id=0,
            decode_tp_size=8,
            decode_tp_rank=0,
            dst_kv_item_len=2048,
            dst_state_item_lens=[],
            dst_state_dim_per_tensor=[],
            dst_dcp_size=8,
        )

        with self.assertRaisesRegex(RuntimeError, "KV geometry differs"):
            manager._add_remote_peer(info)

        info.dst_kv_item_len = 4096
        manager._add_remote_peer(info)
        self.assertTrue(info.requires_dcp_relayout)
        self.assertEqual(info.dcp_token_item_lens, [64])


class TestMoriLocalRegistration(CustomTestCase):
    @staticmethod
    def _register(*, kv_len=64, aux_len=8, state_len=32):
        manager = object.__new__(mori_conn.MoriKVManager)
        manager.kv_args = SimpleNamespace(
            gpu_id=0,
            kv_data_ptrs=[0x1000],
            kv_data_lens=[kv_len],
            aux_data_ptrs=[0x2000],
            aux_data_lens=[aux_len],
            state_data_ptrs=[[0x3000]],
            state_data_lens=[[state_len]],
        )
        manager._local_keys = BufferKeys.for_buffers([0x1000], [0x2000], [[0x3000]])
        manager.transport = Mock()
        manager._register_local_buffers()
        return manager.transport.register

    def test_only_a_state_buffer_may_be_zero_length(self):
        """Peers accept a None slot only in the state list of the registration
        message, so a zero-length KV or aux buffer must fail at startup instead
        of reaching a peer as None."""
        for field in ("kv_len", "aux_len"):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, "zero-length"):
                    self._register(**{field: 0})

        register = self._register(state_len=0)
        self.assertEqual(register.call_count, 3)
        self.assertEqual(register.call_args.kwargs["length"], 0)


class TestMoriDsaStateElision(unittest.TestCase):
    """_send_swa_dsa_state must read the dst length of the paired dst entry.

    A prefill PP stage holds a slice of the layers while decode holds all of
    them, so src entry i pairs with dst entry j != i.
    """

    def _send(self, src_layers, dst_layers, src_lens, dst_lens):
        manager = object.__new__(mori_conn.MoriKVManager)
        manager.pp_size = 2
        manager.is_mla_backend = True
        manager.attn_tp_size = 1
        manager._build_contiguous_transfer_plan = Mock(return_value="plan")
        manager._submit_batch_transfer_plan = Mock(return_value=[])
        manager._peers = {"peer": SimpleNamespace(remote="remote")}
        indices = np.array([1, 2], dtype=np.int32)

        manager._send_swa_dsa_state(
            SimpleNamespace(decode_tp_size=1, engine_key="peer"),
            indices,
            indices,
            [f"s{layer}" for layer in src_layers],
            src_lens,
            [
                None if length == 0 else f"d{layer}"
                for layer, length in zip(dst_layers, dst_lens)
            ],
            dst_lens,
            "dsa",
            src_layers,
            dst_layers,
        )
        return manager._submit_batch_transfer_plan.call_args_list

    def test_dst_elision_is_read_at_the_paired_entry(self):
        # Decode elided layer 2 only. Both prefill layers must still be sent;
        # reading dst_lens[i] instead of dst_lens[j] drops layer 3.
        calls = self._send([3, 4], [2, 3, 4], [132, 132], [0, 132, 132])
        self.assertEqual(
            calls,
            [
                call(remote="remote", src="s3", dst="d3", plan="plan"),
                call(remote="remote", src="s4", dst="d4", plan="plan"),
            ],
        )

    def test_elided_dst_entry_is_never_written(self):
        # Decode elided layer 4. Writing to it would use a None descriptor.
        calls = self._send([4, 5], [3, 4, 5], [132, 132], [132, 0, 132])
        self.assertEqual(
            calls, [call(remote="remote", src="s5", dst="d5", plan="plan")]
        )


# GLM-5.2 under PP4: get_pp_indices splits its 78 layers 19/19/20/20;
# the last stage also holds the MTP draft entry.
_DECODE_DSA_ENTRIES = 79
_PP4_STAGES = ((0, 19), (19, 19), (38, 20), (58, 21))


class TestMoriPpDsaStatePairing(CustomTestCase):
    def _manager(self, start_layer, *, hybrid=False):
        manager = object.__new__(mori_conn.MoriKVManager)
        manager.pp_size = 4
        manager.is_mla_backend = True
        manager.is_hybrid_mla_backend = hybrid
        manager.attn_tp_size = 1
        manager.kv_args = SimpleNamespace(prefill_start_layer=start_layer)
        manager._build_contiguous_transfer_plan = Mock(return_value="plan")
        manager._submit_batch_transfer_plan = Mock(return_value=[])
        manager._peers = {"peer": SimpleNamespace(remote="remote")}
        return manager

    def _send_unlabeled_state(
        self, manager, *, state_type, num_src, num_dst=_DECODE_DSA_ENTRIES
    ):
        manager._send_swa_dsa_state(
            peer_info=SimpleNamespace(decode_tp_size=4, engine_key="peer"),
            src_state_indices=np.array([3, 4, 9], dtype=np.int32),
            dst_state_indices=np.array([7, 8, 12], dtype=np.int32),
            src_keys=[f"P{i}" for i in range(num_src)],
            src_state_item_lens=[64] * num_src,
            dst_keys=[f"D{j}" for j in range(num_dst)],
            dst_state_item_lens=[64] * num_dst,
            state_type=state_type,
            src_layer_ids=[],
            dst_layer_ids=[],
        )

    def test_unpairable_layouts_still_fail_before_any_write(self):
        """Only plain DSA state pairs by stage offset; SWA, a hybrid linear+DSA pool,
        and a stage overrunning the decode entries all raise before any write."""
        for state_type, hybrid, start_layer, num_src, num_dst, error in (
            ("swa", False, 40, 20, _DECODE_DSA_ENTRIES, "requires layer ids"),
            ("dsa", False, 70, 19, _DECODE_DSA_ENTRIES, "do not match prefill pp"),
            # Hybrid, half the layers full attention: decode lists 40 entries,
            # the stage at layer 20 has 10.
            ("dsa", True, 20, 10, 40, "requires layer ids"),
        ):
            with self.subTest(
                state_type=state_type, hybrid=hybrid, start_layer=start_layer
            ):
                manager = self._manager(start_layer, hybrid=hybrid)

                with self.assertRaisesRegex(RuntimeError, error):
                    self._send_unlabeled_state(
                        manager,
                        state_type=state_type,
                        num_src=num_src,
                        num_dst=num_dst,
                    )

                manager._submit_batch_transfer_plan.assert_not_called()


class _ShardedStateSender:
    _prepare_sharded_dsa_indices = mori_conn.MoriKVManager._prepare_sharded_dsa_indices

    def __init__(self, shard_rank: int, shard_size: int):
        self.kv_shard_rank = shard_rank
        self.kv_shard_size = shard_size
        self._local_keys = BufferKeys.for_buffers([], [], [[0x1000]])
        self._peers = {
            "peer": SimpleNamespace(keys=BufferKeys.for_buffers([], [], [[0x2000]]))
        }
        self.kv_args = KVArgs()
        self.kv_args.state_types = [StateType.DSA]
        self.kv_args.state_item_lens = [[8448]]
        self.kv_args.state_dim_per_tensor = [[]]
        self.kv_args.state_layer_ids = [[]]
        self._send_swa_dsa_state = Mock(return_value=[])


class TestMoriShardedDsaState(unittest.TestCase):
    def _send_state(self, shard_rank, shard_size, src_pages, dst_pages):
        manager = _ShardedStateSender(shard_rank, shard_size)
        peer = SimpleNamespace(
            engine_key="peer",
            dst_state_mem_descs=[["dst"]],
            dst_state_item_lens=[[8448]],
            dst_state_dim_per_tensor=[[]],
            dst_state_layer_ids=[[]],
        )
        mori_conn.MoriKVManager.send_state(
            manager,
            peer,
            [np.array(src_pages, dtype=np.int32)],
            [np.array(dst_pages, dtype=np.int32)],
        )
        return manager._send_swa_dsa_state.call_args_list

    def test_each_owner_sends_its_local_pages_to_the_paired_destinations(self):
        logical = [15, 3, 24, 9, 18, 6]
        dst = [29, 5, 16, 8, 1, 27]
        for rank, local_pages, dst_pages in (
            (0, [12, 9, 3], [16, 1, 27]),
            (1, [7, 1, 4], [29, 5, 8]),
        ):
            with self.subTest(rank=rank):
                (sent,) = self._send_state(rank, 2, logical, dst)
                _, src, dst_sent, *_ = sent.args
                np.testing.assert_array_equal(src, local_pages)
                np.testing.assert_array_equal(dst_sent, dst_pages)

    def test_rank_without_owned_pages_sends_nothing(self):
        self.assertEqual(self._send_state(1, 2, [0, 2], [5, 6]), [])


if __name__ == "__main__":
    unittest.main()
