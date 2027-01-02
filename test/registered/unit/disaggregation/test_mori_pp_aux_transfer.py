"""Unit tests for MoriKVManager auxiliary metadata transfer across PP stages.

Regression for sgl-project/sglang#60085: MoriKVManager._submit_kv_transfer
previously gated send_aux() on self.pp_group.is_last_rank. Under PP-Prefill +
PP-Decode (P PP == D PP > 1), Decode PP rank r < pp_size - 1 pairs exclusively
with Prefill PP rank r, so skipping send_aux() left Decode's metadata_buffers
bootstrap_room at 0 and caused _apply_metadata_gate() to downgrade KVPoll.Success
to KVPoll.Transferring indefinitely.
"""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import KVArgs, KVPoll
from sglang.srt.disaggregation.common.conn import CommonKVManager
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.utils import _apply_metadata_gate
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mori_stub import mori_stub
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _MockPPGroup:
    def __init__(self, *, is_last_rank: bool):
        self.is_last_rank = is_last_rank

    def broadcast_object(self, obj, src=0):
        return obj


class _FakeZmqContext:
    def set(self, *args, **kwargs):
        pass


class _FakeThread:
    def __init__(self, *args, **kwargs):
        pass

    def start(self):
        pass


def _make_kv_args(*, pp_rank: int, tp_rank: int) -> KVArgs:
    args = KVArgs()
    args.engine_rank = tp_rank
    args.pp_rank = pp_rank
    args.system_dp_rank = 0
    args.kv_data_ptrs = [0x1000]
    args.kv_data_lens = [16]
    args.kv_item_lens = [16]
    args.kv_layer_ids = []
    args.kv_cache_dtype_str = "bfloat16"
    args.aux_data_ptrs = [0x2000]
    args.aux_data_lens = [16]
    args.aux_item_lens = [16]
    args.state_types = []
    args.state_sub_pools = []
    args.state_wire_keys = []
    args.state_window_tails = []
    args.state_data_ptrs = []
    args.state_data_lens = []
    args.state_item_lens = []
    args.state_layer_ids = []
    args.state_dim_per_tensor = []
    args.state_slice_outer_counts = []
    args.state_conv_shard_groups = []
    args.is_hybrid_mla_backend = False
    args.swa_kv_cache_layout = None
    args.ib_device = ""
    args.gpu_id = 0
    args.page_size = 1
    return args


class TestMoriPPAuxTransfer(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        stub = mori_stub()
        if stub is not None:
            stub.start()
            cls.addClassCleanup(stub.stop)
        from sglang.srt.disaggregation.mori import conn as mori_conn
        from sglang.srt.disaggregation.mori.peer_info import (
            KVArgsRegisterInfo,
            TransferInfo,
        )

        cls.mori_conn = mori_conn
        cls.manager_class = mori_conn.MoriKVManager
        cls.transfer_info_class = TransferInfo
        cls.peer_info_class = KVArgsRegisterInfo

    def _make_manager(
        self,
        *,
        pp_size: int = 2,
        pp_rank: int = 0,
        attn_tp_size: int = 1,
        attn_tp_rank: int = 0,
        decode_tp_size: int = 1,
        decode_tp_rank: int = 0,
        dst_aux_index: int = 5,
        room: int = 41,
    ):
        is_last_rank = pp_rank == pp_size - 1
        kv_args = _make_kv_args(pp_rank=pp_rank, tp_rank=attn_tp_rank)
        server_args = SimpleNamespace(
            disaggregation_transfer_backend="mori",
            pp_size=pp_size,
            tp_size=attn_tp_size,
        )

        with ExitStack() as stack:
            ctx_override = get_context().override_server_args(
                disaggregation_transfer_backend="mori",
                pp_size=pp_size,
                tp_size=attn_tp_size,
            )
            ctx_override.install()
            stack.callback(ctx_override.restore)
            stack.enter_context(
                get_parallel().override(
                    pp_size=pp_size,
                    pp_rank=pp_rank,
                    pp_group=_MockPPGroup(is_last_rank=is_last_rank),
                    attn_tp_size=attn_tp_size,
                    attn_tp_rank=attn_tp_rank,
                    attn_cp_size=1,
                    attn_cp_rank=0,
                    attn_dcp_size=1,
                    attn_dcp_rank=0,
                    attn_dp_size=1,
                    attn_dp_rank=0,
                    dp_size=1,
                    tp_size=attn_tp_size,
                    enable_cp_tp_group_sharing=False,
                    enable_kv_cache_sharding=False,
                    dist_init_addr=None,
                )
            )
            stack.enter_context(
                patch.object(
                    CommonKVManager, "register_to_bootstrap", return_value=None
                )
            )
            stack.enter_context(
                patch(
                    "sglang.srt.disaggregation.common.conn.get_local_ip_auto",
                    return_value="127.0.0.1",
                )
            )
            stack.enter_context(
                patch(
                    "sglang.srt.disaggregation.common.conn.PPConsensusStore",
                    side_effect=lambda *args, **kwargs: {},
                )
            )
            stack.enter_context(
                patch(
                    "sglang.srt.disaggregation.common.conn.zmq.Context",
                    return_value=_FakeZmqContext(),
                )
            )
            stack.enter_context(
                patch(
                    "sglang.srt.disaggregation.common.conn.get_zmq_socket_on_host",
                    return_value=(19000 + pp_rank, Mock()),
                )
            )
            stack.enter_context(
                patch(
                    "sglang.srt.disaggregation.mori.conn.zmq.Context",
                    return_value=_FakeZmqContext(),
                )
            )
            stack.enter_context(
                patch.object(self.manager_class, "init_engine", return_value=None)
            )
            stack.enter_context(
                patch.object(
                    self.manager_class, "_register_local_buffers", return_value=None
                )
            )
            stack.enter_context(
                patch.object(
                    self.manager_class, "_start_bootstrap_thread", return_value=None
                )
            )
            stack.enter_context(
                patch(
                    "sglang.srt.disaggregation.mori.conn.threading.Thread",
                    _FakeThread,
                )
            )
            manager = self.manager_class(
                kv_args,
                DisaggregationMode.PREFILL,
                server_args,
                is_mla_backend=False,
            )

        manager.request_status[room] = KVPoll.WaitingForInput
        peer_info = self.peer_info_class(
            endpoint="127.0.0.1",
            dst_port=9000 + pp_rank,
            engine_key="decode-peer",
            engine_desc=b"desc",
            dst_kv_mem_descs=[b"kv"],
            dst_aux_mem_descs=[b"aux"],
            dst_state_mem_descs=[],
            gpu_id=0,
            decode_tp_size=decode_tp_size,
            decode_tp_rank=decode_tp_rank,
            dst_kv_item_len=16,
            dst_state_item_lens=[],
            dst_state_dim_per_tensor=[],
        )
        manager.decode_kv_args_table["decode-peer"] = peer_info
        manager.transfer_infos[room] = {
            "decode-peer": self.transfer_info_class(
                room=room,
                endpoint="127.0.0.1",
                dst_port=9000 + pp_rank,
                engine_key="decode-peer",
                dst_kv_indices=np.array([3, 4], dtype=np.int32),
                dst_aux_index=dst_aux_index,
                dst_state_indices=[],
                required_dst_info_num=1,
                is_dummy=False,
            )
        }

        kv_handles = [object()]
        aux_handles = [object()]
        manager.send_kvcache = Mock(return_value=kv_handles)
        manager.send_aux = Mock(return_value=aux_handles)
        return manager, peer_info, kv_handles, aux_handles

    def test_all_pp_stages_send_aux_on_last_chunk(self):
        """Both non-last (rank 0) and last (rank 1) PP prefill stages must send
        aux metadata to their paired decode stage (matching Mooncake and NIXL)."""
        for pp_rank in (0, 1):
            with self.subTest(pp_rank=pp_rank):
                manager, peer_info, kv_handles, aux_handles = self._make_manager(
                    pp_size=2,
                    pp_rank=pp_rank,
                    dst_aux_index=5,
                    room=41,
                )

                statuses = manager._submit_kv_transfer(
                    bootstrap_room=41,
                    kv_indices=np.array([7], dtype=np.int32),
                    index_slice=slice(0, 1),
                    is_last_chunk=True,
                    aux_index=9,
                )

                self.assertEqual(statuses, kv_handles + aux_handles)
                manager.send_kvcache.assert_called_once()
                manager.send_aux.assert_called_once_with(peer_info, 9, 5, 41)
                self.assertEqual(manager.request_status[41], KVPoll.Transferring)

    def test_aux_guards_preserved_for_non_last_pp_stage(self):
        """Removing the pp_group.is_last_rank check keeps non-last-chunk,
        missing-aux, negative dst_aux_index, and TP aux-writer gating intact."""
        # Non-last chunk skips send_aux.
        manager, _, kv_handles, _ = self._make_manager(pp_size=2, pp_rank=0)
        statuses = manager._submit_kv_transfer(
            bootstrap_room=41,
            kv_indices=np.array([7], dtype=np.int32),
            index_slice=slice(0, 1),
            is_last_chunk=False,
            aux_index=9,
        )
        self.assertEqual(statuses, kv_handles)
        manager.send_aux.assert_not_called()

        # aux_index=None skips send_aux.
        manager, _, kv_handles, _ = self._make_manager(pp_size=2, pp_rank=0)
        statuses = manager._submit_kv_transfer(
            bootstrap_room=41,
            kv_indices=np.array([7], dtype=np.int32),
            index_slice=slice(0, 1),
            is_last_chunk=True,
            aux_index=None,
        )
        self.assertEqual(statuses, kv_handles)
        manager.send_aux.assert_not_called()

        # Negative dst_aux_index skips send_aux.
        manager, _, kv_handles, _ = self._make_manager(
            pp_size=2, pp_rank=0, dst_aux_index=-1
        )
        statuses = manager._submit_kv_transfer(
            bootstrap_room=41,
            kv_indices=np.array([7], dtype=np.int32),
            index_slice=slice(0, 1),
            is_last_chunk=True,
            aux_index=9,
        )
        self.assertEqual(statuses, kv_handles)
        manager.send_aux.assert_not_called()

        # Under P TP=2 -> D TP=1 on PP stage 0, only TP rank 0 is the aux writer.
        for tp_rank, expects_aux in ((0, True), (1, False)):
            with self.subTest(tp_rank=tp_rank):
                manager, peer_info, kv_handles, aux_handles = self._make_manager(
                    pp_size=2,
                    pp_rank=0,
                    attn_tp_size=2,
                    attn_tp_rank=tp_rank,
                    decode_tp_size=1,
                    decode_tp_rank=0,
                )
                statuses = manager._submit_kv_transfer(
                    bootstrap_room=41,
                    kv_indices=np.array([7], dtype=np.int32),
                    index_slice=slice(0, 1),
                    is_last_chunk=True,
                    aux_index=9,
                )
                if expects_aux:
                    self.assertEqual(statuses, kv_handles + aux_handles)
                    manager.send_aux.assert_called_once_with(peer_info, 9, 5, 41)
                else:
                    self.assertEqual(statuses, kv_handles)
                    manager.send_aux.assert_not_called()

    def test_decode_metadata_gate_passes_after_stage0_aux_transfer(self):
        """Decode PP rank 0's metadata gate stays stuck at Transferring until
        Prefill PP rank 0 actually sends the aux row populating bootstrap_room."""
        room = 41
        dst_aux_index = 5
        metadata_buffers = SimpleNamespace(
            bootstrap_room=torch.zeros((8, 1), dtype=torch.int64)
        )
        decode_req = SimpleNamespace(
            req=SimpleNamespace(bootstrap_room=room, bootstrap_host="127.0.0.1"),
            metadata_buffer_index=dst_aux_index,
        )

        # Before stage 0 transfers aux, Success is downgraded to Transferring.
        polls = [int(KVPoll.Success)]
        _apply_metadata_gate(polls, [decode_req], metadata_buffers)
        self.assertEqual(polls, [int(KVPoll.Transferring)])

        manager, _, kv_handles, aux_handles = self._make_manager(
            pp_size=2, pp_rank=0, dst_aux_index=dst_aux_index, room=room
        )

        def _simulate_send_aux(_peer_info, _prefill_aux_idx, dst_idx, bootstrap_room):
            metadata_buffers.bootstrap_room[dst_idx, 0] = bootstrap_room
            return aux_handles

        manager.send_aux = Mock(side_effect=_simulate_send_aux)
        statuses = manager._submit_kv_transfer(
            bootstrap_room=room,
            kv_indices=np.array([7], dtype=np.int32),
            index_slice=slice(0, 1),
            is_last_chunk=True,
            aux_index=9,
        )
        self.assertEqual(statuses, kv_handles + aux_handles)

        polls = [int(KVPoll.Success)]
        _apply_metadata_gate(polls, [decode_req], metadata_buffers)
        self.assertEqual(polls, [int(KVPoll.Success)])


if __name__ == "__main__":
    unittest.main()
