"""Mori prefill PP stages must send aux for the decode peer they own."""

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mori_stub import mori_stub
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestMoriPPAuxTransfer(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        stub = mori_stub()
        if stub is not None:
            stub.start()
            cls.addClassCleanup(stub.stop)
        from sglang.srt.disaggregation.mori.conn import MoriKVManager
        from sglang.srt.disaggregation.mori.peer_info import TransferInfo

        cls.manager_class = MoriKVManager
        cls.transfer_info_class = TransferInfo

    def _make_manager(self, *, is_last_rank: bool):
        manager = object.__new__(self.manager_class)
        manager.disaggregation_mode = DisaggregationMode.PREFILL
        manager.request_status = {41: KVPoll.WaitingForInput}
        manager.transfer_lock = threading.Lock()
        manager.transfer_infos = {
            41: {
                "peer": self.transfer_info_class(
                    room=41,
                    endpoint="127.0.0.1",
                    dst_port=9000,
                    engine_key="peer",
                    dst_kv_indices=np.array([3, 4], dtype=np.int32),
                    dst_aux_index=5,
                    dst_state_indices=[],
                    required_dst_info_num=1,
                    is_dummy=False,
                )
            }
        }
        manager.decode_kv_args_table = {
            "peer": SimpleNamespace(
                requires_dcp_relayout=False,
                aux_layout_error=None,
                decode_tp_rank=0,
                decode_tp_size=1,
            )
        }
        manager._local_keys = SimpleNamespace(state=[])
        manager.pp_group = SimpleNamespace(is_last_rank=is_last_rank)
        manager.kv_shard_state_peer_only = False
        manager.aux_writer_tp = (1, 0)
        manager.update_status = Mock()

        kv_handles = [object()]
        aux_handles = [object()]
        manager.send_kvcache = Mock(return_value=kv_handles)
        manager.send_aux = Mock(return_value=aux_handles)
        return manager, kv_handles, aux_handles

    def test_aux_transfer_is_independent_of_prefill_pp_stage(self):
        for is_last_rank in (False, True):
            with self.subTest(is_last_rank=is_last_rank):
                manager, kv_handles, aux_handles = self._make_manager(
                    is_last_rank=is_last_rank
                )

                statuses = manager._submit_kv_transfer(
                    bootstrap_room=41,
                    kv_indices=np.array([7], dtype=np.int32),
                    index_slice=slice(0, 1),
                    is_last_chunk=True,
                    aux_index=9,
                )

                self.assertEqual(statuses, kv_handles + aux_handles)
                manager.send_aux.assert_called_once()
                self.assertEqual(manager.send_aux.call_args.args[1:], (9, 5, 41))
                manager.update_status.assert_called_once_with(41, KVPoll.Transferring)


if __name__ == "__main__":
    unittest.main()
