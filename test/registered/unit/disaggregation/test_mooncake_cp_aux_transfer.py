"""The aux payload is CP-replicated, so only CP rank 0 needs to send it."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestMooncakeCPAuxTransfer(CustomTestCase):
    def _send_aux(
        self, cp_size, cp_rank, layer_split=False, sharing=False, kv_shard_size=1
    ):
        manager = object.__new__(MooncakeKVManager)
        manager.attn_cp_size = cp_size
        manager.attn_cp_rank = cp_rank
        manager.kv_shard_size = kv_shard_size
        manager.enable_custom_mem_pool = False
        manager.custom_mem_pool_type = None
        manager.kv_args = SimpleNamespace(aux_data_ptrs=[0x1000], aux_item_lens=[64])
        manager._local_keys = SimpleNamespace(aux=["src_aux_key"])
        manager._peers = {
            "session": SimpleNamespace(keys=SimpleNamespace(aux=["dst_aux_key"]))
        }
        manager._transfer_copies = Mock(return_value=0)
        req = SimpleNamespace(mooncake_session_id="session", dst_aux_index=0)

        with get_context().override_server_args(
            enable_dsa_cache_layer_split=layer_split,
            enable_cp_tp_group_sharing=sharing,
        ):
            rc = manager.send_aux(req, 0, [0x2000], None)
        return rc, manager._transfer_copies.called

    def test_only_rank_zero_sends_aux(self):
        cases = [
            (1, 0, False, False, 1, True),
            (8, 0, False, False, 1, True),
            (8, 1, False, False, 1, False),
            (8, 7, False, False, 1, False),
            (8, 1, True, False, 1, True),
            (8, 1, False, True, 1, True),
            (8, 1, False, False, 2, True),
        ]

        for (
            cp_size,
            cp_rank,
            layer_split,
            sharing,
            kv_shard_size,
            expect_send,
        ) in cases:
            with self.subTest(
                cp_size=cp_size,
                cp_rank=cp_rank,
                layer_split=layer_split,
                sharing=sharing,
                kv_shard_size=kv_shard_size,
            ):
                rc, transferred = self._send_aux(
                    cp_size, cp_rank, layer_split, sharing, kv_shard_size
                )
                self.assertEqual(rc, 0)
                self.assertEqual(transferred, expect_send)


if __name__ == "__main__":
    unittest.main()
