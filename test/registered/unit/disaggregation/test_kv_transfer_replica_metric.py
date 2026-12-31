"""Unit tests for KV-transfer replication accounting in PD disaggregation.

In Prefill-CP + Decode-TP (e.g. prefill CP8, decode TP8), by default only prefill
CP rank 0 transfers, replicating its KV to every decode TP rank. get_transfer_metric()
must report bytes put on the wire (logical KV size x fan-out). The fan-out equals
required_dst_info_num -- a topological invariant -- so it is resolved once and cached
on the shared CommonKVManager.
"""

import unittest
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.common.conn import CommonKVManager, CommonKVSender
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cpu_ci(est_time=9, stage="nightly", runner_config="cpu-intel-ut")

ROOM = 7
KV_ITEM_LENS_SUM = 100
# Two state components with different per-index sizes (7 and 2 bytes).
STATE_ITEM_LENS = [[3, 4], [2]]


def _room(fan_out):
    """A room of `fan_out` destinations, each reporting required_dst_info_num.

    All infos in a room report the same required_dst_info_num (the registration
    barrier waits until that many arrive), so the resolver reads it off any one.
    """
    return {
        f"sess{i}": SimpleNamespace(
            required_dst_info_num=fan_out, is_dummy=False, decode_prefix_len=0
        )
        for i in range(fan_out)
    }


def _make_kv_mgr(is_mla_backend):
    """CommonKVManager bypassing __init__, wiring only the fields the path reads."""
    mgr = CommonKVManager.__new__(CommonKVManager)
    mgr.is_mla_backend = is_mla_backend
    mgr.is_dummy_cp_rank = False
    mgr.request_status = {}
    mgr._deferred_ack_targets = {}
    mgr._deferred_ack_poisoned_rooms = set()
    mgr._staging_outstanding = {}
    mgr.kv_item_lens_sum = KV_ITEM_LENS_SUM
    mgr.kv_args = SimpleNamespace(
        state_item_lens=STATE_ITEM_LENS, state_types=[StateType.SWA, StateType.MAMBA]
    )
    mgr._kv_replica_factor = None if is_mla_backend else 1
    return mgr


def _make_sender(kv_mgr):
    with patch(
        "sglang.srt.disaggregation.common.conn.get_parallel",
        return_value=SimpleNamespace(num_dp_ranks=1),
    ):
        return CommonKVSender(kv_mgr, "127.0.0.1:9000", ROOM)


class TestKVTransferReplicaMetric(CustomTestCase):
    def test_dsa_tail_counts_only_live_slots(self):
        """The tail descriptor can cover two segments of one request row."""
        mgr = _make_kv_mgr(is_mla_backend=True)
        mgr.resolve_kv_replica_factor(_room(2))
        mgr.kv_args.state_types = [StateType.DSA, StateType.DSA_TAIL]
        mgr.kv_args.state_item_lens = [[256], [96, 0, 96]]
        for tail, live in (([], 0), ([1, 0, 1, 0, 0, 6], 1), ([1, 4, 2, 0, 1, 6], 3)):
            with self.subTest(tail=tail):
                sender = _make_sender(mgr)
                sender._record_transfer_indices([], [[4, 5], tail])
                self.assertEqual(
                    sender.get_transfer_metric().transfer_total_bytes,
                    (2 * 256 + live * 32) * 2,
                )

    def test_canary_bytes_follow_writer_election_and_room_fanout(self):
        """Label bytes must survive even when decode opens the room first."""
        for mla, info_first in product((False, True), repeat=2):
            for src, dst, rank, copies in ((1, 2, 0, 2), (2, 1, 0, 1), (2, 1, 1, 0)):
                with self.subTest(
                    mla=mla, info_first=info_first, src=src, dst=dst, rank=rank
                ):
                    mgr = _make_kv_mgr(is_mla_backend=mla)
                    mgr.attn_tp_size, mgr.kv_args.engine_rank = src, rank
                    mgr.kv_args.state_types = [
                        StateType.KV_CANARY,
                        StateType.KV_CANARY_SWA,
                    ]
                    mgr.kv_args.state_item_lens = [[512], [256]]
                    mgr._has_canary_labels = True
                    infos = _room(max(1, dst // src))
                    mgr.req_to_decode_prefix_len = {}
                    mgr.transfer_infos = {}
                    mgr.decode_kv_args_table = {
                        key: SimpleNamespace(dst_attn_tp_size=dst)
                        if mla
                        else SimpleNamespace(decode_tp_size=dst)
                        for key in infos
                    }

                    if not info_first:
                        sender = _make_sender(mgr)
                    for key, info in infos.items():
                        mgr._record_transfer_info(ROOM, key, info, len(infos))
                    if info_first:
                        sender = _make_sender(mgr)
                    mgr.transfer_infos.clear()
                    sender._record_transfer_indices([1], [[1], [2]])
                    self.assertEqual(
                        sender.get_transfer_metric().transfer_total_bytes,
                        KV_ITEM_LENS_SUM * (len(infos) if mla else 1)
                        + copies * (512 + 256),
                    )

    def test_mla_scales_kv_and_state_bytes_by_fan_out(self):
        # CP rank 0 replicates to 4 decode TP ranks; both kv and state scale.
        mgr = _make_kv_mgr(is_mla_backend=True)
        sender = _make_sender(mgr)

        mgr.resolve_kv_replica_factor(_room(4))
        self.assertEqual(mgr._kv_replica_factor, 4)

        sender._record_transfer_indices(
            np.arange(8, dtype=np.int32),
            [np.arange(5, dtype=np.int32), np.arange(1, dtype=np.int32)],
        )
        expected = (8 * KV_ITEM_LENS_SUM + 5 * 7 + 1 * 2) * 4
        self.assertEqual(sender.get_transfer_metric().transfer_total_bytes, expected)


if __name__ == "__main__":
    unittest.main()
