"""Unit tests for KV-transfer replication accounting in PD disaggregation.

In Prefill-CP + Decode-TP (e.g. prefill CP8, decode TP8), by default only prefill
CP rank 0 transfers, replicating its KV to every decode TP rank. get_transfer_metric()
must report bytes put on the wire (logical KV size x fan-out). The fan-out equals
required_dst_info_num -- a topological invariant -- so it is resolved once and cached
on the shared CommonKVManager.
"""

import unittest
from types import SimpleNamespace

import numpy as np

from sglang.srt.disaggregation.base.conn import KVTransferMetric, StateType
from sglang.srt.disaggregation.common.conn import CommonKVManager, CommonKVSender
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cpu_ci(est_time=9, stage="nightly", runner_config="cpu-intel-ut")

KV_ITEM_LENS_SUM = 100
# Two state components with different per-index sizes (7 and 2 bytes).
STATE_ITEM_LENS = [[3, 4], [2]]


def _room(fan_out):
    """A room of `fan_out` destinations, each reporting required_dst_info_num.

    All infos in a room report the same required_dst_info_num (the registration
    barrier waits until that many arrive), so the resolver reads it off any one.
    """
    return {
        f"sess{i}": SimpleNamespace(required_dst_info_num=fan_out)
        for i in range(fan_out)
    }


def _make_kv_mgr(is_mla_backend):
    """CommonKVManager bypassing __init__, wiring only the fields the path reads."""
    mgr = CommonKVManager.__new__(CommonKVManager)
    mgr.is_mla_backend = is_mla_backend
    mgr.kv_item_lens_sum = KV_ITEM_LENS_SUM
    mgr.kv_args = SimpleNamespace(
        state_item_lens=STATE_ITEM_LENS, state_types=[StateType.SWA, StateType.MAMBA]
    )
    mgr._kv_replica_factor = None if is_mla_backend else 1
    return mgr


class _ConcreteKVSender(CommonKVSender):
    """CommonKVSender is abstract: `poll` and `failure_exception` are backend
    duties, so it cannot be instantiated (not even via __new__, which enforces
    ABC completeness). This stub supplies them so the shared metric path can be
    exercised without pulling in a transfer backend.
    """

    def poll(self):
        raise NotImplementedError

    def failure_exception(self):
        raise NotImplementedError


def _make_sender(kv_mgr):
    """CommonKVSender bypassing __init__, wiring only the fields the path reads."""
    sender = _ConcreteKVSender.__new__(_ConcreteKVSender)
    sender._transfer_metric = KVTransferMetric()
    sender._transfer_num_kv_indices = 0
    sender._transfer_state_bytes = 0
    sender.kv_mgr = kv_mgr
    return sender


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
