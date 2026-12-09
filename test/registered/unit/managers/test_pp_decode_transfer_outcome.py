"""PP consensus on the outcome of PD decode KV transfers.

Each PP stage of a disaggregated decode receives the KV of its own layers. A
prefill abort that lands after the first prefill stage finished sending fails
only the later decode stages, so the stages must agree not only on which
transfers concluded but also on whether each one failed, and a failure on one
stage must reach every stage down the release chain.
"""

import os
import tempfile
import unittest
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.common.conn import KVTransferError
from sglang.srt.disaggregation.decode import DecodeTransferQueue
from sglang.srt.distributed import communication_op
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
)
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq, decode_queue, leaving_retirer
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def _stage(first_rank: bool, succeeded, failed, prev=None):
    """A PP stage whose own receivers report `succeeded` / `failed` rids."""
    return SimpleNamespace(
        pp_group=SimpleNamespace(is_first_rank=first_rank),
        disagg_decode_transfer_queue=SimpleNamespace(
            queue=decode_queue(ListKind.PD_RECEIVING)
        ),
        get_rids=lambda queue, is_send, *groups: (list(succeeded), list(failed)),
        _pp_recv_pyobj_from_prev_stage=lambda: prev,
    )


def _consensus(stage):
    return SchedulerPPMixin._pp_pd_get_decode_transferred_ids(stage)


class TestPPDecodeTransferOutcomeConsensus(CustomTestCase):
    def test_first_stage_reports_its_own_outcomes(self):
        stage = _stage(first_rank=True, succeeded=["a"], failed=["b"])
        self.assertEqual(_consensus(stage), {"a": False, "b": True})

    def test_failure_on_any_stage_fails_the_transfer_on_every_stage(self):
        stage1 = _stage(
            first_rank=False,
            succeeded=["c"],
            failed=["r"],
            prev={"r": False, "c": False},
        )
        self.assertEqual(_consensus(stage1), {"r": True, "c": False})
        stage2 = _stage(first_rank=False, succeeded=["r"], failed=[], prev={"r": True})
        self.assertEqual(_consensus(stage2), {"r": True})

    def test_only_transfers_concluded_on_every_stage_are_released(self):
        stage = _stage(
            first_rank=False, succeeded=["a", "b"], failed=[], prev={"b": False}
        )
        self.assertEqual(_consensus(stage), {"b": False})

    def test_empty_previous_consensus_releases_nothing(self):
        stage = _stage(first_rank=False, succeeded=["a"], failed=[], prev={})
        self.assertEqual(_consensus(stage), {})


class _GlooStage(SchedulerPPMixin):
    """A PD decode PP stage with only what the transfer consensus, its release
    and their transport read; it keeps what the transport last delivered and
    in how many messages."""

    def __init__(self, stage, failed):
        self.pp_group = SimpleNamespace(
            is_first_rank=stage == 0, is_last_rank=stage == 1
        )
        self.world_group = SimpleNamespace(cpu_group=dist.group.WORLD)
        self.disagg_decode_transfer_queue = SimpleNamespace(
            queue=decode_queue(ListKind.PD_RECEIVING)
        )
        self.failed = failed

    def get_rids(self, queue, is_send, *groups):
        return [], list(self.failed)

    def _pp_recv_pyobj_from_prev_stage(self, tag=0):
        with (
            patch.object(dist, "irecv", wraps=dist.irecv) as irecv,
            patch.object(dist, "broadcast", wraps=dist.broadcast) as broadcast,
        ):
            self.received = super()._pp_recv_pyobj_from_prev_stage(tag)
        # Taken from the previous stage, and passed on in the attention TP group.
        self.messages = (irecv.call_count, broadcast.call_count)
        return self.received


def _pp2_attn_tp2_worker(rank, store_path):
    """One rank of PP2 x attention TP2: the transfer consensus goes to stage 1
    and its release back to stage 0, over the real point_to_point_pyobj and the
    real broadcast_pyobj under attn_cp_tp_broadcast_pyobj (the two attention
    group lookups stand in for the parallel state, over real gloo subgroups)."""
    store = dist.FileStore(store_path, 4)
    dist.init_process_group(
        "gloo", store=store, rank=rank, world_size=4, timeout=timedelta(seconds=60)
    )
    stage_groups = [dist.new_group(ranks) for ranks in ([0, 1], [2, 3])]
    stage, attn_tp_rank = divmod(rank, 2)
    attn_tp_group = SimpleNamespace(
        world_size=2,
        rank_in_group=attn_tp_rank,
        rank=rank,
        ranks=[2 * stage, 2 * stage + 1],
        cpu_group=stage_groups[stage],
    )
    attn_cp_group = SimpleNamespace(
        world_size=1, rank_in_group=0, rank=rank, ranks=[rank]
    )
    with (
        published_topology(
            role="scheduler", ranks={"world_rank": rank}, tp_size=2, pp_size=2
        ),
        patch.object(communication_op, "get_attn_tp_group", return_value=attn_tp_group),
        patch.object(communication_op, "get_attn_cp_group", return_value=attn_cp_group),
    ):
        # No transfer concluded, one failed, none again.
        for failed in ([], ["r"], []):
            node = _GlooStage(stage, failed)
            expected = dict.fromkeys(failed, True)
            # An empty consensus is a lone size; one with rids, a size and a
            # payload. Only the attention TP 0 rank talks to the other stage.
            sizes = 2 if expected else 1
            consensus = SchedulerPPMixin._pp_pd_get_decode_transferred_ids(node)
            assert consensus == expected, (rank, consensus)
            if stage == 0:
                works = node._pp_send_pyobj_to_next_stage(consensus, async_send=True)
                node._pp_recv_pyobj_from_prev_stage()
            else:
                works, _ = SchedulerPPMixin._pp_pd_send_consensus_release_ids(
                    node, [object()], 0, None, consensus
                )
            received, messages = node.received, node.messages
            assert type(received) is dict and received == expected, (rank, received)
            assert messages == (sizes * (1 - attn_tp_rank), sizes), (rank, messages)
            assert len(works) == sizes * (1 - attn_tp_rank), (rank, works)
            for work in works:
                work.wait()
            # A plain empty list is a lone size too and arrives as [].
            if stage == 0:
                works = node._pp_send_pyobj_to_next_stage([], async_send=True)
                assert len(works) == 1 - attn_tp_rank, (rank, works)
                for work in works:
                    work.wait()
            else:
                assert node._pp_recv_pyobj_from_prev_stage() == [], (rank,)
                assert node.messages == (1 - attn_tp_rank, 1), (rank, node.messages)
    dist.barrier()
    dist.destroy_process_group()


class TestPPDecodeTransferConsensusOnGloo(CustomTestCase):
    def test_consensus_reaches_every_stage_and_attention_rank_as_sent(self):
        """The consensus is a dict, empty when no transfer concluded; both
        attention TP ranks of the receiving stage get it as a dict, not as [],
        and the empty one still in a single message per transport."""
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(
                _pp2_attn_tp2_worker,
                args=(os.path.join(tmp, "store"),),
                nprocs=4,
                join=True,
            )


class _Receiver:
    def __init__(self, poll):
        self._poll = poll
        self.abort_notified = False
        self.cleared = False

    def poll(self):
        return self._poll

    def clear(self):
        self.cleared = True

    def failure_exception(self):
        raise KVTransferError(
            7, "Failed due to an unknown reason from another rank", True
        )


def _decode_req(rid, poll):
    return SimpleNamespace(
        req=FakeReq(
            rid=rid, bootstrap_room=7, return_logprob=False, finished_reason=None
        ),
        kv_receiver=_Receiver(poll),
        metadata_buffer_index=1,
        hicache_restore_status=None,
        host_staged=False,
        pending_metadata=None,
    )


def _transfer_queue(decode_reqs):
    queue = DecodeTransferQueue.__new__(DecodeTransferQueue)
    queue.queue = decode_queue(ListKind.PD_RECEIVING, decode_reqs)
    queue.enable_staging = False
    queue.enable_host_receive = False
    queue.enable_deferred_kv_release = False
    queue.gloo_group = MagicMock()
    queue.req_to_metadata_buffer_idx_allocator = MagicMock()
    queue.tp_rank = 0
    queue.tree_cache = MagicMock()
    queue.metadata_buffers = MagicMock()
    queue._clean_hicache_prefetch_resources = MagicMock()
    queue._commit_transfer_to_req = MagicMock()
    queue._record_transfer_failure = MagicMock()
    queue.request_retirer = leaving_retirer()
    queue.scheduler = SimpleNamespace(
        enable_decode_hicache=False,
        enable_hisparse=False,
        metrics_reporter=SimpleNamespace(enable_metrics=False),
        output_streamer=SimpleNamespace(stream_output=MagicMock()),
    )
    return queue


class _PopTransferredCase(CustomTestCase):
    def setUp(self):
        super().setUp()
        # The release collective sizes itself from the gloo group; answer as one rank.
        for target, kwargs in (
            ("torch.distributed.get_world_size", {"return_value": 1}),
            (
                "sglang.srt.disaggregation.decode.poll_and_all_reduce",
                {
                    "side_effect": lambda pollers, group, **kw: [
                        p.poll() for p in pollers
                    ]
                },
            ),
            ("sglang.srt.disaggregation.decode.prepare_abort", {}),
        ):
            patcher = patch(target, **kwargs)
            patcher.start()
            self.addCleanup(patcher.stop)


class TestPopTransferredFollowsConsensusOutcome(_PopTransferredCase):
    def test_consensus_failure_overrides_a_local_success(self):
        admitted = _decode_req("s", KVPoll.Success)
        failed_elsewhere = _decode_req("f", KVPoll.Success)
        not_yet_agreed = _decode_req("h", KVPoll.Success)
        queue = _transfer_queue([admitted, failed_elsewhere, not_yet_agreed])

        reqs, outcomes = queue.move_transferred_with_outcomes(
            IndexedReqList(ListKind.WAITING), {"s": False, "f": True}
        )

        self.assertEqual(reqs, [admitted.req])
        self.assertEqual(outcomes, {"s": False, "f": True})
        self.assertEqual(list(queue.queue.items()), [not_yet_agreed])
        queue._commit_transfer_to_req.assert_called_once_with(admitted)
        queue.request_retirer.release.assert_called_once_with(
            failed_elsewhere.req, checkpoint=False
        )
        queue._record_transfer_failure.assert_called_once_with(
            "Failed due to an unknown reason from another rank"
        )

    def test_local_failure_is_reported_downstream(self):
        failed_here = _decode_req("f", KVPoll.Failed)
        queue = _transfer_queue([failed_here])

        reqs, outcomes = queue.move_transferred_with_outcomes(
            IndexedReqList(ListKind.WAITING), {"f": False}
        )

        self.assertEqual(reqs, [])
        self.assertEqual(outcomes, {"f": True})
        self.assertEqual(list(queue.queue.items()), [])

    def test_non_pp_path_keeps_the_request_list(self):
        admitted = _decode_req("s", KVPoll.Success)
        queue = _transfer_queue([admitted])
        self.assertEqual(
            queue.move_transferred(IndexedReqList(ListKind.WAITING)), [admitted.req]
        )


class TestHostStagedLandedCount(_PopTransferredCase):
    """Host-staged transfers whose KV landed but that the device does not admit
    are counted for /v1/loads; the count covers only the last pass."""

    def _host_queue(self, admit: bool):
        landed = _decode_req("l", KVPoll.Success)
        landed.host_staged = True
        pending = _decode_req("p", KVPoll.WaitingForInput)
        pending.host_staged = True
        queue = _transfer_queue([landed, pending])
        queue.enable_host_receive = True
        prealloc = MagicMock()
        prealloc.allocate_host_staged.return_value = admit
        queue.scheduler.disagg_decode_prealloc_queue = prealloc
        return queue, landed, pending

    def test_landed_transfer_the_device_refuses_is_counted(self):
        queue, landed, pending = self._host_queue(admit=False)
        self.assertEqual(queue.move_transferred(IndexedReqList(ListKind.WAITING)), [])
        self.assertEqual(queue.num_host_staged_landed, 1)
        self.assertEqual(list(queue.queue.items()), [landed, pending])

    def test_admitted_transfer_is_not_counted(self):
        queue, landed, pending = self._host_queue(admit=True)
        self.assertEqual(
            queue.move_transferred(IndexedReqList(ListKind.WAITING)), [landed.req]
        )
        self.assertEqual(queue.num_host_staged_landed, 0)
        self.assertEqual(list(queue.queue.items()), [pending])


if __name__ == "__main__":
    unittest.main()
