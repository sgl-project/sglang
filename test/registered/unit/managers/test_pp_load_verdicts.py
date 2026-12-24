"""PD prefill results held on every PP stage until the last stage's load verdict."""

import unittest
from collections import deque
from types import SimpleNamespace
from unittest import mock

from sglang.srt.distributed.pp_sync_window import PPSyncSendWindow
from sglang.srt.managers.scheduler_components import pp_load_verdicts
from sglang.srt.managers.scheduler_components.pp_load_verdicts import PPLoadVerdicts
from sglang.srt.managers.scheduler_pp_mixin import PPBatchMetadata
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=9, suite="base-a-test-cpu")

PP_SIZE = 3


class _Store:
    """One stage's PPConsensusStore. What the others put reaches the first stage
    only when the test delivers it."""

    def __init__(self, stores):
        self.values = {}
        self.delivered = {}
        self._stores = stores
        stores.append(self)

    def __setitem__(self, key, value):
        self.values[key] = value

    def pop(self, key, default=None):
        self.delivered.pop(key, None)
        return self.values.pop(key, default)

    def deliver(self, key):
        self.delivered[key] = self.values[key]

    def collect(self, key):
        return [self.values.get(key)] + [
            store.delivered.get(key) for store in self._stores[1:]
        ]


class _Link:
    """The pipeline's host channel: what a stage sends, the next one receives."""

    def __init__(self):
        self.inbox = [deque() for _ in range(PP_SIZE)]

    def group(self, rank):
        def send_object(data, dst, async_send, tag):
            self.inbox[dst].append((tag, data))
            return []

        def recv_object(src, tag):
            sent_tag, data = self.inbox[rank].popleft()
            assert (src, sent_tag) == (rank - 1, tag)
            return data

        return SimpleNamespace(send_object=send_object, recv_object=recv_object)


def _req(rid):
    return SimpleNamespace(rid=rid)


class _Pipeline:
    def __init__(self):
        self.stores, self.link = [], _Link()
        self.stages = [
            PPLoadVerdicts(
                _Store(self.stores),
                pp_group=self.link.group(rank),
                pp_rank=rank,
                pp_size=PP_SIZE,
                attn_cp_cpu_group=None,
                attn_tp_cpu_group=None,
                send_window=PPSyncSendWindow(4),
            )
            for rank in range(PP_SIZE)
        ]

    def hold(self, name, reqs, *, awaits=True):
        metadata = PPBatchMetadata(
            can_run_cuda_graph=False,
            linker_load_reqs=tuple(reqs) if awaits else None,
            pd_local_result=True,
        )
        for stage in self.stages:
            assert stage.must_hold(SimpleNamespace(reqs=reqs), metadata)
            stage.hold(SimpleNamespace(reqs=reqs), name, metadata)

    def settle(self):
        """One loop iteration; every stage must settle the same results."""
        settled = [
            [(held.result, failed) for held, failed in stage.settle()]
            for stage in self.stages
        ]
        assert settled == [settled[0]] * PP_SIZE, settled
        assert not any(self.link.inbox)
        return settled[0]


class TestPPLoadVerdicts(CustomTestCase):
    def setUp(self):
        super().setUp()
        patcher = mock.patch.object(
            pp_load_verdicts,
            "all_reduce_attn_tp_cp",
            side_effect=lambda states, *groups: states,
        )
        self.reduce = patcher.start()
        self.addCleanup(patcher.stop)
        self.pipeline = _Pipeline()
        self.last = self.pipeline.stages[-1]
        self.last_store = self.pipeline.stores[-1]

    def test_nothing_held_takes_no_round(self):
        self.assertEqual(self.pipeline.settle(), [])
        self.reduce.assert_not_called()

    def test_held_until_the_last_stage_has_answered(self):
        reqs = [_req("a"), _req("b"), _req("c")]
        self.last.publish(reqs, ["b"])
        self.pipeline.hold("first", reqs)
        self.assertEqual(self.pipeline.settle(), [])
        self.last_store.deliver("load-verdict-0")
        self.assertEqual(self.pipeline.settle(), [("first", ("b",))])
        self.assertEqual(self.pipeline.settle(), [])
        self.assertEqual(self.last_store.values, {})

    def test_results_settle_in_launch_order(self):
        for name in ("first", "second", "third"):
            reqs = [_req(name)]
            self.last.publish(reqs, [])
            self.pipeline.hold(name, reqs)
        self.last_store.deliver("load-verdict-1")
        self.assertEqual(self.pipeline.settle(), [])
        self.last_store.deliver("load-verdict-0")
        self.assertEqual(self.pipeline.settle(), [("first", ()), ("second", ())])
        self.last_store.deliver("load-verdict-2")
        self.assertEqual(self.pipeline.settle(), [("third", ())])

    def test_a_requests_later_chunk_keeps_its_place(self):
        chunked, other = _req("chunked"), _req("other")
        self.last.publish([chunked], ["chunked"])
        self.pipeline.hold("chunk 1", [chunked])
        no_verdict = PPBatchMetadata(can_run_cuda_graph=False, pd_local_result=True)
        for stage in self.pipeline.stages:
            self.assertTrue(stage.awaits(chunked))
            # A result of other requests does not wait.
            self.assertFalse(stage.must_hold(SimpleNamespace(reqs=[other]), no_verdict))
        self.pipeline.hold("chunk 2", [chunked, other], awaits=False)
        for stage in self.pipeline.stages:
            self.assertFalse(stage.awaits(other))
        self.last.publish([other], [])
        self.pipeline.hold("next", [other])
        self.assertEqual(self.pipeline.settle(), [])
        # The result between them takes no verdict of its own.
        self.last_store.deliver("load-verdict-0")
        self.assertEqual(
            self.pipeline.settle(), [("chunk 1", ("chunked",)), ("chunk 2", ())]
        )
        self.last_store.deliver("load-verdict-1")
        self.assertEqual(self.pipeline.settle(), [("next", ())])

    def test_only_a_local_result_awaits_a_verdict(self):
        reqs = (_req("a"),)
        for local, rows, awaits in (
            (True, reqs, True),
            (True, None, False),
            # The ring brings it.
            (False, reqs, False),
        ):
            with self.subTest(local=local, rows=rows):
                metadata = PPBatchMetadata(
                    can_run_cuda_graph=False,
                    linker_load_reqs=rows,
                    pd_local_result=local,
                )
                self.assertIs(metadata.awaits_load_verdict, awaits)

    def test_first_stage_ranks_agree(self):
        """A row pending on one rank keeps the result; one failed there fails it."""
        reqs = [_req("a"), _req("b")]
        self.last.publish(reqs, [])
        self.pipeline.hold("first", reqs)
        self.last_store.deliver("load-verdict-0")
        for peer, settled in (
            ([1, -1], []),
            ([0, 1], [("first", ("a",))]),
        ):
            self.reduce.side_effect = lambda states, *groups: [
                min(pair) for pair in zip(states, peer, strict=True)
            ]
            self.assertEqual(self.pipeline.settle(), settled)

    def test_verdict_names_every_row_a_batch_may_have(self):
        reqs = [_req(str(row)) for row in range(pp_load_verdicts.MAX_VERDICT_ROWS)]
        failed = tuple(req.rid for req in reqs[1:])
        self.last.publish(reqs, failed)
        self.assertLess(self.last_store.values["load-verdict-0"], 1 << 63)
        self.pipeline.hold("wide", reqs)
        self.last_store.deliver("load-verdict-0")
        self.assertEqual(self.pipeline.settle(), [("wide", failed)])


if __name__ == "__main__":
    unittest.main()
