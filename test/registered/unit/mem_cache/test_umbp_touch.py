"""Unit tests for touching the objects a UMBP load will read.

A lookup changes nothing in the store, so the objects a settled hit will read
are touched right before the read: by the direct linker when it queues a
layer-wise load, and by the HiCache prefetch thread once the ranks agree on the
hit. The store answers per key whether it still holds the object; without
an answer, a lookup does.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

import sglang.srt.mem_cache.unified_cache.unified_cache_linker as unified_cache_linker
from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.storage.umbp.umbp_direct_linker import (
    CHUNK_PAGES,
    UMBPDirectLinker,
)
from sglang.srt.mem_cache.unified_cache.components import ExternalLinkerLoadPhase
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    ExternalCacheHitMarker,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

HELD = unified_cache_linker._TouchVerdict.HELD
LOST = unified_cache_linker._TouchVerdict.LOST
FAILED = unified_cache_linker._TouchVerdict.FAILED


def make_linker(client, *, num_layers=1):
    linker = UMBPDirectLinker.__new__(UMBPDirectLinker)
    linker.num_layers = num_layers
    linker._stats = {
        "touch": 0,
        "touch_lookup": 0,
        "touch_lost": 0,
        "touch_keys": 0,
        "touch_seconds": 0.0,
    }
    linker.pool_group = SimpleNamespace(
        resolve_transfers=lambda transfers, allow_partial, allow_missing_kv: transfers
    )
    linker.pools = {
        PoolName.KV: SimpleNamespace(
            packed=True, components=[None], objects_per_page=1
        ),
        PoolName.SWA: SimpleNamespace(
            packed=True, components=[None], objects_per_page=1
        ),
    }
    linker.storage = SimpleNamespace(
        client=client,
        _get_hybrid_page_component_keys=lambda keys, transfer: (
            [f"{key}_{transfer.name}" for key in keys],
            1,
        ),
    )
    return linker


class TestDirectLinkerTouch(CustomTestCase):
    def test_touches_and_checks_exactly_the_keys_the_load_reads(self):
        client = mock.MagicMock()
        client.batch_touch_and_check.side_effect = lambda keys: [True] * len(keys)
        linker = make_linker(client)
        transfers = [
            PoolTransfer(name=PoolName.KV, keys=["a", "b", "c"]),
            PoolTransfer(name=PoolName.SWA, keys=["c"]),
        ]
        self.assertTrue(linker.touch_and_check("rid", transfers))
        # Tail first, so the head ends up the most recent.
        client.batch_touch_and_check.assert_called_once_with(
            ["c_swa", "c_kv", "b_kv", "a_kv"]
        )
        client.batch_exists.assert_not_called()
        self.assertEqual(linker._stats["touch"], 1)
        self.assertEqual(linker._stats["touch_keys"], 4)
        self.assertEqual(linker._stats["touch_lookup"], 0)

    def test_an_object_lost_since_the_lookup_refuses_the_load(self):
        client = mock.MagicMock()
        client.batch_touch_and_check.return_value = [True, False, True]
        linker = make_linker(client)
        transfers = [PoolTransfer(name=PoolName.KV, keys=["a", "b", "c"])]
        self.assertFalse(linker.touch_and_check("rid", transfers))
        client.batch_exists.assert_not_called()
        self.assertEqual(linker._stats["touch_lost"], 1)

    def test_an_empty_answer_is_checked_by_lookup(self):
        # An older server, or a failed call, answers with nothing.
        client = mock.MagicMock()
        client.batch_touch_and_check.return_value = []
        client.batch_exists.side_effect = lambda keys: [True] * len(keys)
        linker = make_linker(client)
        transfers = [PoolTransfer(name=PoolName.KV, keys=["a", "b"])]
        self.assertTrue(linker.touch_and_check("rid", transfers))
        client.batch_exists.assert_called_once_with(["b_kv", "a_kv"])
        self.assertEqual(linker._stats["touch_lookup"], 1)

    def test_a_client_without_touch_and_check_is_checked_by_lookup(self):
        client = mock.MagicMock(spec=["batch_exists"])
        client.batch_exists.return_value = [True, False]
        linker = make_linker(client)
        transfers = [PoolTransfer(name=PoolName.KV, keys=["a", "b"])]
        self.assertFalse(linker.touch_and_check("rid", transfers))
        self.assertEqual(linker._stats["touch_lost"], 1)

    def test_keys_go_in_chunks_and_stop_at_the_first_loss(self):
        client = mock.MagicMock()
        client.batch_touch_and_check.side_effect = [
            [True] * CHUNK_PAGES,
            [True] * (CHUNK_PAGES - 1) + [False],
            AssertionError("asked past the loss"),
        ]
        linker = make_linker(client)
        keys = [f"p{i}" for i in range(CHUNK_PAGES * 2 + 1)]
        # The first chunk sent is the tail.
        self.assertFalse(
            linker.touch_and_check("rid", [PoolTransfer(name=PoolName.KV, keys=keys)])
        )
        self.assertEqual(client.batch_touch_and_check.call_count, 2)
        first = client.batch_touch_and_check.call_args_list[0].args[0]
        self.assertEqual(first[0], f"p{CHUNK_PAGES * 2}_kv")

    def test_a_short_lookup_result_is_an_error(self):
        client = mock.MagicMock()
        client.batch_touch_and_check.return_value = []
        client.batch_exists.return_value = [True]
        linker = make_linker(client)
        transfers = [PoolTransfer(name=PoolName.KV, keys=["a", "b"])]
        with self.assertRaisesRegex(RuntimeError, "result-size mismatch"):
            linker.touch_and_check("rid", transfers)


def make_wrapper(*, touch, touches_loads=True, others=None):
    """``others`` is the verdict of the other ranks, MINed into this one's."""
    reduced = []

    def all_reduce(tensor, op):
        reduced.append((tensor.tolist(), op))
        if others is not None:
            tensor.copy_(torch.minimum(tensor, torch.tensor([others])))

    wrapper = unified_cache_linker.UnifiedCacheLinkerWrapper.__new__(
        unified_cache_linker.UnifiedCacheLinkerWrapper
    )
    wrapper.cache = SimpleNamespace(_all_reduce_attn_groups=all_reduce, page_size=2)
    wrapper.cache_linker = SimpleNamespace(
        touches_loads=touches_loads,
        touch_and_check=touch,
        load=mock.Mock(return_value=True),
    )
    wrapper.lost_touches = {}
    return wrapper, reduced


class TestWrapperTouchLoad(CustomTestCase):
    def test_a_linker_without_touch_costs_no_collective(self):
        wrapper, reduced = make_wrapper(
            touches_loads=False, touch=mock.Mock(side_effect=AssertionError)
        )
        self.assertEqual(wrapper._touch_load("rid", []), HELD)
        self.assertEqual(reduced, [])

    def test_every_rank_holding_everything_loads(self):
        wrapper, reduced = make_wrapper(touch=lambda rid, transfers: True)
        self.assertEqual(wrapper._touch_load("rid", []), HELD)
        self.assertEqual(reduced, [([HELD], torch.distributed.ReduceOp.MIN)])

    def test_a_loss_on_another_rank_matches_again(self):
        wrapper, _ = make_wrapper(touch=lambda rid, transfers: True, others=LOST)
        self.assertEqual(wrapper._touch_load("rid", []), LOST)
        self.assertEqual(wrapper.lost_touches, {"rid": 1})

    def test_a_hit_that_keeps_losing_objects_loads_nothing(self):
        wrapper, _ = make_wrapper(touch=lambda rid, transfers: False)
        attempts = unified_cache_linker._TOUCH_ATTEMPTS
        verdicts = [wrapper._touch_load("rid", []) for _ in range(attempts)]
        self.assertEqual(verdicts, [LOST] * (attempts - 1) + [FAILED])
        self.assertEqual(wrapper.lost_touches, {})

    def test_a_held_touch_forgets_earlier_losses(self):
        wrapper, _ = make_wrapper(touch=lambda rid, transfers: True)
        wrapper.lost_touches["rid"] = 2
        self.assertEqual(wrapper._touch_load("rid", []), HELD)
        self.assertEqual(wrapper.lost_touches, {})

    def test_a_failing_touch_still_joins_the_collective_and_loads_nothing(self):
        wrapper, reduced = make_wrapper(
            touch=mock.Mock(side_effect=RuntimeError("rpc"))
        )
        self.assertEqual(wrapper._touch_load("rid", []), FAILED)
        self.assertEqual(reduced, [([FAILED], torch.distributed.ReduceOp.MIN)])


class TestLoadBackTouch(CustomTestCase):
    """What ``load_back`` hands the scheduler for each agreed verdict."""

    def load_back(self, verdict):
        wrapper, _ = make_wrapper(touch=lambda rid, transfers: verdict == HELD)
        if verdict == FAILED:
            wrapper.cache_linker.touch_and_check = mock.Mock(
                side_effect=RuntimeError("rpc")
            )
        phases = []
        transfer = PoolTransfer(
            name=PoolName.KV, keys=["h0"], device_indices=torch.tensor([7, 8])
        )
        component = SimpleNamespace(
            build_external_linker_transfer=lambda phase, node, keys: transfer,
            update_external_linker_load=lambda phase, req, full, t, prefix_len: (
                phases.append(phase) or t
            ),
        )
        wrapper._components = (component,)
        wrapper._skipped_windows = ()
        wrapper.hit_markers = {
            "rid": ExternalCacheHitMarker(tail_hashes=["h0"], device_hit_len=0)
        }
        wrapper.private_load_indices = {}
        wrapper.inflight_load_rids = []
        req = SimpleNamespace(rid="rid", last_node="node", swa_branching_seqlen=None)
        return wrapper.load_back(req), phases, wrapper

    def test_held_queues_the_load(self):
        result, phases, wrapper = self.load_back(HELD)
        self.assertEqual(result, (2, "node"))
        self.assertEqual(phases, [ExternalLinkerLoadPhase.PREPARE])
        wrapper.cache_linker.load.assert_called_once()

    def test_lost_undoes_the_load_and_asks_admission_to_retry(self):
        result, phases, wrapper = self.load_back(LOST)
        self.assertIsNone(result)
        self.assertEqual(phases, [ExternalLinkerLoadPhase.ABORT])
        wrapper.cache_linker.load.assert_not_called()

    def test_failed_recomputes(self):
        result, phases, wrapper = self.load_back(FAILED)
        self.assertEqual(result, (0, "node"))
        self.assertEqual(phases, [ExternalLinkerLoadPhase.ABORT])
        wrapper.cache_linker.load.assert_not_called()


class TestPrefetchTouch(CustomTestCase):
    PAGE = 4

    def make_controller(self, touch_hit, *, others=None, requery=None):
        """``others`` is the verdict of the other ranks; ``requery`` the
        rank-agreed hit counts of each query that runs again."""
        reduced = []

        def all_reduce(tensor, op, groups):
            reduced.append(tensor.item())
            if others is not None:
                tensor.fill_(min(tensor.item(), others))

        controller = HiCacheController.__new__(HiCacheController)
        controller.page_size = self.PAGE
        controller.prefetch_threshold = self.PAGE
        controller.prefetch_hits_sync_groups = ["group"]
        controller._all_reduce = all_reduce
        backend = type("Backend", (), {})
        if touch_hit is not None:
            backend.touch_hit = lambda self, keys, transfers: touch_hit(keys, transfers)
        controller.storage_backend = backend()
        counts = iter(requery or [])

        def query(operation):
            count = next(counts)
            return [f"h{i}" for i in range(count // self.PAGE)], count

        controller._storage_hit_query = mock.Mock(side_effect=query)
        controller._sync_prefetch_hit_query = lambda operation, count: count
        return controller, reduced

    @staticmethod
    def operation():
        return SimpleNamespace(request_id="r", pool_transfers=None)

    def test_a_backend_without_touch_leaves_the_hit_alone(self):
        controller, reduced = self.make_controller(None)
        hashes = ["h0", "h1", "h2"]
        self.assertEqual(
            controller._touch_prefetch_hit(self.operation(), hashes, 12), (hashes, 12)
        )
        self.assertEqual(reduced, [])

    def test_a_mock_backend_does_not_opt_in(self):
        controller, reduced = self.make_controller(None)
        controller.storage_backend = mock.Mock()
        self.assertEqual(
            controller._touch_prefetch_hit(self.operation(), ["h0"], 4), (["h0"], 4)
        )
        self.assertEqual(reduced, [])

    def test_a_hit_below_the_prefetch_threshold_is_not_touched(self):
        controller, reduced = self.make_controller(
            mock.Mock(side_effect=AssertionError)
        )
        controller.prefetch_threshold = 8
        self.assertEqual(
            controller._touch_prefetch_hit(self.operation(), ["h0"], 4), (["h0"], 4)
        )
        self.assertEqual(reduced, [])

    def test_a_miss_is_not_touched_or_reduced(self):
        controller, reduced = self.make_controller(
            mock.Mock(side_effect=AssertionError)
        )
        self.assertEqual(
            controller._touch_prefetch_hit(self.operation(), [], 0), ([], 0)
        )
        self.assertEqual(reduced, [])

    def test_the_settled_hit_is_touched_once(self):
        touch_hit = mock.Mock(return_value=True)
        controller, reduced = self.make_controller(touch_hit)
        hashes = ["h0", "h1", "h2", "h3"]
        self.assertEqual(
            controller._touch_prefetch_hit(self.operation(), hashes, 12)[1], 12
        )
        touch_hit.assert_called_once_with(["h0", "h1", "h2"], None)
        self.assertEqual(reduced, [2])
        controller._storage_hit_query.assert_not_called()

    def test_a_short_touch_queries_again_and_touches_the_shorter_hit(self):
        touch_hit = mock.Mock(side_effect=[False, True])
        controller, _ = self.make_controller(touch_hit, requery=[8])
        hashes, count = controller._touch_prefetch_hit(
            self.operation(), ["h0", "h1", "h2"], 12
        )
        self.assertEqual(count, 8)
        self.assertEqual(
            touch_hit.call_args_list,
            [mock.call(["h0", "h1", "h2"], None), mock.call(["h0", "h1"], None)],
        )

    def test_a_short_touch_on_another_rank_queries_again_here_too(self):
        controller, _ = self.make_controller(
            mock.Mock(return_value=True), others=1, requery=[4, 4]
        )
        # The agreed query then keeps the shorter hit.
        self.assertEqual(
            controller._touch_prefetch_hit(self.operation(), ["h0", "h1"], 8)[1], 4
        )
        self.assertEqual(controller._storage_hit_query.call_count, 2)

    def test_a_short_touch_with_nothing_lost_keeps_the_hit(self):
        controller, _ = self.make_controller(
            mock.Mock(return_value=False), requery=[16]
        )
        self.assertEqual(
            controller._touch_prefetch_hit(self.operation(), ["h0", "h1", "h2"], 12)[1],
            12,
        )

    def test_a_hit_that_keeps_losing_objects_loads_nothing(self):
        touch_hit = mock.Mock(return_value=False)
        controller, _ = self.make_controller(touch_hit, requery=[12, 8, 4])
        self.assertEqual(
            controller._touch_prefetch_hit(
                self.operation(), ["h0", "h1", "h2", "h3"], 16
            )[1],
            0,
        )
        self.assertEqual(touch_hit.call_count, 3)

    def test_a_failing_touch_still_joins_the_reduce_and_loads_nothing(self):
        controller, reduced = self.make_controller(
            mock.Mock(side_effect=RuntimeError("rpc"))
        )
        self.assertEqual(
            controller._touch_prefetch_hit(self.operation(), ["h0"], 4)[1], 0
        )
        self.assertEqual(reduced, [0])
        controller._storage_hit_query.assert_not_called()


if __name__ == "__main__":
    unittest.main()
