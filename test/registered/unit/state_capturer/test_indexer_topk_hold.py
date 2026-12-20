"""A retracted request returns the indexer rows it captured before the retract."""

import gc
import os
import tempfile
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from sglang.srt.managers import schedule_batch
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.runtime_context import restore_context, snapshot_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.state_capturer import indexer_topk as mod
from sglang.srt.state_capturer.base import BaseTopkCapturer
from sglang.srt.state_capturer.routed_experts_forcing import (
    set_global_routed_experts_forcing,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

LAYERS, WIDTH, PROMPT = 2, 4, 6


class _PackedHostCache(mod.NvmeMmapHostCache):
    """Stores rows negated, as the Elias-Fano cache stores them packed."""

    def write_rows(self, out_cache_loc, topk, **kwargs):
        super().write_rows(out_cache_loc, -topk, **kwargs)


class _Engine:
    """One request's forwards: a row holds ``100 * pass + position``."""

    def __init__(self, tmp, cache_cls=mod.NvmeMmapHostCache):
        self.cache = cache_cls(
            256, LAYERS, WIDTH, "test", cache_dir=tmp, evict_interval_bytes=0
        )
        self.capturer = mod.IndexerTopkCapturer.__new__(mod.IndexerTopkCapturer)
        BaseTopkCapturer.__init__(
            self.capturer,
            256,
            1,
            LAYERS,
            WIDTH,
            "cpu",
            "test",
            allocate_device_cache=False,
            host_cache=self.cache,
        )
        self.pool = SimpleNamespace(
            req_to_token=torch.zeros((4, 64), dtype=torch.int32)
        )
        self.passes = 0
        self._next_slot = 1

    def request(self, *, start_len=0, return_indexer_topk=True):
        return Req(
            "rid",
            "",
            array("q", range(PROMPT)),
            SamplingParams(),
            return_indexer_topk=return_indexer_topk,
            routed_experts_start_len=start_len,
        )

    def prefill(self, req):
        """Compute every position of the request's tokens in a new pass."""
        self.passes += 1
        req.kv.req_pool_idx = self.passes
        self._forward(req, 0, PROMPT + len(req.output_ids))
        if not req.output_ids:
            req.output_ids.append(0)

    def decode(self, req, steps):
        for _ in range(steps):
            position = PROMPT + len(req.output_ids) - 1
            self._forward(req, position, position + 1)
            req.output_ids.append(0)

    def _forward(self, req, start, stop):
        slots = torch.arange(self._next_slot, self._next_slot + stop - start)
        self._next_slot += stop - start
        self.pool.req_to_token[req.kv.req_pool_idx, start:stop] = slots
        rows = torch.arange(start, stop, dtype=torch.int32) + 100 * self.passes
        self.cache.write_rows(slots, rows[:, None, None].expand(-1, LAYERS, WIDTH))
        req.kv.kv_committed_len = stop

    def retract(self, req):
        self.capturer.snapshot_on_retract(req, req_to_token=self.pool.req_to_token)
        # The freed slots are reused: their rows are no longer the request's.
        slots = self.pool.req_to_token[req.kv.req_pool_idx, : req.kv.kv_committed_len]
        self.cache.buffer[slots.long()] = 77
        req.kv.req_pool_idx = None
        req.kv.kv_committed_len = 0

    def collect(self, req, num_tokens=None):
        """Rows ``[start_len, n - 1)`` as the result processor collects them."""
        rows = self.capturer.get_topk(
            req_pool_idx=req.kv.req_pool_idx,
            seqlen=num_tokens or PROMPT + len(req.output_ids),
            req_to_token_pool=self.pool,
            start_len=req.routed_experts_start_len,
            held=req.held_indexer_topk,
        )
        # The rows leave as the cache stores them: their receiver unpacks them.
        if isinstance(self.cache, _PackedHostCache):
            rows = -rows
        self.assert_uniform(rows)
        return rows[:, 0, 0].tolist()

    @staticmethod
    def assert_uniform(rows):
        assert rows.shape[1:] == (LAYERS, WIDTH), rows.shape
        assert (rows == rows[:, :1, :1]).all()


class TestIndexerTopkHold(unittest.TestCase):
    def setUp(self):
        self.addCleanup(restore_context, snapshot_context())
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def engine(self, **kwargs):
        engine = _Engine(self.tmp.name, **kwargs)
        self.addCleanup(engine.cache.destroy)
        return engine

    def held_files(self):
        return [
            os.path.join(root, name)
            for root, _, names in os.walk(self.tmp.name)
            for name in names
            if name.endswith(".rows")
        ]

    def test_unretracted_request_returns_live_rows(self):
        engine = self.engine()
        req = engine.request(start_len=2)
        engine.prefill(req)
        engine.decode(req, 3)
        self.assertIsNone(req.held_indexer_topk)
        self.assertEqual(engine.collect(req), [100 + p for p in range(2, 9)])
        self.assertEqual(self.held_files(), [])

    def test_retracts_keep_the_rows_of_the_first_forward(self):
        for cache_cls in (mod.NvmeMmapHostCache, _PackedHostCache):
            with self.subTest(cache_cls=cache_cls.__name__):
                engine = self.engine(cache_cls=cache_cls)
                req = engine.request(start_len=2)
                engine.prefill(req)
                engine.decode(req, 3)  # 10 tokens: rows of positions 0..8 in pass 1
                engine.retract(req)
                held = req.held_indexer_topk
                self.assertEqual((held.start, held.end), (2, 9))

                engine.prefill(req)  # pass 2 recomputes positions 0..9
                engine.decode(req, 2)  # 12 tokens
                self.assertEqual(
                    engine.collect(req),
                    [100 + p for p in range(2, 9)] + [200 + p for p in (9, 10)],
                )

                # A second retract holds only the rows past the held ones.
                engine.retract(req)
                self.assertEqual((held.start, held.end), (2, 11))
                engine.prefill(req)  # pass 3
                engine.decode(req, 1)  # 13 tokens
                expected = (
                    [100 + p for p in range(2, 9)] + [200 + p for p in (9, 10)] + [311]
                )
                self.assertEqual(engine.collect(req), expected)
                # Output trimmed at a stop string: fewer rows than are held.
                self.assertEqual(engine.collect(req, num_tokens=8), expected[:5])
                self.assertEqual(engine.collect(req, num_tokens=2), [])

                files = self.held_files()
                self.assertEqual(len(files), 2)
                self.assertTrue(all(f.startswith(self.tmp.name) for f in files))
                del held
                req.held_indexer_topk = None
                gc.collect()
                self.assertEqual(self.held_files(), [])

    def test_snapshot_excludes_in_flight_rows(self):
        """Under overlap scheduling a retract can land while the request's last
        forward is in flight, before the capture writes its rows."""
        engine = self.engine()
        req = engine.request()
        engine.prefill(req)
        engine.decode(req, 2)  # 9 tokens
        engine._forward(req, 8, 9)  # launched, its token not yet appended
        engine.retract(req)
        self.assertEqual(req.held_indexer_topk.end, 8)

    def test_nothing_to_hold(self):
        engine = self.engine()
        # Not asked for the rows.
        req = engine.request(return_indexer_topk=False)
        engine.prefill(req)
        engine.decode(req, 2)
        engine.retract(req)
        self.assertIsNone(req.held_indexer_topk)
        # Retracted before its first token, and again without KV.
        req = engine.request()
        engine.prefill(req)
        del req.output_ids[:]
        engine.retract(req)
        req.output_ids.append(0)
        engine.retract(req)
        self.assertIsNone(req.held_indexer_topk)
        # Every computed row is below the start length.
        req = engine.request(start_len=PROMPT + 5)
        engine.prefill(req)
        engine.decode(req, 2)
        engine.retract(req)
        self.assertIsNone(req.held_indexer_topk)
        self.assertEqual(self.held_files(), [])

    def test_no_host_cache_on_this_rank(self):
        engine = self.engine()
        req = engine.request()
        engine.prefill(req)
        engine.decode(req, 2)
        engine.capturer.host_cache = None
        engine.capturer.snapshot_on_retract(req, req_to_token=engine.pool.req_to_token)
        self.assertIsNone(req.held_indexer_topk)

    def test_forcing_holds_the_rows_of_its_requests(self):
        """Routed-experts forcing holds the indexer rows of a session's request
        itself, and its re-prefill captures them again: nothing to hold here."""
        engine = self.engine()
        forcing = SimpleNamespace(indexer=engine.capturer)
        set_global_routed_experts_forcing(forcing)
        req = engine.request()
        engine.prefill(req)
        engine.decode(req, 2)
        req.routed_experts_forcing_state = object()
        engine.retract(req)
        self.assertIsNone(req.held_indexer_topk)
        # A request without a session key is not forced, nor is any request when
        # forcing does not replay the indexer.
        for state, indexer in ((None, engine.capturer), (object(), None)):
            forcing.indexer = indexer
            req = engine.request()
            engine.prefill(req)
            engine.decode(req, 2)
            req.routed_experts_forcing_state = state
            engine.retract(req)
            self.assertEqual(req.held_indexer_topk.end, 8)

    def test_destroy_removes_held_files(self):
        engine = self.engine()
        req = engine.request()
        engine.prefill(req)
        engine.decode(req, 2)
        engine.retract(req)
        self.assertEqual(len(self.held_files()), 1)
        engine.cache.destroy()
        self.assertEqual(self.held_files(), [])
        req.held_indexer_topk = None  # Its file went with the directory.
        gc.collect()

    def test_collecting_the_rows_removes_the_held_files(self):
        engine = self.engine()
        req = engine.request()
        engine.prefill(req)
        engine.decode(req, 2)
        engine.retract(req)
        engine.prefill(req)
        self.assertEqual(len(self.held_files()), 1)
        mod.set_global_indexer_capturer(engine.capturer)
        SchedulerBatchResultProcessor._maybe_collect_indexer_topk(
            SimpleNamespace(req_to_token_pool=engine.pool), req
        )
        self.assertEqual(
            req.indexer_topk[:, 0, 0].tolist(), [100 + p for p in range(8)]
        )
        self.assertEqual(self.held_files(), [])

    def test_elias_fano_rows_leave_as_unsigned_words(self):
        """What tells the rows' receiver to unpack them."""
        engine = self.engine()
        engine.capturer._ef = SimpleNamespace()
        req = engine.request()
        engine.prefill(req)
        engine.decode(req, 2)
        self.assertEqual(
            engine.capturer.get_topk(1, 8, engine.pool).dtype, torch.uint32
        )
        engine.retract(req)
        engine.prefill(req)
        mod.set_global_indexer_capturer(engine.capturer)
        SchedulerBatchResultProcessor._maybe_collect_indexer_topk(
            SimpleNamespace(req_to_token_pool=engine.pool), req
        )
        sent = req.indexer_topk.numpy()
        self.assertEqual(sent.dtype, np.uint32)
        self.assertEqual(sent[:, 0, 0].tolist(), [100 + p for p in range(8)])

    def test_forced_rows_are_checked_on_the_host(self):
        """The device unpacks them, and cannot raise on a row it cannot unpack."""
        words = mod._EliasFanoHostCache.WORDS
        engine = self.engine()
        cache = mod.NvmeMmapHostCache(
            8, LAYERS, words, "ef", cache_dir=self.tmp.name, evict_interval_bytes=0
        )
        self.addCleanup(cache.destroy)
        cache.write_rows(
            torch.arange(8),
            torch.arange(8, dtype=torch.int32)[:, None, None].expand(-1, LAYERS, words),
        )
        capturer = engine.capturer
        capturer.host_cache = cache
        capturer.num_indexer_layers = LAYERS
        capturer._ef = SimpleNamespace(check=Mock())
        self.assertEqual(capturer.stored_topk_size, words)

        path = cache.hold_rows(torch.tensor([5, 6, 7]))
        rows = capturer.read_held([(path, 1, 2)])
        self.assertEqual(rows.shape, (2, LAYERS, words))
        self.assertEqual(rows[:, 0, 0].tolist(), [6, 7])
        (checked,), _ = capturer._ef.check.call_args
        self.assertEqual(checked.shape, (2 * LAYERS, words))
        self.assertEqual(capturer.read_held([]).shape, (0, LAYERS, words))
        capturer._ef.check.assert_called_once()

        capturer._ef.check.side_effect = RuntimeError("Invalid indexer EF row 0")
        with self.assertRaisesRegex(RuntimeError, "Invalid indexer EF row"):
            capturer.read_held([(path, 0, 3)])
        with self.assertRaisesRegex(ValueError, "holds fewer than 4 rows"):
            capturer.read_held([(path, 2, 2)])
        # A slot outside the cache is no row of it.
        with self.assertRaises(IndexError):
            cache.read_rows(torch.tensor([-1]))

    def test_cache_counts_its_reads_and_writes(self):
        engine = self.engine()
        cache = engine.cache
        req = engine.request()
        engine.prefill(req)  # one write of six rows
        engine.collect(req)
        path = cache.hold_rows(torch.tensor([1, 2]))
        cache.read_held_rows(
            path, 0, 2, out=torch.empty((2, LAYERS, WIDTH), dtype=torch.int32)
        )
        cache._ops_logged_at = 0.0
        with self.assertLogs(mod.logger, "INFO") as logs:
            cache.evict_page_cache()
        self.assertEqual(
            cache._op_calls,
            {
                "write_rows": 1,
                "evict_page_cache": 1,
                "read_rows": 1,
                "read_held_rows": 1,
            },
        )
        self.assertRegex(logs.output[-1], r"has spent .* s in 1 write_rows, ")

    def test_release_req_snapshots_before_the_release(self):
        engine = self.engine()
        req = engine.request()
        engine.prefill(req)
        engine.decode(req, 2)
        mod.set_global_indexer_capturer(engine.capturer)

        def retract(retracted, *, offload_kv):
            self.assertEqual(retracted.held_indexer_topk.end, 8)
            engine.retract(retracted)
            return True

        tree_cache = SimpleNamespace(req_to_token_pool=engine.pool)
        with patch.object(schedule_batch, "evict_from_tree_cache"):
            schedule_batch.release_req(
                req=req,
                remaing_req_count=0,
                tree_cache=tree_cache,
                request_retirer=SimpleNamespace(retract=retract),
            )
        # The reset keeps the held rows; only the collected ones are dropped.
        self.assertEqual(req.held_indexer_topk.end, 8)
        self.assertIsNone(req.indexer_topk)
        engine.prefill(req)
        self.assertEqual(engine.collect(req), [100 + p for p in range(8)])

        # An input_embeds request restarts its generation: the rows held for the
        # discarded tokens go with them.
        req.input_embeds = [[0.0]]
        with patch.object(schedule_batch, "evict_from_tree_cache"):
            schedule_batch.release_req(
                req=req,
                remaing_req_count=0,
                tree_cache=tree_cache,
                request_retirer=SimpleNamespace(
                    retract=lambda retracted, *, offload_kv: engine.retract(retracted)
                ),
            )
        self.assertEqual(len(req.output_ids), 0)
        self.assertIsNone(req.held_indexer_topk)
        gc.collect()
        self.assertEqual(self.held_files(), [])
        engine.prefill(req)
        engine.decode(req, 2)
        self.assertEqual(engine.collect(req), [300 + p for p in range(8)])


if __name__ == "__main__":
    unittest.main()
