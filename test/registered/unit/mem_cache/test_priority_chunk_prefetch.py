"""Unit tests for bounded priority-chunk HiCache prefetch."""

from __future__ import annotations

import threading
import time
import unittest
from queue import Queue
from types import SimpleNamespace

import torch

from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)


class _FakePrefetchOp:
    def __init__(self, rid: str, num_pages: int, *, terminated: bool = False):
        self.request_id = rid
        self.hash_value = [f"{rid}_p{i}" for i in range(num_pages)]
        self.host_indices = torch.arange(num_pages * 128, dtype=torch.int64)
        self.prefix_keys = ["root"]
        self.sidecar_hash_values = None
        self.sidecar_hit_pages = 0
        self.pool_transfers = [
            PoolTransfer(
                name=PoolName.MAMBA,
                host_indices=torch.arange(2, dtype=torch.int64),
                keys=[f"{rid}_mamba_0"],
                indices_from_pool=None,
            )
        ]
        self._terminated = terminated

    def is_terminated(self) -> bool:
        return self._terminated


class TestPriorityChunkPrefetch(unittest.TestCase):
    def _run_rank(self, rank_id: int, ops: list[_FakePrefetchOp]):
        ctrl = object.__new__(HybridCacheController)
        ctrl.page_size = 128
        ctrl.storage_stop_event = threading.Event()
        ctrl.prefetch_buffer = Queue()
        ctrl.prefetch_sync_queue = Queue()
        ctrl.pp_prefetch_command_thread = None

        active = 0
        max_active = 0
        sidecar_calls = 0
        done_ops = 0
        lock = threading.Lock()
        started_chunks: list[tuple[str, int]] = []

        def fake_batch_get_v2(transfers, extra_info=None):
            nonlocal active, max_active, sidecar_calls
            with lock:
                active += 1
                max_active = max(max_active, active)
                sidecar_calls += 1
            try:
                # Long enough to overlap with concurrent KV chunk reads if
                # _page_transfer_sidecar bypassed _prefetch_chunk_executor.
                time.sleep(0.03)
                return {t.name: [True] * len(t.keys or []) for t in transfers}
            finally:
                with lock:
                    active -= 1

        ctrl.storage_backend = SimpleNamespace(
            supports_fused_kv_get_v2=True,
            batch_get_v2=fake_batch_get_v2,
        )

        def fake_kv_batch(op, batch_hashes, batch_host_indices, extra_info, kv_derived):
            nonlocal active, max_active
            chunk_idx = int(batch_hashes[0].split("_p")[1]) // 64
            with lock:
                active += 1
                max_active = max(max_active, active)
                started_chunks.append((op.request_id, chunk_idx))
            try:
                expected_prefix = ["root"] + op.hash_value[: chunk_idx * 64]
                self.assertEqual(extra_info.prefix_keys, expected_prefix)
                self.assertEqual(
                    int(batch_host_indices.numel()), len(batch_hashes) * 128
                )
                # Inverted chunk delays between rank 0 and rank 1.
                delay = (
                    (0.036 - 0.006 * (chunk_idx % 5))
                    if rank_id == 0
                    else (0.006 * (chunk_idx % 5) + 0.004)
                )
                time.sleep(delay)
                if op.request_id == "long0" and chunk_idx == 1 and rank_id == 1:
                    return 30
                if op.request_id == "med2" and chunk_idx == 0 and rank_id == 0:
                    return 0
                return len(batch_hashes)
            finally:
                with lock:
                    active -= 1

        ctrl._page_transfer_kv_batch = fake_kv_batch
        ctrl._sync_trailing_keys = lambda *a, **kw: None
        ctrl._resolve_sidecar_nonkv_derived_pool_transfers = lambda *a, **kw: None

        def hybrid_page_transfer(self_ctrl, op):
            nonlocal done_ops
            kv_pages = HiCacheController._page_transfer(self_ctrl, op)
            # Exercise real HybridCacheController._page_transfer_sidecar!
            HybridCacheController._page_transfer_sidecar(self_ctrl, op, kv_pages)
            with lock:
                done_ops += 1
                if done_ops == len(ops):
                    ctrl.storage_stop_event.set()
                    ctrl.prefetch_buffer.put(None)
            return kv_pages

        ctrl._page_transfer = hybrid_page_transfer.__get__(ctrl, HybridCacheController)

        for op in ops:
            ctrl.prefetch_buffer.put(op)
        HiCacheController.prefetch_io_aux_func(ctrl)

        acks = []
        while not ctrl.prefetch_sync_queue.empty():
            acks.append(ctrl.prefetch_sync_queue.get())
        return acks, max_active, started_chunks, sidecar_calls

    def test_mixed_long_short_inverted_delays_partial_miss_and_real_sidecar_bound(self):
        # Put short0 (1 chunk -> hits real _page_transfer_sidecar immediately) right
        # before long1 (512p = 8 chunks occupying all 4 chunk workers) so any bypass
        # of _prefetch_chunk_executor in _page_transfer_sidecar spikes max_active >= 5.
        def make_ops():
            return [
                _FakePrefetchOp("short0", 32),
                _FakePrefetchOp("long1", 512),
                _FakePrefetchOp("long0", 320),
                _FakePrefetchOp("med2", 130),
                _FakePrefetchOp("cancel3", 192, terminated=True),
                _FakePrefetchOp("short4", 40),
            ]

        results = {}

        def target(rank_id: int):
            results[rank_id] = self._run_rank(rank_id, make_ops())

        t0 = threading.Thread(target=target, args=(0,))
        t1 = threading.Thread(target=target, args=(1,))
        t0.start()
        t1.start()
        t0.join()
        t1.join()

        acks0, max0, started0, sc0 = results[0]
        acks1, max1, _, sc1 = results[1]

        # Real _page_transfer_sidecar actually ran batch_get_v2 on full-KV-hit ops.
        self.assertGreaterEqual(sc0, 3)
        self.assertGreaterEqual(sc1, 3)

        # Strict aggregate concurrency bound <= 4 across KV chunks + real sidecar reads.
        self.assertEqual(max0, 4)
        self.assertEqual(max1, 4)

        # Identical (rid, is_kv_ack, completed_req) ACK stream across TP ranks.
        sig0 = [(a.rid, a.completed_tokens is not None, a.completed_req) for a in acks0]
        sig1 = [(a.rid, a.completed_tokens is not None, a.completed_req) for a in acks1]
        self.assertEqual(sig0, sig1)

        # Exact MIN-reduced contiguous prefixes per request.
        min_kv: dict[str, list[int]] = {}
        for a0, a1 in zip(acks0, acks1):
            if a0.completed_tokens is not None:
                min_kv.setdefault(a0.rid, []).append(
                    min(a0.completed_tokens, a1.completed_tokens)
                )

        self.assertEqual(min_kv["short0"], [32 * 128])
        self.assertEqual(min_kv["long1"], [64 * 128 * (i + 1) for i in range(8)])
        self.assertEqual(
            min_kv["long0"], [64 * 128, 94 * 128, 94 * 128, 94 * 128, 94 * 128]
        )
        self.assertEqual(min_kv["med2"], [0, 0, 0])
        self.assertEqual(min_kv["cancel3"], [0, 0, 0])
        self.assertEqual(min_kv["short4"], [40 * 128])

        # Real hybrid sidecar ACK strictly follows KV chunk ACKs and precedes completed_req.
        for rid in ["short0", "long1", "long0", "med2", "cancel3", "short4"]:
            op_acks = [
                (a.completed_tokens is not None, a.completed_req, a.pool_hits)
                for a in acks0
                if a.rid == rid
            ]
            self.assertEqual(op_acks[-2][:2], (False, False))
            self.assertEqual(op_acks[-1][:2], (False, True))
            self.assertTrue(
                all(is_kv and not done for is_kv, done, _ in op_acks[:-2])
            )
            if rid in ("short0", "long1", "short4"):
                self.assertEqual(op_acks[-2][2], {PoolName.MAMBA: 1})


if __name__ == "__main__":
    unittest.main()
