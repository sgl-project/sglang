"""Unit tests for bounded priority-chunk HiCache prefetch."""

from __future__ import annotations

import threading
import time
import unittest
from queue import Queue
from types import SimpleNamespace

import torch

from sglang.srt.managers.cache_controller import HiCacheController, PrefetchAck


class _FakePrefetchOp:
    def __init__(self, rid: str, num_pages: int, *, terminated: bool = False):
        self.request_id = rid
        self.hash_value = [f"{rid}_p{i}" for i in range(num_pages)]
        self.host_indices = torch.arange(num_pages * 128, dtype=torch.int64)
        self.prefix_keys = ["root"]
        self.pool_transfers = []
        self._terminated = terminated

    def is_terminated(self) -> bool:
        return self._terminated


class TestPriorityChunkPrefetch(unittest.TestCase):
    def _run_rank(self, rank_id: int, ops: list[_FakePrefetchOp]):
        ctrl = object.__new__(HiCacheController)
        ctrl.page_size = 128
        ctrl.storage_backend = SimpleNamespace(supports_fused_kv_get_v2=True)
        ctrl.storage_stop_event = threading.Event()
        ctrl.prefetch_buffer = Queue()
        ctrl.prefetch_sync_queue = Queue()

        active = 0
        max_active = 0
        done_ops = 0
        lock = threading.Lock()
        started_chunks: list[tuple[str, int]] = []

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
                self.assertEqual(int(batch_host_indices.numel()), len(batch_hashes) * 128)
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

        orig_pt = HiCacheController._page_transfer

        def hybrid_pt(self_ctrl, op):
            nonlocal active, max_active, done_ops
            kv_pages = orig_pt(self_ctrl, op)
            # Simulate a non-KV sidecar read routed through the shared chunk executor.
            chunk_exec = getattr(self_ctrl, "_prefetch_chunk_executor", None)
            tls = getattr(self_ctrl, "_ack_sink_tls", None)
            op_seq = getattr(tls, "op_seq", 0) if tls is not None else 0

            def _sidecar_read():
                nonlocal active, max_active
                with lock:
                    active += 1
                    max_active = max(max_active, active)
                try:
                    time.sleep(0.005)
                finally:
                    with lock:
                        active -= 1

            if chunk_exec is not None:
                chunk_exec.submit((op_seq, 1 << 30), _sidecar_read).result()
            else:
                _sidecar_read()

            self_ctrl._emit_prefetch_ack(
                PrefetchAck(rid=op.request_id, operation=op, completed_tokens=None)
            )
            with lock:
                done_ops += 1
                if done_ops == len(ops):
                    ctrl.storage_stop_event.set()
                    ctrl.prefetch_buffer.put(None)
            return kv_pages

        ctrl._page_transfer_kv_batch = fake_kv_batch
        ctrl._page_transfer = hybrid_pt.__get__(ctrl, HiCacheController)

        for op in ops:
            ctrl.prefetch_buffer.put(op)
        ctrl.prefetch_io_aux_func()

        acks = []
        while not ctrl.prefetch_sync_queue.empty():
            acks.append(ctrl.prefetch_sync_queue.get())
        return acks, max_active, started_chunks

    def test_mixed_long_short_inverted_delays_partial_miss_and_sidecar_bound(self):
        # Mix a long head op (320p = 5 chunks) with short (32p), partial/full miss,
        # cancelled, and trailing long/short ops across two ranks with inverted delays.
        def make_ops():
            return [
                _FakePrefetchOp("long0", 320),
                _FakePrefetchOp("short1", 32),
                _FakePrefetchOp("med2", 130),
                _FakePrefetchOp("cancel3", 192, terminated=True),
                _FakePrefetchOp("short4", 40),
                _FakePrefetchOp("long5", 256),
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

        acks0, max0, started0 = results[0]
        acks1, max1, _ = results[1]

        # Strict concurrency bound <= 4 including non-KV sidecar reads.
        self.assertEqual(max0, 4)
        self.assertEqual(max1, 4)

        # Head long op fans out across all 4 workers first.
        self.assertTrue(all(rid == "long0" for rid, _ in started0[:4]))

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

        self.assertEqual(min_kv["long0"], [64 * 128, 94 * 128, 94 * 128, 94 * 128, 94 * 128])
        self.assertEqual(min_kv["short1"], [32 * 128])
        self.assertEqual(min_kv["med2"], [0, 0, 0])
        self.assertEqual(min_kv["cancel3"], [0, 0, 0])
        self.assertEqual(min_kv["short4"], [40 * 128])
        self.assertEqual(min_kv["long5"], [64 * 128, 128 * 128, 192 * 128, 256 * 128])

        # Hybrid sidecar ACK always strictly follows KV chunk ACKs and precedes completed_req.
        for rid in ["long0", "short1", "med2", "cancel3", "short4", "long5"]:
            op_acks = [
                (a.completed_tokens is not None, a.completed_req)
                for a in acks0
                if a.rid == rid
            ]
            self.assertEqual(op_acks[-2], (False, False))
            self.assertEqual(op_acks[-1], (False, True))
            self.assertTrue(all(is_kv and not done for is_kv, done in op_acks[:-2]))


if __name__ == "__main__":
    unittest.main()
