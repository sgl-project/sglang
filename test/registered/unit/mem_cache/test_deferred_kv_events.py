"""Unit tests for deferred KV-event hashing and Rust event unpacking."""

import array
import sys
import threading
import time
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import zmq

from sglang.srt.disaggregation.kv_events import (
    BlockRemoved,
    BlockStored,
    DeferredKVEventBatch,
    KVEventBatch,
    StorageMedium,
    ZmqEventPublisher,
)
from sglang.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams
from sglang.srt.mem_cache.events import (
    KvEventLoraNames,
    _DeferredHashChain,
    _DeferredHashSlice,
)
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class TestDeferredKvEvents(unittest.TestCase):
    def test_deferred_batch_materializes_on_publisher_thread(self):
        ctx = zmq.Context.instance()
        pub = ZmqEventPublisher(
            attn_dp_rank=0,
            endpoint="tcp://127.0.0.1:0",
            replay_endpoint=None,
            bind=True,
        )
        self.addCleanup(pub.shutdown)
        self.assertTrue(pub.supports_deferred_publish)

        sub = ctx.socket(zmq.SUB)
        sub.setsockopt(zmq.SUBSCRIBE, b"")
        sub.setsockopt(zmq.RCVTIMEO, 3000)
        sub.connect(pub._local_pub_endpoint)
        self.addCleanup(sub.close, linger=0)
        time.sleep(0.15)

        called_threads = []

        def materialize():
            called_threads.append(threading.current_thread().name)
            return [
                BlockStored(
                    block_hashes=[42],
                    parent_block_hash=None,
                    token_ids=[1, 2, 3, 4],
                    block_size=4,
                    lora_id=None,
                    medium=StorageMedium.GPU,
                )
            ]

        pub.publish(DeferredKVEventBatch(materialize, ts=123.5))
        pub.publish(DeferredKVEventBatch(lambda: [], ts=124.0))
        pub._event_queue.join()

        topic, seq_bytes, payload = sub.recv_multipart()
        self.assertEqual(topic, b"")
        self.assertEqual(int.from_bytes(seq_bytes, "big"), 0)
        decoded = msgspec.msgpack.decode(payload, type=KVEventBatch)
        self.assertEqual(decoded.ts, 123.5)
        self.assertEqual(len(decoded.events), 1)
        self.assertEqual(decoded.events[0].block_hashes, [42])
        self.assertEqual(called_threads, ["zmq-publisher"])

    def _run_radix_sequence(
        self,
        *,
        async_hashing: bool,
        dynamo_format: bool,
        defer_materialize: bool = False,
    ):
        lora_id = "a" * 32
        lora_names = KvEventLoraNames()
        lora_names.register(lora_id=lora_id, lora_name="adapter-alpha")
        cache = RadixCache.create_simulated(
            mock_allocator=SimpleNamespace(
                page_size=4,
                device="cpu",
                free_segment=lambda _v, start_pos=0: None,
            ),
            page_size=4,
            enable_kv_cache_events=True,
            dynamo_kv_event_format=dynamo_format,
            kv_event_lora_names=lora_names,
        )
        if async_hashing:
            cache.kv_events.enable_async_hashing()

        pending = []

        def drain():
            if async_hashing:
                deferred = cache.take_deferred_events()
                if deferred is None:
                    return []
                if defer_materialize:
                    pending.append(deferred)
                    return []
                batch = deferred.materialize()
                return batch.events if batch is not None else []
            return cache.take_events()

        events = []
        seqs = [
            ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], None, None),
            ([1, 2, 3, 4, 5, 6, 7, 8, 99, 100, 101, 102], None, None),
            ([1, 2, 3, 4, 200, 201, 202, 203], None, None),
            ([10, 20, 30, 40, 50, 60, 70, 80], "tenant-a", None),
            ([10, 20, 30, 40, 81, 82, 83, 84], "tenant-a", None),
            ([1, 2, 3, 4, 5, 6, 7, 8], None, f"ns-{lora_id}"),
            ([1, 2, 3, 4, 9, 10, 11, 12], "tenant-b", f"ns-{lora_id}"),
        ]
        for toks, salt, extra_key in seqs:
            key = RadixKey(
                token_ids=array.array("q", toks),
                extra_key=extra_key,
                cache_salt=salt,
            )
            cache.insert(InsertParams(key=key))
            events.extend(drain())

        cache.evict(EvictParams(num_tokens=20))
        events.extend(drain())
        cache.reset()
        events.extend(drain())
        for deferred in pending:
            batch = deferred.materialize()
            if batch is not None:
                events.extend(batch.events)
        return events

    def test_deferred_hashing_matches_sync_across_splits_salt_and_lora(self):
        for dynamo_format in (False, True):
            sync_events = self._run_radix_sequence(
                async_hashing=False, dynamo_format=dynamo_format
            )
            self.assertGreater(len(sync_events), 0)
            sync_encoded = [msgspec.msgpack.encode(e) for e in sync_events]
            for defer_materialize in (False, True):
                async_events = self._run_radix_sequence(
                    async_hashing=True,
                    dynamo_format=dynamo_format,
                    defer_materialize=defer_materialize,
                )
                self.assertEqual(
                    [msgspec.msgpack.encode(e) for e in async_events],
                    sync_encoded,
                    f"dynamo_format={dynamo_format} defer_materialize={defer_materialize}",
                )

    def test_rust_recorder_take_deferred_matches_sync_and_drains_super(self):
        ext_name = "sglang.srt.mem_cache.rust_tree_core.extension"
        fake_ext = types.ModuleType(ext_name)
        fake_ext.bindings = SimpleNamespace()
        raw_tagged = [
            ("all_blocks_cleared",),
            (
                "block_stored",
                [101, 102],
                None,
                [1, 2, 3, 4],
                2,
                StorageMedium.GPU.value,
                None,
                None,
                None,
                None,
                False,
            ),
            ("block_removed", [102], StorageMedium.GPU.value, None),
        ]
        extra_ev = BlockRemoved(block_hashes=[999], medium=StorageMedium.CPU)

        with patch.dict(
            sys.modules, {} if ext_name in sys.modules else {ext_name: fake_ext}
        ):
            from sglang.srt.mem_cache.rust_tree_core.adapter import (
                _RustKVCacheEventRecorder,
            )

            def make_rec():
                buf = list(raw_tagged)

                def take_events():
                    out = list(buf)
                    buf.clear()
                    return out

                binding = SimpleNamespace(take_events=take_events)
                rec = _RustKVCacheEventRecorder(
                    binding=binding,
                    enabled=True,
                    page_size=2,
                    lora_names=KvEventLoraNames(),
                    dynamo_format=False,
                )
                rec.enqueue(extra_ev)
                return rec

            sync_events = make_rec().take()
            deferred = make_rec().take_deferred()
            self.assertIsNotNone(deferred)
            async_events = deferred.materialize().events
            self.assertEqual(
                [msgspec.msgpack.encode(e) for e in async_events],
                [msgspec.msgpack.encode(e) for e in sync_events],
            )

    def test_deferred_chain_concurrent_resolve_is_consistent(self):
        key = RadixKey(token_ids=array.array("q", list(range(32))), cache_salt="s")
        chain = _DeferredHashChain(key=key, page_size=4)
        sl = _DeferredHashSlice(chain, 1, 6)
        results = []
        barrier = threading.Barrier(8)

        def worker():
            barrier.wait()
            results.append(sl.resolve())

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(results), 8)
        self.assertTrue(all(r == results[0] for r in results))
        self.assertEqual(len(results[0]), 5)


if __name__ == "__main__":
    unittest.main()
