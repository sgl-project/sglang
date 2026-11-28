"""Native persistent pools restore one complete producer generation."""

import ctypes
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.hicache_storage import (
    HiCacheFile,
    HiCacheStorageConfig,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

NAMES = (
    PoolName.DEEPSEEK_V4_C1,
    PoolName.DEEPSEEK_V4_C1_INDEXER,
    PoolName.DEEPSEEK_V4_C2,
    PoolName.DEEPSEEK_V4_C2_INDEXER,
)
PLAN = SimpleNamespace(pool_names=NAMES, fingerprint="a" * 64)
COMPATIBILITY = "b" * 64


class CpuPool:
    page_size = 2

    def __init__(self):
        self.buffers = [(ctypes.c_ubyte * 32)() for _ in range(2)]

    def fill(self, value):
        for buffer in self.buffers:
            ctypes.memset(ctypes.addressof(buffer), value, len(buffer))

    def get_page_buffer_meta(self, indices):
        ptrs, sizes = [], []
        for first in indices.reshape(-1, self.page_size)[:, 0].tolist():
            for buffer in self.buffers:
                ptrs.append(ctypes.addressof(buffer) + first // self.page_size * 16)
                sizes.append(16)
        return ptrs, sizes

    def page(self):
        return b"".join(bytes(buffer)[:16] for buffer in self.buffers)


class ImmutableSdk:
    """Only the external SDK is replaced; real bytes cross its pointer API."""

    def __init__(self):
        self.objects = {}
        self.fail_put_at = None
        self.short_get = False
        self.unavailable = False

    def put(self, key, value, *args):
        self.objects.setdefault(key, bytes(value))
        return 0

    def get(self, key):
        return self.objects.get(key, b"")

    def get_size(self, key):
        return len(self.get(key))

    def remove(self, key, force=False):
        self.objects.pop(key, None)
        return 0

    def batch_is_exist(self, keys):
        return [int(key in self.objects) for key in keys]

    def batch_put_from_multi_buffers(self, keys, ptrs, sizes, *args):
        result = []
        for i, (key, pointers, lengths) in enumerate(
            zip(keys, ptrs, sizes, strict=True)
        ):
            if i == self.fail_put_at:
                result.append(-1)
                continue
            self.put(
                key,
                b"".join(
                    ctypes.string_at(p, n)
                    for p, n in zip(pointers, lengths, strict=True)
                ),
            )
            result.append(0)
        return result

    def batch_get_into_multi_buffers(self, keys, ptrs, sizes):
        if self.unavailable:
            raise OSError("store disconnected")
        result = []
        for key, pointers, lengths in zip(keys, ptrs, sizes, strict=True):
            value = self.get(key)
            if self.short_get:
                value = value[:-1]
            offset = 0
            for pointer, length in zip(pointers, lengths, strict=True):
                part = value[offset : offset + length]
                if part:
                    ctypes.memmove(pointer, part, len(part))
                offset += length
            result.append(len(value))
        return result


def backend(sdk=None, prefix="test", compatibility=None):
    cache = object.__new__(MooncakeStore)
    cache.store = sdk if sdk is not None else ImmutableSdk()
    cache.registered_pools = {name: CpuPool() for name in NAMES}
    cache.mem_pool_host = SimpleNamespace(kv_buffer=None)
    cache.config_prefix, cache.mla_suffix = prefix, "0"
    cache.storage_config = SimpleNamespace(
        extra_config={"dsv4_cache_namespace_digest": compatibility}
    )
    cache.is_mla_backend = True
    cache._use_group_semantics = cache._supports_session_ids = False
    cache._replicate_config_cls = SimpleNamespace
    cache.configure_persistent_pool_bundle(PLAN)
    return cache


def transfers():
    return [
        PoolTransfer(name=name, keys=["page0"], host_indices=torch.arange(2))
        for name in NAMES
    ]


def fill(cache, value):
    for pool in cache.registered_pools.values():
        pool.fill(value)


def all_ok(result):
    return set(result) == set(NAMES) and all(
        value == [True] for value in result.values()
    )


class TestDsv4MooncakeBundle(CustomTestCase):
    def test_partial_generation_repair_restores_all_pools_in_a_new_consumer(self):
        cache = backend()
        fill(cache, 11)
        self.assertTrue(all_ok(cache.batch_set_v2(transfers())))
        old = cache._load_persistent_manifest("page0")
        spec = cache._persistent_pool_bundle
        key = spec.object_key(
            "page0",
            cache._persistent_pool_bundle_namespace,
            old["generation"],
            str(NAMES[-1]),
        )
        cache.store.remove(key, force=True)
        self.assertEqual(cache.batch_exists_v2(["page0"], transfers()).kv_hit_pages, 0)
        fill(cache, 22)
        self.assertTrue(all_ok(cache.batch_set_v2(transfers())))
        self.assertNotEqual(
            old["generation"], cache._load_persistent_manifest("page0")["generation"]
        )
        reader = backend(cache.store)
        self.assertTrue(all_ok(reader.batch_get_v2(transfers())))
        self.assertEqual(
            [p.page() for p in reader.registered_pools.values()], [bytes([22]) * 32] * 4
        )

    def test_failed_generation_never_publishes(self):
        cache = backend()
        cache.store.fail_put_at = 2
        fill(cache, 11)
        result = cache.batch_set_v2(transfers())
        self.assertEqual(result, {name: [False] for name in NAMES})
        self.assertIsNone(cache._load_persistent_manifest("page0"))
        self.assertEqual(cache.batch_exists_v2(["page0"], transfers()).kv_hit_pages, 0)

    def test_short_read_refuses_every_pool(self):
        cache = backend()
        fill(cache, 11)
        self.assertTrue(all_ok(cache.batch_set_v2(transfers())))
        reader = backend(cache.store)
        cache.store.short_get = True
        self.assertEqual(
            reader.batch_get_v2(transfers()), {name: [False] for name in NAMES}
        )

    def test_namespaces_and_pool_members_are_not_interchangeable(self):
        cache = backend()
        fill(cache, 11)
        self.assertTrue(all_ok(cache.batch_set_v2(transfers())))
        other = backend(cache.store, prefix="other")
        self.assertEqual(other.batch_exists_v2(["page0"], transfers()).kv_hit_pages, 0)
        with self.assertRaises(ValueError):
            cache.batch_set_v2(transfers()[:-1])

    def test_pinned_generation_survives_manifest_replacement_or_removal(self):
        cache = backend(compatibility=COMPATIBILITY)
        fill(cache, 11)
        self.assertTrue(all_ok(cache.batch_set_v2(transfers())))
        first = cache.describe_persistent_page("page0")
        self.assertIsNotNone(first)
        manifest_key = cache._persistent_pool_bundle.manifest_key(
            first.logical_key, first.namespace
        )
        cache.store.remove(manifest_key, force=True)
        fill(cache, 22)
        self.assertTrue(all_ok(cache.batch_set_v2(transfers())))
        second = cache.describe_persistent_page("page0")
        self.assertNotEqual(first.generation, second.generation)
        reader = backend(cache.store, compatibility=COMPATIBILITY)
        self.assertEqual(
            reader.persistent_page_domain(),
            (first.backend, first.namespace, first.compatibility, first.fingerprint),
        )
        self.assertTrue(all_ok(reader.read_persistent_pages([first], transfers())))
        self.assertEqual(
            [p.page() for p in reader.registered_pools.values()], [bytes([11]) * 32] * 4
        )
        self.assertTrue(all_ok(reader.batch_get_v2(transfers())))
        self.assertEqual(
            [p.page() for p in reader.registered_pools.values()], [bytes([22]) * 32] * 4
        )
        cache.store.remove(first.objects[0].key, force=True)
        self.assertEqual(
            reader.read_persistent_pages([first], transfers()),
            {name: [False] for name in NAMES},
        )
        self.assertTrue(all_ok(reader.read_persistent_pages([second], transfers())))

    def test_pinned_read_checks_namespace_object_keys_and_payload(self):
        cache = backend(compatibility=COMPATIBILITY)
        fill(cache, 11)
        self.assertTrue(all_ok(cache.batch_set_v2(transfers())))
        ref = cache.describe_persistent_page("page0")
        miss = {name: [False] for name in NAMES}
        bad = replace(ref.objects[0], key=ref.objects[1].key)
        self.assertEqual(
            cache.read_persistent_pages(
                [replace(ref, objects=(bad, *ref.objects[1:]))], transfers()
            ),
            miss,
        )
        for prefix, digest in (("other", COMPATIBILITY), ("test", "c" * 64)):
            reader = backend(cache.store, prefix=prefix, compatibility=digest)
            self.assertEqual(reader.read_persistent_pages([ref], transfers()), miss)
        with self.assertRaises(ValueError):
            cache.read_persistent_pages([ref], transfers()[:-1])
        cache.store.unavailable = True
        self.assertEqual(cache.read_persistent_pages([ref], transfers()), miss)
        cache.store.unavailable = False
        cache.store.objects[ref.objects[0].key] = bytes([99]) * 32
        self.assertEqual(cache.read_persistent_pages([ref], transfers()), miss)


class FileCpuPool:
    page_size = 2
    page_bytes = 32

    def __init__(self, pages):
        self.data = torch.zeros(pages * self.page_bytes, dtype=torch.uint8)

    def get_dummy_flat_data_page(self):
        return torch.empty_like(self.get_data_page(0))

    def get_data_page(self, offset, flat=False):
        start = offset // self.page_size * self.page_bytes
        return self.data[start : start + self.page_bytes]

    def set_from_flat_data_page(self, offset, page):
        self.get_data_page(offset).copy_(page)


def file_backend(path, compatibility=None, *, pages=1):
    cache = HiCacheFile(
        HiCacheStorageConfig(
            tp_rank=0,
            tp_size=1,
            pp_rank=0,
            pp_size=1,
            attn_cp_rank=0,
            attn_cp_size=1,
            is_mla_model=True,
            enable_storage_metrics=False,
            is_page_first_layout=True,
            model_name="test",
            extra_config={
                "file_storage_path": path,
                "dsv4_cache_namespace_digest": compatibility,
                "enable_metadata_cache": False,
            },
        ),
    )
    for name in NAMES:
        cache.register_mem_host_pool_v2(FileCpuPool(pages), name)
    cache.configure_persistent_pool_bundle(PLAN)
    return cache


_INTERRUPT_FILE_WRITE = """
import os
import runpy
import sys
from pathlib import Path

source, directory, suffix = sys.argv[1:]
fixtures = runpy.run_path(source)
cache = fixtures['file_backend'](directory, fixtures['COMPATIBILITY'])
replace = os.replace

def hold_before_replace(staging, destination):
    if os.fspath(destination).endswith(suffix):
        marker = Path(directory, 'write-ready')
        pending = marker.with_suffix('.pending')
        pending.write_text(os.fspath(staging))
        replace(pending, marker)
        sys.stdin.readline()
    return replace(staging, destination)

os.replace = hold_before_replace
assert fixtures['all_ok'](cache.batch_set_v2(fixtures['transfers']()))
"""


class TestDsv4FileBundle(CustomTestCase):
    def test_restart_reclaims_interrupted_native_file_writes(self):
        """Reopening the cache reclaims staging without deleting a live writer's file."""
        for suffix in (".json", ".bin"):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as path:
                writer = subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        _INTERRUPT_FILE_WRITE,
                        __file__,
                        path,
                        suffix,
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                try:
                    marker = Path(path) / "write-ready"
                    deadline = time.monotonic() + 15
                    while not marker.exists() and writer.poll() is None:
                        self.assertLess(
                            time.monotonic(), deadline, "File gate timed out"
                        )
                        time.sleep(0.02)
                    self.assertTrue(marker.exists(), writer.returncode)
                    staged = Path(marker.read_text())
                    abandoned = staged.with_name("1" * 32 + ".tmp")
                    abandoned.write_bytes(b"abandoned by another writer")
                    consumer = file_backend(path, COMPATIBILITY)
                    self.assertTrue(staged.stat().st_size)
                    self.assertFalse(abandoned.exists())
                    self.assertIsNone(consumer.describe_persistent_page("page0"))

                    writer.kill()
                    self.assertEqual(writer.wait(timeout=5), -signal.SIGKILL)
                    if suffix == ".json":
                        consumer = file_backend(path, COMPATIBILITY)
                        self.assertFalse(staged.exists())
                    self.assertTrue(all_ok(consumer.batch_set_v2(transfers())))
                    self.assertFalse(staged.exists())
                    self.assertIsNotNone(consumer.describe_persistent_page("page0"))
                finally:
                    if writer.poll() is None:
                        writer.kill()
                    writer.communicate(timeout=5)

    def test_versioned_directory_and_pinned_reads_across_restart(self):
        with tempfile.TemporaryDirectory() as path:
            legacy = file_backend(path)
            self.assertTrue(all_ok(legacy.batch_set_v2(transfers())))
            self.assertIsNone(legacy.describe_persistent_page("page0"))
            self.assertIsNone(legacy.persistent_page_domain())
            producer = file_backend(path, COMPATIBILITY)
            self.assertEqual(
                producer.batch_exists_v2(["page0"], transfers()).kv_hit_pages, 0
            )
            for pool in producer.registered_pools.values():
                pool.data.fill_(11)
            self.assertTrue(all_ok(producer.batch_set_v2(transfers())))
            first = producer.describe_persistent_page("page0")
            self.assertIsNotNone(first)
            # Publish a later generation while preserving the first objects.
            Path(producer._bundle_manifest_path("page0")).unlink()
            for pool in producer.registered_pools.values():
                pool.data.fill_(22)
            self.assertTrue(all_ok(producer.batch_set_v2(transfers())))
            consumer = file_backend(path, COMPATIBILITY)
            self.assertEqual(
                consumer.persistent_page_domain(),
                (first.backend, first.namespace, first.compatibility, first.fingerprint),
            )
            self.assertTrue(
                all_ok(consumer.read_persistent_pages([first], transfers()))
            )
            for pool in consumer.registered_pools.values():
                self.assertEqual(pool.data.tolist(), [11] * 32)
            self.assertTrue(all_ok(consumer.batch_get_v2(transfers())))
            for pool in consumer.registered_pools.values():
                self.assertEqual(pool.data.tolist(), [22] * 32)
            other = file_backend(path, "c" * 64)
            self.assertNotEqual(
                other.persistent_page_domain(), consumer.persistent_page_domain()
            )
            self.assertIsNone(other.describe_persistent_page("page0"))
            self.assertEqual(
                other.read_persistent_pages([first], transfers()),
                {name: [False] for name in NAMES},
            )
            Path(consumer.file_path, f"{first.objects[-1].key}.bin").write_bytes(
                b"x" * 32
            )
            self.assertEqual(
                consumer.read_persistent_pages([first], transfers()),
                {name: [False] for name in NAMES},
            )
            for pool in consumer.registered_pools.values():
                self.assertEqual(pool.data.tolist(), [22] * 32)
            self.assertTrue(other.clear())
            self.assertTrue(all_ok(consumer.batch_get_v2(transfers())))
            self.assertTrue(all_ok(legacy.batch_get_v2(transfers())))

    def test_failed_bundle_leaves_its_host_rows_intact_between_hits(self):
        with tempfile.TemporaryDirectory() as path:
            producer = file_backend(path, COMPATIBILITY, pages=3)
            keys = ["page0", "page1", "page2"]
            batch = [
                PoolTransfer(name=name, keys=keys, host_indices=torch.arange(6))
                for name in NAMES
            ]
            for pool_index, pool in enumerate(producer.registered_pools.values()):
                for page in range(3):
                    pool.get_data_page(page * pool.page_size).fill_(
                        10 * (pool_index + 1) + page
                    )
            self.assertEqual(
                producer.batch_set_v2(batch), {name: [True] * 3 for name in NAMES}
            )
            refs = [producer.describe_persistent_page(key) for key in keys]
            damaged = refs[1].objects[-1]
            Path(producer.file_path, f"{damaged.key}.bin").write_bytes(
                b"x" * damaged.size
            )

            consumer = file_backend(path, COMPATIBILITY, pages=3)
            for pinned in (False, True):
                with self.subTest(pinned=pinned):
                    for pool in consumer.registered_pools.values():
                        pool.data.fill_(99)
                    hits = (
                        consumer.read_persistent_pages(refs, batch)
                        if pinned
                        else consumer.batch_get_v2(batch)
                    )
                    self.assertEqual(
                        hits, {name: [True, False, True] for name in NAMES}
                    )
                    for name, pool in consumer.registered_pools.items():
                        expected = producer.registered_pools[name]
                        self.assertTrue(torch.equal(pool.data[:32], expected.data[:32]))
                        self.assertTrue(torch.all(pool.data[32:64] == 99))
                        self.assertTrue(torch.equal(pool.data[64:], expected.data[64:]))


if __name__ == "__main__":
    unittest.main()
