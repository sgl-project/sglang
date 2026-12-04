"""Online Engram publication, lookup and staging-buffer lifetime contracts."""

import asyncio
import importlib
import json
import os
import sys
import types
import unittest
from contextlib import contextmanager
from typing import ClassVar
from unittest.mock import Mock, patch

import numpy as np
import torch

from sglang.srt.mem_cache.engram import close_engram_store, get_engram_store
from sglang.srt.mem_cache.engram.table import HiCacheEngramTable
from sglang.srt.runtime_context import get_context, get_parallel, get_resources
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def flashkv_config(namespace, **options):
    return json.dumps({"backend": "flashkv", "namespace": namespace, **options})


@contextmanager
def engram_config(config, *, tp_rank=0):
    """Publish --hi-engram-config for one TP rank."""
    with (
        get_context().override_server_args(hi_engram_config=config, tp_size=2),
        get_parallel().override(tp_rank=tp_rank),
    ):
        yield


def make_storage(config):
    """Open the store of a fresh reader rank through the rank accessor."""
    close_engram_store()
    with engram_config(config, tp_rank=1):
        return get_engram_store(layout="test")


def make_flashkv_store(namespace, *, tp_rank=0):
    """Open one rank's store directly, so a test can hold several ranks at once."""
    from sglang.srt.mem_cache.storage.flashkv.flashkv_engram import FlashKVEngramStore

    with get_parallel().override(tp_rank=tp_rank):
        store = FlashKVEngramStore(
            {"namespace": namespace, "gpu_read": False}, layout="fp8-v1"
        )
    store.register_table("weight", 31, 8)
    return store


class Tables:
    """As in FlashKV, the tables are fixed at construction."""

    rows: ClassVar[dict] = {}
    chunk_rows = 4

    def __init__(self, *, tables, namespace, io_workers=8, gpu_device_id=-1):
        if not tables:
            raise ValueError("tables must be a nonempty name-to-spec mapping")
        self.specs = dict(tables)
        self.io_workers = io_workers
        self.namespace = namespace
        self.gpu_device_id = gpu_device_id
        self.active_iterator = False

    def get_table_spec(self, name):
        return self.specs[name]

    def is_populated(self, name):
        return (self.namespace, name) in self.rows

    def populate(self, name, *, read_rows_into):
        # The adapter never hands over a whole matrix, which FlashKV would register.
        spec = self.specs[name]
        rows = np.empty((spec["num_rows"], spec["row_bytes"]), dtype=np.uint8)
        slot = np.empty((self.chunk_rows, spec["row_bytes"]), dtype=np.uint8)
        for start in range(0, len(rows), self.chunk_rows):
            chunk = slot[: len(rows) - start]
            read_rows_into(start, chunk)
            rows[start : start + len(chunk)] = chunk
        self.rows[self.namespace, name] = rows

    @contextmanager
    def register_buffer(self, buffer):
        yield

    def lookup(self, names, ids, output, *, registered=False):
        assert registered, "The adapter owns the output pool registration"
        live = ids[:, 0] != -1
        output[live, 0] = self.rows[self.namespace, names[0]][ids[live, 0]]

    def close(self):
        pass


class TestFlashKVEngramGpuInitialization(CustomTestCase):
    def setUp(self):
        Tables.rows = {}
        module = types.ModuleType("flashkv.engram")
        module.EngramStore = Tables
        self.enterContext(patch.dict(sys.modules, {"flashkv.engram": module}))

    def test_prepare_uses_rank_reader(self):
        reader = Mock()
        storage = make_flashkv_store("gpu-initialization")
        storage._gpu_reader = reader
        try:
            storage.publish("weight", torch.zeros((31, 8), dtype=torch.uint8))
            reader.prepare.assert_called_once_with(storage.engram, "weight")
            self.assertIs(storage._gpu_tables["weight"], reader.prepare.return_value)
        finally:
            storage._gpu_reader = None
            storage.close()


class TestFlashKVEngram(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        # Import native dependencies before patch.dict snapshots sys.modules;
        # removing and reimporting Triton's extension is not supported.
        importlib.import_module("sglang.srt.entrypoints.engine")

    def setUp(self):
        Tables.rows = {}
        module = types.ModuleType("flashkv.engram")
        module.EngramStore = Tables
        self.modules = patch.dict(sys.modules, {"flashkv.engram": module})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.addCleanup(close_engram_store)

    def storage(self, *, writer=True, namespace="checkpoint"):
        store = make_flashkv_store(namespace, tp_rank=0 if writer else 1)
        self.addCleanup(store.close)
        return store

    def test_global_publication_and_readonly_repartition(self):
        weight = torch.arange(248, dtype=torch.uint8).reshape(31, 8)
        writer = self.storage()
        writer.publish("weight", weight)
        for rank in range(3):
            lo, hi = 31 * rank // 3, 31 * (rank + 1) // 3
            reader = self.storage(writer=False)
            reader.publish("weight")
            ids = torch.arange(lo, hi).reshape(-1, 1)
            actual = reader.lookup("weight", ids)
            torch.testing.assert_close(actual[:, 0], weight[lo:hi], rtol=0, atol=0)
        writer.close()

    def test_packed_publication_and_lookup(self):
        storage = self.storage()
        weight = torch.arange(186, dtype=torch.uint8).reshape(31, 6)
        scale = torch.arange(62, dtype=torch.uint8).reshape(31, 2)
        storage.publish("weight", torch.cat([weight, scale], dim=1))
        ids = torch.tensor([[30, 0, 30, -1, 12]])
        actual = storage.lookup("weight", ids)
        expected = torch.cat([weight, scale], dim=1)[ids.clamp_min(0)]
        expected[ids == -1] = 0
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        storage.close()

    def test_missing_table_times_out_for_nonwriter(self):
        storage = self.storage(writer=False)
        with patch(
            "sglang.srt.mem_cache.storage.flashkv.flashkv_engram._TABLE_WAIT_SECONDS", 0
        ):
            with self.assertRaises(TimeoutError):
                storage.publish("weight")
        self.assertFalse(Tables.rows)

    def test_population_requirement_and_attach_without_checkpoint(self):
        src = torch.arange(248, dtype=torch.uint8).reshape(31, 8)
        writer = self.storage()
        self.assertTrue(writer.register_table("weight", 31, 8).needs_population)
        with self.assertRaisesRegex(ValueError, "complete byte rows"):
            writer.publish("weight")
        writer.publish("weight", src)
        # Only the writer stages rows; an already published table needs none.
        for reader, staged in [
            (self.storage(), True),
            (self.storage(writer=False), False),
        ]:
            self.assertEqual(
                reader.register_table("weight", 31, 8).needs_population, staged
            )
            with patch.object(Tables, "populate", side_effect=AssertionError):
                reader.publish("weight")
            actual = reader.lookup("weight", torch.tensor([3, 5]))
            torch.testing.assert_close(actual, src[[3, 5]])
        writer.close()

    def test_first_publication_opens_one_client_and_closes_registration(self):
        src = torch.arange(248, dtype=torch.uint8).reshape(31, 8)
        store = self.storage()
        store.register_table("other", 31, 8)
        with self.assertRaisesRegex(ValueError, "another layout"):
            store.register_table("other", 31, 4)
        self.assertIsNone(store.engram)
        store.publish("weight", src)
        client = store.engram
        with self.assertRaisesRegex(RuntimeError, "register 'late' before it"):
            store.register_table("late", 31, 8)
        store.publish("other", src.flip([0]))
        self.assertIs(store.engram, client)
        self.assertEqual(sorted(client.specs), ["other", "weight"])
        torch.testing.assert_close(store.lookup("other", torch.tensor([0])), src[30:])

    def test_closing_before_any_publication_opens_no_client(self):
        store = self.storage()
        store.close()
        self.assertIsNone(store.engram)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            store.register_table("other", 31, 8)

    def test_model_table_tiles_into_strided_output(self):
        from sglang.srt.mem_cache.engram.table import HiCacheEngramTable
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_engram import (
            MooncakeEngramStore,
        )

        class LocalRows(MooncakeEngramStore):
            def publish(self, key, rows=None, *, read_rows_into=None):
                self.rows = rows.clone()

            def lookup(self, key, ids):
                return self.rows[ids].masked_fill((ids == -1).unsqueeze(-1), 0)

            def close(self):
                del self.rows

        backend = LocalRows({}, layout="test")
        with get_resources().override(engram_store=backend):
            table = HiCacheEngramTable(
                table_id="weight",
                layout="test",
                num_rows=4,
                columns={"weight": (2, torch.uint8)},
                owned_range=(2, 4),
            )

        rows = torch.arange(8, dtype=torch.uint8).reshape(4, 2)
        table.load_checkpoint_component("weight", rows)
        table.initialize()
        torch.testing.assert_close(backend.rows, rows[2:4])
        ids = torch.tensor([[2, -1, 1, 3]])
        expected = torch.stack((rows[2], rows[0] * 0, rows[0] * 0, rows[3]))[None]

        def copy_rows(packed, dest):
            dest.copy_(packed)

        single = torch.empty_like(expected)
        self.assertIsNone(table.lookup_into(ids, single, convert_rows=copy_rows))
        torch.testing.assert_close(single, expected)
        repeated = ids.expand(3, -1)
        for limit in (1, 3, 4, 7):
            table.max_lookup_rows = limit
            pool = torch.empty(limit, 2, dtype=torch.uint8)

            lookup = backend.lookup

            def lookup_tile(key, tile_ids):
                view = pool[: tile_ids.numel()].view(*tile_ids.shape, 2)
                return view.copy_(lookup(key, tile_ids))

            # Every tile aliases the same scratch space. The strided destination
            # must retain earlier rows when the last partial tile overwrites it.
            dest = torch.empty(3, 4, 4, dtype=torch.uint8)[:, :, ::2]
            with patch.object(backend, "lookup", side_effect=lookup_tile):
                table.lookup_into(repeated, dest, convert_rows=copy_rows)
            torch.testing.assert_close(dest, expected.expand_as(dest))
        backend.close()

    def test_checkpoint_packing_orders_threads_and_source_lifetime(self):
        import weakref
        from concurrent.futures import ThreadPoolExecutor

        from sglang.srt.mem_cache.engram.table import EngramCheckpoint

        for mxfp4 in [False, True]:
            width = 128 if mxfp4 else 256
            for order in [("weight", "scale"), ("scale", "weight")]:
                with self.subTest(mxfp4=mxfp4, order=order):
                    packed = EngramCheckpoint(
                        31,
                        {
                            "weight": (
                                width,
                                torch.uint8 if mxfp4 else torch.float8_e4m3fn,
                            ),
                            "scale": (8, torch.float8_e8m0fnu),
                        },
                        needs_population=True,
                    )
                    sources = {
                        "weight": torch.arange(31 * width, dtype=torch.uint8)
                        .reshape(31, width)
                        .view(torch.uint8 if mxfp4 else torch.float8_e4m3fn),
                        "scale": torch.arange(31 * 8, dtype=torch.uint8)
                        .reshape(31, 8)
                        .view(torch.float8_e8m0fnu),
                    }
                    expected = torch.cat(
                        [
                            sources[name].view(torch.uint8)
                            for name in ["weight", "scale"]
                        ],
                        dim=1,
                    )
                    refs = [weakref.ref(tensor) for tensor in sources.values()]
                    with ThreadPoolExecutor(max_workers=2) as executor:
                        list(
                            executor.map(
                                lambda name: packed.load(name, sources[name]), order
                            )
                        )
                    sources.clear()
                    self.assertTrue(all(ref() is None for ref in refs))
                    with packed.open_rows() as (result, read_rows_into):
                        self.assertIsNone(read_rows_into)
                        self.assertTrue(result.is_contiguous())
                        torch.testing.assert_close(result, expected, rtol=0, atol=0)
                    with self.assertRaisesRegex(RuntimeError, "Duplicate"):
                        packed.load(
                            "scale",
                            torch.zeros((31, 8), dtype=torch.uint8).view(
                                torch.float8_e8m0fnu
                            ),
                        )

    def test_checkpoint_validation_without_reader_allocation(self):
        from sglang.srt.mem_cache.engram.table import EngramCheckpoint

        with patch(
            "torch.empty", side_effect=AssertionError("reader allocated packed rows")
        ):
            packed = EngramCheckpoint(
                31,
                {
                    "weight": (256, torch.float8_e4m3fn),
                    "scale": (8, torch.float8_e8m0fnu),
                },
                needs_population=False,
            )
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            packed.validate()
        weight = torch.zeros((31, 256), dtype=torch.uint8).view(torch.float8_e4m3fn)
        for invalid in [weight[:30], weight[:, ::2], weight.view(torch.uint8)]:
            with self.assertRaisesRegex(ValueError, "model layout"):
                packed.load("weight", invalid)
        packed.load("weight", weight)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            packed.validate()
        packed.load(
            "scale", torch.zeros((31, 8), dtype=torch.uint8).view(torch.float8_e8m0fnu)
        )
        with packed.open_rows() as result:
            self.assertEqual(result, (None, None))

    def test_nonwriter_waits_for_metadata_visibility(self):
        src = torch.arange(248, dtype=torch.uint8).reshape(31, 8)
        self.storage().publish("weight", src)
        # A reader rank has no table in its own store yet, so this namespace
        # stands for the other process: the bytes are on the server already.
        reader = self.storage(writer=False, namespace="late-reader")
        Tables.rows[reader.namespace, "weight"] = src.numpy()
        with (
            patch.object(Tables, "is_populated", side_effect=[False, False, True]),
            patch("sglang.srt.mem_cache.storage.flashkv.flashkv_engram.time.sleep"),
            patch.object(Tables, "populate", side_effect=AssertionError("readonly")),
        ):
            reader.publish("weight")
        actual = reader.lookup("weight", torch.tensor([5, 6]))
        self.assertTrue(torch.equal(actual, src[5:7]))

    def test_live_reload_and_use_after_close_rejected(self):
        src = torch.zeros((31, 8), dtype=torch.uint8)
        storage = self.storage()
        storage.publish("weight", src)
        with self.assertRaisesRegex(RuntimeError, "reload"):
            storage.publish("weight", src)
        storage.close()
        storage.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            storage.lookup("weight", torch.tensor([0]))

    def test_reused_buffer_masks_and_returned_rows_own_storage(self):
        src = torch.arange(248, dtype=torch.uint8).reshape(31, 8)
        storage = self.storage()
        storage.publish("weight", src)
        first = storage.lookup("weight", torch.tensor([[3, 5, 3], [-1, 7, -1]]))
        saved = first.clone()
        address = next(iter(storage._buffers.values())).tensor.data_ptr()
        second = storage.lookup("weight", torch.tensor([[-1, 1, -1]]))
        self.assertEqual(
            address,
            next(iter(storage._buffers.values())).tensor.data_ptr(),
        )
        self.assertTrue(torch.equal(first, saved))
        self.assertFalse(second[0, [0, 2]].any())
        self.assertTrue(torch.equal(second[0, 1], src[1]))
        empty = storage.lookup("weight", torch.empty((0, 3), dtype=torch.int64))
        self.assertEqual(empty.shape, (0, 3, 8))
        storage.close()
        self.assertFalse(storage._buffers)

    def test_same_width_tables_share_one_registration(self):
        from concurrent.futures import ThreadPoolExecutor

        store = self.storage()
        store.register_table("other", 31, 8)
        first = torch.arange(248, dtype=torch.uint8).reshape(31, 8)
        store.publish("weight", first)
        store.publish("other", first.flip([0]))
        ids = torch.arange(31)
        with (
            patch.object(
                store.engram, "register_buffer", wraps=store.engram.register_buffer
            ) as register,
            ThreadPoolExecutor(max_workers=2) as workers,
        ):
            reads = [
                workers.submit(store.lookup_many, [name], ids)
                for name in ("weight", "other") * 4
            ]
            for i, read in enumerate(reads):
                (rows,) = read.result()
                torch.testing.assert_close(rows, first.flip([0]) if i % 2 else first)
            register.assert_called_once()
        store.close()

    def test_duplicate_tables_only_read_once(self):
        src = torch.arange(248, dtype=torch.uint8).reshape(31, 8)
        storage = self.storage()
        storage.publish("weight", src)
        read = storage.engram.lookup
        with patch.object(storage.engram, "lookup", wraps=read) as counted:
            a, b = storage.lookup_many(["weight", "weight"], torch.tensor([2, 4]))
        self.assertEqual(counted.call_count, 1)
        self.assertTrue(torch.equal(a, b))
        storage.close()

    def test_gpu_lookup_preserves_duplicates_and_checks_capacity_before_io(self):
        store = self.storage()
        store.register_table("scale", 31, 3)
        store.loaded.update(["weight", "scale"])
        store._gpu_tables = {"weight": object(), "scale": object()}
        ids = Mock(dtype=torch.int64, is_cuda=True)
        ids.numel.return_value = 4
        ids.contiguous.return_value = ids
        reader = Mock(output_capacity=512)
        a, b = object(), object()
        reader.lookup.side_effect = [a, b]
        store._gpu_reader = reader
        try:
            outputs = store.lookup_many(["scale", "weight", "scale"], ids)
            self.assertEqual(outputs, (a, b, a))
            self.assertEqual(reader.lookup.call_count, 2)
            first, second = reader.lookup.call_args_list
            self.assertIs(first.args[0], store._gpu_tables["scale"])
            self.assertIs(second.args[0], store._gpu_tables["weight"])
            self.assertEqual(first.kwargs, dict(offset=0, zero_missing=True))
            self.assertEqual(second.kwargs, dict(offset=256, zero_missing=True))
            reader.lookup.reset_mock()
            ids.numel.return_value = 100
            with self.assertRaisesRegex(ValueError, "output pool is too small"):
                store.lookup_many(["scale", "weight"], ids)
            reader.lookup.assert_not_called()
        finally:
            store._gpu_reader = None
            store.close()

    def test_close_waits_before_unregister_and_is_retryable(self):
        src = torch.zeros((31, 8), dtype=torch.uint8)
        storage = self.storage()
        storage.publish("weight", src)
        storage.lookup("weight", torch.tensor([0]))
        order = []

        class Copy:
            def synchronize(self):
                order.append("wait")
                if len(order) == 1:
                    raise KeyboardInterrupt()

        pool = next(iter(storage._buffers.values()))
        pool._copy = Copy()
        resources = pool._registration
        original_close = resources.__exit__

        def unregister(*args):
            order.append("unregister")
            original_close(None, None, None)

        with patch.object(resources, "__exit__", side_effect=unregister):
            with self.assertRaises(KeyboardInterrupt):
                storage.close()
            self.assertFalse(storage.closed)
            self.assertEqual(order, ["wait"])
            storage.close()
        self.assertEqual(order, ["wait", "wait", "unregister"])

    def test_pool_registers_only_on_growth_and_caches_spec(self):
        storage = self.storage()
        src = torch.arange(248, dtype=torch.uint8).reshape(31, 8)
        storage.publish("weight", src)
        active = set()
        registrations = []

        @contextmanager
        def register(buffer):
            address = buffer.ctypes.data
            registrations.append(address)
            active.add(address)
            try:
                yield
            finally:
                active.remove(address)

        with (
            patch.object(storage.engram, "register_buffer", side_effect=register),
            patch.object(storage.engram, "get_table_spec", side_effect=AssertionError),
        ):
            for count in [3, 4, 1, 0, 5, 8, 2]:
                output = storage.lookup("weight", torch.arange(count))
                self.assertTrue(torch.equal(output, src[:count]))
                self.assertEqual(len(active), 1)
            self.assertEqual(len(registrations), 2)
            storage.close()
            self.assertFalse(active)

    def test_interrupted_release_never_reuses_old_registration(self):
        # Test interruption both before and after the underlying unregister.
        for after_release in [False, True]:
            with self.subTest(after_release=after_release):
                storage = self.storage()
                storage.publish("weight", torch.zeros((31, 8), dtype=torch.uint8))
                storage.lookup("weight", torch.tensor([0]))
                pool = next(iter(storage._buffers.values()))
                tensor = pool.tensor
                registration = pool._registration
                release = registration.__exit__

                def interrupt(*args):
                    if after_release:
                        release(*args)
                    raise KeyboardInterrupt()

                with patch.object(registration, "__exit__", side_effect=interrupt):
                    with self.assertRaises(KeyboardInterrupt):
                        storage.lookup("weight", torch.tensor([0, 1]))
                self.assertIs(pool.tensor, tensor)
                with self.assertRaisesRegex(RuntimeError, "release failed"):
                    storage.lookup("weight", torch.tensor([0]))
                with self.assertRaisesRegex(RuntimeError, "release failed"):
                    storage.close()
                # Test-only cleanup: the fake registration can be drained safely.
                release(None, None, None)
                pool._registration = None
                pool._release_failed = False
                storage.close()

    def test_invalid_layout_before_publication(self):
        src = torch.zeros((31, 8), dtype=torch.uint8)
        with self.assertRaises(ValueError):
            self.storage().publish("weight", src[:, :4])
        self.assertFalse(Tables.rows)

    def test_online_lookup_graph_selection(self):
        from sglang.srt.arg_groups.cuda_graph_hook import parse_cuda_graph_config
        from sglang.srt.arg_groups.overrides import resolution_result
        from sglang.srt.server_args import ServerArgs

        for enabled, disabled, expected in [
            (False, False, "full"),
            (True, False, "breakable"),
            (True, True, "disabled"),
        ]:
            args = ServerArgs(
                model_path="dummy",
                enable_hi_engram=enabled,
                hi_engram_config='{"backend":"flashkv","namespace":"test","gpu_read":false}',
                disable_cuda_graph=disabled,
            )
            parse_cuda_graph_config(args)
            self.assertEqual(
                resolution_result(args, "cuda_graph_config").decode.backend, expected
            )
        args = ServerArgs(
            model_path="dummy",
            enable_hi_engram=True,
            cuda_graph_backend_decode="full",
            hi_engram_config='{"backend":"flashkv","namespace":"test","gpu_read":false}',
        )
        with self.assertRaisesRegex(ValueError, "breakable"):
            parse_cuda_graph_config(args)

    def test_gpu_lookup_allows_full_graph(self):
        from sglang.srt.arg_groups.cuda_graph_hook import parse_cuda_graph_config
        from sglang.srt.arg_groups.overrides import resolution_result
        from sglang.srt.server_args import ServerArgs

        args = ServerArgs(
            model_path="dummy",
            enable_hi_engram=True,
            cuda_graph_backend_decode="full",
            hi_engram_config='{"backend":"flashkv","namespace":"test"}',
        )
        parse_cuda_graph_config(args)
        self.assertEqual(
            resolution_result(args, "cuda_graph_config").decode.backend, "full"
        )

    def test_config_fails_closed(self):
        self.assertEqual(str(make_storage(None).local_dir), "/dev/shm/sglang-engram")
        # "mooncake" is an alias selecting the same local store.
        self.assertEqual(
            str(make_storage('{"backend":"mooncake"}').local_dir),
            "/dev/shm/sglang-engram",
        )
        for config in [
            "{",
            "[]",
            '{"backend":"flashkv","namespace":"x","typo":1}',
            '{"backend":"unknown","namespace":"x"}',
            '{"namespace":"x"}',
            '{"backend":"remote"}',
            '{"backend":"flashkv","namespace":"x","timeout":1800}',
            '{"backend":"flashkv","namespace":"x","read_only":false}',
            '{"backend":"flashkv","namespace":"x","io_workers":8}',
            '{"backend":"flashkv","namespace":"x","gpu_read":null}',
            '{"backend":"flashkv","namespace":"x","gpu_read":{"backend":"nccl","host":"x","port":true,"session_id":"s"}}',
            '{"backend":"flashkv","namespace":"x","gpu_read":{"backend":"nccl","host":"x","port":0,"session_id":"s"}}',
            '{"backend":"flashkv","namespace":"x","gpu_read":{"backend":"nccl","host":"x","port":1,"session_id":""}}',
        ]:
            with self.subTest(config=config), self.assertRaises(ValueError):
                make_storage(config)
        store = make_storage('{"backend":"flashkv","namespace":"x","gpu_read":false}')
        self.assertEqual(store.namespace, "x/test")
        self.assertIsNone(store.engram)


class TestEngramConfigResolution(CustomTestCase):
    """--hi-engram-config resolves once into backend capabilities."""

    def resolve(self, config):
        from sglang.srt.mem_cache.engram import resolve_engram

        return resolve_engram(
            types.SimpleNamespace(enable_hi_engram=True, hi_engram_config=config)
        )

    def test_disabled_engram_resolves_to_nothing(self):
        from sglang.srt.mem_cache.engram import resolve_engram

        # Malformed while disabled: nothing reads the config, nothing validates it.
        args = types.SimpleNamespace(enable_hi_engram=False, hi_engram_config="{")
        self.assertIsNone(resolve_engram(args))

    def test_backend_capabilities(self):
        for backend, config, supports, cuda in [
            ("flashkv", '{"backend":"flashkv","namespace":"x"}', True, True),
            (
                "flashkv",
                '{"backend":"flashkv","namespace":"x","gpu_read":false}',
                False,
                True,
            ),
            (
                "flashkv",
                '{"backend":"flashkv","namespace":"x","gpu_read":true}',
                True,
                True,
            ),
            ("local", '{"backend":"local"}', True, False),
            ("local", "{}", True, False),
            ("mooncake", '{"backend":"mooncake"}', True, False),
        ]:
            with self.subTest(config=config):
                engram = self.resolve(config)
                self.assertEqual(engram.backend, backend)
                self.assertEqual(engram.supports_cuda_graph, supports)
                self.assertEqual(engram.requires_cuda, cuda)

    def test_invalid_config_fails_before_a_table_exists(self):
        for config in [
            "{",
            "[]",
            '{"backend":"unknown"}',
            '{"backend":"flashkv"}',
            '{"namespace":"x"}',
            '{"backend":"flashkv","namespace":"x","typo":1}',
            '{"backend":"flashkv","namespace":"x","gpu_read":"false"}',
            '{"backend":"local","typo":1}',
            '{"backend":"local","local_dir":""}',
        ]:
            with self.subTest(config=config), self.assertRaises(ValueError):
                self.resolve(config)

    def test_local_backend_keeps_full_cuda_graphs(self):
        from sglang.srt.arg_groups.cuda_graph_hook import parse_cuda_graph_config
        from sglang.srt.arg_groups.overrides import resolution_result
        from sglang.srt.server_args import ServerArgs

        args = ServerArgs(
            model_path="dummy",
            enable_hi_engram=True,
            cuda_graph_backend_decode="full",
            hi_engram_config='{"backend":"local"}',
        )
        parse_cuda_graph_config(args)
        self.assertEqual(
            resolution_result(args, "cuda_graph_config").decode.backend, "full"
        )

    def test_dummy_model_path_still_validates(self):
        # A dummy/none model path returns from the pipeline before the cuda-graph
        # and model steps; the config step has to reject a bad backend there.
        from sglang.srt.server_args import ServerArgs

        args = ServerArgs(
            model_path="dummy",
            enable_hi_engram=True,
            hi_engram_config='{"backend":"nope"}',
        )
        with self.assertRaisesRegex(ValueError, "Unknown Engram storage backend"):
            args.resolve_once()


class TestFlashKVEngramLifecycle(CustomTestCase):
    def setUp(self):
        Tables.rows = {}
        self.enterContext(
            patch.dict(
                sys.modules,
                {"flashkv.engram": types.SimpleNamespace(EngramStore=Tables)},
            )
        )
        self.addCleanup(close_engram_store)

    def rank(self, namespace="shutdown", **options):
        """Publish the config of the writer rank for the rest of the test."""
        self.enterContext(engram_config(flashkv_config(namespace, **options)))

    def gpu_reader(self, capacity=4096):
        """Stand in for the GPU reader this rank opens on device 0."""
        from sglang.srt.mem_cache.storage.flashkv import flashkv_engram as adapter

        reader = Mock(output_capacity=capacity)
        for mocked in (
            patch.object(
                adapter.FlashKVEngramStore,
                "_create_gpu_reader",
                return_value=reader,
            ),
            patch("torch.cuda.current_device", return_value=0),
            patch("torch.cuda.is_initialized", return_value=True),
            patch("torch.cuda.synchronize"),
        ):
            self.enterContext(mocked)
        # Close the store while CUDA is still mocked.
        self.addCleanup(close_engram_store)
        return reader

    def table(self, table_id="rows", width=8):
        return HiCacheEngramTable(
            table_id=table_id,
            layout="test",
            num_rows=4,
            columns={"weight": (width, torch.uint8)},
            owned_range=(0, 4),
        )

    def test_layers_open_one_store_per_rank(self):
        from concurrent.futures import ThreadPoolExecutor

        self.rank(gpu_read=False)

        def layer(index):
            store = get_engram_store(layout="test")
            store.register_table(f"layer{index}", 4, 8)
            return store

        with ThreadPoolExecutor(max_workers=4) as workers:
            stores = list(workers.map(layer, range(8)))
        self.assertTrue(all(store is stores[0] for store in stores))
        self.assertIs(get_resources().engram_store, stores[0])
        self.assertEqual(set(stores[0]._specs), {f"layer{i}" for i in range(8)})
        self.assertIsNone(stores[0].engram)
        stores[0].close()
        replacement = get_engram_store(layout="test")
        self.assertIsNot(replacement, stores[0])
        self.assertIs(get_engram_store(layout="test"), replacement)
        close_engram_store()
        self.assertTrue(replacement.closed)
        self.assertIsNone(get_resources().engram_store)

    def test_reregistered_table_must_match_row_count(self):
        self.rank(gpu_read=False)
        backend = self.table().store
        backend.register_table("rows", 4, 8)
        with self.assertRaisesRegex(ValueError, "another layout"):
            backend.register_table("rows", 5, 8)
        self.assertEqual(backend._specs["rows"]["num_rows"], 4)

    def test_open_rank_keeps_its_store_and_rejects_another_layout(self):
        self.rank(gpu_read=False)
        store = self.table().store
        self.assertEqual(store.namespace, "shutdown/test")
        # The rank reads --hi-engram-config once: later layers neither parse it
        # again nor reopen the connection.
        with engram_config("{"):
            self.assertIs(self.table("other").store, store)
        with self.assertRaisesRegex(ValueError, "holds 'test' tables"):
            get_engram_store(layout="other")
        self.assertIs(get_resources().engram_store, store)

    def test_rank_shutdown_closes_connection_before_reader(self):
        reader = self.gpu_reader()
        self.rank(gpu_read=True)
        store = self.table().store
        self.assertIs(self.table("draft").store, store)
        self.assertIs(store._gpu_reader, reader)
        store.publish("rows", torch.zeros((4, 8), dtype=torch.uint8))
        order = []
        reader.close.side_effect = lambda: order.append("reader")
        self.enterContext(
            patch.object(
                store.engram, "close", side_effect=lambda: order.append("store")
            )
        )
        close_engram_store()
        close_engram_store()
        self.assertEqual(order, ["store", "reader"])
        self.assertIsNone(get_resources().engram_store)

    def test_failed_shutdown_keeps_store_and_reader_for_retry(self):
        reader = self.gpu_reader()
        self.rank(gpu_read=True)
        store = self.table().store
        store.publish("rows", torch.zeros((4, 8), dtype=torch.uint8))
        with (
            patch.object(store.engram, "close", side_effect=RuntimeError("cleanup")),
            self.assertRaisesRegex(RuntimeError, "cleanup"),
        ):
            close_engram_store()
        reader.close.assert_not_called()
        self.assertFalse(store.closed)
        self.assertIs(get_resources().engram_store, store)
        close_engram_store()
        reader.close.assert_called_once()
        self.assertTrue(store.closed)

    def test_failed_connection_is_retried_by_the_next_publication(self):
        reader = self.gpu_reader()
        self.rank(gpu_read=True)
        store = self.table().store
        rows = torch.zeros((4, 8), dtype=torch.uint8)
        with (
            patch.object(Tables, "__init__", side_effect=OSError("unreachable")),
            self.assertRaisesRegex(OSError, "unreachable"),
        ):
            store.publish("rows", rows)
        self.assertIsNone(store.engram)
        reader.close.assert_not_called()
        store.publish("rows", rows)
        reader.prepare.assert_called_once_with(store.engram, "rows")
        close_engram_store()
        reader.close.assert_called_once()

    def test_rank_store_allocates_one_gpu_pool(self):
        reader = Mock(output_capacity=64 << 20)
        client = Mock(
            return_value=reader,
            DEFAULT_OUTPUT_BYTES=64 << 20,
            OUTPUT_TRAILER_BYTES=8,
        )
        self.rank(gpu_read=True)
        with (
            patch.dict(
                sys.modules,
                {
                    "flashkv.engram.gpu.client": types.SimpleNamespace(
                        GpuReadClient=client
                    )
                },
            ),
            patch.object(torch, "empty") as allocate,
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "is_initialized", return_value=True),
            patch.object(torch.cuda, "synchronize"),
        ):
            target, draft = self.table("target"), self.table("draft")
            # One rank, one store: one connection and one output pool.
            self.assertIs(draft.store, target.store)
            self.assertIs(target.store._gpu_reader, reader)
            allocate.assert_called_once_with(
                (64 << 20) + 8, dtype=torch.uint8, device=torch.device("cuda", 0)
            )
            client.assert_called_once_with(output_buffer=allocate.return_value)
            close_engram_store()
            reader.close.assert_called_once()

    def test_table_lookup_limit_follows_gpu_pool(self):
        with engram_config(flashkv_config("cpu-pool", gpu_read=False)):
            cpu = self.table()
        self.assertFalse(cpu.supports_cuda_graph)
        self.assertIsNone(cpu.max_lookup_rows)
        self.assertIsNone(cpu.store._gpu_reader)
        close_engram_store()

        reader = self.gpu_reader(capacity=4096)
        for options in ({}, {"gpu_read": True}):
            with (
                self.subTest(options=options),
                engram_config(flashkv_config("test", **options)),
            ):
                table = self.table("rows-160", width=160)
                self.assertTrue(table.supports_cuda_graph)
                self.assertEqual(table.max_lookup_rows, 4096 // 160)
                other = self.table("rows-128", width=128)
                self.assertIs(table.store, other.store)
                self.assertEqual(other.max_lookup_rows, 32)
                with self.assertRaisesRegex(ValueError, "must fit one"):
                    self.table("too-wide", width=4097)
                reader.close.assert_not_called()
                close_engram_store()
                reader.close.assert_called_once()
                reader.close.reset_mock()
        for value in ({}, {"contexts": 4}, {"output_bytes": 4096}, None, 1, "false"):
            with (
                self.subTest(value=value),
                engram_config(flashkv_config("test", gpu_read=value)),
                self.assertRaisesRegex(ValueError, "boolean"),
            ):
                self.table()


class TestGpuEngramEnvironment(CustomTestCase):
    def test_engine_reaps_children_when_graceful_shutdown_fails(self):
        from sglang.srt.entrypoints import engine as module

        manager = object.__new__(module.TokenizerManager)
        manager._subprocess_watchdog = None
        manager.cuda_vmm_feature_transport = Mock()
        engine = object.__new__(module.Engine)
        engine._attached = False
        engine.tokenizer_manager = manager
        engine._drain_engram_workers_on_shutdown = True
        with (
            patch.object(
                manager, "shutdown_schedulers", side_effect=RuntimeError("send failed")
            ),
            patch.object(module, "kill_process_tree") as reap,
            self.assertRaisesRegex(RuntimeError, "send failed"),
        ):
            engine.shutdown()
        reap.assert_called_once_with(os.getpid(), include_parent=False, wait_timeout=60)
        manager.cuda_vmm_feature_transport.shutdown.assert_called_once()

    def test_shutdown_without_event_loop_keeps_async_socket_owned(self):
        import zmq
        import zmq.asyncio

        from sglang.srt.managers import tokenizer_manager as module
        from sglang.srt.managers.io_struct import ShutdownReq, sock_recv

        context = zmq.asyncio.Context()
        sync_context = zmq.Context.shadow(context.underlying)
        receiver = sync_context.socket(zmq.PULL)
        receiver.setsockopt(zmq.RCVTIMEO, 1000)
        receiver.bind("inproc://engram-shutdown")
        sender = context.socket(zmq.PUSH)
        sender.connect("inproc://engram-shutdown")
        manager = types.SimpleNamespace(
            send_to_scheduler=sender, tokenizer_ipc_name=None
        )
        try:
            previous_loop = asyncio.get_event_loop_policy().get_event_loop()
        except RuntimeError:
            previous_loop = None
        asyncio.set_event_loop(None)
        try:
            with patch.object(
                module,
                "collect_scheduler_processes",
                side_effect=[[types.SimpleNamespace(pid=123)], [], []],
            ):
                module.TokenizerManager.shutdown_schedulers(manager)
            self.assertIsInstance(sock_recv(receiver), ShutdownReq)
            self.assertFalse(sender.closed)
            with self.assertRaises(RuntimeError):
                asyncio.get_event_loop()
            with patch.object(module, "collect_scheduler_processes", return_value=[]):
                module.TokenizerManager.shutdown_schedulers(manager)
            self.assertEqual(receiver.poll(timeout=10), 0)
        finally:
            asyncio.set_event_loop(previous_loop)
            sender.close(linger=0)
            receiver.close(linger=0)
            context.term()

    def test_shutdown_with_unavailable_receiver_returns_for_process_cleanup(self):
        import zmq
        import zmq.asyncio

        from sglang.srt.managers import tokenizer_manager as module

        context = zmq.asyncio.Context()
        sender = context.socket(zmq.PUSH)
        manager = types.SimpleNamespace(
            send_to_scheduler=sender, tokenizer_ipc_name=None
        )
        try:
            with (
                patch.object(
                    module,
                    "collect_scheduler_processes",
                    return_value=[types.SimpleNamespace(pid=123)],
                ),
                patch.object(module.logger, "warning") as warning,
            ):
                module.TokenizerManager.shutdown_schedulers(manager)
                warning.assert_called_once()
            self.assertFalse(sender.closed)
        finally:
            sender.close(linger=0)
            context.term()

    def test_rejects_legacy_nccl_backend(self):
        with self.assertRaisesRegex(ValueError, "gpu_read must be a boolean"):
            make_storage(
                '{"backend":"flashkv","namespace":"test","gpu_read":{"backend":"nccl"}}'
            )


if __name__ == "__main__":
    unittest.main()
