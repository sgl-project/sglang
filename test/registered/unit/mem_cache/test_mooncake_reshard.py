"""CPU tests for the C++ Store PiecePut HiCache integration."""

import ctypes
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from datetime import timedelta
from itertools import count
from pathlib import Path
from queue import Queue
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
)
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
from sglang.srt.mem_cache.storage.mooncake_store.reshard_adapter import (
    ReshardManager,
    _head_ownership,
    collect_reshard_metadata,
    get_reshard_reader_type,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def pool(layers=3, heads=2, start=0, layout="page_first"):
    obj = MHATokenToKVPoolHost.__new__(MHATokenToKVPoolHost)
    obj.layout = layout
    obj.page_size = 4
    obj.size = 16
    obj.layer_num = obj.target_layer_num = layers
    obj.head_num = heads
    obj.head_dim = obj.v_head_dim = 8
    obj.start_layer = start
    obj.end_layer = start + layers
    obj.dtype = torch.float16
    pages = obj.size // obj.page_size
    dims = {
        "page_first": (obj.size, layers, heads, 8),
        "layer_first": (layers, obj.size, heads, 8),
        "page_first_direct": (pages, layers, obj.page_size, heads, 8),
        "page_head": (pages, heads, obj.page_size, layers, 8),
    }[layout]
    obj.kv_buffer = torch.zeros((2, *dims), dtype=torch.float16)
    return obj


def config():
    return HiCacheStorageConfig(
        tp_rank=0,
        tp_size=2,
        pp_rank=0,
        pp_size=2,
        attn_cp_rank=0,
        attn_cp_size=1,
        is_mla_model=False,
        enable_storage_metrics=False,
        is_page_first_layout=True,
        model_name="cpu-test",
        extra_config={"kv_reshard": {"model_revision": "revision"}},
    )


def collect(ctrl, cfg, total_kv_heads=4):
    model = SimpleNamespace(
        is_multimodal=False,
        num_hidden_layers=5,
        get_total_num_kv_heads=lambda: total_kv_heads,
        hf_config=SimpleNamespace(to_dict=lambda: {"layers": 5}),
    )

    from sglang.srt.mem_cache.storage.mooncake_store.reshard_adapter import (
        _describe_page,
    )

    def collect_rank_metadata(output, parts, group):
        if group == "tp":
            for t in range(cfg.tp_size):
                output[t] = [dict(parts[0], tp=t, writer_instance=f"tp-{t}")]
        else:
            for pp, layers in enumerate(([0, 1, 2], [3, 4])):
                if "error" in parts[0]:
                    output[pp] = [dict(row, pp=pp) for row in parts]
                    continue
                fake = pool(
                    layers=len(layers),
                    heads=parts[0]["heads"],
                    start=layers[0],
                    layout=ctrl.storage_host_pool.layout,
                )
                output[pp] = [
                    dict(
                        row,
                        pp=pp,
                        layers=layers,
                        writer_instance=f"pp-{pp}-tp-{row['tp']}",
                        exports={
                            name: _describe_page(fake, name) for name in row["exports"]
                        },
                    )
                    for row in parts
                ]

    with (
        patch(
            "sglang.srt.runtime_context.get_server_args",
            return_value=SimpleNamespace(dp_size=1, enable_lora=False),
        ),
        patch("sglang.srt.runtime_context.process_model_config", return_value=model),
        patch(
            "torch.distributed.get_world_size",
            side_effect=lambda group: cfg.tp_size if group == "tp" else cfg.pp_size,
        ),
        patch("torch.distributed.all_gather_object", side_effect=collect_rank_metadata),
    ):
        return collect_reshard_metadata(ctrl, cfg)


def _check_attach_consensus(rank, directory):
    dist = torch.distributed
    timeout = timedelta(seconds=10)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{directory}/rdzv",
        rank=rank,
        world_size=4,
        timeout=timeout,
    )
    try:
        for ranks in ([0, 1], [2, 3], [0, 2], [1, 3]):
            g = dist.new_group(ranks, timeout=timeout)
            if rank in ranks:
                if ranks[0] // 2 == ranks[1] // 2:
                    tp = g
                else:
                    pp = g
        cfg = config()
        cfg.pp_rank, cfg.tp_rank = divmod(rank, 2)
        host = pool(
            layers=3 if cfg.pp_rank == 0 else 2, start=0 if cfg.pp_rank == 0 else 3
        )
        ctrl = SimpleNamespace(
            storage_host_pool=host, mem_pool_host=host, tp_group=tp, pp_group=pp
        )
        model = SimpleNamespace(
            is_multimodal=False,
            num_hidden_layers=5,
            get_total_num_kv_heads=lambda: 4,
            hf_config=SimpleNamespace(to_dict=dict),
        )
        with (
            patch(
                "sglang.srt.runtime_context.get_server_args",
                return_value=SimpleNamespace(),
            ),
            patch(
                "sglang.srt.runtime_context.process_model_config", return_value=model
            ),
        ):
            if rank == 2:
                host.v_head_dim += 1
            try:
                collect_reshard_metadata(ctrl, cfg)
            except Exception as exc:
                diagnostic = str(exc)
            else:
                diagnostic = "unexpected success"
            Path(directory, f"rank-{rank}").write_text(diagnostic)
            host.v_head_dim = host.head_dim
            if rank == 1:
                ctrl.storage_backend = object()
            try:
                collect_reshard_metadata(ctrl, cfg)
            except ValueError as exc:
                assert "PP0/TP1" in str(exc) and "retry detach" in str(exc)
            else:
                raise AssertionError("expected a coordinated cleanup-pending error")
            ctrl.storage_backend = None
            # All ranks left both axes of the failed attempt in sync.
            metadata = collect_reshard_metadata(ctrl, cfg)
            assert len(metadata["parts"]) == 4
    finally:
        dist.destroy_process_group()


def _has_piece_put():
    try:
        from mooncake.store import MooncakeDistributedStore
    except ImportError:
        return False
    return hasattr(MooncakeDistributedStore, "batch_piece_put")


@unittest.skipUnless(
    get_reshard_reader_type() is not None and _has_piece_put(),
    "requires Mooncake GatherPageReader and PiecePut",
)
class TestMooncakeReshard(unittest.TestCase):
    def test_attach_failure_is_agreed_across_tp_and_pp(self):
        with tempfile.TemporaryDirectory() as directory:
            torch.multiprocessing.spawn(
                _check_attach_consensus, args=(directory,), nprocs=4
            )
            messages = {
                Path(directory, f"rank-{rank}").read_text() for rank in range(4)
            }
            self.assertEqual(len(messages), 1)
            self.assertRegex(messages.pop(), r"PP1/TP0.*matching K/V dimensions")

    def test_collects_actual_unequal_layers_and_shared_writer_cohort(self):
        host = pool()
        ctrl = SimpleNamespace(
            storage_host_pool=host, mem_pool_host=host, tp_group="tp", pp_group="pp"
        )
        cfg = config()
        meta = collect(ctrl, cfg)
        self.assertEqual(
            [p["layers"] for p in meta["parts"]], [[0, 1, 2], [0, 1, 2], [3, 4], [3, 4]]
        )
        self.assertEqual(len(meta["writer_id"]), 64)
        self.assertEqual(
            [_head_ownership(meta, r)[0] for r in meta["parts"]], [0, 2, 0, 2]
        )

    def test_rejects_unsupported_hybrid_and_missing_revision(self):
        host = pool()
        ctrl = SimpleNamespace(
            storage_host_pool=host,
            mem_pool_host=SimpleNamespace(entries=[1, 2]),
            tp_group="tp",
            pp_group="pp",
        )
        with self.assertRaises(ValueError):
            collect(ctrl, config())
        ctrl.mem_pool_host = host
        cfg = config()
        cfg.kv_sharded_store = True
        with self.assertRaisesRegex(ValueError, "KV sharding"):
            collect(ctrl, cfg)
        cfg.kv_sharded_store = False
        cfg.extra_config["kv_reshard"].pop("model_revision")
        with self.assertRaises(ValueError):
            collect(ctrl, cfg)

    def adapter(self, layout="page_first", settings=None, host=None):
        if host is None:
            host = pool(layout=layout)
        cfg = config()
        cfg.extra_config["kv_reshard"].update(settings or {})
        cfg.kv_reshard_metadata = collect(
            SimpleNamespace(
                storage_host_pool=host, mem_pool_host=host, tp_group="tp", pp_group="pp"
            ),
            cfg,
        )
        raw = Mock()
        raw.register_buffer.return_value = raw.unregister_buffer.return_value = 0
        adapter = ReshardManager(raw, host, cfg)
        self.addCleanup(adapter.close)
        return adapter, host, raw

    def single_rank(self, raw, host, *, mla=False):
        cfg = config()
        cfg.tp_size = cfg.pp_size = 1
        cfg.is_mla_model = mla
        ctrl = SimpleNamespace(
            storage_host_pool=host, mem_pool_host=host, tp_group=None, pp_group=None
        )
        cfg.kv_reshard_metadata = collect(
            ctrl, cfg, total_kv_heads=1 if mla else host.head_num
        )
        manager = ReshardManager(raw, host, cfg)
        self.addCleanup(manager.close)
        return manager

    def backend(self, manager, raw):
        from contextlib import nullcontext

        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
            MooncakeStore,
        )

        backend = MooncakeStore.__new__(MooncakeStore)
        backend.unified_suffixes = backend.config_prefix = None
        backend.enable_storage_metrics = backend.is_mla_backend = (
            backend.should_split_heads
        ) = False
        backend.kv_reshard, backend.store, backend.mem_pool_host = (
            manager,
            raw,
            manager.pool,
        )
        backend.request_context = lambda **kwargs: nullcontext()
        return backend

    def test_detach_attempts_all_unregistrations_and_can_retry(self):
        from sglang.srt.managers.cache_controller import HiCacheController
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
            MooncakeStore,
        )
        from sglang.srt.mem_cache.unified_cache.storage_attachment import (
            StorageAttachment,
        )

        manager, _, raw = self.adapter()
        pointers = []
        for component in manager.components:
            writer = component.writer
            writer._register_header()
            pointers.append(writer.header_ptr)
        scratch = manager._scratch_ptr
        reader = Mock()
        manager.reader = reader
        pending = {pointers[0]}

        def unregister(ptr):
            if ptr in pending:
                pending.remove(ptr)
                return -1
            return 0

        raw.unregister_buffer.side_effect = unregister
        backend = MooncakeStore.__new__(MooncakeStore)
        hbm = backend.hbm_segment = Mock()
        backend.kv_reshard = manager
        cc = HiCacheController.__new__(HiCacheController)
        cc.storage_backend, cc.enable_storage = backend, True
        cc.storage_stop_event = Event()
        cc._stop_storage_threads = Mock()
        cc._destroy_sync_groups = Mock()
        cc.prefetch_hits_sync_groups, cc.prefetch_completion_sync_groups = [], []
        cache = Mock(
            cache_controller=cc, enable_storage=True, storage_kv_events_enabled=False
        )
        attachment = StorageAttachment(cache)
        with patch.object(attachment, "_release_pending_storage_ops"):
            ok, message = attachment.detach()
            calls = [c.args[0] for c in raw.unregister_buffer.call_args_list]
            self.assertCountEqual(calls, [*pointers, scratch])
            self.assertFalse(ok)
            self.assertIn("detach", message.lower())
            self.assertFalse(cache.enable_storage)
            self.assertFalse(cc.enable_storage)
            self.assertIs(cc.storage_backend, backend)
            self.assertIs(backend.kv_reshard, manager)
            hbm.close.assert_called_once()
            with self.assertRaisesRegex(RuntimeError, "detach"):
                cc.attach_storage_backend("mooncake")
            self.assertTrue(attachment.detach()[0])
        self.assertIsNone(cc.storage_backend)
        self.assertEqual(raw.unregister_buffer.call_args_list[-1].args, (pointers[0],))
        self.assertEqual(raw.unregister_buffer.call_count, 4)
        reader.close.assert_called_once()
        hbm.close.assert_called_once()
        self.assertIsNone(backend.kv_reshard)

    def test_attach_rollback_keeps_failed_scratch_registration_for_retry(self):
        from sglang.srt.managers import cache_controller
        from sglang.srt.mem_cache.hicache_storage import StorageBackendCloseError
        from sglang.srt.mem_cache.storage import StorageBackendFactory

        manager, host, raw = self.adapter()
        scratch = manager._scratch_ptr
        raw.unregister_buffer.side_effect = [-1, -1, 0]
        backend = self.backend(manager, raw)
        backend.hbm_segment = None
        backend.register_mem_pool_host = Mock(side_effect=RuntimeError("attach failed"))
        cc = object.__new__(cache_controller.HiCacheController)
        cc.storage_host_pool = host
        cc.enable_storage = False
        cc.storage_stop_event = Event()
        cc.prefetch_hits_sync_groups, cc.prefetch_completion_sync_groups = [], []
        cc._stop_storage_threads = Mock()
        cc._destroy_sync_groups = Mock()
        cc._generate_storage_config = Mock(return_value=config())
        with (
            patch.object(cache_controller, "ensure_native_hash"),
            patch.object(
                cache_controller,
                "get_memory",
                return_value=SimpleNamespace(hicache_storage_key_scheme="legacy"),
            ),
            patch.object(
                cache_controller,
                "get_parallel",
                return_value=SimpleNamespace(attn_dcp_size=1),
            ),
            patch.object(StorageBackendFactory, "create_backend", return_value=backend),
            patch(
                "sglang.srt.mem_cache.storage.mooncake_store.reshard_adapter.collect_reshard_metadata",
                return_value={},
            ),
            self.assertRaisesRegex(StorageBackendCloseError, "retry detach"),
        ):
            cc.attach_storage_backend(
                "mooncake", storage_backend_extra_config=config().extra_config
            )
        self.assertFalse(cc.enable_storage)
        self.assertIs(cc.storage_backend, backend)
        with self.assertRaises(StorageBackendCloseError):
            cc.detach_storage_backend()
        self.assertIs(cc.storage_backend, backend)
        self.assertEqual(manager._scratch_ptr, scratch)
        cc.detach_storage_backend()
        self.assertIsNone(cc.storage_backend)
        self.assertIsNone(manager._scratch_ptr)
        self.assertEqual(
            [call.args for call in raw.unregister_buffer.call_args_list],
            [(scratch,)] * 3,
        )

    def test_reader_supplies_registration_size(self):
        from sglang.srt.mem_cache.hicache_storage import STORAGE_BATCH_SIZE

        reader = get_reshard_reader_type()
        with patch.object(
            reader, "scratch_bytes", return_value=8192, create=True
        ) as size:
            manager, _, store = self.adapter()
            size.assert_called_once_with(STORAGE_BATCH_SIZE)
            self.assertEqual(len(manager._scratch), 8192)
            store.register_buffer.assert_any_call(manager._scratch_ptr, 8192)

    def test_piece_write_requires_backup_id(self):
        manager, _, raw = self.adapter()
        backend = self.backend(manager, raw)
        for info in (None, HiCacheStorageExtraInfo()):
            with self.assertRaisesRegex(ValueError, "backup ID"):
                backend.batch_set_v1(["page"], torch.arange(4), info)
        raw.batch_is_exist.assert_not_called()
        raw.batch_piece_put.assert_not_called()

    def test_piece_success_waits_for_full_publication(self):
        manager, host, raw = self.adapter()
        writer = manager.components[0].writer
        raw.batch_is_exist.side_effect = [[0], [0], [1], [1]]
        raw.batch_piece_put.return_value = [0]
        args = (["page"], [[host.k_buffer.data_ptr()]], [[writer.size]])
        with patch("time.sleep") as wait:
            self.assertEqual(writer.upload(*args, backup_id=0), [0])
            wait.assert_called_once()
        self.assertEqual(writer.upload(*args, backup_id=0), [0])
        raw.batch_piece_put.assert_called_once()

    def test_hard_failure_does_not_stop_polling_other_pages(self):
        manager, host, raw = self.adapter()
        writer = manager.components[0].writer
        keys = ["late", "hit", "failed", "exists", "busy"]
        raw.batch_piece_put.return_value = [0, -600, -705, -1010]
        raw.batch_is_exist.side_effect = [
            [0, 1, 0, 0, 0],  # Pre-existing hit skips PiecePut.
            [0, 0, 0, 0],  # Nothing else has been published yet.
            [1, 1, 0],
            [1],
        ]
        with patch("time.sleep"):
            result = writer.upload(
                keys,
                [[host.k_buffer.data_ptr()]] * len(keys),
                [[writer.size]] * len(keys),
                backup_id=0,
            )
        self.assertEqual(result, [0, 0, -600, 0, 0])
        self.assertEqual(
            [call.args[0] for call in raw.batch_is_exist.call_args_list],
            [
                keys,
                ["late", "failed", "exists", "busy"],
                ["late", "exists", "busy"],
                ["busy"],
            ],
        )

    def test_only_unpublished_pages_fail_at_deadline(self):
        manager, host, raw = self.adapter()
        writer = manager.components[0].writer
        keys = ["failed", "late", "missing", "busy"]
        raw.batch_piece_put.return_value = [-600, 0, 0, -1010]
        raw.batch_is_exist.side_effect = [[0] * 4, [0] * 4, [1, 0, 0]]
        with patch(
            "sglang.srt.mem_cache.storage.mooncake_store.piece_writer.time"
        ) as clock:
            clock.monotonic.side_effect = [0, 1, 11]
            result = writer.upload(
                keys,
                [[host.k_buffer.data_ptr()]] * len(keys),
                [[writer.size]] * len(keys),
                backup_id=0,
            )
        self.assertEqual(result, [-600, 0, -1, -1010])
        clock.sleep.assert_called_once()

    def test_unpublished_piece_times_out_and_retry_uses_new_write_id(self):
        manager, host, raw = self.adapter()
        writer = manager.components[0].writer
        raw.batch_is_exist.return_value = [0]
        raw.batch_piece_put.return_value = [0]
        args = (["page"], [[host.k_buffer.data_ptr()]], [[writer.size]])
        with patch("time.monotonic", side_effect=[0, 11, 12, 23]):
            self.assertNotEqual(writer.upload(*args, backup_id=0), [0])
            self.assertNotEqual(writer.upload(*args, backup_id=1), [0])
        first, second = raw.batch_piece_put.call_args_list
        self.assertNotEqual(
            first.args[0][0].target.write_id, second.args[0][0].target.write_id
        )

    def test_header_registration_failure_cannot_submit(self):
        manager, _, raw = self.adapter()
        raw.register_buffer.return_value = -1
        raw.batch_is_exist.return_value = [0]
        with self.assertRaisesRegex(RuntimeError, "PiecePut header"):
            manager.batch_set_v1(["key"], torch.arange(4), backup_id=0)
        raw.batch_piece_put.assert_not_called()

    def test_page_keys_are_topology_free_and_pool_replacement_is_rejected(self):
        adapter, host, _ = self.adapter()
        tagged = "tenant_model_hash"
        k, v = adapter.components
        self.assertEqual(
            adapter.object_keys([tagged]),
            [
                f"{tagged}_m{k.model_domain}_gather_bytes_key",
                f"{tagged}_m{v.model_domain}_gather_bytes_value",
            ],
        )
        host.kv_buffer = host.kv_buffer.clone()
        with self.assertRaisesRegex(ValueError, "pool changed"):
            adapter.read_pages(["hash"], torch.arange(4))

    def test_non_adjacent_pages_across_dense_layouts(self):
        def logical(host):
            # [K/V, page, token, layer, head, dim] in every layout.
            kv = host.kv_buffer
            if host.layout == "page_head":
                return kv.permute(0, 1, 3, 4, 2, 5)
            if host.layout == "page_first_direct":
                return kv.transpose(2, 3)
            if host.layout == "layer_first":
                kv = kv.transpose(1, 2)
            return kv.unflatten(1, (-1, host.page_size))

        layouts = ("page_first", "layer_first", "page_first_direct", "page_head")
        keys = ["a", "b"]
        for layout in layouts:
            raw, _ = self.memory_store()
            src = pool(layers=5, heads=4, layout=layout)
            src.kv_buffer.copy_(
                torch.arange(src.kv_buffer.numel())
                .reshape_as(src.kv_buffer)
                .remainder(997)
            )
            writer = self.single_rank(raw, src)
            indices = torch.tensor([8, 9, 10, 11, 0, 1, 2, 3])
            self.assertEqual(
                writer.batch_set_v1(keys, indices, backup_id=0), [True, True]
            )
            for dest in layouts:
                with self.subTest(source=layout, destination=dest):
                    dst = pool(layers=5, heads=4, layout=dest)
                    reader = self.backend(self.single_rank(raw, dst), raw)
                    target = torch.tensor([4, 5, 6, 7, 12, 13, 14, 15])
                    self.assertEqual(reader.batch_get_v1(keys, target), [True, True])
                    torch.testing.assert_close(
                        logical(dst)[:, [1, 3]], logical(src)[:, [2, 0]], rtol=0, atol=0
                    )
                    self.assertEqual(logical(dst)[:, [0, 2]].count_nonzero(), 0)

    def test_custom_source_mapping_rejects_other_component_buffer(self):
        host = pool()
        indices = torch.arange(host.page_size)
        pointers, sizes = host.get_page_buffer_meta(indices)
        with patch.object(
            host, "get_page_buffer_meta", return_value=(pointers[::-1], sizes)
        ):
            adapter, _, _ = self.adapter(host=host)
            with patch.object(
                type(adapter.components[0].writer), "upload", return_value=[0]
            ) as upload:
                with self.assertRaisesRegex(ValueError, "source page spans"):
                    adapter.batch_set_v1(["page"], indices, backup_id=0)
            upload.assert_not_called()
            with patch.object(adapter.reader, "batch_get_into") as read:
                with self.assertRaisesRegex(ValueError, "page spans"):
                    adapter.read_pages(["page"], indices)
            read.assert_not_called()

    def test_custom_source_mapping_is_queried_for_the_actual_batch(self):
        host = pool()
        original = host.get_page_buffer_meta
        indices = torch.tensor([8, 9, 10, 11, 0, 1, 2, 3])
        remapped = indices.reshape(-1, host.page_size).flip(0).flatten()
        pointers, sizes = original(remapped)
        with patch.object(
            host, "get_page_buffer_meta", return_value=(pointers, sizes)
        ) as lookup:
            adapter, _, _ = self.adapter(host=host)
            with patch.object(
                type(adapter.components[0].writer), "upload", return_value=[0, 0]
            ) as upload:
                self.assertEqual(
                    adapter.batch_set_v1(["a", "b"], indices, backup_id=0), [True, True]
                )
            lookup.assert_called_once_with(indices)
            for plane, call in enumerate(upload.call_args_list):
                self.assertEqual(call.args[1], [[p] for p in pointers[plane::2]])
                self.assertEqual(call.args[2], [[n] for n in sizes[plane::2]])

    @staticmethod
    def memory_store():
        objects = {}
        raw = Mock()
        raw.register_buffer.return_value = raw.unregister_buffer.return_value = 0
        raw.batch_is_exist.side_effect = lambda keys: [int(k in objects) for k in keys]

        from threading import Lock

        pieces = {}
        lock = Lock()

        def put(items):
            with lock:
                for item in items:
                    target = item.target
                    row = pieces.setdefault((item.key, target.write_id), {})
                    assert target.offset not in row
                    row[target.offset] = b"".join(
                        ctypes.string_at(p, n)
                        for p, n in zip(item.ptrs, item.sizes, strict=True)
                    )
                    if sum(map(len, row.values())) == target.total_size:
                        data = bytearray()
                        for off in sorted(row):
                            assert off == len(data)
                            data.extend(row[off])
                        objects[item.key] = bytes(data)
                        del pieces[item.key, target.write_id]
            return [0] * len(items)

        def get(snapshot, pointers, keys, destinations, sources, sizes):
            result = []
            for ptr, names, dsts, srcs, lengths in zip(
                pointers, keys, destinations, sources, sizes
            ):
                group = []
                for key, doffs, soffs, lens in zip(names, dsts, srcs, lengths):
                    counts = []
                    for dst, src, n in zip(doffs, soffs, lens):
                        data = snapshot[key][src : src + n]
                        ctypes.memmove(ptr + dst, data, len(data))
                        counts.append(len(data))
                    group.append(counts)
                result.append(group)
            return result

        raw.batch_piece_put.side_effect = put
        raw.prepare_get_into_ranges_snapshot.side_effect = lambda keys: {
            k: objects.get(k, b"") for k in keys
        }
        raw.get_into_ranges_from_snapshot.side_effect = get
        return raw, objects

    def test_replicated_kv_backup_and_cross_topology_restore(self):
        from sglang.srt.managers.cache_controller import HiCacheController
        from sglang.srt.mem_cache.pool_host.page_unified import PageUnifiedLayout

        def attach(raw, tp, heads, layout):
            ranks = []
            for rank in range(tp):
                local_heads = max(1, heads // tp)
                host = pool(layers=5, heads=local_heads)
                if layout == "page_unified":
                    host.layout = layout
                    host.page_unified_layout = PageUnifiedLayout(
                        page_size=4,
                        layer_num=5,
                        head_num=local_heads,
                        head_group_num=1,
                        head_dim=8,
                        itemsize=2,
                    )
                    host.kv_buffer = torch.zeros(
                        host.page_unified_layout.page_dims(4), dtype=host.dtype
                    )
                cfg = config()
                cfg.tp_rank, cfg.tp_size, cfg.pp_size = rank, tp, 1
                ctrl = SimpleNamespace(
                    storage_host_pool=host,
                    mem_pool_host=host,
                    tp_group="tp",
                    pp_group=None,
                )
                cfg.kv_reshard_metadata = collect(ctrl, cfg, total_kv_heads=heads)
                manager = ReshardManager(raw, host, cfg)
                self.addCleanup(manager.close)
                cc = HiCacheController.__new__(HiCacheController)
                cc.storage_config = cfg
                cc._backup_sequence = count()
                cc.page_size = host.page_size
                cc.backup_queue, cc.ack_backup_queue = Queue(), Queue()
                cc.storage_stop_event = Event()
                cc.page_set_func = Mock(
                    side_effect=lambda keys, indices, info, m=manager: all(
                        m.batch_set_v1(keys, indices, backup_id=info.backup_id)
                    )
                )
                self.assertEqual(cc.backup_skip, rank % max(1, tp // heads) != 0)
                self.assertTrue(
                    all(
                        (c.writer is None) == cc.backup_skip for c in manager.components
                    )
                )
                ranks.append((cc, manager, host))
            return ranks

        def backup(ranks, key, slot):
            indices = torch.arange(slot * 4, slot * 4 + 4)
            with ThreadPoolExecutor(len(ranks)) as threads:
                ops = []
                try:
                    for cc, _, _ in ranks:
                        op_id = cc.write_storage(indices, [], hash_value=[key])
                        ops.append((cc, op_id, threads.submit(cc.backup_thread_func)))
                    for cc, op_id, _ in ops:
                        op = cc.ack_backup_queue.get(timeout=15)
                        self.assertEqual(op.id, op_id)
                        self.assertEqual(
                            op.completed_tokens, 0 if cc.backup_skip else 4
                        )
                        self.assertEqual(
                            cc.page_set_func.call_count, int(not cc.backup_skip)
                        )
                finally:
                    for cc, _, _ in ops:
                        cc.storage_stop_event.set()
                        cc.backup_queue.put(None)
                for _, _, job in ops:
                    job.result()

        def page(host, slot):
            # A [K/V, token, layer, head, dim] view of the requested physical slot.
            if host.layout == "page_unified":
                return host.kv_buffer[slot, 0].permute(1, 2, 0, 3, 4)
            return host.kv_buffer[:, slot * 4 : (slot + 1) * 4]

        def restore(manager, key):
            self.assertTrue(
                all(n > 0 for n in manager.read_pages([key], torch.arange(4, 8)))
            )

        for tp, heads in ((2, 1), (4, 2)):
            for layout in ("page_first", "page_unified"):
                with self.subTest(tp=tp, heads=heads, layout=layout):
                    raw, objects = self.memory_store()
                    replicated = attach(raw, tp, heads, layout)
                    single = attach(raw, 1, heads, layout)
                    expected = torch.arange(
                        2 * 4 * 5 * heads * 8, dtype=torch.float16
                    ).view(2, 4, 5, heads, 8)
                    for rank, (cc, _, host) in enumerate(replicated):
                        head = rank // (tp // heads)
                        page(host, 0).copy_(expected[:, :, :, head : head + 1])
                        if cc.backup_skip:
                            page(host, 0).fill_(-1)
                    backup(replicated, "from-tp", 0)
                    _, reader, host = single[0]
                    self.assertEqual(set(objects), set(reader.object_keys(["from-tp"])))

                    restore(reader, "from-tp")
                    self.assertTrue(torch.equal(page(host, 1), expected))
                    backup(single, "from-one", 1)
                    for rank, (_, manager, local) in enumerate(replicated):
                        restore(manager, "from-one")
                        head = rank // (tp // heads)
                        self.assertTrue(
                            torch.equal(
                                page(local, 1), expected[:, :, :, head : head + 1]
                            )
                        )

    def _two_writers(self, raw):
        managers = []
        hosts = []
        for rank in range(2):
            host = pool(layers=5, heads=2, layout="page_first_direct")
            cfg = config()
            cfg.tp_rank = rank
            cfg.tp_size = 2
            cfg.pp_size = 1
            cfg.kv_reshard_metadata = collect(
                SimpleNamespace(
                    storage_host_pool=host,
                    mem_pool_host=host,
                    tp_group="tp",
                    pp_group=None,
                ),
                cfg,
            )
            # All ranks in this simulated cohort share the same publisher ID.
            cfg.kv_reshard_metadata["writer_id"] = self.id()
            manager = ReshardManager(raw, host, cfg)
            self.addCleanup(manager.close)
            hosts.append(host)
            managers.append(manager)
            page = host.kv_buffer[:, 1]
            page.copy_(
                torch.arange(page.numel()).reshape_as(page).remainder(251) + rank * 300
            )
        return managers, hosts

    def test_k_lookup_error_does_not_shift_the_next_v_write(self):
        raw, objects = self.memory_store()
        managers, _ = self._two_writers(raw)
        backends = [self.backend(m, raw) for m in managers]
        indices = torch.arange(4, 8)
        first = HiCacheStorageExtraInfo(backup_id=0)
        with (
            patch.object(raw, "batch_is_exist", return_value=[-1]),
            self.assertRaisesRegex(RuntimeError, "lookup failed"),
        ):
            backends[1].batch_set_v1(["first"], indices, first)
        # Only rank 0 reaches V. Expire both publication polls without sleeping.
        with patch(
            "sglang.srt.mem_cache.storage.mooncake_store.piece_writer.time"
        ) as clock:
            clock.monotonic.side_effect = [0, 11, 12, 23]
            self.assertEqual(
                backends[0].batch_set_v1(["first"], indices, first), [False]
            )
        self.assertFalse(objects)
        retry = HiCacheStorageExtraInfo(backup_id=1)
        with ThreadPoolExecutor(2) as executor:
            writes = [
                executor.submit(b.batch_set_v1, ["next"], indices, retry)
                for b in backends
            ]
            for task in writes:
                self.assertEqual(task.result(timeout=15), [True])
        self.assertEqual(set(objects), set(managers[0].object_keys(["next"])))

    def test_direct_writes_matching_planes_in_rank_order(self):
        raw, objects = self.memory_store()
        managers, hosts = self._two_writers(raw)
        with ThreadPoolExecutor(2) as executor:
            writes = [
                executor.submit(m.batch_set_v1, ["x"], torch.arange(4, 8), backup_id=0)
                for m in managers
            ]
            for task in writes:
                self.assertEqual(task.result(timeout=15), [True])
        keys = managers[0].object_keys(["x"])
        self.assertEqual(len(keys), 2)
        self.assertEqual(set(keys), set(objects))
        for plane, key in enumerate(keys):
            header = managers[0].components[plane].writer.header
            expected = b"".join(h.kv_buffer[plane, 1].numpy().tobytes() for h in hosts)
            self.assertEqual(objects[key][len(header) :], expected)

    def test_unified_reshard_restores_both_planes_with_different_head_groups(self):
        from sglang.srt.mem_cache.pool_host.page_unified import PageUnifiedLayout

        raw, objects = self.memory_store()
        managers = []
        tensors = []
        for groups in (2, 4):
            host = pool(layers=5, heads=4)
            host.layout = "page_unified"
            host.page_unified_layout = PageUnifiedLayout(
                page_size=4,
                layer_num=5,
                head_num=4,
                head_group_num=groups,
                head_dim=8,
                itemsize=2,
            )
            host.kv_buffer = torch.zeros(
                host.page_unified_layout.page_dims(4), dtype=host.dtype
            )
            managers.append(self.single_rank(raw, host))
            tensors.append(host.kv_buffer)
        writer, reader = managers
        src, dst = tensors
        src[1].copy_(torch.arange(src[1].numel()).reshape_as(src[1]).remainder(997))
        self.assertEqual(
            writer.batch_set_v1(["hit"], torch.arange(4, 8), backup_id=0), [True]
        )
        self.assertEqual(list(objects), reader.object_keys(["hit"]))
        (key,) = writer.object_keys(["hit"])
        header = writer.components[0].writer.header
        self.assertEqual(
            objects[key][len(header) :], src[1].contiguous().numpy().tobytes()
        )
        backend = self.backend(reader, raw)
        self.assertEqual(backend.batch_exists(["hit", "missing"]), 1)
        for slot in (2, 0):
            indices = torch.arange(4 * slot, 4 * slot + 8)
            self.assertEqual(
                backend.batch_get_v1(["hit", "missing"], indices), [True, False]
            )
            # Two heads per group in the writer, one in the reader.
            expected = src[1].permute(0, 4, 1, 2, 3, 5).reshape_as(dst[slot])
            torch.testing.assert_close(dst[slot], expected, rtol=0, atol=0)

    def test_unified_dense_latent_uses_the_registered_page_bytes(self):
        from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
        from sglang.srt.mem_cache.pool_host.page_unified import PageUnifiedLayout

        host = MLATokenToKVPoolHost.__new__(MLATokenToKVPoolHost)
        host.layout, host.dtype = "page_unified", torch.float16
        host.size, host.page_size, host.kv_cache_dim = 16, 4, 8
        host.start_layer, host.end_layer = 0, 5
        host.layer_num = host.target_layer_num = 5
        host.dsa_kv_cache_store_fp8 = False
        host.page_unified_layout = PageUnifiedLayout(
            page_size=4,
            layer_num=5,
            head_num=1,
            head_group_num=1,
            head_dim=8,
            itemsize=2,
            is_mla=True,
        )
        tensor = torch.zeros(host.page_unified_layout.page_dims(4), dtype=host.dtype)
        host.kv_buffer = tensor
        raw, objects = self.memory_store()
        manager = self.single_rank(raw, host, mla=True)
        tensor[1].copy_(torch.arange(tensor[1].numel()).reshape_as(tensor[1]))
        self.assertEqual(
            manager.batch_set_v1(["hit"], torch.arange(4, 8), backup_id=0), [True]
        )
        self.assertEqual(list(objects), manager.object_keys(["hit"]))
        self.assertEqual(
            manager.read_pages(["hit"], torch.arange(8, 12)), [tensor[1].nbytes]
        )
        torch.testing.assert_close(tensor[2], tensor[1], rtol=0, atol=0)

        # Direct MLA can pad each page for I/O alignment. Only its payload
        # belongs to the key, and the next slot starts at page_stride_bytes.
        direct = copy(host)
        direct.layout = "page_first_direct"
        direct.dcp_size, direct.storage_page_align = 1, 512
        pitch = direct.page_stride_bytes // host.dtype.itemsize
        backing = torch.full((4, pitch), -1, dtype=host.dtype)
        direct.kv_buffer = backing[:, : tensor[1].numel()].view(4, 5, 4, 1, 8)
        reader = self.backend(self.single_rank(raw, direct, mla=True), raw)
        self.assertEqual(reader.batch_get_v1(["hit"], torch.arange(12, 16)), [True])
        torch.testing.assert_close(direct.kv_buffer[3].squeeze(-2), tensor[1])
        self.assertTrue((backing[:, tensor[1].numel() :] == -1).all())

    def test_writer_describes_real_strides_with_unchanged_pool_name(self):

        raw, _ = self.memory_store()
        src = pool(layers=5, heads=4, layout="page_first_direct")
        dst = pool(layers=5, heads=4, layout="page_first_direct")
        # Logical [plane,page,layer,token,head,dim]; head precedes layer in storage.
        src.kv_buffer = torch.empty((2, 4, 4, 5, 4, 8), dtype=src.dtype).permute(
            0, 1, 3, 4, 2, 5
        )
        src.kv_buffer.copy_(
            torch.arange(src.kv_buffer.numel()).reshape_as(src.kv_buffer).remainder(997)
        )

        writer, reader = self.single_rank(raw, src), self.single_rank(raw, dst)
        expected = writer.components[0].writer.manifest.slices[0]
        self.assertEqual(expected.strides[-2], 5 * 4 * 8 * 2)
        self.assertEqual(
            writer.batch_set_v1(["hash"], torch.arange(4, 8), backup_id=0), [True]
        )
        result = reader.read_pages(["hash"], torch.arange(8, 12))
        self.assertTrue(all(n > 0 for n in result))
        torch.testing.assert_close(dst.kv_buffer[:, 2], src.kv_buffer[:, 1])

    def test_restores_existing_head_packed_keys_and_skips_republication(self):
        from mooncake.reshard.kv_cache import (
            ByteSlice,
            ObjectGeometry,
            encode_gather_object_header,
        )

        raw, objects = self.memory_store()
        host = pool(layers=5, heads=4, layout="page_first_direct")
        manager = self.single_rank(raw, host)
        expected = torch.arange(2 * 5 * 4 * 4 * 8, dtype=host.dtype).reshape(
            2, 5, 4, 4, 8
        )
        for key, plane in zip(manager.object_keys(["old"]), expected, strict=True):
            packed = plane.permute(2, 1, 0, 3).contiguous()
            logical = packed.permute(2, 1, 0, 3)
            piece = ByteSlice(
                (0, 0, 0, 0),
                tuple(logical.shape),
                0,
                tuple(i * logical.element_size() for i in logical.stride()),
            )
            geom = ObjectGeometry(
                piece.shape, logical.element_size(), (packed.nbytes,), (piece,)
            )
            objects[key] = encode_gather_object_header(geom) + packed.numpy().tobytes()
        backend = self.backend(manager, raw)
        self.assertEqual(backend.batch_get_v1(["old"], torch.arange(4, 8)), [True])
        torch.testing.assert_close(host.kv_buffer[:, 1], expected, rtol=0, atol=0)
        self.assertEqual(
            manager.batch_set_v1(["old"], torch.arange(8, 12), backup_id=0), [True]
        )
        raw.batch_piece_put.assert_not_called()

    def test_sdk_round_trip_through_adapter(self):
        host = pool(layers=5, heads=4)
        raw, objects = self.memory_store()
        adapter = self.single_rank(raw, host)
        for n, tensor in enumerate((host.k_buffer, host.v_buffer), start=1):
            tensor[:4].copy_(
                n * 100 + torch.arange(tensor[:4].numel()).reshape_as(tensor[:4])
            )
        keys = ["hit", "miss"]
        self.assertEqual(
            adapter.batch_set_v1(keys[:1], torch.arange(4), backup_id=0), [True]
        )
        backend = self.backend(adapter, raw)
        # The very same reader handles two homogeneous physical batches.
        self.assertTrue(
            backend.batch_set_v1(
                ["second"], torch.arange(4, 8), HiCacheStorageExtraInfo(backup_id=1)
            )[0]
        )
        with patch.object(
            adapter.reader, "batch_get_into", wraps=adapter.reader.batch_get_into
        ) as read:
            self.assertEqual(
                backend.batch_get_v1(["hit", "second"], torch.arange(8, 16)),
                [True, True],
            )
        k0, v0, k1, v1 = adapter.object_keys(["hit", "second"])
        self.assertEqual(
            [tuple(c.args[0]) for c in read.call_args_list], [(k0, k1), (v0, v1)]
        )
        self.assertEqual(
            [c.kwargs["target_manifest"] for c in read.call_args_list],
            [c.target for c in adapter.components],
        )
        self.assertEqual(backend.batch_get_v1(keys, torch.arange(8, 16)), [True, False])
        for t in (host.k_buffer, host.v_buffer):
            torch.testing.assert_close(t[8:12], t[:4], rtol=0, atol=0)
        k, v = adapter.object_keys(keys[:1])
        self.assertEqual(backend.batch_exists(keys), 1)
        # Even if the first K is missing, the V reader receives its full batch.
        first_k = objects.pop(k0)
        with patch.object(
            adapter.reader, "batch_get_into", wraps=adapter.reader.batch_get_into
        ) as read:
            self.assertEqual(
                backend.batch_get_v1(["hit", "second"], torch.arange(8, 16)),
                [False, False],
            )
        self.assertEqual(
            [tuple(call.args[0]) for call in read.call_args_list], [(k0, k1), (v0, v1)]
        )
        objects[k0] = first_k
        second_v = objects.pop(v1)
        self.assertEqual(
            backend.batch_get_v1(["hit", "second"], torch.arange(8, 16)), [True, False]
        )
        objects[v1] = second_v
        saved = objects[k]
        del objects[v]
        self.assertEqual(backend.batch_exists(keys), 0)
        self.assertEqual(backend.batch_get_v1(keys[:1], torch.arange(8, 12)), [False])
        self.assertEqual(
            backend.batch_set_v1(
                keys[:1], torch.arange(4), HiCacheStorageExtraInfo(backup_id=2)
            ),
            [True],
        )
        self.assertEqual(backend.batch_exists(keys), 1)
        self.assertEqual(backend.batch_get_v1(keys, torch.arange(8, 16)), [True, False])
        self.assertEqual(objects[k], saved)
        self.assertEqual(set(objects), {k, v, k1, v1})
        self.assertEqual(backend.batch_get_v1([], torch.arange(0)), [])


class TestReshardIntegration(unittest.TestCase):
    def test_backup_id_survives_skipped_batches_and_local_prefetch(self):
        from sglang.srt.managers.cache_controller import (
            HiCacheController,
            PrefetchOperation,
        )
        from sglang.srt.mem_cache.hicache_storage import STORAGE_BATCH_SIZE
        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
            HybridCacheController,
        )

        for cls in (HiCacheController, HybridCacheController):
            for fail_first in (False, True):
                with self.subTest(controller=cls.__name__, fail_first=fail_first):
                    cc = object.__new__(cls)
                    cc._backup_sequence = count()
                    cc.backup_queue = Queue()
                    cc.page_size = 1
                    cc.storage_stop_event = Event()
                    cc.page_set_func = Mock(side_effect=[not fail_first, True, True])
                    write = (
                        cc._page_backup
                        if cls is HiCacheController
                        else cc._page_backup_kv_with_trace
                    )
                    n = STORAGE_BATCH_SIZE + 1
                    cc.write_storage(
                        torch.arange(n), [], hash_value=[str(i) for i in range(n)]
                    )
                    write(cc.backup_queue.get_nowait())
                    if fail_first:
                        PrefetchOperation("local", [])
                    cc.write_storage(torch.arange(1), [], hash_value=["next"])
                    write(cc.backup_queue.get_nowait())
                    self.assertEqual(
                        [c.args[2].backup_id for c in cc.page_set_func.call_args_list],
                        [0, 1] if fail_first else [0, 0, 1],
                    )

    def test_reader_discovery_without_supported_sdk(self):
        from sglang.srt.mem_cache.storage.mooncake_store import reshard_adapter

        with patch.object(
            reshard_adapter,
            "import_module",
            side_effect=ModuleNotFoundError(name="mooncake.reshard"),
        ):
            self.assertIsNone(get_reshard_reader_type())
        with patch.object(
            reshard_adapter,
            "import_module",
            return_value=SimpleNamespace(GatherPageReader=object),
        ):
            self.assertIsNone(get_reshard_reader_type())
        with patch.object(
            reshard_adapter,
            "import_module",
            side_effect=ModuleNotFoundError(name="broken_dependency"),
        ):
            with self.assertRaises(ModuleNotFoundError):
                get_reshard_reader_type()


if __name__ == "__main__":
    unittest.main()
