# SPDX-License-Identifier: Apache-2.0
"""HiCache TP page contracts with a CPU host pool and a fake Mooncake binding."""

import ctypes
import queue
import threading
import unittest
from collections import namedtuple
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from transformers import PretrainedConfig

from sglang.srt.managers.cache_controller import HiCacheController, StorageOperation
from sglang.srt.mem_cache.hicache_storage import (
    STORAGE_BATCH_SIZE,
    HiCacheStorageConfig,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
from sglang.srt.mem_cache.storage.mooncake_store import pieceput
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestPiecePut(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.store = Mock()
        self.store.setup.return_value = self.store.register_buffer.return_value = 0
        bindings = SimpleNamespace(
            PieceTarget=namedtuple("PieceTarget", "offset total_size write_id"),
            PutItem=namedtuple("PutItem", "key ptrs size target"),
        )
        self.enterContext(
            patch.object(pieceput, "import_module", return_value=bindings)
        )
        self.enterContext(
            patch.object(
                MooncakeStore, "_import_mooncake_store", return_value=lambda: self.store
            )
        )
        self.hf = PretrainedConfig()
        self.hf.rope_parameters = {"rope_theta": 10000.0}
        self.snapshots = Path(self.enterContext(TemporaryDirectory())) / "snapshots"
        folder = self.snapshots / ("a" * 40)
        folder.mkdir(parents=True)
        (folder / "config.json").touch()
        self.model = SimpleNamespace(
            model_path=str(folder),
            hf_config=self.hf,
            revision="a" * 40,
            dtype=torch.bfloat16,
            quantization=None,
            sliding_window_size=None,
            pointer_head=None,
        )
        self.enterContext(
            get_context().override_server_args(
                _model_config=self.model, load_format="auto"
            )
        )
        self.cfg = HiCacheStorageConfig(
            tp_rank=0,
            tp_size=2,
            pp_rank=0,
            pp_size=1,
            attn_cp_rank=0,
            attn_cp_size=1,
            is_mla_model=False,
            enable_storage_metrics=False,
            is_page_first_layout=True,
            model_name="test",
            kv_cache_dtype=torch.bfloat16,
            extra_config=dict(
                master_server_address="localhost:50051",
                protocol="tcp",
                local_buffer_size=0,
                check_server=False,
            ),
        )
        self.backend = MooncakeStore(self.cfg)
        device = MHATokenToKVPool(
            size=8,
            page_size=2,
            dtype=torch.uint8,
            head_num=1,
            head_dim=4,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
            enable_alt_stream=False,
        )
        self.pool = MHATokenToKVPoolHost(
            device.get_device_pool_infos()[0].buffer_info,
            host_to_device_ratio=2,
            host_size=0,
            page_size=2,
            layout="page_first",
            pin_memory=False,
            device_capacity_tokens=device.size,
            start_layer=device.start_layer,
            end_layer=device.end_layer,
            io_backend="direct",
        )
        self.backend.register_mem_pool_host(self.pool)
        self.slots = torch.tensor([4, 5, 0, 1])

    def test_page_identity(self):
        def prefix():
            return pieceput.PiecePutPages(self.backend).prefix

        original = prefix()
        self.assertRegex(original, r"^sglang-piece-v1:[0-9a-f]{64}:$")
        with patch.dict(self.cfg.extra_config, extra_backend_tag="team-a"):
            self.assertEqual(prefix(), f"team-a_{original}")
        self.backend.config_prefix = "/another/worker"
        self.hf.context_len = 8192
        self.assertEqual(prefix(), original)
        self.hf.rope_parameters = {"rope_theta": 1000000.0}
        self.assertNotEqual(prefix(), original)
        self.cfg.kv_cache_dtype = torch.float8_e4m3fn
        e4m3 = prefix()
        self.cfg.kv_cache_dtype = torch.float8_e5m2
        self.assertNotEqual(prefix(), e4m3)

    def test_stale_local_revision(self):
        original = pieceput.PiecePutPages(self.backend).prefix
        other = self.snapshots / ("b" * 40)
        other.mkdir()
        (other / "config.json").touch()
        self.model.model_path = str(other)
        with self.assertRaisesRegex(ValueError, "conflicts"):
            pieceput.PiecePutPages(self.backend)
        self.model.revision = None
        self.assertNotEqual(pieceput.PiecePutPages(self.backend).prefix, original)

    def test_hub_aliases_share_the_loaded_snapshot(self):
        local = pieceput.PiecePutPages(self.backend).prefix
        folder = self.model.model_path
        self.model.model_path = "org/model"
        with patch(
            "sglang.srt.model_loader.loader.loaded_checkpoint_files",
            return_value=(folder, ()),
        ) as loaded:
            for revision in (None, "main", "release", "a" * 40):
                self.model.revision = revision
                self.assertEqual(pieceput.PiecePutPages(self.backend).prefix, local)
                loaded.assert_called_with("org/model", revision)

    def test_layout_and_snapshot_read(self):
        ptrs, sizes = self.pool.get_page_buffer_meta(self.slots)
        self.store.batch_piece_put.return_value = [-705, 0]
        self.store.get_into_ranges_from_snapshot.return_value = ([[8], [8]], [[8], [2]])
        keys = ["a", "b"]
        for rank in range(self.cfg.tp_size):
            self.cfg.tp_rank = rank
            pages = pieceput.PiecePutPages(self.backend)
            pages.epoch = "group"
            ok, written, _ = pages.put(keys, self.slots, pages.begin_backup().target)
            self.assertEqual((ok, written), ([True, True], 1))
            first, last = self.store.batch_piece_put.call_args.args[0]
            self.assertEqual(first.ptrs + last.ptrs, ptrs)
            self.assertEqual(last.size, sizes[-1])
            self.assertEqual(last.target, (16 * rank, 32, "group:0"))
            self.assertEqual(pages.get(keys, self.slots)[0], [True, False])
            snapshot, _, _, offsets, sources, _ = (
                self.store.get_into_ranges_from_snapshot.call_args.args
            )
            self.assertIs(
                snapshot, self.store.prepare_get_into_ranges_snapshot.return_value
            )
            self.assertEqual(offsets, [[[16], [0]]] * 2)
            self.assertEqual(sources, [[[rank * 16]] * 2, [[rank * 16 + 8]] * 2])
        self.store.batch_is_exist.assert_not_called()

    def test_only_conflicts_are_polled(self):
        pages = pieceput.PiecePutPages(self.backend)
        self.store.batch_piece_put.return_value = [-1010, -705]
        self.store.batch_is_exist.side_effect = [[0], [1]]
        with patch.object(pieceput.time, "sleep"):
            ok, written, _ = pages.put(
                ["busy", "done"], self.slots, pages.begin_backup().target
            )
        self.assertEqual((ok, written), ([True, True], 0))
        self.store.batch_piece_put.assert_called_once()
        self.assertEqual(
            [c.args[0] for c in self.store.batch_is_exist.call_args_list],
            [["busy"], ["busy"]],
        )

    def test_probe_and_fallback(self):
        def copy(snapshot, bases, *args):
            ctypes.memmove(bases[0] + 1, bases[0], 1)
            return [[[1]]]

        self.store.batch_piece_put.return_value = [0]
        self.store.batch_is_exist.return_value = [1]
        self.store.get_into_ranges_from_snapshot.side_effect = copy
        with (
            patch.object(pieceput, "dist") as dist,
            patch.object(
                pieceput,
                "_all_ready",
                side_effect=lambda group, ready: ready,
            ) as vote,
        ):
            dist.get_world_size.return_value = 2
            dist.get_rank.return_value = 0

            def gather(offers, local, group):
                offers[:] = [local, (local[0], None) if local else None]

            dist.all_gather_object.side_effect = gather
            group = object()

            def initialize(finish):
                finish(self.backend)

            with self.assertRaisesRegex(RuntimeError, "setup"):
                pieceput.attach(Mock(side_effect=RuntimeError("setup")), group, ())
            vote.assert_called_once_with(group, False)

            native_keys = self.backend._tag_keys(["page"])
            with patch.dict(self.cfg.extra_config, enable_pieceput=False):
                pieceput.attach(initialize, group, ())
                dist.all_gather_object.assert_called_once()
                self.store.batch_piece_put.assert_not_called()
                self.assertIsNone(self.backend.begin_shared_backup)
                self.assertEqual(self.backend._tag_keys(["page"]), native_keys)

            pieceput.attach(initialize, group, ())
            self.assertIsNotNone(self.backend.begin_shared_backup)
            self.store.unregister_buffer.assert_called_once()
            self.store.batch_piece_put.assert_called_once()
            # Each native buffer (8 bytes) fits, but the full TP page (32) does not.
            self.store.batch_piece_put.side_effect = lambda items: [
                -1 if items[0].target.total_size > 16 else 0
            ]
            pieceput.attach(initialize, group, ())
            self.assertIsNone(self.backend.begin_shared_backup)
            self.assertEqual(self.backend._tag_keys(["page"]), native_keys)
            item = self.store.batch_piece_put.call_args.args[0][0]
            self.assertEqual(item.target.total_size, 32)
            self.store.batch_piece_put.reset_mock()
            with patch.object(pieceput.mmap, "mmap", side_effect=OSError()):
                pieceput.attach(initialize, group, ())
            self.assertFalse(vote.call_args.args[1])
            self.assertIsNone(self.backend.begin_shared_backup)
            self.backend._use_custom_replica_config = True
            pieceput.attach(initialize, group, ())
            self.assertIsNone(self.backend.begin_shared_backup)
            self.store.batch_piece_put.assert_not_called()

    def _backup_controller(self, cls):
        class BackupController(cls):
            def __init__(self, backend):
                self.storage_backend = backend
                self.storage_config = backend.storage_config
                self.enable_storage_metrics = (
                    backend.storage_config.enable_storage_metrics
                )
                self.page_size = backend.mem_pool_host.page_size
                self.storage_stop_event = threading.Event()
                self.backup_queue = queue.SimpleQueue()
                self.page_set_func = self._page_set_zero_copy

        self.backend.pieceput = pieceput.PiecePutPages(self.backend)
        self.backend.pieceput.epoch = "tp"
        return BackupController(self.backend)

    def test_sidecar_failure_keeps_primary_write_but_not_ack(self):
        """A failed Mamba backup must not strand the other ranks' KV pieces."""
        cc = self._backup_controller(HybridCacheController)
        self.store.batch_piece_put.return_value = [0, 0]
        for outcome, expected in [
            (RuntimeError("sidecar"), 0),
            ({PoolName.MAMBA: [False]}, 0),
            ({PoolName.MAMBA: [True]}, 4),
        ]:
            self.store.batch_piece_put.reset_mock()
            extra = PoolTransfer(name=PoolName.MAMBA, keys=["b"])
            cc.write_storage(self.slots, [], ["a", "b"], extra_pools=[extra])
            op = cc.backup_queue.get()
            with patch.object(self.backend, "batch_set_v2", side_effect=[outcome]):
                cc._page_backup_with_stable_layout(op)
            self.store.batch_piece_put.assert_called_once()
            self.assertEqual(op.completed_tokens, expected)

    def test_failed_batch_does_not_strand_the_suffix(self):
        keys = [str(i) for i in range(2 * STORAGE_BATCH_SIZE + 1)]
        for cls, write in [
            (HiCacheController, HiCacheController._page_backup),
            (
                HybridCacheController,
                HybridCacheController._page_backup_with_stable_layout,
            ),
        ]:
            cc = self._backup_controller(cls)
            for seq, failure in enumerate((False, RuntimeError())):
                StorageOperation(None, [])
                cc.write_storage(torch.arange(2 * len(keys)), [], keys)
                op = cc.backup_queue.get()
                cc.page_set_func = Mock(side_effect=[True, failure, True])
                write(cc, op)
                calls = cc.page_set_func.call_args_list
                self.assertEqual(
                    [c.args[2].target.write_id for c in calls], [f"tp:{seq}"] * 3
                )
                self.assertIs(calls[0].args[2], calls[-1].args[2])
                self.assertEqual(calls[-1].args[0], keys[-1:])
                self.assertEqual(op.completed_tokens, 2 * STORAGE_BATCH_SIZE)

            cc.storage_backend.pieceput = None
            cc.page_set_func = Mock(return_value=False)
            cc.write_storage(torch.arange(2 * len(keys)), [], keys)
            write(cc, cc.backup_queue.get())
            cc.page_set_func.assert_called_once()


if __name__ == "__main__":
    unittest.main()
