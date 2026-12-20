# SPDX-License-Identifier: Apache-2.0
"""CPU tests for HiCache TP backup and Mooncake page layout without native bindings."""

import itertools
import queue
import sys
import threading
import unittest
from collections import namedtuple
from functools import partial
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.managers.cache_controller import HiCacheController, StorageOperation
from sglang.srt.mem_cache.hicache_storage import (
    STORAGE_BATCH_SIZE,
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    HiCacheStorageFailureInjector,
    PoolName,
    model_fingerprint,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
from sglang.srt.mem_cache.storage.mooncake_store import pieceput
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def make_pool():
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
    return MHATokenToKVPoolHost(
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


class TestMooncakePiecePut(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.store = Mock()
        self.store.setup.return_value = self.store.register_buffer.return_value = 0
        self.sdk = ModuleType("mooncake.store")
        self.sdk.MooncakeDistributedStore = lambda: self.store
        self.sdk.PieceTarget = namedtuple("PieceTarget", "offset total_size write_id")
        self.sdk.PutItem = namedtuple("PutItem", "key ptrs size target")
        self.enterContext(patch.dict(sys.modules, {"mooncake.store": self.sdk}))
        self.cfg = HiCacheStorageConfig(
            tp_rank=0,
            tp_size=2,
            pp_rank=0,
            pp_size=1,
            attn_cp_rank=0,
            attn_cp_size=1,
            is_mla_model=False,
            enable_storage_metrics=True,
            is_page_first_layout=True,
            model_name="model",
            model_fingerprint="a" * 64,
            extra_config=dict(
                master_server_address="localhost:50051",
                protocol="tcp",
                local_buffer_size=0,
                check_server=False,
            ),
        )
        self.backend = MooncakeStore(self.cfg)
        self.pool = make_pool()
        self.backend.register_mem_pool_host(self.pool)
        self.slots = torch.tensor([4, 5, 0, 1])
        spec = SimpleNamespace(speculative_algorithm=None)
        parallel = SimpleNamespace(attn_tp_group=SimpleNamespace(cpu_group=object()))
        dist = Mock()
        dist.is_initialized.return_value = True
        dist.get_world_size.return_value = 2
        self.vote = Mock(side_effect=lambda offer, _: [offer, (1, offer[1], None)])
        self.probe = Mock(return_value=True)
        self.enterContext(
            patch.multiple(
                pieceput,
                get_spec=lambda: spec,
                get_parallel=lambda: parallel,
                dist=dist,
                _agree=self.vote,
                _probe=self.probe,
            )
        )

    def test_registration_hook_and_fallback(self):
        wrapper = HiCacheStorageFailureInjector(self.backend, 0, 0)
        wrapper.on_host_pools_registered()
        self.assertIsNotNone(self.backend.pieceput)
        first_epoch = self.backend.pieceput.epoch
        wrapper.on_host_pools_registered()
        self.assertNotEqual(self.backend.pieceput.epoch, first_epoch)
        self.probe.return_value = False
        wrapper.on_host_pools_registered()
        self.assertIsNone(self.backend.pieceput)
        self.probe.reset_mock()
        self.vote.side_effect = lambda x, _: [x, (1, "different-layout", None)]
        wrapper.on_host_pools_registered()
        self.assertIsNone(self.backend.pieceput)
        self.probe.assert_not_called()

    def test_older_bindings_keep_native_keys(self):
        with patch.object(self.store, "batch_piece_put", None):
            self.backend.on_host_pools_registered()
            self.assertIsNone(self.backend.pieceput)
        del self.sdk.PieceTarget
        self.backend.on_host_pools_registered()
        self.assertIsNone(self.backend.pieceput)
        self.probe.assert_not_called()
        self.store.batch_is_exist.return_value = [1, 1]
        self.assertEqual(self.backend.batch_exists(["p"]), 1)
        self.store.batch_is_exist.assert_called_once_with(
            ["model_p_0_k", "model_p_0_v"]
        )

    def test_unsupported_configurations_skip_probe(self):
        for attr, value in [
            ("unified_suffixes", ["grid"]),
            ("is_mla_model", True),
            ("attn_cp_size", 2),
            ("dcp_size", 2),
            ("pp_size", 2),
            ("should_split_heads", True),
            ("rank_replicated", True),
            ("kv_sharded_store", True),
            ("storage_writer_override", False),
            ("tp_size", 1),
        ]:
            with self.subTest(attr=attr), patch.object(self.cfg, attr, value):
                self.backend.on_host_pools_registered()
                self.assertIsNone(self.backend.pieceput)
        self.probe.assert_not_called()

    def test_custom_replica_count_keeps_native_writes(self):
        self.sdk.ReplicateConfig = lambda: SimpleNamespace(replica_num=1)
        self.cfg.extra_config["replica_num"] = 2
        backend = MooncakeStore(self.cfg)
        backend.register_mem_pool_host(self.pool)
        backend.on_host_pools_registered()
        self.probe.assert_not_called()
        self.assertIsNone(backend.pieceput)

        self.store.batch_is_exist.return_value = [0, 0]
        self.store.batch_put_from.return_value = [0, 0]
        self.assertEqual(backend.batch_set_v1(["p"], self.slots[:2]), [True])
        self.assertEqual(self.store.batch_put_from.call_args.args[3].replica_num, 2)

    def test_incompatible_buffers_fall_back(self):
        with patch.object(self.pool, "v_head_dim", 3):
            self.backend.on_host_pools_registered()
            self.assertIsNone(self.backend.pieceput)
        scaled = SimpleNamespace(scales=object())
        with patch.object(
            self.pool, "_buffer_infos", (*self.pool._buffer_infos, scaled)
        ):
            self.backend.on_host_pools_registered()
            self.assertIsNone(self.backend.pieceput)
        self.probe.assert_not_called()

    def test_model_and_recurrent_state_isolation(self):
        def layout(dtype):
            info = SimpleNamespace(temporal=torch.empty(1, 1, 2, dtype=dtype), conv=[])
            state = SimpleNamespace(
                layout="page_first", num_mamba_layers=1, buffer_info=info
            )
            return pieceput._recurrent_layout({PoolName.MAMBA: state})

        self.assertNotEqual(layout(torch.float32), layout(torch.bfloat16))
        with self.assertRaises(ValueError):
            pieceput._recurrent_layout({PoolName.DRAFT: object()})
        self.cfg.model_fingerprint = None
        self.backend.on_host_pools_registered()
        self.assertIsNone(self.backend.pieceput)
        self.probe.assert_not_called()

    def test_tp_layout_and_write_round(self):
        for width in (2, 4, 8):
            keys = set()
            for rank in range(width):
                self.cfg.tp_rank, self.cfg.tp_size = rank, width
                pages = pieceput.PiecePutPages(self.backend)
                pages.epoch = "tp"
                names = pages.keys(["a", "b"])
                keys.add(names[1])
                self.store.batch_is_exist.return_value = [1, 0]
                self.store.batch_piece_put.return_value = [0]
                result, count, _ = pages.put(names, self.slots, 0)
                self.assertEqual((result, count), ([True, True], 1))
                (item,) = self.store.batch_piece_put.call_args.args[0]
                self.assertEqual(item.key, names[1])
                self.assertEqual(item.target, (16 * rank, 16 * width, "tp:0"))
                self.assertEqual(item.size, 8)
                self.assertEqual(
                    item.ptrs,
                    [self.pool.k_buffer.data_ptr(), self.pool.v_buffer.data_ptr()],
                )
            self.assertEqual(len(keys), 1)

    def test_backup_order_ignores_prefetch_and_survives_batching(self):
        # Exercise both queue paths, including a backup split across two RPCs.
        for cls, run in [
            (HiCacheController, HiCacheController._page_backup),
            (HybridCacheController, HybridCacheController._page_backup_kv_with_trace),
        ]:
            cc = SimpleNamespace(
                backup_queue=queue.SimpleQueue(),
                _backup_sequence=itertools.count(),
                storage_stop_event=threading.Event(),
                page_size=2,
                page_set_func=Mock(return_value=True),
            )
            cc._enqueue_storage_backup = partial(
                HiCacheController._enqueue_storage_backup, cc
            )
            for seq in range(2):
                StorageOperation(None, [])
                keys = [str(i) for i in range(STORAGE_BATCH_SIZE + 1)]
                oid = cls.write_storage(cc, torch.arange(2 * len(keys)), [], keys)
                op = cc.backup_queue.get()
                self.assertEqual(op.id, oid)
                run(cc, op)
                calls = cc.page_set_func.call_args_list
                self.assertEqual([c.args[2].backup_id for c in calls], [seq, seq])
                cc.page_set_func.reset_mock()

    def test_effective_config_isolates_pages_and_sidecars(self):
        from transformers import PretrainedConfig

        text = PretrainedConfig(rms_norm_eps=1e-6)
        text.rope_parameters = {"rope_type": "default", "rope_theta": 10000.0}
        model = SimpleNamespace(
            hf_config=PretrainedConfig(text_config=text),
            model_path="org/model",
            revision="a" * 40,
            dtype=torch.bfloat16,
            quantization=None,
            sliding_window_size=None,
        )

        def keys():
            self.cfg.model_fingerprint = model_fingerprint(model)
            self.backend.on_host_pools_registered()
            self.assertIsNotNone(self.backend.pieceput)
            return self.backend._tag_keys(["p", "p_0_temporal"])

        original = keys()
        self.assertTrue(original[1].startswith(original[0] + "_"))
        text.rope_parameters = dict(reversed(list(text.rope_parameters.items())))
        text._name_or_path = "/other/worker"
        self.assertEqual(keys(), original)
        for owner, name, value in (
            (
                text,
                "rope_parameters",
                {"rope_type": "default", "rope_theta": 1000000.0},
            ),
            (text, "rms_norm_eps", 1e-5),
            (model, "revision", "b" * 40),
            (model, "dtype", torch.float16),
            (model, "quantization", "fp8"),
            (model, "sliding_window_size", 4096),
        ):
            with self.subTest(name=name), patch.object(owner, name, value):
                self.assertTrue(set(original).isdisjoint(keys()))

    def test_snapshot_identity_and_external_scales(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from transformers import PretrainedConfig

        model = SimpleNamespace(
            hf_config=PretrainedConfig(),
            model_path="org/model",
            revision="main",
            dtype=torch.bfloat16,
            quantization=None,
            sliding_window_size=None,
        )
        self.assertIsNone(model_fingerprint(model))
        with TemporaryDirectory() as root:
            path = Path(root) / "snapshots" / ("a" * 40)
            path.mkdir(parents=True)
            (path / "config.json").touch()
            model.model_path = str(path)
            snapshot = model_fingerprint(model)
            self.assertIsNotNone(snapshot)
            model.model_path = "org/model"
            model.hf_config._commit_hash = "a" * 40
            self.assertEqual(model_fingerprint(model), snapshot)
            scales = path / "scales.json"
            scales.write_text('{"k":1,"v":2}')
            original = model_fingerprint(model, kv_scale_path=scales)
            self.assertIsNotNone(original)
            scales.write_text('{"v":2, "k":1}')
            self.assertEqual(original, model_fingerprint(model, kv_scale_path=scales))
            scales.write_text('{"k":3,"v":2}')
            self.assertNotEqual(
                original, model_fingerprint(model, kv_scale_path=scales)
            )
            scales.unlink()
            self.assertIsNone(model_fingerprint(model, kv_scale_path=scales))

    def test_scattered_read_checks_both_ranges(self):
        self.backend.on_host_pools_registered()
        self.store.get_into_ranges_from_snapshot.return_value = ([[8], [8]], [[8], [2]])
        keys = ["a", "b"]
        self.assertEqual(self.backend.batch_get_v1(keys, self.slots), [True, False])
        names = self.backend.pieceput.keys(keys)
        self.store.get_into_ranges_from_snapshot.assert_called_once_with(
            self.store.prepare_get_into_ranges_snapshot.return_value,
            [self.pool.k_buffer.data_ptr(), self.pool.v_buffer.data_ptr()],
            [names, names],
            [[[16], [0]], [[16], [0]]],
            [[[0], [0]], [[8], [8]]],
            [[[8], [8]], [[8], [8]]],
        )

    def test_competing_writers_and_misses(self):
        self.backend.on_host_pools_registered()
        keys = ["ready", "partial", "later"]
        self.store.batch_is_exist.return_value = [1, 0, 1]
        self.assertEqual(self.backend.batch_exists(keys), 1)
        self.store.batch_is_exist.assert_called_once_with(
            self.backend.pieceput.keys(keys)
        )
        self.store.batch_is_exist.side_effect = [[0, 0, -1], [0, 1]]
        self.store.batch_piece_put.return_value = [-1010, -705]
        extra = HiCacheStorageExtraInfo(backup_id=0)
        ok = self.backend.batch_set_v1(keys, torch.arange(6), extra)
        self.assertEqual(ok, [False, True, False])
        self.assertEqual(len(self.store.batch_piece_put.call_args.args[0]), 2)
        self.assertFalse(self.backend.backup_pgs)

    def test_transfer_metrics_exclude_lookup_and_preparation(self):
        self.backend.on_host_pools_registered()
        clock = Mock()
        clock.perf_counter.side_effect = [1.0, 3.0]

        def lookup(_):
            clock.perf_counter.assert_not_called()
            return [1, 0]

        self.store.batch_is_exist.side_effect = lookup
        self.store.batch_piece_put.return_value = [0]
        with patch.object(pieceput, "time", clock):
            self.backend.batch_set_v1(
                ["a", "b"], self.slots, HiCacheStorageExtraInfo(backup_id=0)
            )
        self.assertEqual(self.backend.backup_pgs, [1])
        self.assertEqual(self.backend.backup_bandwidth, [16 / (1 << 30) / 2])

    def test_hits_do_not_rewrite_and_partial_input_is_rejected(self):
        self.backend.on_host_pools_registered()
        self.store.batch_is_exist.return_value = [1, 1]
        extra = HiCacheStorageExtraInfo(backup_id=0)
        with patch.object(self.pool, "get_page_buffer_meta") as get_buffers:
            self.assertEqual(
                self.backend.batch_set_v1(["a", "b"], self.slots, extra), [True, True]
            )
            with self.assertRaises(ValueError):
                self.backend.batch_set_v1(["a", "b"], self.slots[:-1], extra)
            with self.assertRaises(ValueError):
                self.backend.batch_set_v1(["a", "b"], self.slots)
            get_buffers.assert_not_called()
        self.store.batch_piece_put.assert_not_called()


if __name__ == "__main__":
    unittest.main()
