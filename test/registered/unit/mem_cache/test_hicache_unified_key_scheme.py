import threading
import unittest
from dataclasses import replace
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.arg_groups.hicache_hook import (
    handle_hicache,
    handle_hicache_ratio_default,
)
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.environ import envs
from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.mem_cache.deepseek_v4_buffer_info import DSV4PagedBufferInfo
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.device_pool_info import DevicePoolInfo
from sglang.srt.mem_cache.hicache_key_scheme import derive_namespace, namespace_digest
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheFile,
    HiCacheStorageConfig,
    PoolName,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool
from sglang.srt.mem_cache.pool_host.page_unified import PageUnifiedLayout
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _resolve(**overrides):
    """Run the real hicache resolution; the rewrites land in the resolution record."""
    fields = dict(
        model_path="dummy",
        enable_hierarchical_cache=True,
        hicache_storage_backend="file",
        hicache_storage_key_scheme="unified",
    )
    fields.update(overrides)
    args = ServerArgs(**fields)
    # The ratio default is a separate hook; handle_hicache refuses an unsized
    # host pool without it.
    handle_hicache_ratio_default(args)
    handle_hicache(args)
    return args


class TestUnifiedKeySchemeArgs(CustomTestCase):
    def test_page_unified_storage_requires_distinct_keys(self):
        with self.assertRaisesRegex(ValueError, "requires.*unified"):
            _resolve(
                hicache_storage_key_scheme="rank-suffix",
                hicache_mem_layout="page_unified",
            )
        args = _resolve(
            hicache_storage_key_scheme="rank-suffix",
            hicache_mem_layout="page_unified",
            hicache_storage_backend=None,
        )
        self.assertEqual(resolution_result(args, "hicache_mem_layout"), "page_unified")

    def test_partition_configs_require_the_unified_scheme(self):
        with self.assertRaisesRegex(ValueError, "require --hicache-storage-key-scheme"):
            _resolve(
                hicache_storage_key_scheme="rank-suffix",
                hicache_storage_head_partition=2,
            )

    def test_non_positive_partition_config_is_refused(self):
        for field in (
            "hicache_storage_head_partition",
            "hicache_storage_layer_partition",
        ):
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, "must be positive"),
            ):
                _resolve(**{field: 0})

    def test_unified_needs_a_supported_storage_backend(self):
        with self.assertRaisesRegex(ValueError, "needs"):
            _resolve(hicache_storage_backend=None)
        for backend in ("hf3fs", "nixl"):
            with self.subTest(backend=backend), self.assertRaises(NotImplementedError):
                _resolve(hicache_storage_backend=backend)

    def test_unified_accepts_speculative_decoding(self):
        args = _resolve(speculative_algorithm="EAGLE")
        self.assertEqual(resolution_result(args, "hicache_mem_layout"), "page_unified")

    def test_unified_refuses_decode_context_parallelism(self):
        with self.assertRaisesRegex(NotImplementedError, "decode context parallelism"):
            _resolve(dcp_size=2)

    def test_unified_refuses_shared_decode_host_receive_pool(self):
        with self.assertRaisesRegex(ValueError, "layer_first"):
            _resolve(
                disaggregation_mode="decode",
                disaggregation_decode_host_receive_threshold=0.5,
            )


class TestDSV4ControllerUnifiedKeys(CustomTestCase):
    def _config(self, *, tp_rank=0, cp_size=1, dcp_size=1):
        device = object.__new__(DeepSeekV4TokenToKVPool)
        device.dtype = torch.float16
        device.page_size = 16
        device.start_layer = 4
        device.layer_num = 4
        device.index_pools = {}
        info = DevicePoolInfo(
            pool_name=PoolName.DEEPSEEK_V4_C4,
            indices_from_pool=PoolName.KV,
            layer_ids=(4, 7),
            buffer_info=DSV4PagedBufferInfo.from_buffers(
                (torch.zeros(3, 32, dtype=torch.uint8),) * 2,
                page_slots=4,
                layout="v4",
            ),
        )
        device.get_device_pool_infos = lambda: (info,)
        anchor = SimpleNamespace(
            layout="page_unified", page_size=16, storage_format_tag=None
        )
        paged = SimpleNamespace(
            layout="page_unified", page_size=16, layer_num=2, item_bytes=32
        )
        entries = [
            SimpleNamespace(name=name, host_pool=host, packed_draft_device_pools=())
            for name, host in ((PoolName.KV, anchor), (info.pool_name, paged))
        ]
        controller = object.__new__(HiCacheController)
        controller.page_size = 16
        controller.mem_pool_device = device
        controller.storage_host_pool = anchor
        controller.mem_pool_host = SimpleNamespace(
            layout="page_unified", entries=entries
        )
        controller.enable_storage_metrics = False
        parallel = SimpleNamespace(
            tp_rank=tp_rank,
            tp_size=2,
            attn_tp_rank=tp_rank,
            attn_tp_size=2,
            attn_dcp_size=dcp_size,
            attn_dcp_rank=0,
            pp_rank=1,
            pp_size=2,
        )
        memory = SimpleNamespace(
            hicache_storage_key_scheme="unified",
            hicache_storage_head_partition=None,
            hicache_storage_layer_partition=None,
        )
        with (
            patch(
                "sglang.srt.managers.cache_controller.get_memory", return_value=memory
            ),
            patch(
                "sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler.get_memory",
                return_value=memory,
            ),
            patch(
                "sglang.srt.managers.cache_controller.get_parallel",
                return_value=parallel,
            ),
            patch(
                "sglang.srt.managers.cache_controller.is_dp_attention_enabled",
                return_value=False,
            ),
            patch.object(
                controller, "get_attn_cp_rank_and_size", return_value=(0, cp_size)
            ),
        ):
            return controller._generate_storage_config("org/dsv4")

    def test_replicated_pools_keep_global_layers_and_elect_one_tp_writer(self):
        """A logical anchor must not send DS sidecars through the dense KV grid."""
        writer, reader = self._config(), self._config(tp_rank=1)
        self.assertIsNone(writer.unified_suffixes)
        self.assertTrue(writer.is_storage_writer)
        self.assertFalse(reader.is_storage_writer)
        self.assertEqual(writer.unified_pool_plans, reader.unified_pool_plans)
        plan = writer.unified_pool_plans[PoolName.DEEPSEEK_V4_C4]
        self.assertEqual(plan.chunk_spans, ((0, 32), (32, 32)))
        self.assertTrue(plan.suffixes[0].endswith("_L4-5"))
        self.assertTrue(plan.suffixes[1].endswith("_L7-8"))

    def test_native_pool_plans_reject_token_sharded_pages(self):
        for kwargs in ({"cp_size": 2}, {"dcp_size": 2}):
            with (
                self.subTest(**kwargs),
                self.assertRaisesRegex(NotImplementedError, "CP or DCP"),
            ):
                self._config(**kwargs)

    def test_mooncake_rejects_native_pool_plans(self):
        """Native pool pages must never fall back to rank-based Mooncake keys."""
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
            MooncakeStore,
        )

        with self.assertRaisesRegex(NotImplementedError, "requires the file backend"):
            MooncakeStore(self._config())


class TestControllerUnifiedKeys(CustomTestCase):
    def _controller(self, *, mla=False, grouped=True, cls=HiCacheController):
        device_pool = object.__new__(MLATokenToKVPool) if mla else SimpleNamespace()
        # FP8 variants share a uint8 storage view but require distinct keys.
        device_pool.dtype = torch.float8_e4m3fn
        device_pool.store_dtype = torch.uint8
        # Buffer-info host pools expose the physical dtype and no device_pool.
        host_pool = SimpleNamespace(
            dtype=torch.uint8,
            head_num=0 if mla else 4,
            head_group_num=1,
            start_layer=4,
            end_layer=8,
            layer_num=4,
            target_layer_num=4,
            page_unified_layout=PageUnifiedLayout(
                page_size=16,
                layer_num=4,
                head_num=1 if mla else 4,
                head_group_num=1,
                head_dim=128,
                itemsize=1,
                is_mla=mla,
            ),
        )
        controller = object.__new__(cls)
        controller.page_size = 16
        controller.storage_host_pool = host_pool
        if grouped:
            anchor = SimpleNamespace(host_pool=host_pool, device_pool=device_pool)
            controller.mem_pool_host = SimpleNamespace(
                entries=[anchor], anchor_entry=anchor
            )
            # A composite device pool need not describe its anchor's physical KV.
            controller.mem_pool_device = SimpleNamespace(dtype=torch.float16)
        else:
            controller.mem_pool_host = host_pool
            controller.mem_pool_device = device_pool
        return controller

    def _suffixes(self, controller, *, attn_cp_size=1):
        memory = SimpleNamespace(
            hicache_storage_key_scheme="unified",
            hicache_storage_head_partition=4,
            hicache_storage_layer_partition=4,
        )
        parallel = SimpleNamespace(
            tp_rank=5,
            tp_size=8,
            attn_tp_rank=1,
            attn_tp_size=2,
            pp_rank=1,
            pp_size=2,
        )
        with (
            patch(
                "sglang.srt.managers.cache_controller.get_memory", return_value=memory
            ),
            patch(
                "sglang.srt.managers.cache_controller.get_parallel",
                return_value=parallel,
            ),
        ):
            return controller._build_unified_plan(
                "org/model", attn_cp_size=attn_cp_size
            ).suffixes

    def test_anchor_dtype_and_attention_topology_define_mha_keys(self):
        namespace = derive_namespace(
            model_id="org/model",
            dtype="float8_e4m3fn",
            page_size=16,
            rank_replicated=False,
            total_kv_heads=8,
            head_group=4,
            layer_partition=4,
        )
        self.assertEqual(
            self._suffixes(self._controller()),
            [f"{namespace_digest(namespace)}_L4-8_H1"],
        )

    def test_anchor_mla_pool_has_no_head_coordinate(self):
        namespace = derive_namespace(
            model_id="org/model",
            dtype="float8_e4m3fn",
            page_size=16,
            rank_replicated=True,
            total_kv_heads=0,
            head_group=0,
            layer_partition=4,
        )
        self.assertEqual(
            self._suffixes(self._controller(mla=True)),
            [f"{namespace_digest(namespace)}_L4-8"],
        )

    def test_standalone_and_grouped_pools_share_logical_identity(self):
        for mla in (False, True):
            with self.subTest(mla=mla):
                self.assertEqual(
                    self._suffixes(self._controller(mla=mla, grouped=False)),
                    self._suffixes(self._controller(mla=mla)),
                )

    def test_full_page_cp_keeps_attention_tp_shard_keys(self):
        for mla in (False, True):
            with self.subTest(mla=mla):
                controller = self._controller(mla=mla)
                self.assertEqual(
                    self._suffixes(controller, attn_cp_size=4),
                    self._suffixes(controller, attn_cp_size=1),
                )

    def test_runtime_attach_refuses_dcp_pool(self):
        controller = self._controller(mla=True)
        controller.storage_host_pool.dcp_size = 2
        with self.assertRaisesRegex(NotImplementedError, "decode context parallelism"):
            self._suffixes(controller)

    def test_cp_writer_election_preserves_each_attention_tp_shard(self):
        # With attention DP, the storage TP rank is attention-group-local.
        # Every MHA head shard needs a writer, while MLA needs a single writer.
        expected_writers = {
            (False, False): [(0, 0), (1, 0), (0, 1), (1, 1)],
            (False, True): [(0, 0), (0, 1)],
            (True, False): [(0, 0), (1, 0)],
            (True, True): [(0, 0)],
        }
        for (unified, mla), expected in expected_writers.items():
            with self.subTest(unified=unified, mla=mla):
                writers = []
                for cp_rank in range(2):
                    for tp_rank in range(2):
                        controller = self._controller(mla=mla)
                        controller.enable_storage = False
                        controller.storage_host_pool.layout = (
                            "page_unified" if unified else "page_first"
                        )
                        controller.mem_pool_host.size = 256
                        controller.mem_pool_host.logical_size = 256
                        controller.host_memory_mode = "cache"
                        controller.storage_stop_event = threading.Event()
                        config = HiCacheStorageConfig(
                            tp_rank=tp_rank,
                            tp_size=2,
                            pp_rank=0,
                            pp_size=1,
                            attn_cp_rank=cp_rank,
                            attn_cp_size=2,
                            is_mla_model=mla,
                            enable_storage_metrics=False,
                            is_page_first_layout=not unified,
                            model_name="org/model",
                            unified_suffixes=["shared"] if unified else None,
                        )
                        self.assertEqual(
                            config.is_storage_writer, (tp_rank, cp_rank) in expected
                        )
                        memory = SimpleNamespace(
                            hicache_storage_key_scheme=(
                                "unified" if unified else "rank-suffix"
                            )
                        )
                        with (
                            patch(
                                "sglang.srt.managers.cache_controller.get_memory",
                                return_value=memory,
                            ),
                            patch(
                                "sglang.srt.managers.cache_controller.get_parallel",
                                return_value=SimpleNamespace(attn_dcp_size=1),
                            ),
                            patch.object(controller, "_stop_storage_threads"),
                            patch.object(controller, "_start_storage_threads"),
                            patch.object(
                                controller,
                                "_generate_storage_config",
                                return_value=config,
                            ),
                            patch.object(
                                controller, "_create_sync_groups", return_value=[]
                            ),
                            patch(
                                "sglang.srt.mem_cache.storage.StorageBackendFactory.create_backend",
                                return_value=MagicMock(),
                            ),
                        ):
                            controller.attach_storage_backend("file")
                        if not controller.backup_skip:
                            writers.append((tp_rank, cp_rank))
                self.assertEqual(writers, expected)

    def test_attention_dp_config_uses_local_tp_and_cp_ranks(self):
        controller = self._controller(mla=True)
        controller.mem_pool_device = controller.mem_pool_host.anchor_entry.device_pool
        controller.mem_pool_host.layout = "page_unified"
        controller.storage_host_pool.storage_format_tag = None
        controller.enable_storage_metrics = False
        parallel = SimpleNamespace(
            tp_rank=6,
            tp_size=8,
            attn_tp_rank=0,
            attn_tp_size=2,
            attn_cp_rank=1,
            attn_cp_size=2,
            attn_dp_rank=1,
            attn_dcp_size=1,
            attn_dcp_rank=0,
            pp_rank=0,
            pp_size=1,
        )
        with (
            patch(
                "sglang.srt.managers.cache_controller.get_parallel",
                return_value=parallel,
            ),
            patch(
                "sglang.srt.managers.cache_controller.is_dp_attention_enabled",
                return_value=True,
            ),
            patch.object(controller, "get_attn_cp_rank_and_size", return_value=(1, 2)),
            patch.object(controller, "_build_unified_plan", return_value=None),
        ):
            config = controller._generate_storage_config("org/model")
        self.assertEqual((config.tp_rank, config.tp_size, config.dp_rank), (0, 2, 1))
        self.assertEqual((config.attn_cp_rank, config.attn_cp_size), (1, 2))
        self.assertTrue(config.is_mla_model)

    def test_config_pairs_grid_keys_with_physical_page_spans(self):
        # MHA key order alternates head groups, while each group's layers are
        # contiguous in memory. Include a short final PP layer chunk.
        cases = (
            (False, 4, [(0, 16384), (32768, 16384), (16384, 16384), (49152, 16384)]),
            (False, 3, [(0, 16384), (24576, 16384), (16384, 8192), (40960, 8192)]),
            (True, 4, [(0, 4096), (4096, 4096)]),
            (True, 3, [(0, 4096), (4096, 2048)]),
        )
        for mla, layer_num, expected_spans in cases:
            with self.subTest(mla=mla, layer_num=layer_num):
                controller = self._controller(mla=mla, grouped=False)
                host_pool = controller.storage_host_pool
                host_pool.layout = "page_unified"
                host_pool.storage_format_tag = None
                host_pool.layer_num = layer_num
                host_pool.target_layer_num = layer_num
                host_pool.end_layer = 4 + layer_num
                host_pool.head_group_num = 1 if mla else 2
                host_pool.page_unified_layout = PageUnifiedLayout(
                    page_size=16,
                    layer_num=layer_num,
                    head_num=1 if mla else 4,
                    head_group_num=1 if mla else 2,
                    head_dim=128,
                    itemsize=1,
                    is_mla=mla,
                )
                controller.enable_storage_metrics = False
                parallel = SimpleNamespace(
                    tp_rank=1,
                    tp_size=2,
                    attn_tp_rank=1,
                    attn_tp_size=2,
                    attn_dcp_size=1,
                    attn_dcp_rank=0,
                    pp_rank=1,
                    pp_size=2,
                )
                memory = SimpleNamespace(
                    hicache_storage_key_scheme="unified",
                    hicache_storage_head_partition=2,
                    hicache_storage_layer_partition=2,
                )
                with (
                    patch(
                        "sglang.srt.managers.cache_controller.get_memory",
                        return_value=memory,
                    ),
                    patch(
                        "sglang.srt.managers.cache_controller.get_parallel",
                        return_value=parallel,
                    ),
                    patch(
                        "sglang.srt.managers.cache_controller.is_dp_attention_enabled",
                        return_value=False,
                    ),
                    patch.object(
                        controller, "get_attn_cp_rank_and_size", return_value=(0, 1)
                    ),
                ):
                    config = controller._generate_storage_config("org/model")

                namespace = derive_namespace(
                    model_id="org/model-dtype_float8_e4m3fn",
                    dtype="float8_e4m3fn",
                    page_size=16,
                    rank_replicated=mla,
                    total_kv_heads=0 if mla else 8,
                    head_group=0 if mla else 2,
                    layer_partition=2,
                )
                digest = namespace_digest(namespace)
                head_suffixes = ("",) if mla else ("_H2", "_H3")
                self.assertEqual(
                    config.unified_suffixes,
                    [
                        f"{digest}_{layers}{heads}"
                        for layers in ("L4-6", f"L6-{4 + layer_num}")
                        for heads in head_suffixes
                    ],
                )
                self.assertEqual(config.unified_chunk_spans, expected_spans)

    def test_incompatible_host_grids_are_rejected(self):
        for unsupported in ("missing_geometry", "noncontiguous_layers"):
            with self.subTest(unsupported=unsupported):
                controller = self._controller()
                if unsupported == "missing_geometry":
                    del controller.storage_host_pool.page_unified_layout
                else:
                    controller.storage_host_pool.target_layer_num += 1
                with self.assertRaises(NotImplementedError):
                    self._suffixes(controller)

    def _hybrid_controller(self, sidecar_name=PoolName.SWA, cls=HiCacheController):
        controller = self._controller(cls=cls)
        anchor = controller.mem_pool_host.anchor_entry
        anchor.name = PoolName.KV
        anchor.packed_draft_device_pools = ()
        sidecar = SimpleNamespace(
            name=sidecar_name,
            host_pool=SimpleNamespace(**vars(anchor.host_pool)),
            device_pool=anchor.device_pool,
            packed_draft_device_pools=(),
        )
        controller.mem_pool_host.entries.append(sidecar)
        return controller

    def _hybrid_patches(self, *, pp_size=1, layer_partition=None):
        memory = SimpleNamespace(
            hicache_storage_key_scheme="unified",
            hicache_storage_head_partition=4,
            hicache_storage_layer_partition=layer_partition,
        )
        parallel = SimpleNamespace(
            attn_tp_rank=1, attn_tp_size=2, pp_rank=0, pp_size=pp_size
        )
        return (
            patch(
                "sglang.srt.managers.cache_controller.get_memory", return_value=memory
            ),
            patch(
                "sglang.srt.managers.cache_controller.get_parallel",
                return_value=parallel,
            ),
        )

    def test_packed_draft_layers_get_draft_chunks_after_the_target(self):
        controller = self._controller(grouped=False)
        host_pool = controller.storage_host_pool
        host_pool.layer_num = 5
        host_pool.page_unified_layout = PageUnifiedLayout(
            page_size=16,
            layer_num=5,
            head_num=4,
            head_group_num=1,
            head_dim=128,
            itemsize=1,
        )
        spec = SimpleNamespace(
            speculative_draft_model_path=None, speculative_draft_model_revision=None
        )
        with patch("sglang.srt.managers.cache_controller.get_spec", return_value=spec):
            plan = self._plan(controller)
        draft_namespace = derive_namespace(
            model_id="org/model-draft-target",
            dtype="float8_e4m3fn",
            page_size=16,
            rank_replicated=False,
            total_kv_heads=8,
            head_group=4,
            layer_partition=4,
        )
        self.assertEqual(
            plan.suffixes[-1], f"{namespace_digest(draft_namespace)}_draft_L0-1_H1"
        )
        self.assertEqual(
            plan.chunk_spans(host_pool.page_unified_layout),
            [(0, 65536), (65536, 16384)],
        )

    def test_packed_and_sidecar_drafts_share_partitioned_keys(self):
        packed = self._controller(grouped=False)
        packed.storage_host_pool.layer_num = 7
        packed.storage_host_pool.page_unified_layout = PageUnifiedLayout(
            page_size=16,
            layer_num=7,
            head_num=4,
            head_group_num=1,
            head_dim=128,
            itemsize=1,
        )
        sidecar = self._hybrid_controller(PoolName.DRAFT)
        draft_entry = sidecar.mem_pool_host.entries[-1]
        draft_entry.host_pool.layer_num = 3
        draft_entry.host_pool.target_layer_num = 3
        draft_entry.host_pool.page_unified_layout = PageUnifiedLayout(
            page_size=16,
            layer_num=3,
            head_num=4,
            head_group_num=1,
            head_dim=128,
            itemsize=1,
        )
        spec = SimpleNamespace(
            speculative_draft_model_path="org/draft",
            speculative_draft_model_revision=None,
        )
        memory_patch, parallel_patch = self._hybrid_patches(layer_partition=2)
        with (
            memory_patch,
            parallel_patch,
            patch("sglang.srt.managers.cache_controller.get_spec", return_value=spec),
        ):
            packed_suffixes = packed._build_unified_plan(
                "org/model", attn_cp_size=1
            ).suffixes
            sidecar_suffixes, _ = sidecar._unified_sidecar_chunks(
                draft_entry, model_name="org/model", attn_cp_size=1
            )
        self.assertEqual(
            [suffix for suffix in packed_suffixes if "_draft_" in suffix],
            sidecar_suffixes,
        )
        self.assertEqual(
            [suffix.split("_draft_")[1] for suffix in sidecar_suffixes],
            ["L0-2_H1", "L2-3_H1"],
        )

    def test_draft_sidecar_is_keyed_by_the_draft_model(self):
        spec = SimpleNamespace(
            speculative_draft_model_path="org/draft",
            speculative_draft_model_revision="v2",
        )
        with patch("sglang.srt.managers.cache_controller.get_spec", return_value=spec):
            _, sidecar_chunks = self._hybrid_plans(
                self._hybrid_controller(PoolName.DRAFT)
            )
        namespace = derive_namespace(
            model_id="org/model-draft-org/draft@v2",
            dtype="float8_e4m3fn",
            page_size=16,
            rank_replicated=False,
            total_kv_heads=8,
            head_group=4,
        )
        self.assertEqual(
            sidecar_chunks,
            ([f"{namespace_digest(namespace)}_draft_L0-4_H1"], [(0, 65536)]),
        )

    def _plan(self, controller):
        memory = SimpleNamespace(
            hicache_storage_key_scheme="unified",
            hicache_storage_head_partition=4,
            hicache_storage_layer_partition=4,
        )
        parallel = SimpleNamespace(attn_tp_rank=1, attn_tp_size=2, pp_rank=1, pp_size=2)
        with (
            patch(
                "sglang.srt.managers.cache_controller.get_memory", return_value=memory
            ),
            patch(
                "sglang.srt.managers.cache_controller.get_parallel",
                return_value=parallel,
            ),
        ):
            return controller._build_unified_plan("org/model", attn_cp_size=1)

    def _hybrid_plans(self, controller, *, pp_size=1):
        memory_patch, parallel_patch = self._hybrid_patches(pp_size=pp_size)
        with memory_patch, parallel_patch:
            return (
                controller._build_unified_plan("org/model", attn_cp_size=1).suffixes,
                controller._unified_sidecar_chunks(
                    controller.mem_pool_host.entries[-1],
                    model_name="org/model",
                    attn_cp_size=1,
                ),
            )

    def test_swa_sidecar_gets_tagged_pool_local_chunks(self):
        namespace = derive_namespace(
            model_id="org/model",
            dtype="float8_e4m3fn",
            page_size=16,
            rank_replicated=False,
            total_kv_heads=8,
            head_group=4,
        )
        digest = namespace_digest(namespace)
        anchor_suffixes, sidecar_chunks = self._hybrid_plans(self._hybrid_controller())
        self.assertEqual(anchor_suffixes, [f"{digest}_full_L0-4_H1"])
        self.assertEqual(sidecar_chunks, ([f"{digest}_swa_L0-4_H1"], [(0, 65536)]))

    def test_sidecar_chunks_reach_the_backend_before_its_buffers(self):
        controller = self._hybrid_controller(cls=HybridCacheController)
        anchor, sidecar = controller.mem_pool_host.entries
        controller.storage_config = SimpleNamespace(
            unified_suffixes=["anchor"], model_name="org/model", attn_cp_size=1
        )
        controller.storage_backend = MagicMock()
        memory_patch, parallel_patch = self._hybrid_patches()
        with memory_patch, parallel_patch:
            controller._register_storage_pool(anchor)
            controller._register_storage_pool(sidecar)
        _, expected_chunks = self._hybrid_plans(controller)
        self.assertEqual(
            controller.storage_backend.mock_calls,
            [
                unittest.mock.call.register_mem_host_pool_v2(
                    anchor.host_pool, PoolName.KV
                ),
                unittest.mock.call.register_unified_sidecar("swa", *expected_chunks),
                unittest.mock.call.register_mem_host_pool_v2(
                    sidecar.host_pool, PoolName.SWA
                ),
            ],
        )

    def test_hybrid_unified_rejects_unsupported_sidecars_and_pp(self):
        with self.assertRaisesRegex(NotImplementedError, "draft sidecar pools only"):
            self._hybrid_plans(self._hybrid_controller(PoolName.INDEXER))
        with self.assertRaisesRegex(NotImplementedError, "pipeline parallelism"):
            self._hybrid_plans(self._hybrid_controller(), pp_size=2)


class TestFileBackendUnifiedKeys(CustomTestCase):
    def _config(self, unified_suffixes):
        return HiCacheStorageConfig(
            tp_rank=1,
            tp_size=4,
            pp_rank=0,
            pp_size=1,
            attn_cp_rank=0,
            attn_cp_size=1,
            is_mla_model=False,
            enable_storage_metrics=False,
            is_page_first_layout=False,
            model_name="org/model",
            unified_suffixes=unified_suffixes,
        )

    def test_unified_suffix_replaces_the_whole_rank_suffix(self):
        """No tp/pp/cp coordinate may survive, or the key stops being portable."""
        backend = HiCacheFile.__new__(HiCacheFile)
        config = self._config(["ukv1-abc_L0-80_H1"])
        config.attn_cp_rank = 3
        config.attn_cp_size = 4
        HiCacheFile._init_config_suffix(backend, config)
        self.assertEqual(backend.config_suffix, "_ukv1-abc_L0-80_H1")
        self.assertEqual(backend.tp_config_suffix, backend.config_suffix)

    def test_file_round_trip_and_eviction_ownership_follow_writer_election(self):
        # Full-page CP replicas share files; MLA also shares across TP ranks.
        cases = (
            (False, 1, 0, True),
            (False, 1, 1, False),
            (True, 0, 0, True),
            (True, 1, 0, False),
            (True, 0, 1, False),
        )
        value = torch.arange(16, dtype=torch.uint8)
        for mla, tp_rank, cp_rank, owns_files in cases:
            with (
                self.subTest(mla=mla, tp_rank=tp_rank, cp_rank=cp_rank),
                TemporaryDirectory() as directory,
                envs.SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR.override(directory),
            ):
                owner_config = replace(
                    self._config(["ukv1-abc_L0-80" + ("" if mla else "_H1")]),
                    is_mla_model=mla,
                    tp_rank=0 if mla else tp_rank,
                    attn_cp_size=2,
                    extra_config={
                        "enable_metadata_cache": True,
                        "metadata_ttl": 60,
                        "max_size": "32",
                        "min_free_space": "0",
                        "eviction_ratio": 1.0,
                    },
                )
                writer = HiCacheFile(owner_config)
                self.assertTrue(writer.set("existing", value))

                # Initializing another rank scans shared files for metadata,
                # while its evictor must track only the elected writer's files.
                backend = HiCacheFile(
                    replace(owner_config, tp_rank=tp_rank, attn_cp_rank=cp_rank)
                )
                self.assertTrue(backend.exists("existing"))
                restored = torch.empty_like(value)
                self.assertIs(backend.get("existing", restored), restored)
                torch.testing.assert_close(restored, value)
                self.assertEqual(backend.set("new", value), owns_files)
                self.assertTrue(writer.exists("existing"))

    def test_multi_chunk_grid_requires_byte_spans(self):
        """Coordinates alone cannot identify a chunk's position in a page."""
        backend = HiCacheFile.__new__(HiCacheFile)
        with self.assertRaises(ValueError):
            HiCacheFile._init_config_suffix(backend, self._config(["a", "b"]))


if __name__ == "__main__":
    unittest.main()
