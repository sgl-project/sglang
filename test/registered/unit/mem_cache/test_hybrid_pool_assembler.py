"""Unit tests for hybrid HiCache pool assembly."""

import random
import threading
import unittest
from functools import partial
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.mem_cache.device_pool_info import IndexKeyLayout, MLABufferInfo
from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler
from sglang.srt.mem_cache.hybrid_cache.host_pool_config import (
    prepare_host_pool_config,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
    PrefetchOperation,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
    StackBuildResult,
    _check_device_pools_present,
    _KvStrategy,
    _require_single_row_dsv4_swa_pages,
    build_host_pool_group,
    build_hybrid_swa_group,
    build_unified_host_stack,
    validate_fused_hicache_draft,
)
from sglang.srt.mem_cache.kv.decl import MHAGeometry, WindowLifetime
from sglang.srt.mem_cache.kv.layout.mha import DraftMHAView, MHAHostLayout
from sglang.srt.mem_cache.layout.fused_draft import (
    FusedDraftPlacement,
)
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, KVCache
from sglang.srt.mem_cache.page_interleave import (
    PageInterleavePlacement,
    PageShardSpec,
)
from sglang.srt.mem_cache.page_interleave_pool import PageInterleaveKVPoolMixin
from sglang.srt.mem_cache.pool_host import HostPoolGroup, PoolEntry
from sglang.srt.mem_cache.pool_host import dsa as pool_host_dsa
from sglang.srt.mem_cache.pool_host import unified as unified_host
from sglang.srt.mem_cache.pool_host.base import HostKVCache
from sglang.srt.mem_cache.pool_host.page_interleave import PageInterleaveHostPool
from sglang.srt.mem_cache.pool_host.qsa import QSAIndexerPoolHost
from sglang.srt.mem_cache.pool_host.sdsa import SdsaIndexerPoolHost
from sglang.srt.mem_cache.pool_host.unified import UnifiedPageEnvelopeHostPool
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import build_test_unified_pools

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestBlockGroupPrefetch(CustomTestCase):
    def setUp(self):
        self.pool = PoolName.DEEPSEEK_V4_C128
        self.controller = SimpleNamespace(
            page_size=128,
            mem_pool_host=SimpleNamespace(
                anchor_entry=SimpleNamespace(name=PoolName.KV),
                entry_map={
                    self.pool: SimpleNamespace(host_pool=SimpleNamespace(page_size=16))
                },
            ),
            append_host_mem_release=MagicMock(),
        )

    def _transfer(self, **kwargs):
        return PoolTransfer(
            name=self.pool,
            keys=["__placeholder__"] * 4,
            hit_policy=PoolHitPolicy.BLOCK_GROUPS,
            block_pages=16,
            group_pages=1,
            **kwargs,
        )

    def test_shared_allocation_counts_complete_blocks(self):
        for hit_pages, slots in (
            (0, 0),
            (15, 0),
            (16, 16),
            (31, 16),
            (32, 32),
            (80, 64),
        ):
            for trimmed in (False, True):
                with self.subTest(hit_pages=hit_pages, trimmed=trimmed):
                    transfer = self._transfer()
                    operation = SimpleNamespace(
                        pool_transfers=[transfer],
                        sidecar_hash_values=["original"] if trimmed else None,
                        sidecar_hit_pages=hit_pages,
                    )
                    need_size = 0 if trimmed else hit_pages * 128
                    requests, transfers = (
                        HybridCacheController._shared_prefetch_requests(
                            self.controller, operation, need_size
                        )
                    )
                    self.assertEqual(
                        requests, [(PoolName.KV, need_size), (self.pool, slots)]
                    )
                    self.assertIs(transfers[0], transfer)

    def test_empty_block_plan_does_not_allocate_a_page(self):
        transfer = self._transfer()
        for keys in (None, []):
            with self.subTest(keys=keys):
                transfer.keys = keys
                operation = SimpleNamespace(
                    pool_transfers=[transfer], sidecar_hash_values=None
                )
                requests, _ = HybridCacheController._shared_prefetch_requests(
                    self.controller, operation, 4096
                )
                self.assertEqual(requests[-1], (self.pool, 0))

    def test_sync_rewrites_endpoints_and_releases_only_excess_slots(self):
        hashes = [f"H{i}" for i in range(1, 65)]
        for hit_pages, blocks in ((0, 0), (15, 0), (16, 1), (31, 1), (32, 2), (64, 4)):
            with self.subTest(hit_pages=hit_pages):
                release = self.controller.append_host_mem_release
                release.reset_mock()
                transfer = self._transfer(host_indices=torch.arange(64))
                HybridCacheController._sync_trailing_keys(
                    self.controller, [transfer], hashes, hit_pages
                )
                self.assertEqual(
                    transfer.keys, [f"H{16 * i}" for i in range(1, blocks + 1)]
                )
                self.assertEqual(
                    transfer.host_indices.tolist(), list(range(blocks * 16))
                )
                if blocks < 4:
                    release.assert_called_once()
                    freed = release.call_args.kwargs["extra_pools"]
                    self.assertEqual(len(freed), 1)
                    self.assertEqual(freed[0].name, self.pool)
                    self.assertEqual(
                        freed[0].host_indices.tolist(), list(range(blocks * 16, 64))
                    )
                else:
                    release.assert_not_called()
                release.reset_mock()
                HybridCacheController._sync_trailing_keys(
                    self.controller, [transfer], hashes, hit_pages
                )
                release.assert_not_called()

    def test_sync_does_not_free_unallocated_or_derived_slots(self):
        for derived in (False, True):
            with self.subTest(derived=derived):
                indices = torch.arange(64) if derived else None
                transfer = self._transfer(
                    host_indices=indices,
                    indices_from_pool=PoolName.KV if derived else None,
                )
                HybridCacheController._sync_trailing_keys(
                    self.controller, [transfer], [f"H{i}" for i in range(1, 33)], 32
                )
                self.assertEqual(transfer.keys, ["H16", "H32"])
                self.assertIs(transfer.host_indices, indices)
        self.controller.append_host_mem_release.assert_not_called()

    def test_trailing_window_still_uses_last_hit_hashes(self):
        transfer = PoolTransfer(
            name=self.pool,
            keys=["planned"] * 4,
            host_indices=torch.arange(64),
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )
        HybridCacheController._sync_trailing_keys(
            self.controller, [transfer], ["H1", "H2", "H3", "H4"], 2
        )
        self.assertEqual(transfer.keys, ["H1", "H2"])
        self.assertEqual(transfer.host_indices.tolist(), list(range(32)))
        freed = self.controller.append_host_mem_release.call_args.kwargs["extra_pools"][
            0
        ]
        self.assertEqual(freed.host_indices.tolist(), list(range(32, 64)))


class TestDeepSeekV4SWAPageLayout(CustomTestCase):
    def test_split_physical_rows_are_rejected_for_hicache_consumers(self):
        with self.assertRaisesRegex(ValueError, "direct SWA KV layout"):
            _require_single_row_dsv4_swa_pages(
                logical_page_size=256,
                physical_page_size=64,
                consumer="test consumer",
            )

    def test_matching_page_geometry_is_supported(self):
        _require_single_row_dsv4_swa_pages(
            logical_page_size=256,
            physical_page_size=256,
            consumer="test consumer",
        )


class TestHybridStageLayerMappings(CustomTestCase):
    def test_mamba_and_kv_budgets(self):
        full, swa, state = (SimpleNamespace(host_capacity_bytes=n) for n in (6, 2, 2))
        sizes = hybrid_pool_assembler._mamba_host_sizes
        for size, mamba, expected in (
            (0, None, (None, None, 0)),
            (100, None, (60, 20, 20)),
            (100, 30, (75, 25, 30)),
            (0, 30, (None, None, 30)),
        ):
            with (
                self.subTest(size=size, mamba=mamba),
                get_context().override_server_args(
                    enable_hierarchical_cache=True,
                    hicache_size=size,
                    hicache_mamba_size=mamba,
                ),
            ):
                self.assertEqual(sizes((full, swa), state), expected)
                if mamba is not None:
                    self.assertEqual(sizes((full,), state), (size or None, 30))

    def test_minimax_rejects_unrestorable_modes_before_host_allocation(self):
        for pp_size, index_kv_pool, error, message in (
            (2, None, NotImplementedError, "pipeline parallelism"),
            (1, object(), ValueError, "value-bearing"),
        ):
            with (
                self.subTest(pp_size=pp_size),
                patch.object(hybrid_pool_assembler, "build_kv_host_pool") as allocate,
                self.assertRaisesRegex(error, message),
            ):
                try:
                    hybrid_pool_assembler.build_minimax_sparse_hicache_stack(
                        params=SimpleNamespace(pp_size=pp_size),
                        sparse_pool=SimpleNamespace(index_kv_pool=index_kv_pool),
                        load_cache_event=None,
                        storage_backend=None,
                    )
                finally:
                    allocate.assert_not_called()


def _dsa_pool_stub(*, layer_num: int, size: int = 4096, shard: tuple | None = None):
    """DSATokenToKVPool shape without CUDA. ``shard=(rank, size)`` marks the pool
    layer-sharded with rank owning a contiguous local layer range."""
    pool = object.__new__(DSATokenToKVPool)
    pool.layer_num = layer_num
    pool.size = size
    pool.start_layer = 0
    pool.end_layer = layer_num - 1
    pool.store_dtype = torch.bfloat16
    pool.kv_lora_rank = 512
    pool.qk_rope_head_dim = 64
    pool.kv_cache_dim = 576
    pool.index_head_dim = 128
    pool.quant_block_size = 128
    pool.device = "cpu"
    pool.page_size = 64
    pool.index_page_size = 64
    pool.index_kpool = 1
    pool.model_layer_ids = tuple(range(layer_num))
    pool.kv_buffer = [
        torch.empty((128, 1, 576), dtype=pool.store_dtype) for _ in range(layer_num)
    ]
    pool.data_ptrs = torch.tensor(
        [b.data_ptr() for b in pool.kv_buffer], dtype=torch.uint64
    )
    pool.kv_scale_buffer = None
    pool.dsa_kv_cache_store_fp8 = False
    pool.host_capacity_tokens = None
    pool.skip_topk_layers = [False] * layer_num
    pool.skip_kv_layers = [False] * layer_num
    pool.index_key_cache = SimpleNamespace(
        buffer=[torch.empty((2, 64 * 132), dtype=torch.uint8) for _ in range(layer_num)]
    )
    pool.layer_shard_enabled = shard is not None
    if shard is not None:
        from sglang.srt.layers.cp.utils import get_layer_shard_range

        rank, shard_size = shard
        pool.layer_shard_size = shard_size
        pool._owned_local_layer_range = lambda: get_layer_shard_range(
            rank, shard_size, layer_num
        )
    return pool


def _target_params(drafts=(), page_size=64):
    return SimpleNamespace(
        page_size=page_size,
        mtp_draft_device_pools=tuple(drafts),
        token_to_kv_pool_allocator=None,
        tp_cache_group=None,
        attn_cp_cache_group=None,
        attn_tp_cache_group=None,
        pp_cache_group=None,
    )


# Mirror geometry for the 4096-token stubs at page 64 and host ratio 2:
# 8256 host tokens (2 x 4096 plus one reserve page) = 129 pages. The MLA row is
# kv_cache_dim 576 x bf16 = 1152 B per layer. The DSA index row is 132 B per
# token, 8448 B per page, per layer.
_HOST_SIZE, _HOST_PAGES, _KV_ROW, _INDEX_ROW, _INDEX_PAGE = 8256, 129, 1152, 132, 8448


class TestDeclaredStackStructure(CustomTestCase):
    """Everything the controller reads from a declared target stack, pinned
    against the pre-declaration DSA and plain-KV assembly it replaced: entry
    order, anchor, device owners, layer mapper over every transfer layer,
    packed drafts, mirror geometry, controller arguments, sidecars."""

    def setUp(self):
        # Structural CPU tests allocate pageable memory, without CUDA registration.
        self.enterContext(
            patch.object(
                hybrid_pool_assembler,
                "DSAIndexerPoolHost",
                partial(pool_host_dsa.DSAIndexerPoolHost, pin_memory=False),
            )
        )

    def _run(self, *, pool, drafts, full_layer_mapping, page_size=64):
        from sglang.srt.mem_cache.pool_host.mla import (
            MLAHostAllocation,
            MLATokenToKVPoolHost,
        )

        def dummy_kv_host(**kwargs):
            pool = kwargs["kv_pool"]
            drafts = kwargs["mtp_draft_device_pools"]
            width = kwargs["kv_pool"].kv_cache_dim or (
                pool.kv_lora_rank + pool.qk_rope_head_dim
            )
            target_layer_num = (
                (pool.layer_num + pool.layer_shard_size - 1) // pool.layer_shard_size
                if pool.layer_shard_enabled
                else pool.layer_num
            )
            return MLATokenToKVPoolHost(
                MLAHostAllocation(
                    dtype=pool.store_dtype,
                    kv_lora_rank=pool.kv_lora_rank,
                    qk_rope_head_dim=pool.qk_rope_head_dim,
                    kv_cache_dim=width,
                    size_per_token=width
                    * pool.store_dtype.itemsize
                    * (target_layer_num + len(drafts)),
                    draft_layer_num=len(drafts),
                ),
                device_capacity_tokens=pool.size,
                start_layer=pool.start_layer,
                end_layer=pool.end_layer,
                target_layer_num=target_layer_num,
                host_to_device_ratio=2,
                host_size=0,
                page_size=kwargs["page_size"],
                layout="page_first",
                pin_memory=False,
            )

        with (
            patch.object(hybrid_pool_assembler, "build_kv_host_pool", dummy_kv_host),
            patch.object(
                hybrid_pool_assembler, "_get_allocator_type", return_value="default"
            ),
        ):
            config = prepare_host_pool_config(
                root=pool,
                full_layer_mapping=dict(full_layer_mapping),
                transfer_layer_id_max=max(full_layer_mapping) + 1,
                transfer_page_size=page_size,
                packed_draft_device_pools=drafts,
            )
            group = build_host_pool_group(config=config)
            self.addCleanup(group.destroy)
        return SimpleNamespace(
            host_pool_group=group,
            sidecars=[c.sidecar_spec() for c in config.sidecars],
        )

    def test_dummy_kv_does_not_disable_indexer_allocation(self):
        pool = _dsa_pool_stub(layer_num=1)
        stack = self._run(pool=pool, drafts=(), full_layer_mapping={0: 0})
        indexer = stack.host_pool_group.get_pool(PoolName.INDEXER)
        self.assertFalse(indexer._is_dummy)
        self.assertIsNotNone(indexer.index_k_with_scale_buffer)


class TestPackedDraftPairing(CustomTestCase):
    """Packing appends draft layers to the target host_pools, so a draft must
    declare every target pool with an identical per-layer layout."""

    def test_draft_without_indexer_is_rejected(self):
        # The pre-declaration filter on ``index_k_with_scale_buffer`` dropped
        # such a draft silently, leaving its state without any host mirror.
        target = _dsa_pool_stub(layer_num=2)
        no_index = _dsa_pool_stub(layer_num=1)
        no_index.index_key_cache = SimpleNamespace(buffer=[])
        with self.assertRaisesRegex(ValueError, "differ from target"):
            prepare_host_pool_config(
                root=target,
                full_layer_mapping={i: i for i in range(target.layer_num)},
                transfer_layer_id_max=target.layer_num,
                transfer_page_size=64,
                packed_draft_device_pools=(no_index,),
            )

    def test_draft_with_empty_index_layers_is_rejected(self):
        # A 0-row placeholder layer would be packed as a null device pointer.
        target = _dsa_pool_stub(layer_num=2)
        shared = _dsa_pool_stub(layer_num=1)
        shared.skip_topk_layers = [True]
        shared.index_key_cache = SimpleNamespace(buffer=[object()])
        with self.assertRaisesRegex(ValueError, "differ from target"):
            prepare_host_pool_config(
                root=target,
                full_layer_mapping={i: i for i in range(target.layer_num)},
                transfer_layer_id_max=target.layer_num,
                transfer_page_size=64,
                packed_draft_device_pools=(shared,),
            )
        partial = _dsa_pool_stub(layer_num=2)
        partial.skip_topk_layers = [False, True]
        with self.assertRaisesRegex(ValueError, "exactly one KV layer"):
            prepare_host_pool_config(
                root=target,
                full_layer_mapping={i: i for i in range(target.layer_num)},
                transfer_layer_id_max=target.layer_num,
                transfer_page_size=64,
                packed_draft_device_pools=(partial,),
            )

    def _target_with_optional_indexer(self, layer_num=2):
        # The target allows a draft to omit its index keys, as SDSA's pool does.
        target = _dsa_pool_stub(layer_num=layer_num)
        infos = DSATokenToKVPool.get_device_pool_infos(target)
        target.get_device_pool_infos = lambda: tuple(
            msgspec.structs.replace(
                info, draft_may_omit=info.pool_name is PoolName.INDEXER
            )
            for info in infos
        )
        return target

    def _prepare(self, target, drafts):
        return prepare_host_pool_config(
            root=target,
            full_layer_mapping={i: i for i in range(target.layer_num)},
            transfer_layer_id_max=target.layer_num,
            transfer_page_size=64,
            packed_draft_device_pools=drafts,
        )

    def test_draft_may_omit_a_sidecar_the_target_allows(self):
        target = self._target_with_optional_indexer()
        no_index = _dsa_pool_stub(layer_num=1)
        no_index.index_key_cache = SimpleNamespace(buffer=[])
        config = self._prepare(target, (no_index,))
        self.assertEqual([s.pool_name for s in config.sidecars], [PoolName.INDEXER])

    def test_drafts_must_agree_on_an_optional_sidecar(self):
        # Sidecar layers are numbered by position among the drafts that carry
        # them, so a mixed set would map keys to the wrong draft layer.
        target = self._target_with_optional_indexer()
        with_index = _dsa_pool_stub(layer_num=1)
        no_index = _dsa_pool_stub(layer_num=1)
        no_index.index_key_cache = SimpleNamespace(buffer=[])
        with self.assertRaisesRegex(ValueError, "some packed drafts"):
            self._prepare(target, (with_index, no_index))

    def test_index_key_layout_mismatch_is_rejected(self):
        target = _dsa_pool_stub(layer_num=2)
        wide = _dsa_pool_stub(layer_num=1)
        wide.index_head_dim = 256
        with self.assertRaisesRegex(ValueError, "layout"):
            prepare_host_pool_config(
                root=target,
                full_layer_mapping={i: i for i in range(target.layer_num)},
                transfer_layer_id_max=target.layer_num,
                transfer_page_size=64,
                packed_draft_device_pools=(wide,),
            )

    def test_pool_with_only_shared_topk_layers_declares_kv_only(self):
        pool = _dsa_pool_stub(layer_num=2)
        pool.skip_topk_layers = [True, True]
        self.assertEqual(
            [d.pool_name for d in pool.get_device_pool_infos()], [PoolName.KV]
        )


class TestKeyRowSidecarHosts(CustomTestCase):
    """Uncompressed key rows (SDSA) and compressed ones (QSA) build different hosts,
    and QSA keeps rejecting an uncompressed ratio."""

    def _config(self, compress_ratio):
        info = SimpleNamespace(
            key_layout=IndexKeyLayout.KEY_ROWS,
            compress_ratio=compress_ratio,
            page_size=64,
        )
        return SimpleNamespace(
            pool_name=PoolName.INDEXER,
            buffer_info=info,
            device_to_host_layer={0: 0},
        )

    def test_qsa_host_rejects_uncompressed_rows(self):
        with self.assertRaisesRegex(ValueError, "QSA indexer host"):
            hybrid_pool_assembler._build_qsa_indexer_host_pool(
                config=self._config(1), root_host_pool=SimpleNamespace(page_size=64)
            )

    def test_sdsa_host_rejects_compressed_rows(self):
        with self.assertRaisesRegex(ValueError, "one key row per KV token"):
            SdsaIndexerPoolHost(self._config(4).buffer_info)

    def test_host_pool_names_follow_the_subclass(self):
        info = self._config(1).buffer_info
        info.validate = lambda: None
        info.page_views = lambda: []
        info.page_bytes = 64
        seen = {}

        def fake_init(self, **kw):
            seen[type(self).__name__] = kw["pool_name"]

        with (
            patch(
                "sglang.srt.mem_cache.pool_host.qsa.DeepSeekV4PagedHostPool.__init__",
                fake_init,
            ),
            patch.object(QSAIndexerPoolHost, "get_size_per_token", return_value=0),
        ):
            kw = dict(num_host_pages=1, layout="layer_first")
            QSAIndexerPoolHost(info, **kw)
            SdsaIndexerPoolHost(info, **kw)
        self.assertEqual(seen["QSAIndexerPoolHost"], "qsa_indexer")
        self.assertEqual(seen["SdsaIndexerPoolHost"], "sdsa_indexer")


class TestKvHostPoolRow(CustomTestCase):
    """The legacy KV constructor takes its row width from the MLA pool (an fp8 DSA
    store is wider than kv_lora_rank + qk_rope_head_dim) and refuses packed
    drafts whose KV rows differ from the target's."""

    def _build(self, pool, drafts=(), host_cls=None):
        seen = {}
        for device_pool in (pool, *drafts):
            device_pool.model_layer_ids = tuple(range(device_pool.layer_num))
            device_pool.kv_buffer = [
                torch.empty(
                    (
                        device_pool.size + device_pool.page_size,
                        1,
                        device_pool.kv_cache_dim,
                    ),
                    dtype=device_pool.store_dtype,
                )
                for _ in range(device_pool.layer_num)
            ]
            device_pool.data_ptrs = torch.tensor(
                [buffer.data_ptr() for buffer in device_pool.kv_buffer],
                dtype=torch.uint64,
            )
            device_pool.kv_scale_buffer = None
            device_pool.dsa_kv_cache_store_fp8 = False
            device_pool.host_capacity_tokens = None

        def fake_host(buffer_info, ratio, size, page_size, layout, **kwargs):
            seen.update(kwargs)
            return SimpleNamespace(layer_num=kwargs["target_layer_num"])

        with (
            patch.object(
                hybrid_pool_assembler, "MLATokenToKVPoolHost", host_cls or fake_host
            ),
            patch.object(
                hybrid_pool_assembler,
                "get_parallel",
                return_value=SimpleNamespace(dcp_enabled=False),
            ),
            patch.object(
                hybrid_pool_assembler,
                "get_memory",
                return_value=SimpleNamespace(
                    hicache_ratio=2,
                    hicache_size=0,
                    hicache_io_backend="kernel",
                    hicache_mem_layout="page_first",
                ),
            ),
            patch.object(
                hybrid_pool_assembler, "_get_allocator_type", return_value="default"
            ),
        ):
            hybrid_pool_assembler.build_kv_host_pool(
                kv_pool=pool,
                page_size=64,
                mtp_draft_device_pools=drafts,
            )
        return seen

    def test_packed_draft_with_a_different_kv_row_is_rejected(self):
        pool = _dsa_pool_stub(layer_num=2)
        draft = _dsa_pool_stub(layer_num=1)
        draft.store_dtype = torch.float8_e4m3fn
        # The host rejects the draft before it allocates anything.
        with self.assertRaisesRegex(ValueError, "KV row"):
            self._build(
                pool, (draft,), host_cls=hybrid_pool_assembler.MLATokenToKVPoolHost
            )
        self._build(pool, (_dsa_pool_stub(layer_num=1),))


class TestDevicePoolPlanning(CustomTestCase):
    def test_rejects_invalid_sources_and_duplicate_names_before_allocation(self):
        pool = _dsa_pool_stub(layer_num=2)
        kv, indexer = pool.get_device_pool_infos()
        cases = (
            (
                (
                    kv,
                    msgspec.structs.replace(
                        indexer, indices_from_pool=PoolName.INDEXER
                    ),
                ),
                "indices_from_pool",
            ),
            ((indexer,), "primary KV"),
            ((kv, indexer, indexer), "duplicate"),
        )
        for infos, error in cases:
            with self.subTest(error=error):
                pool.get_device_pool_infos = lambda: infos
                with self.assertRaisesRegex(ValueError, error):
                    prepare_host_pool_config(
                        root=pool,
                        full_layer_mapping={0: 0, 1: 1},
                        transfer_layer_id_max=2,
                        transfer_page_size=64,
                    )


class TestHostPoolPreflight(CustomTestCase):
    """Malformed device inputs must fail before reserving host memory."""

    def test_incompatible_packed_index_fails_before_allocation(self):
        target = _dsa_pool_stub(layer_num=2)
        bad_index = _dsa_pool_stub(layer_num=1)
        # Same 132 bytes per row, different key/scale format.
        bad_index.index_head_dim = 132
        bad_index.quant_block_size = 256
        for draft, error in ((bad_index, "index key layout"),):
            with (
                self.subTest(error=error),
                patch.object(hybrid_pool_assembler, "build_kv_host_pool") as allocate,
            ):
                with self.assertRaisesRegex(ValueError, error):
                    _KvStrategy().build(
                        cache=None,
                        kvcache=target,
                        params=_target_params((draft,)),
                        server_args=None,
                        load_cache_event=None,
                    )
                allocate.assert_not_called()

    def test_packed_draft_rejects_duplicate_pool_names(self):
        target = _dsa_pool_stub(layer_num=2)
        draft = _dsa_pool_stub(layer_num=1)
        declarations = draft.get_device_pool_infos()
        draft.get_device_pool_infos = lambda: (*declarations, declarations[1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            prepare_host_pool_config(
                root=target,
                full_layer_mapping={i: i for i in range(target.layer_num)},
                transfer_layer_id_max=target.layer_num,
                transfer_page_size=64,
                packed_draft_device_pools=(draft,),
            )

    def test_transfer_range_is_not_the_number_of_entries(self):
        target = _dsa_pool_stub(layer_num=2)
        with self.assertRaisesRegex(ValueError, "transfer layer 4"):
            prepare_host_pool_config(
                root=target,
                full_layer_mapping={0: 0, 4: 1},
                transfer_layer_id_max=2,
                transfer_page_size=64,
            )


class TestDeclaredPoolVerification(CustomTestCase):
    def _result_with(self, *names):
        group = SimpleNamespace(entry_map={n: object() for n in names})
        return StackBuildResult(
            host_pool_group=group,
            cache_controller=None,
            component_host_pools={},
            device_pool_names=(PoolName.KV, PoolName.INDEXER),
        )

    def test_missing_declared_indexer_raises(self):
        pool = _dsa_pool_stub(layer_num=2)
        with self.assertRaisesRegex(ValueError, "indexer"):
            _check_device_pools_present(
                kvcache=pool,
                result=self._result_with(PoolName.KV),
                strategy=_KvStrategy(),
            )


_ASSEMBLER = "sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler."


def _build_unified_swa_pool(
    page_size: int = 4, *, fused_draft=None, total_bytes: int = 4096
):
    from sglang.test.unified_allocator_fixtures import setup_allocator_context

    setup_allocator_context()
    return build_test_unified_pools(
        device="cpu",
        kv_cache_dtype=torch.float16,
        head_num=2,
        head_dim=4,
        v_head_dim=4,
        swa_head_num=2,
        swa_head_dim=4,
        swa_v_head_dim=4,
        page_size=page_size,
        start_layer=0,
        end_layer=4,
        swa_attention_layer_ids=[3],
        full_attention_layer_ids=[0, 1, 2],
        total_bytes=total_bytes,
        enable_memory_saver=False,
        need_sort=False,
        lazy_compaction=True,
        fused_draft=fused_draft,
    )


def _build_unified_host_pair(bundle):
    pool = bundle.token_to_kv_pool
    return UnifiedPageEnvelopeHostPool.build_hybrid_swa_pool_pair(
        device_pools=tuple(map(pool.layer_router.view, ("full", "swa"))),
        host_to_device_ratio=1.0,
        host_size=0,
        page_size=pool.page_size,
        layout="layer_first",
        pin_memory=False,
        allocator_type="default",
    )


class TestFusedDraftHiCacheValidation(CustomTestCase):
    def test_fused_draft_binding_uses_its_host_sub_pool(self):
        """Every fused band backs up its complete host entry."""
        geometry = MHAGeometry(
            head_num=2, head_dim=4, v_head_dim=4, kv_cache_dtype=torch.float16
        )
        # The pool's window states no length: its sub-pool is "window", which
        # hosts as a window.
        for host in ("full", "window"):
            with self.subTest(host=host):
                placement = FusedDraftPlacement.from_counts(
                    counts={host: [1]},
                    geometries={host: geometry},
                )
                bundle = _build_unified_swa_pool(fused_draft=placement)
                draft = DraftMHAView(
                    arena=bundle.arena,
                    host_spec=bundle.storage.plan.sub_pool(host).spec,
                    layer_lanes={0: 0},
                    page_size=bundle.token_to_kv_pool.page_size,
                )
                validate_fused_hicache_draft(draft_device_pools=(draft,))
                layout = bundle.storage.host_layout(host)
                self.assertEqual(
                    layout.get_page_envelope_buffer().shape[1],
                    bundle.storage.plan.sub_pool(host).spec.entry_bytes()
                    * bundle.token_to_kv_pool.page_size,
                )

    def test_registration_checks_every_sub_pool_holding_draft_parts(self):
        """Each sub-pool holding draft parts, a draft-only band included, must
        back up to a host pool that keeps its complete entry; a target sub-pool
        holding no part is not checked."""
        geometry = MHAGeometry(
            head_num=2, head_dim=4, v_head_dim=4, kv_cache_dtype=torch.float16
        )
        placement = FusedDraftPlacement.from_counts(
            counts={"full": [1], "window_64": [1]},
            geometries={"full": geometry, "window_64": geometry},
            lifetimes={"window_64": WindowLifetime(window=64)},
        )
        storage = _build_unified_swa_pool(fused_draft=placement).storage
        hosting = storage.draft_hosting_sub_pools()
        self.assertEqual(set(hosting), {"full", "window_64"})
        envelope = object.__new__(UnifiedPageEnvelopeHostPool)

        def tree_cache(host_pool_of):
            entries = {
                storage.host_pool_name(name): SimpleNamespace(
                    host_pool=host_pool_of(name)
                )
                for name in hosting
            }
            return SimpleNamespace(
                kv_storage=lambda: storage,
                cache_controller=SimpleNamespace(
                    mem_pool_host=SimpleNamespace(entry_map=entries)
                ),
            )

        validate_fused_hicache_draft(tree_cache=tree_cache(lambda name: envelope))
        with self.assertRaisesRegex(
            ValueError, "'window_64' must preserve the complete declared entry"
        ):
            validate_fused_hicache_draft(
                tree_cache=tree_cache(
                    lambda name: envelope if name == "full" else object()
                )
            )


class TestUnifiedPageEnvelopeHostPool(CustomTestCase):
    def test_shared_hosts_use_one_captured_description_per_device_pool(self):
        """Shared backing and both hosts must consume the same captured views."""
        bundle = _build_unified_swa_pool()
        pool = bundle.token_to_kv_pool
        full, swa = map(pool.layer_router.view, ("full", "swa"))
        full_info = full.get_device_pool_infos()
        swa_info = swa.get_device_pool_infos()
        with (
            patch.object(full, "get_device_pool_infos", side_effect=[full_info]),
            patch.object(swa, "get_device_pool_infos", side_effect=[swa_info]),
            patch.object(
                full,
                "get_page_envelope_buffer",
                side_effect=AssertionError("recapture"),
            ),
            patch.object(
                swa, "get_page_envelope_buffer", side_effect=AssertionError("recapture")
            ),
            patch.object(
                full,
                "get_contiguous_buf_infos",
                side_effect=AssertionError("legacy read"),
            ),
            patch.object(
                swa,
                "get_contiguous_buf_infos",
                side_effect=AssertionError("legacy read"),
            ),
        ):
            full_host, swa_host = _build_unified_host_pair(bundle)
        self.addCleanup(full_host.destroy)
        self.addCleanup(swa_host.destroy)
        self.assertIs(
            full_host._device_page_buffer,
            full_info[0].buffer_info.page_envelope.pages,
        )
        self.assertIs(
            swa_host._device_page_buffer,
            swa_info[0].buffer_info.page_envelope.pages,
        )
        self.assertIs(
            full_host.shared_allocation_domain, swa_host.shared_allocation_domain
        )
        indices = full_host.alloc(full_host.available_size())
        self.assertIsNotNone(indices)
        self.assertIsNone(
            swa_host.alloc(swa_host.available_size() + swa_host.page_size)
        )
        full_host.free(indices)
        self.assertIsNotNone(swa_host.alloc(swa_host.page_size))

    def test_unbacked_page_view_is_rejected_before_host_allocation(self):
        """A reserved tensor view cannot authorize transfer beyond backed bytes."""
        bundle = _build_unified_swa_pool()
        full = bundle.token_to_kv_pool.layer_router.view("full")
        pages = full.get_page_envelope_buffer()
        accessible_bytes = pages.nbytes - pages.shape[1]
        with (
            patch.object(full._arena, "accessible_bytes", accessible_bytes),
            patch(
                "sglang.srt.mem_cache.pool_host.unified._SharedPageEnvelopeHostBacking"
            ) as backing,
        ):
            with self.assertRaisesRegex(ValueError, "page-envelope"):
                _build_unified_host_pair(bundle)
            backing.assert_not_called()

    def test_fused_draft_description_has_no_page_envelope(self):
        """Fused draft K/V rides in its host's envelopes, so describing it must not
        request an envelope of its own."""
        geometry = MHAGeometry(
            head_num=2, head_dim=4, v_head_dim=4, kv_cache_dtype=torch.float16
        )
        placement = FusedDraftPlacement.from_counts(
            counts={"full": [1]}, geometries={"full": geometry}
        )
        bundle = _build_unified_swa_pool(fused_draft=placement)
        draft = DraftMHAView(
            arena=bundle.arena,
            host_spec=bundle.storage.plan.sub_pool("full").spec,
            layer_lanes={0: 0},
            page_size=bundle.token_to_kv_pool.page_size,
        )
        (info,) = draft.get_device_pool_infos()
        self.assertIsNone(info.buffer_info.page_envelope)
        for described, actual in zip(
            info.buffer_info.buffers.k, draft.k_buffer, strict=True
        ):
            self.assertIs(described, actual)

    def test_packed_drafts_are_not_silently_dropped_by_shared_arena(self):
        storage = _build_unified_swa_pool().token_to_kv_pool_allocator.storage
        draft = _build_unified_swa_pool().token_to_kv_pool
        for full_indices in (False, True):
            draft.swa_uses_full_indices = full_indices
            with (
                self.subTest(full_indices=full_indices),
                patch(_ASSEMBLER + "get_memory", return_value=_unified_memory(None)),
                patch(
                    _ASSEMBLER + "get_parallel",
                    return_value=SimpleNamespace(dcp_enabled=False),
                ),
                patch(_ASSEMBLER + "_get_allocator_type", return_value="default"),
                patch.object(
                    MHAHostLayout,
                    "build",
                    side_effect=NotImplementedError("packed pool reached host factory"),
                ),
                patch.object(
                    UnifiedPageEnvelopeHostPool, "build_hybrid_swa_pool_pair"
                ) as build_pair,
            ):
                with self.assertRaises(Exception):
                    build_unified_host_stack(
                        storage=storage,
                        params=_unified_params(storage, drafts=(draft,)),
                        cache=None,
                        load_cache_event=None,
                        storage_backend=None,
                    )
                build_pair.assert_not_called()

    def test_sidecar_read_error_is_a_cache_miss_with_unified_memory(self):
        from sglang.srt.runtime_context import publish, reset_context
        from sglang.srt.server_args import ServerArgs

        seen_prefixes = []

        class FailingStorage:
            def batch_get_v2(self, transfers, *, extra_info=None):
                seen_prefixes.append(extra_info.prefix_keys)
                raise ValueError("sidecar read failed")

        self.addCleanup(reset_context)
        reset_context()
        publish(
            ServerArgs(model_path="dummy", enable_unified_memory=True),
            role="tokenizer",
        )
        cc = HybridCacheController.__new__(HybridCacheController)
        cc.storage_backend = FailingStorage()
        cc.prefetch_sync_queue = Queue()
        cc.storage_stop_event = threading.Event()
        operation = PrefetchOperation(
            CacheRequestHandle("r", 0),
            [1],
            pool_transfers=[PoolTransfer(name=PoolName.SWA)],
        )
        operation.hash_value = ["h0"]
        operation.prefix_keys = ["prefix"]
        with self.assertLogs(level="ERROR"):
            cc._page_transfer_sidecar(operation, kv_completed_pages=1)
        ack = cc.prefetch_sync_queue.get_nowait()
        self.assertIs(ack.operation, operation)
        self.assertEqual(ack.pool_hits, {})
        self.assertTrue(cc.prefetch_sync_queue.empty())
        self.assertEqual(seen_prefixes, [["prefix", "h0"]])

    def test_shorter_prefetch_reserves_full_and_swa_without_mutating_probe_keys(self):
        page_size = 4
        full_pool, swa_pool = _build_unified_host_pair(
            _build_unified_swa_pool(page_size)
        )
        self.addCleanup(full_pool.destroy)
        self.addCleanup(swa_pool.destroy)
        cc = HybridCacheController.__new__(HybridCacheController)
        cc.page_size = page_size
        cc.host_memory_mode = "cache"
        cc.attn_cp_group = cc.attn_tp_group = cc.tp_group = None
        cc.mem_pool_host = HostPoolGroup(
            [
                PoolEntry(PoolName.KV, full_pool, None, None),
                PoolEntry(PoolName.SWA, swa_pool, None, None),
            ]
        )
        hit_tokens = full_pool.available_size()
        hashes = [str(i) for i in range(hit_tokens // page_size)]
        transfer = PoolTransfer(
            name=PoolName.SWA,
            keys=hashes[-2:],
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )
        operation = PrefetchOperation(
            CacheRequestHandle("r", 0),
            list(range(hit_tokens)),
            pool_transfers=[transfer],
        )
        operation.hash_value = hashes
        self.assertIsNone(cc.alloc_prefetch_host_buffers(operation, hit_tokens))
        fitting = [
            n
            for n in range(page_size, hit_tokens + 1, page_size)
            if cc.can_fit_prefetch_host_buffers(operation, n, empty=False)
        ]
        self.assertTrue(fitting)
        self.assertEqual(transfer.keys, hashes[-2:])
        length = max(fitting)
        self.assertLess(length, hit_tokens)
        host_indices = cc.alloc_prefetch_host_buffers(operation, length)
        self.assertEqual(host_indices.numel(), length)
        self.assertEqual(transfer.host_indices.numel(), 2 * page_size)
        self.assertEqual(
            transfer.keys, hashes[length // page_size - 2 : length // page_size]
        )
        cc.free_prefetch_host_buffers(operation, host_indices)

        # A hit-time rematch can trim some or all FULL pages while the entire
        # trailing SWA window still needs staging from the same shared arena.
        for full_tokens in (page_size, 0):
            with self.subTest(full_tokens=full_tokens):
                transfer.keys = hashes[-2:]
                operation.hash_value = list(hashes)
                operation.storage_hit_count = hit_tokens
                operation.sidecar_hash_values = None
                operation.prefetch_kv_page_offset = 0
                cc.trim_prefetch_full_head(operation, hit_tokens - full_tokens)
                self.assertEqual(
                    operation.prefetch_kv_page_offset,
                    (hit_tokens - full_tokens) // page_size,
                )
                self.assertTrue(
                    cc.can_fit_prefetch_host_buffers(operation, full_tokens)
                )
                host_indices = cc.alloc_prefetch_host_buffers(operation, full_tokens)
                self.assertEqual(host_indices.numel(), full_tokens)
                self.assertEqual(transfer.host_indices.numel(), 2 * page_size)
                self.assertEqual(transfer.keys, hashes[-2:])
                cc.free_prefetch_host_buffers(operation, host_indices)

    def test_shared_arena_can_reuse_bytes_across_sides(self):
        page_size = 4
        full_pool, swa_pool = _build_unified_host_pair(
            _build_unified_swa_pool(page_size)
        )
        self.addCleanup(full_pool.destroy)
        self.addCleanup(swa_pool.destroy)

        full_indices = full_pool.alloc(full_pool.available_size())
        self.assertIsNotNone(full_indices)
        self.assertIsNotNone(swa_pool.alloc(swa_pool.available_size()))
        self.assertIsNone(swa_pool.alloc(page_size))

        full_pool.free(full_indices[page_size:])
        self.assertIsNotNone(swa_pool.alloc(page_size))

    def test_envelope_copy_dispatch_per_platform(self):
        """Only CUDA kernel copies of multi-token pages use token-row indices."""
        for page_size in (1, 4):
            full_host, swa_host = _build_unified_host_pair(
                _build_unified_swa_pool(page_size, total_bytes=4096 * page_size)
            )
            self.addCleanup(full_host.destroy)
            self.addCleanup(swa_host.destroy)
            for host in (full_host, swa_host):
                with self.subTest(page_size=page_size, pool=host.pool_label):
                    self._check_envelope_copy_dispatch(host)

    def test_token_row_copy_ignores_nonpositive_block_quota(self):
        """A zero or negative SGLANG_HICACHE_BLOCK_QUOTA falls back to the default
        row-copy quota; the copy launcher divides by the quota."""
        page_size = 4
        full_host, swa_host = _build_unified_host_pair(
            _build_unified_swa_pool(page_size, total_bytes=4096 * page_size)
        )
        self.addCleanup(full_host.destroy)
        self.addCleanup(swa_host.destroy)
        pages = torch.zeros(2, full_host.item_bytes, dtype=torch.uint8)
        rows = torch.arange(2 * page_size)
        quotas = []
        with patch.object(
            unified_host,
            "transfer_kv_per_layer_mla",
            lambda **kwargs: quotas.append(kwargs["block_quota"]),
            create=True,
        ):
            for override in (0, -1, 8):
                with envs.SGLANG_HICACHE_BLOCK_QUOTA.override(override):
                    full_host._transfer_token_rows(
                        src=pages, dst=pages.clone(), src_indices=rows, dst_indices=rows
                    )
        self.assertEqual(quotas, [2, 2, 8])

    def test_token_row_copies_need_packed_token_entries(self):
        """Hybrid-SWA MHA envelopes, with or without fused draft, copy token rows."""
        geometry = MHAGeometry(
            head_num=2, head_dim=4, v_head_dim=4, kv_cache_dtype=torch.float16
        )
        placement = FusedDraftPlacement.from_counts(
            counts={"full": [1]}, geometries={"full": geometry}
        )
        for fused_draft in (None, placement):
            with self.subTest(fused_draft=fused_draft is not None):
                bundle = _build_unified_swa_pool(
                    64, fused_draft=fused_draft, total_bytes=4096 * 64
                )
                router = bundle.token_to_kv_pool.layer_router
                for name in ("full", "swa"):
                    info = router.view(name)._page_envelope_info()
                    self.assertTrue(info.token_rows)
                if fused_draft is not None:
                    self.assertTrue(bundle.storage.host_layout("full").token_rows)
                for host in _build_unified_host_pair(bundle):
                    self.addCleanup(host.destroy)
                    with (
                        patch.object(unified_host, "_is_cuda", True),
                        patch.object(
                            host,
                            "_device_page_buffer",
                            SimpleNamespace(device=torch.device("cuda")),
                        ),
                    ):
                        self.assertTrue(host._copies_token_rows("kernel"))

    def _check_envelope_copy_dispatch(self, host):
        page_size = host.page_size
        src_pages, dst_pages = torch.tensor([5, 2, 7]), torch.tensor([0, 6, 3])

        def tokens(pages):
            return (pages[:, None] * page_size + torch.arange(page_size)).reshape(-1)

        for cuda, device, backend in (
            (True, "cuda", "kernel"),
            (True, "cuda", "direct"),
            (True, "cpu", "kernel"),
            (False, "cuda", "kernel"),
        ):
            with (
                patch.object(unified_host, "_is_cuda", cuda),
                patch.object(
                    host,
                    "_device_page_buffer",
                    SimpleNamespace(device=torch.device(device)),
                ),
            ):
                self.assertEqual(
                    host._copies_token_rows(backend),
                    cuda and device == "cuda" and backend == "kernel" and page_size > 1,
                )
        with (
            patch.object(unified_host, "_is_cuda", True),
            patch.object(
                host,
                "_device_page_buffer",
                SimpleNamespace(device=torch.device("cuda")),
            ),
            patch.object(host, "_token_rows", False),
        ):
            self.assertFalse(host._copies_token_rows("kernel"))

        host_tokens, device_tokens = tokens(dst_pages), tokens(src_pages)
        for rows in (True, False):
            with (
                patch.object(host, "_copies_token_rows", return_value=rows),
                patch.object(host, "_transfer_token_rows") as row_copy,
                patch.object(host, "_transfer_pages") as page_copy,
            ):
                host.backup_from_device_all_layer_physical(
                    None, host_tokens, device_tokens, "kernel"
                )
                host.load_to_device_per_layer_physical(
                    None, host_tokens, device_tokens, 0, "kernel"
                )
            if rows:
                self.assertEqual(page_copy.call_count, 0)
                backup, load = row_copy.call_args_list
                self.assertIs(backup.kwargs["src_indices"], device_tokens)
                self.assertIs(load.kwargs["src_indices"], host_tokens)
            else:
                self.assertEqual(row_copy.call_count, 0)
                backup, load = page_copy.call_args_list
                self.assertTrue(torch.equal(backup.args[2], src_pages))
                self.assertTrue(torch.equal(load.args[3], src_pages))

        src = torch.randint(0, 256, (8, host.item_bytes), dtype=torch.uint8)
        calls = []

        def kernel_copy(**kwargs):
            calls.append(("mla", kwargs))
            item = kwargs["item_size"]
            dst_rows = kwargs["dst"].view(-1, item)
            dst_rows[kwargs["dst_indices"]] = kwargs["src"].view(-1, item)[
                kwargs["src_indices"]
            ]

        def direct_copy(**kwargs):
            calls.append(("direct", kwargs))

        for copy in ("rows", "rocm", "direct"):
            dst = torch.zeros_like(src)
            calls.clear()
            with (
                patch.object(unified_host, "_is_cuda", copy == "rows"),
                patch.object(unified_host, "_is_hip", copy != "rows"),
                patch.object(
                    unified_host, "transfer_kv_per_layer_mla", kernel_copy, create=True
                ),
                patch.object(
                    unified_host, "transfer_kv_direct", direct_copy, create=True
                ),
                patch.object(
                    host,
                    "_device_page_buffer",
                    SimpleNamespace(device=torch.device("meta")),
                ),
            ):
                if copy == "rows":
                    host._transfer_token_rows(
                        src=src,
                        dst=dst,
                        src_indices=tokens(src_pages),
                        dst_indices=tokens(dst_pages),
                    )
                else:
                    backend = "kernel" if copy == "rocm" else "direct"
                    host._transfer_pages(src, dst, src_pages, dst_pages, backend)
            ((kind, kwargs),) = calls
            if copy == "direct":
                self.assertEqual(kind, "direct")
                self.assertEqual(kwargs["page_size"], 1)
                self.assertIs(kwargs["src_indices"], src_pages)
                continue
            self.assertEqual(kind, "mla")
            self.assertTrue(torch.equal(dst[dst_pages], src[src_pages]))
            untouched = torch.ones(len(dst), dtype=torch.bool)
            untouched[dst_pages] = False
            self.assertFalse(dst[untouched].any())
            if copy == "rows":
                self.assertEqual(kwargs["item_size"], host.size_per_token)
                self.assertTrue(torch.equal(kwargs["src_indices"], tokens(src_pages)))
                self.assertIn("block_quota", kwargs)
            else:
                self.assertEqual(
                    set(kwargs),
                    {"src", "dst", "src_indices", "dst_indices", "item_size"},
                )
                self.assertIs(kwargs["src_indices"], src_pages)
                self.assertEqual(kwargs["item_size"], host.item_bytes)

    def test_compaction_keeps_every_live_page_and_packs_the_side(self):
        for page_size in (1, 4, 64):
            for seed in range(4):
                with self.subTest(page_size=page_size, seed=seed):
                    self._check_random_compaction(page_size, random.Random(seed))

    def _check_random_compaction(self, page_size, rng):
        hosts = dict(
            zip(
                ("full", "swa"),
                _build_unified_host_pair(
                    _build_unified_swa_pool(page_size, total_bytes=4096 * page_size)
                ),
            )
        )
        for host in hosts.values():
            self.addCleanup(host.destroy)
        backing = hosts["full"].shared_allocation_domain
        compact_side = backing._compact_side
        compacted_with_holes = {
            side.grow_direction: 0 for side in backing.sides.values()
        }
        moves_per_page = {}

        def checked_compact(side):
            before = dict(side.logical_to_physical)
            if side.free_physical_pages:
                compacted_with_holes[side.grow_direction] += 1
            compact_side(side)
            for logical, page in side.logical_to_physical.items():
                if page != before[logical]:
                    key = (side.grow_direction, logical)
                    moves_per_page[key] = moves_per_page.get(key, 0) + 1
            live = sorted(side.physical_to_logical)
            start = 0 if side.grow_direction == "up" else side.page_num - len(live)
            self.assertEqual(live, list(range(start, start + len(live))))
            self.assertEqual(
                {page: logical for logical, page in side.logical_to_physical.items()},
                side.physical_to_logical,
            )

        def page_bytes(name, logical):
            side = backing.sides[name]
            page = side.logical_to_physical[logical]
            return backing.raw[page * side.page_bytes : (page + 1) * side.page_bytes]

        held = {name: [] for name in hosts}
        expected = {}
        with patch.object(backing, "_compact_side", side_effect=checked_compact):
            for _ in range(400):
                name = rng.choice(tuple(hosts))
                host = hosts[name]
                if rng.random() < 0.7:
                    indices = host.alloc(host.page_size * rng.randint(1, 3))
                    if indices is not None:
                        held[name].append(indices)
                        for logical in {int(i) // host.page_size for i in indices}:
                            data = torch.randint(
                                0,
                                256,
                                (backing.sides[name].page_bytes,),
                                dtype=torch.uint8,
                            )
                            page_bytes(name, logical).copy_(data)
                            expected[(name, logical)] = data
                elif held[name]:
                    indices = held[name].pop(rng.randrange(len(held[name])))
                    host.free(indices)
                    for logical in {int(i) // host.page_size for i in indices}:
                        del expected[(name, logical)]
                for (kept, logical), data in expected.items():
                    self.assertTrue(torch.equal(page_bytes(kept, logical), data))
        self.assertTrue(all(compacted_with_holes.values()), compacted_with_holes)
        self.assertGreater(max(moves_per_page.values(), default=0), 1)


class TestUnifiedPageEnvelopeSelection(CustomTestCase):
    """Raw-page backends retain the complete page-envelope host arena."""

    def test_raw_page_backends_select_the_envelope(self):
        storage = _build_unified_swa_pool().token_to_kv_pool_allocator.storage
        for backend, expected in (
            (None, "pair"),
            ("mori", "pair"),
            ("file", "pair"),
            ("mooncake", "kv host"),
            ("dynamic", "kv host"),
        ):
            with (
                self.subTest(backend=backend),
                patch(_ASSEMBLER + "get_memory", return_value=_unified_memory(backend)),
                patch(
                    _ASSEMBLER + "get_parallel",
                    return_value=SimpleNamespace(dcp_enabled=False),
                ),
                patch(_ASSEMBLER + "_get_allocator_type", return_value="default"),
                patch.object(
                    MHAHostLayout,
                    "build",
                    side_effect=NotImplementedError("kv host"),
                ),
                patch.object(
                    UnifiedPageEnvelopeHostPool,
                    "build_hybrid_swa_pool_pair",
                    side_effect=NotImplementedError("pair"),
                ),
            ):
                with self.assertRaises(NotImplementedError) as raised:
                    build_unified_host_stack(
                        storage=storage,
                        params=_unified_params(storage),
                        cache=None,
                        load_cache_event=None,
                        storage_backend=backend,
                    )
                self.assertEqual(str(raised.exception), expected)


def _unified_memory(backend):
    return SimpleNamespace(
        hicache_storage_backend=backend,
        hicache_size=0,
        hicache_ratio=1.0,
        hicache_io_backend="kernel",
        hicache_mem_layout="layer_first",
        hicache_host_memory_mode="auto",
        hicache_mamba_dtype="auto",
    )


def _unified_params(storage, drafts=()):
    return SimpleNamespace(
        page_size=4, mtp_draft_device_pools=drafts, mtp_draft_mamba_pools=()
    )


class TestMtpMhaPhysicalConstruction(CustomTestCase):
    def test_full_token_draft_swa_preserves_capacity_and_physical_rows(self):
        """MTP sidecars keep their capacity override and both draft allocations."""
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
        from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost

        original_init = MHATokenToKVPoolHost.__init__
        allocated = []

        def unpinned(host, *args, **kwargs):
            kwargs["pin_memory"] = False
            original_init(host, *args, **kwargs)
            allocated.append(host)

        def pool(size, layers, start, heads):
            return MHATokenToKVPool(
                size=size,
                page_size=4,
                dtype=torch.float16,
                head_num=heads,
                head_dim=8,
                layer_num=layers,
                device="cpu",
                enable_memory_saver=False,
                start_layer=start,
                end_layer=start + layers,
            )

        for layout in ("layer_first", "page_first"):
            with self.subTest(layout=layout):
                full = pool(32, 2, 20, 2)
                swa = pool(16, 1, 20, 1)
                first, second = pool(16, 1, 23, 1), pool(16, 1, 24, 1)
                first.host_capacity_tokens = 32
                try:
                    with (
                        patch.object(MHATokenToKVPoolHost, "__init__", unpinned),
                        patch.object(
                            hybrid_pool_assembler,
                            "get_memory",
                            return_value=SimpleNamespace(
                                hicache_ratio=1.0,
                                hicache_size=0,
                                hicache_io_backend="kernel",
                                hicache_mem_layout=layout,
                            ),
                        ),
                        patch.object(
                            hybrid_pool_assembler,
                            "get_parallel",
                            return_value=SimpleNamespace(dcp_enabled=False),
                        ),
                        patch.object(
                            hybrid_pool_assembler,
                            "_get_allocator_type",
                            return_value="default",
                        ),
                    ):
                        group = build_hybrid_swa_group(
                            page_size=4,
                            full_kv_pool=full,
                            swa_kv_pool=swa,
                            full_layer_mapping={0: 0, 2: 1},
                            swa_layer_mapping={1: 0},
                            mtp_swa_full_device_pools=(first, second),
                            transfer_layer_id_max=3,
                        )
                    host = group.get_pool(PoolName.DRAFT_SWA)
                    self.assertEqual(group.get_pool(PoolName.KV).size, 36)
                    self.assertEqual(host.device_capacity_tokens, 32)
                    self.assertEqual(host.size, 76)
                    self.assertEqual((host.start_layer, host.end_layer), (23, 24))
                    self.assertEqual((host.target_layer_num, host.layer_num), (1, 2))
                    self.assertIs(host.device_k_buffers[0], first.k_buffer[0])
                    self.assertIs(host.device_k_buffers[1], second.k_buffer[0])
                    self.assertIs(host.device_v_buffers[0], first.v_buffer[0])
                    self.assertIs(host.device_v_buffers[1], second.v_buffer[0])
                    self.assertEqual(
                        [
                            group.get_entry(PoolName.DRAFT_SWA).layer_mapper(i)
                            for i in (0, 3)
                        ],
                        [0, 1],
                    )
                    self.assertEqual(
                        group.get_entry(PoolName.DRAFT_SWA).packed_draft_device_pools,
                        (second,),
                    )
                finally:
                    for host in allocated:
                        host.destroy()
                    allocated.clear()


class TestHostLoadEvictsTheTargetWindowOnly(CustomTestCase):
    """A host load of the target window evicts only the target's shortfall:
    its demand names the target alone, so a fused draft's own window, which a
    target load never writes, keeps its entries."""

    def test_a_short_target_beside_a_draft_window(self):
        evicted = []
        allocator = SimpleNamespace(
            storage=SimpleNamespace(
                plan=SimpleNamespace(
                    primary_window=lambda: SimpleNamespace(name="window_4096")
                )
            ),
            target_window_pool=lambda: "window_4096",
            swa_available_size=lambda: 10,
            window_pool_names=lambda: ("window_4096", "window_128"),
        )
        cache = SimpleNamespace(
            token_to_kv_pool_allocator=allocator,
            evict_for_alloc=lambda params: evicted.append(params),
        )
        hybrid_pool_assembler._evict_swa_for_device_alloc(cache, 16)
        # The cache measures the shortfall on the target's own room.
        self.assertEqual(len(evicted), 1)
        self.assertEqual(evicted[0].window_tokens, {"window_4096": 16})


class _NativeHostPool:
    def __init__(self):
        self.layout = "page_first"
        self.page_size = 64
        self.page_num = 8
        self.device = torch.device("cpu")
        self.size = self.page_num * self.page_size
        self.logical_size = self.size
        self.pin_memory = False
        self.size_per_token = 576
        self.can_use_write_back_jit = False
        self.storage_format_tag = "hnd"
        self.storage_rank_sharded = True
        self.dcp_size = 1
        self.dcp_rank = 0
        self.lock = threading.RLock()
        self.freed = []
        self.destroyed = False

    def alloc(self, need_size, **_kwargs):
        return torch.arange(need_size)

    def free(self, indices):
        self.freed.append(indices)
        return len(indices)

    def available_size(self):
        return self.size

    def clear(self):
        pass

    def destroy(self):
        self.destroyed = True

    def get_size_per_token(self):
        return self.size_per_token

    def init_kv_buffer(self):
        return None

    def get_data_page(self, index, flat=True):
        return torch.empty(0)

    def get_dummy_flat_data_page(self):
        return torch.empty(0)

    def set_from_flat_data_page(self, index, data_page):
        pass

    def backup_from_device_all_layer(self, *args, **kwargs):
        pass

    def load_to_device_per_layer(self, *args, **kwargs):
        pass


class _DelegatingHostPoolWrapper(HostKVCache):
    def __init__(self, native_pool):
        self.host_pool = native_pool

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "host_pool"), name)

    @property
    def logical_size(self) -> int:
        return self.host_pool.logical_size

    @property
    def storage_format_tag(self):
        return self.host_pool.storage_format_tag

    @property
    def storage_rank_sharded(self) -> bool:
        return self.host_pool.storage_rank_sharded

    @property
    def dcp_size(self) -> int:
        return self.host_pool.dcp_size

    @property
    def dcp_rank(self) -> int:
        return self.host_pool.dcp_rank

    def alloc(self, need_size: int):
        return self.host_pool.alloc(need_size)

    def free(self, indices: torch.Tensor) -> int:
        return self.host_pool.free(indices)

    def available_size(self):
        return self.host_pool.available_size()

    def clear(self):
        self.host_pool.clear()

    def destroy(self):
        self.host_pool.destroy()

    def get_size_per_token(self):
        return self.host_pool.get_size_per_token()

    def init_kv_buffer(self):
        return self.host_pool.init_kv_buffer()

    def load_to_device_per_layer(
        self,
        device_pool,
        host_indices,
        device_indices,
        layer_id,
        io_backend,
        *,
        is_draft: bool = False,
    ) -> None:
        self.host_pool.load_to_device_per_layer(
            device_pool,
            host_indices,
            device_indices,
            layer_id,
            io_backend,
            is_draft=is_draft,
        )

    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ) -> None:
        self.host_pool.backup_from_device_all_layer(
            device_pool, host_indices, device_indices, io_backend
        )

    def get_data_page(self, index, flat: bool = True) -> torch.Tensor:
        return self.host_pool.get_data_page(index, flat=flat)

    def get_dummy_flat_data_page(self) -> torch.Tensor:
        return self.host_pool.get_dummy_flat_data_page()

    def set_from_flat_data_page(self, index: int, data_page: torch.Tensor) -> None:
        self.host_pool.set_from_flat_data_page(index, data_page)


class _WrapperDevicePool(KVCache):
    def __init__(self):
        self.kv_cache_dim = 576
        self.start_layer = 0
        self.end_layer = 0
        self.size = 8
        self.host_capacity_tokens = None
        self.layer_shard_enabled = False
        self.hicache_write_back_staging = False
        self._buffer_info = MLABufferInfo(
            buffers=(),
            data_ptrs=None,
            layer_indices=(0,),
            device_layer_num=1,
            page_size=64,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            kv_cache_dim=576,
            dtype=torch.bfloat16,
            device=torch.device("cpu"),
        )

    def get_device_pool_infos(self):
        return (SimpleNamespace(buffer_info=self._buffer_info),)

    def get_key_buffer(self, layer_id: int) -> torch.Tensor:
        return torch.empty(0)

    def get_value_buffer(self, layer_id: int) -> torch.Tensor:
        return torch.empty(0)

    def get_kv_buffer(self, layer_id: int):
        return torch.empty(0), torch.empty(0)

    def set_kv_buffer(self, layer, loc, cache_k, cache_v, *args, **kwargs):
        pass


class TestHostPoolWrapperHook(CustomTestCase):
    def _build(self, device_pool):
        native = _NativeHostPool()
        memory = SimpleNamespace(
            hicache_ratio=2,
            hicache_size=0,
            hicache_mem_layout="page_first",
            hicache_io_backend="kernel",
        )
        with (
            patch.object(
                hybrid_pool_assembler, "MLATokenToKVPoolHost", return_value=native
            ),
            patch.object(
                hybrid_pool_assembler,
                "get_parallel",
                return_value=SimpleNamespace(
                    dcp_enabled=False, attn_dcp_size=1, attn_dcp_rank=0
                ),
            ),
            patch.object(hybrid_pool_assembler, "get_memory", return_value=memory),
            patch.object(
                hybrid_pool_assembler, "_get_allocator_type", return_value="default"
            ),
            patch.object(
                hybrid_pool_assembler,
                "resolve_kv_host_geometry",
                return_value=SimpleNamespace(
                    page_unified_layout=None, target_layer_num=1
                ),
            ),
        ):
            return (
                hybrid_pool_assembler.build_kv_host_pool(
                    kv_pool=device_pool, page_size=64
                ),
                native,
            )

    def test_pool_without_the_hook_gets_the_native_pool(self):
        built, native = self._build(_WrapperDevicePool())
        self.assertIs(built, native)

    def test_returned_wrapper_replaces_the_native_pool(self):
        class _WrappingPool(_WrapperDevicePool):
            def get_host_pool_wrapper(self, native_pool):
                return _DelegatingHostPoolWrapper(native_pool)

        built, native = self._build(_WrappingPool())
        self.assertIsInstance(built, HostKVCache)
        self.assertIs(built.host_pool, native)
        self.assertEqual(built.layout, native.layout)
        self.assertEqual(built.size, native.size)
        self.assertEqual(built.logical_size, native.logical_size)
        self.assertEqual(built.storage_format_tag, "hnd")
        self.assertTrue(built.storage_rank_sharded)
        built.free(torch.arange(64))
        self.assertEqual(len(native.freed), 1)

    def test_none_keeps_the_native_pool(self):
        class _OptOutPool(_WrapperDevicePool):
            def get_host_pool_wrapper(self, native_pool):
                return None

        built, native = self._build(_OptOutPool())
        self.assertIs(built, native)

    def test_a_wrapper_that_does_not_answer_the_contract_is_rejected(self):
        class _BrokenPool(_WrapperDevicePool):
            def get_host_pool_wrapper(self, native_pool):
                self.native_pool = native_pool
                return object()

        pool = _BrokenPool()
        with self.assertRaisesRegex(TypeError, "expected HostKVCache"):
            self._build(pool)
        self.assertTrue(pool.native_pool.destroyed)

    def test_a_wrapper_that_changes_the_page_geometry_is_rejected(self):
        class _ChangedGeometryWrapper(_DelegatingHostPoolWrapper):
            @property
            def page_num(self):
                return self.host_pool.page_num + 1

        class _ChangedGeometryPool(_WrapperDevicePool):
            def get_host_pool_wrapper(self, native_pool):
                self.native_pool = native_pool
                return _ChangedGeometryWrapper(native_pool)

        pool = _ChangedGeometryPool()
        with self.assertRaisesRegex(ValueError, "page_num"):
            self._build(pool)
        self.assertTrue(pool.native_pool.destroyed)

    def test_a_non_kvcache_pool_ignores_a_same_named_hook(self):
        class _LookalikePool:
            def __init__(self):
                pool = _WrapperDevicePool()
                self.__dict__.update(pool.__dict__)
                self._pool = pool

            def get_device_pool_infos(self):
                return self._pool.get_device_pool_infos()

            def get_host_pool_wrapper(self, native_pool):
                return _DelegatingHostPoolWrapper(native_pool)

        built, native = self._build(_LookalikePool())
        self.assertIs(built, native)

    def test_page_interleave_pool_composes_the_sharded_facade(self):
        placement = PageInterleavePlacement(
            PageShardSpec(
                shard_rank=0,
                shard_size=2,
                page_size=64,
                max_prefix_tokens=256,
                chunk_tokens=64,
            )
        )

        class _PageInterleavePool(PageInterleaveKVPoolMixin, _WrapperDevicePool):
            def __init__(self):
                super().__init__()
                self.placement = placement

        built, native = self._build(_PageInterleavePool())
        self.assertIsInstance(built, PageInterleaveHostPool)
        self.assertIs(built.host_pool, native)
        self.assertIs(built.placement, placement)


if __name__ == "__main__":
    unittest.main()
