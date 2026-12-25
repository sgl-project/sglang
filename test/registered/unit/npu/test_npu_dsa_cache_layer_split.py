"""Unit tests for the layer-sharded NPU MLA KV cache pool."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.hardware_backend.npu import dsa_cache_layer_split as split_mod
from sglang.srt.hardware_backend.npu import layer_split_mixin as mixin_mod
from sglang.srt.hardware_backend.npu import memory_pool_npu as pool_mod
from sglang.srt.hardware_backend.npu.dsa_cache_layer_split import (
    KIND_INDEX,
    KIND_KV,
    LayerSplitNPUMLATokenToKVPool,
)
from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMLATokenToKVPool
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.device_pool_info import MLASplitBuffers
from sglang.srt.mem_cache.kv_cache_dtype import QUANT_MODE_TOKEN_INT8
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")

OWNED_ROWS = 4  # layer_num 8, shard_size 2 -> 4 owned layers per rank
ROWS = 8  # pool rows (token slots) in the remote scratches


def _cp_group():
    return SimpleNamespace(ranks=[10, 11], device_group=object())


def _make_pool(**overrides):
    pool = object.__new__(LayerSplitNPUMLATokenToKVPool)
    pool.start_layer = 0
    pool.layer_num = 8
    pool.layer_shard_rank = 0
    pool.layer_shard_size = 2
    pool.layer_shard_enabled = True
    pool.layer_transfer_counter = None
    pool.dtype = torch.bfloat16
    pool.store_dtype = torch.bfloat16
    pool.kv_lora_rank = 4
    pool.qk_rope_head_dim = 2
    pool.kv_cache_dim = 4
    pool.kr_cache_dim = 2
    pool.index_head_dim = 4
    pool.use_combined_kv_buffer = False
    pool.use_fia_nz = False
    # ``dsa_kv_cache_store_fp8`` is a read-only property backed by the C8 flag.
    pool.dsa_kv_cache_store_c8 = False
    pool._requested_indexer_quant_mode = None
    pool.is_draft_worker = False
    pool.cpu_offloading_chunk_size = 2
    pool.dcp_size = 1
    pool.enable_sparsity_driven_kv_offload = False
    # Base-pool attributes the split pool now relies on: ``_create_buffers``
    # delegates to the base allocator and the read paths go through the base
    # KPool/dtype helpers. The real ``__init__`` sets them; this skeleton
    # bypasses it, so mirror the base defaults (see NPUMLATokenToKVPool).
    pool.index_kpool = 1
    pool.kpool_use_compress = False
    pool.rope_dtype = pool.store_dtype
    pool.indexer_kv_store_int8 = False
    pool.indexer_quant = False
    pool.index_k_store_dtype = pool.store_dtype
    pool.index_k_scale_dtype = None
    pool.layer_shard_start = 0
    pool.k_buffer = torch.zeros(OWNED_ROWS, ROWS, 1, pool.kv_cache_dim)
    pool.v_buffer = torch.zeros(OWNED_ROWS, ROWS, 1, pool.kr_cache_dim)
    pool.index_k_buffer = torch.zeros(OWNED_ROWS, ROWS, 1, pool.index_head_dim)
    setattr(pool, "index_k_scale_buffer", None)
    pool.indexer_layer_ids = (0, 1, 2, 3, 4, 5, 6, 7)
    pool.indexer_layer_id_to_slot = {i: i for i in range(8)}
    pool.remote_k_buffer = torch.zeros(ROWS, 1, pool.kv_cache_dim)
    pool.remote_v_buffer = torch.zeros(ROWS, 1, pool.kr_cache_dim)
    pool.remote_index_k_buffer = torch.zeros(ROWS, 1, pool.index_head_dim)
    pool.remote_index_k_scale_buffer = None
    pool._kv_capacity_tokens = ROWS
    pool._kv_used_bound = 0
    pool._idx_used_bound = 0
    kv_state_keys = {
        "remote_kv_layer_id": "remote_layer_id",
        "pending_remote_kv_broadcast": "pending_remote_broadcast",
        "pending_kv_works": "works",
        "pending_remote_kv_layer_id": "pending_remote_layer_id",
    }
    idx_state_keys = {
        "remote_index_layer_id": "remote_layer_id",
        "pending_remote_index_broadcast": "pending_remote_broadcast",
        "pending_index_works": "works",
        "pending_remote_index_layer_id": "pending_remote_layer_id",
    }
    kv_ov, idx_ov = {}, {}
    for key, value in overrides.items():
        if key in kv_state_keys:
            kv_ov[kv_state_keys[key]] = value
        elif key in idx_state_keys:
            idx_ov[idx_state_keys[key]] = value
        else:
            setattr(pool, key, value)
    # The base __init__ derives this from indexer_layer_ids.
    pool.num_indexer_layers = len(pool.indexer_layer_ids)
    pool._ls_states = {}
    pool._register_split_kind(KIND_KV, torch.empty(1, dtype=torch.uint8))
    pool._register_split_kind(KIND_INDEX, pool.remote_index_k_buffer)
    for k, v in kv_ov.items():
        setattr(pool._split_state(KIND_KV), k, v)
    for k, v in idx_ov.items():
        setattr(pool._split_state(KIND_INDEX), k, v)
    return pool


def _parallel():
    return SimpleNamespace(attn_cp_group=_cp_group())


class TestInitAndBuffers(CustomTestCase):
    def test_init_requires_sharding(self):
        pool = object.__new__(LayerSplitNPUMLATokenToKVPool)
        with self.assertRaises(AssertionError):
            pool.__init__(layer_shard_rank=0, layer_shard_size=1)

    def _buffer_pool(self, **overrides):
        if overrides.get("dsa_kv_cache_store_c8"):
            # ``_create_buffers`` delegates to the base allocator, which creates
            # the fp32 index-scale rows for a quantized indexer.
            overrides.setdefault("indexer_quant", True)
            overrides.setdefault("index_k_scale_dtype", torch.float32)
        pool = _make_pool(
            size=8,
            page_size=2,
            kv_page_padding=1,
            index_size=8,
            index_page_size=2,
            index_page_padding=1,
            device="cpu",
            indexer_layer_ids=(0, 1, 4, 5),
            memory_saver_adapter=SimpleNamespace(region=lambda _: nullcontext()),
            **overrides,
        )
        pool._ls_states = {}
        return pool

    def test_create_buffers_rejects_sparsity_offload(self):
        pool = self._buffer_pool(enable_sparsity_driven_kv_offload=True)
        with self.assertRaises(ValueError):
            pool._create_buffers()

    def test_create_buffers_rejects_quantized_indexer(self):
        pool = self._buffer_pool(dsa_kv_cache_store_c8=True)
        with self.assertRaisesRegex(ValueError, "quantized indexer"):
            pool._create_buffers()
        pool = self._buffer_pool(_requested_indexer_quant_mode=QUANT_MODE_TOKEN_INT8)
        with self.assertRaisesRegex(ValueError, "quantized indexer"):
            pool._create_buffers()

    def test_create_buffers_shards_layers(self):
        pool = self._buffer_pool()
        pool._create_buffers()
        # Only owned layers materialize (4 of 8).
        self.assertEqual(pool.k_buffer.shape[0], OWNED_ROWS)
        self.assertEqual(pool.k_buffer.shape[1], 5)
        self.assertEqual(pool.v_buffer.shape[-1], pool.kr_cache_dim)
        # Indexer bookkeeping is rebuilt over owned layers.
        self.assertEqual(pool.indexer_layer_ids, (0, 1))
        self.assertEqual(pool.num_indexer_layers, 2)
        self.assertEqual(pool.indexer_layer_id_to_slot, {0: 0, 1: 1})
        self.assertIsNotNone(pool.index_k_buffer)
        self.assertEqual(pool.index_k_buffer.shape, (2, 5, 2, 1, 4))
        # Remote scratch is full-size and split from one byte allocation.
        self.assertEqual(pool.remote_k_buffer.shape, (5, 2, 1, pool.kv_cache_dim))
        self.assertEqual(pool.remote_v_buffer.shape, (5, 2, 1, pool.kr_cache_dim))
        self.assertIs(
            pool.remote_k_buffer.untyped_storage(),
            pool._split_scratch(KIND_KV).untyped_storage(),
        )
        self.assertEqual(pool._kv_capacity_tokens, 10)
        self.assertIsNotNone(pool.remote_index_k_buffer)
        self.assertEqual(pool.remote_index_k_buffer.shape, (5, 2, 1, 4))
        self.assertIsNone(pool.remote_index_k_scale_buffer)
        kv_state = pool._split_state(KIND_KV)
        self.assertFalse(kv_state.pending_remote_broadcast)
        self.assertEqual(kv_state.works, [])


class TestLayerSharding(CustomTestCase):
    def test_owned_range_and_offsets(self):
        pool = _make_pool()
        self.assertEqual(pool._owned_local_layer_range(), (0, 4))
        self.assertTrue(pool._is_local_layer_owned(3))
        self.assertFalse(pool._is_local_layer_owned(4))
        self.assertTrue(pool._is_layer_owned(3))
        self.assertFalse(pool._is_layer_owned(4))
        self.assertEqual(pool._kv_local_offset(2), 2)
        self.assertEqual(pool._get_layer_owner_rank(2), 0)
        self.assertEqual(pool._get_layer_owner_rank(5), 1)

    def test_second_rank_owns_tail(self):
        pool = _make_pool(layer_shard_rank=1)
        self.assertEqual(pool._owned_local_layer_range(), (4, 8))
        self.assertTrue(pool._is_local_layer_owned(4))
        self.assertEqual(pool._kv_local_offset(5), 1)

    def test_log_shard_plan(self):
        pool = _make_pool()
        with patch.object(mixin_mod.logger, "info") as info:
            pool._log_layer_shard_plan()
        message = info.call_args.args[0]
        self.assertIn("partitions=r0:[0,4); r1:[4,8)", message)

    def test_kv_layer_ids_cover_owned_twice(self):
        # PD KV entries are k and v; owned indexer layers are separate state.
        pool = _make_pool(
            index_k_buffer=torch.zeros(2, ROWS, 1, 4),
            indexer_layer_ids=(0, 1),
        )
        self.assertEqual(pool.get_kv_layer_ids(), [0, 1, 2, 3, 0, 1, 2, 3])
        self.assertEqual(pool.get_state_layer_ids(), [0, 1])


class TestSliceAndViews(CustomTestCase):
    def test_kv_slice_tokens(self):
        pool = _make_pool()
        self.assertEqual(pool._kv_slice_tokens(None), ROWS)
        self.assertEqual(pool._kv_slice_tokens(0), ROWS)
        self.assertEqual(pool._kv_slice_tokens(3), 3)
        self.assertEqual(pool._kv_slice_tokens(ROWS + 5), ROWS)

    def test_maybe_view_dtype(self):
        pool = _make_pool()
        buf = torch.zeros(2, 4)
        self.assertIs(pool._maybe_view_dtype(buf), buf)
        pool.store_dtype = torch.int16
        self.assertEqual(pool._maybe_view_dtype(buf).dtype, torch.bfloat16)

    def test_remote_store_supported(self):
        pool = _make_pool()
        self.assertTrue(pool._remote_store_supported())
        pool.use_combined_kv_buffer = True
        self.assertFalse(pool._remote_store_supported())
        pool.use_combined_kv_buffer = False
        pool.use_fia_nz = True
        self.assertFalse(pool._remote_store_supported())

    def test_remote_index_store_supported(self):
        pool = _make_pool()
        self.assertTrue(pool._remote_index_store_supported())
        pool.remote_index_k_scale_buffer = torch.zeros(1)
        self.assertFalse(pool._remote_index_store_supported())


class TestBroadcasts(CustomTestCase):
    def _bcast(self):
        return SimpleNamespace(broadcast=MagicMock(return_value="work"))

    def test_owner_broadcasts_own_rows(self):
        pool = _make_pool()
        dist = self._bcast()
        with (
            patch.object(
                mixin_mod, "get_parallel", MagicMock(return_value=_parallel())
            ),
            patch.object(torch, "distributed", dist),
        ):
            works = pool._broadcast_kind(KIND_KV, 1, index=3)
        self.assertEqual(works, ["work", "work"])
        # Source is the owner's own buffer row.
        src = dist.broadcast.call_args_list[0].args[0]
        self.assertEqual(src.data_ptr(), pool.k_buffer[1][:3].data_ptr())
        self.assertEqual(dist.broadcast.call_args.kwargs["src"], 10)

    def test_non_owner_broadcasts_into_scratch(self):
        pool = _make_pool()
        dist = self._bcast()
        with (
            patch.object(
                mixin_mod, "get_parallel", MagicMock(return_value=_parallel())
            ),
            patch.object(torch, "distributed", dist),
        ):
            pool._broadcast_kind(KIND_KV, 5, index=None)
        src = dist.broadcast.call_args_list[0].args[0]
        self.assertEqual(src.data_ptr(), pool.remote_k_buffer.view(-1, 4).data_ptr())
        self.assertEqual(dist.broadcast.call_args.kwargs["src"], 11)

    def test_broadcast_index_owned_and_remote(self):
        pool = _make_pool()
        dist = self._bcast()
        with (
            patch.object(
                mixin_mod, "get_parallel", MagicMock(return_value=_parallel())
            ),
            patch.object(torch, "distributed", dist),
        ):
            pool._broadcast_kind(KIND_INDEX, 1, index=3)
            owner_src = dist.broadcast.call_args.args[0]
            pool._broadcast_kind(KIND_INDEX, 5, index=3)
            remote_src = dist.broadcast.call_args.args[0]
        self.assertIsNotNone(pool.index_head_dim)
        self.assertIsNotNone(pool.remote_index_k_buffer)
        self.assertEqual(owner_src.numel(), 3 * pool.index_head_dim)
        self.assertEqual(
            remote_src.data_ptr(), pool.remote_index_k_buffer.view(-1).data_ptr()
        )

    def test_broadcast_index_full_uses_capacity(self):
        pool = _make_pool()
        dist = self._bcast()
        with (
            patch.object(
                mixin_mod, "get_parallel", MagicMock(return_value=_parallel())
            ),
            patch.object(torch, "distributed", dist),
        ):
            pool._broadcast_kind(KIND_INDEX, 5, index=0)
        self.assertIsNotNone(pool.index_head_dim)
        self.assertEqual(
            dist.broadcast.call_args.args[0].numel(),
            ROWS * pool.index_head_dim,
        )


class TestPendingBroadcast(CustomTestCase):
    def test_finalize_kv_without_pending_is_noop(self):
        pool = _make_pool()
        pool._finalize_pending_kind(KIND_KV)
        self.assertFalse(pool._split_state(KIND_KV).pending_remote_broadcast)

    def test_finalize_kv_waits_and_sets_layer(self):
        work = SimpleNamespace(wait=MagicMock())
        pool = _make_pool(
            pending_remote_kv_broadcast=True,
            pending_kv_works=[work],
            pending_remote_kv_layer_id=3,
        )
        pool._finalize_pending_kind(KIND_KV)
        work.wait.assert_called_once()
        st = pool._split_state(KIND_KV)
        self.assertEqual(st.remote_layer_id, 3)
        self.assertIsNone(st.pending_remote_layer_id)
        self.assertFalse(st.pending_remote_broadcast)

    def test_finalize_kv_can_skip_wait_and_layer(self):
        work = SimpleNamespace(wait=MagicMock())
        pool = _make_pool(
            pending_remote_kv_broadcast=True,
            pending_kv_works=[work, None],
            pending_remote_kv_layer_id=3,
        )
        pool._finalize_pending_kind(
            KIND_KV, set_remote_layer_id=False, wait_works=False
        )
        work.wait.assert_not_called()
        self.assertIsNone(pool._split_state(KIND_KV).remote_layer_id)

    def test_finalize_index(self):
        work = SimpleNamespace(wait=MagicMock())
        pool = _make_pool(
            pending_remote_index_broadcast=True,
            pending_index_works=[work],
            pending_remote_index_layer_id=2,
        )
        pool._finalize_pending_kind(KIND_INDEX)
        work.wait.assert_called_once()
        self.assertEqual(pool._split_state(KIND_INDEX).remote_layer_id, 2)


class TestPrefetchAndEnsure(CustomTestCase):
    def test_prefetch_finalizes_other_pending_and_waits_counter(self):
        pool = _make_pool(
            pending_remote_kv_broadcast=True,
            pending_kv_works=[],
            pending_remote_kv_layer_id=2,
        )
        pool._broadcast_kind = MagicMock(return_value=["w"])
        counter = SimpleNamespace(wait_until=MagicMock())
        pool.prefetch_kv_buffer(5, counter, 7, used_bound=3)
        counter.wait_until.assert_called_once_with(7)
        pool._broadcast_kind.assert_called_once_with(KIND_KV, 5, 3)
        st = pool._split_state(KIND_KV)
        self.assertTrue(st.pending_remote_broadcast)
        self.assertEqual(st.pending_remote_layer_id, 5)

    def test_ensure_remote_layer_uses_pending(self):
        pool = _make_pool(
            pending_remote_kv_broadcast=True,
            pending_kv_works=[],
            pending_remote_kv_layer_id=3,
        )
        pool._broadcast_kind = MagicMock()
        pool._ensure_remote_kind(KIND_KV, 3)
        pool._broadcast_kind.assert_not_called()
        self.assertEqual(pool._split_state(KIND_KV).remote_layer_id, 3)

    def test_ensure_remote_layer_broadcasts_synchronously(self):
        pool = _make_pool()
        pool._broadcast_kind = MagicMock(return_value=[])
        pool._ensure_remote_kind(KIND_KV, 5)
        pool._broadcast_kind.assert_called_once_with(KIND_KV, 5, None, wait=True)
        self.assertEqual(pool._split_state(KIND_KV).remote_layer_id, 5)

    def test_ensure_remote_index_layer_owned_pairs_scales(self):
        pool = _make_pool()
        pool.remote_index_k_scale_buffer = torch.zeros(ROWS)
        pool.index_k_scale_buffer = torch.zeros(OWNED_ROWS, ROWS)
        pool._broadcast_kind = MagicMock(return_value=[])
        pool._ensure_remote_kind(KIND_INDEX, 2)
        pool._broadcast_kind.assert_called_once_with(KIND_INDEX, 2, None, wait=True)
        self.assertEqual(pool._split_state(KIND_INDEX).remote_layer_id, 2)


class TestReads(CustomTestCase):
    def test_owned_reads_delegate_to_base(self):
        pool = _make_pool()
        pool._ensure_remote_kind = MagicMock()
        with (
            patch.object(
                NPUMLATokenToKVPool, "get_kv_buffer", MagicMock(return_value="own")
            ),
            patch.object(
                NPUMLATokenToKVPool, "get_key_buffer", MagicMock(return_value="ownk")
            ),
            patch.object(
                NPUMLATokenToKVPool, "get_value_buffer", MagicMock(return_value="ownv")
            ),
            patch.object(pool, "_raise_if_native_kv_cache_disabled"),
        ):
            self.assertEqual(pool.get_kv_buffer(1), "own")
            self.assertEqual(pool.get_key_buffer(1), "ownk")
            self.assertEqual(pool.get_value_buffer(1), "ownv")

    def test_remote_reads_return_scratch(self):
        pool = _make_pool()
        pool._ensure_remote_kind = MagicMock()
        with patch.object(pool, "_raise_if_native_kv_cache_disabled"):
            k, v = pool.get_kv_buffer(5)
            self.assertEqual(k.data_ptr(), pool.remote_k_buffer.data_ptr())
            self.assertEqual(v.data_ptr(), pool.remote_v_buffer.data_ptr())
            self.assertEqual(
                pool.get_key_buffer(5).data_ptr(), pool.remote_k_buffer.data_ptr()
            )
            self.assertEqual(
                pool.get_value_buffer(5).data_ptr(), pool.remote_v_buffer.data_ptr()
            )


class TestWrites(CustomTestCase):
    def _owned_base(self):
        return patch.object(NPUMLATokenToKVPool, "set_kv_buffer", MagicMock())

    def test_cp_gathered_full_owned_registers_remote_layer(self):
        pool = _make_pool()
        with self._owned_base():
            pool.set_kv_buffer(
                _layer(1),
                torch.tensor([0]),
                "k",
                "v",
                cp_gathered_full=True,
            )
        self.assertEqual(pool._split_state(KIND_KV).remote_layer_id, 1)

    def test_chunk_write_falls_back_without_remote_copy(self):
        pool = _make_pool()
        with self._owned_base() as base:
            pool.set_kv_buffer(
                _layer(1),
                torch.tensor([0]),
                "k",
                "v",
                cp_gathered_chunk=True,
            )
        base.assert_called_once()
        self.assertIsNone(pool._split_state(KIND_KV).remote_layer_id)

    def test_write_invalidates_cached_remote_copy(self):
        pool = _make_pool(remote_kv_layer_id=5)
        pool.set_kv_buffer(_layer(5), torch.tensor([0]), "k", "v")
        self.assertIsNone(pool._split_state(KIND_KV).remote_layer_id)


def _layer(layer_id: int, scheme: Any = None) -> RadixAttention:
    """A RadixAttention carrying only the attributes the pool code reads.

    Built with ``object.__new__`` so the device-bound ``__init__`` never runs.
    """
    layer = object.__new__(RadixAttention)
    setattr(layer, "layer_id", layer_id)
    if scheme is not None:
        setattr(layer, "scheme", scheme)
    return layer


class TestStoreRemoteCopy(CustomTestCase):
    def test_skips_combined_and_fia_nz(self):
        pool = _make_pool(use_combined_kv_buffer=True)
        pool._store_remote_copy(_layer(5), torch.tensor([0]), "k", "v")
        self.assertIsNone(pool._split_state(KIND_KV).remote_layer_id)

    def test_scatters_latent_and_rope(self):
        pool = _make_pool()
        with patch.object(split_mod, "scatter_nd_update_", create=True) as scatter_mock:
            pool._store_remote_copy(
                _layer(5),
                torch.tensor([0]),
                torch.zeros(1, pool.kv_lora_rank),
                torch.zeros(1, pool.qk_rope_head_dim),
            )
        self.assertEqual(scatter_mock.call_count, 2)
        self.assertEqual(pool._split_state(KIND_KV).remote_layer_id, 5)


class TestIndexWrites(CustomTestCase):
    def _base(self):
        return (
            patch.object(NPUMLATokenToKVPool, "set_index_k_buffer", MagicMock()),
            patch.object(NPUMLATokenToKVPool, "set_index_k_scale_buffer", MagicMock()),
            patch.object(
                NPUMLATokenToKVPool, "get_index_k_buffer", MagicMock(return_value="own")
            ),
            patch.object(
                NPUMLATokenToKVPool,
                "get_index_k_scale_buffer",
                MagicMock(return_value="scale"),
            ),
        )

    def test_store_remote_index_copy_scatters(self):
        pool = _make_pool()
        pool.store_dtype = torch.int16
        self.assertIsNotNone(pool.index_head_dim)
        with patch.object(split_mod, "scatter_nd_update_", create=True) as scatter_mock:
            pool._store_remote_index_copy(
                5, torch.tensor([0]), torch.zeros(1, pool.index_head_dim)
            )
        scatter_mock.assert_called_once()
        self.assertEqual(pool._split_state(KIND_INDEX).remote_layer_id, 5)

    def test_scale_write_invalidates_and_delegates(self):
        pool = _make_pool(remote_index_layer_id=5)
        _, b2, _, _ = self._base()
        with b2 as base:
            pool.set_index_k_scale_buffer(1, torch.tensor([0]), "s")
            pool.set_index_k_scale_buffer(5, torch.tensor([0]), "s")
        base.assert_called_once()
        self.assertIsNone(pool._split_state(KIND_INDEX).remote_layer_id)

    def test_owned_index_reads_delegate(self):
        pool = _make_pool()
        pool._ensure_remote_kind = MagicMock()
        _, _, b3, b4 = self._base()
        with b3, b4:
            self.assertEqual(pool.get_index_k_buffer(1), "own")
            self.assertEqual(pool.get_index_k_scale_buffer(1), "scale")

    def test_unowned_index_reads_use_scratch(self):
        pool = _make_pool()
        pool.remote_index_k_scale_buffer = torch.zeros(ROWS)
        pool._ensure_remote_kind = MagicMock()
        self.assertIsNotNone(pool.remote_index_k_buffer)
        self.assertEqual(
            pool.get_index_k_buffer(5).data_ptr(),
            pool.remote_index_k_buffer.data_ptr(),
        )
        self.assertIs(
            pool.get_index_k_scale_buffer(5), pool.remote_index_k_scale_buffer
        )

    def test_index_read_requires_allocation(self):
        pool = _make_pool(index_k_buffer=None)
        with self.assertRaises(RuntimeError):
            pool.get_index_k_buffer(1)

    def test_invalidate_index_layer(self):
        pool = _make_pool(remote_index_layer_id=5)
        pool.invalidate_index_layer(4)
        self.assertEqual(pool._split_state(KIND_INDEX).remote_layer_id, 5)
        pool.invalidate_index_layer(5)
        self.assertIsNone(pool._split_state(KIND_INDEX).remote_layer_id)


class TestMoveAndMetadata(CustomTestCase):
    def _paged_pool(self, **overrides):
        kwargs = dict(
            size=8,
            page_size=2,
            kv_page_padding=1,
            index_size=8,
            index_page_size=2,
            index_page_padding=1,
            device="cpu",
            indexer_layer_ids=(0, 1, 4, 5),
            memory_saver_adapter=SimpleNamespace(region=lambda _: nullcontext()),
        )
        kwargs.update(overrides)
        pool = _make_pool(**kwargs)
        pool._ls_states = {}
        pool._create_buffers()
        return pool

    def test_move_kv_cache_empty_is_noop(self):
        pool = self._paged_pool()
        pool.move_kv_cache(torch.zeros(0, dtype=torch.long), torch.zeros(0))
        self.assertTrue(torch.all(pool.k_buffer == 0))

    def test_move_kv_cache_copies_paged_slots_without_clobbering_pages(self):
        # 5 pages x page_size 2 = 10 slots; slot 7 >= kv_pages (5) and slot 1 < 5.
        pool = self._paged_pool()
        flat_k = pool.k_buffer.flatten(1, 2)
        flat_v = pool.v_buffer.flatten(1, 2)
        self.assertIsNotNone(pool.index_k_buffer)
        flat_idx = pool.index_k_buffer.flatten(1, 2)

        flat_k[0, 0] = 1.0
        flat_v[0, 0] = 2.0
        flat_idx[0, 0] = 3.0
        flat_k[0, 6] = 11.0
        flat_v[0, 6] = 12.0
        flat_idx[0, 6] = 13.0
        # Sentinels on page 1 (slots 2, 3) and page 2 (slots 4, 5) must stay intact.
        flat_k[0, 2:6] = 99.0
        flat_v[0, 2:6] = 88.0
        flat_idx[0, 2:6] = 77.0

        pool.move_kv_cache(torch.tensor([7, 1]), torch.tensor([6, 0]))

        self.assertTrue(torch.all(flat_k[0, 7] == 11.0))
        self.assertTrue(torch.all(flat_v[0, 7] == 12.0))
        self.assertTrue(torch.all(flat_idx[0, 7] == 13.0))
        self.assertTrue(torch.all(flat_k[0, 1] == 1.0))
        self.assertTrue(torch.all(flat_v[0, 1] == 2.0))
        self.assertTrue(torch.all(flat_idx[0, 1] == 3.0))
        self.assertTrue(torch.all(flat_k[0, 2:6] == 99.0))
        self.assertTrue(torch.all(flat_v[0, 2:6] == 88.0))
        self.assertTrue(torch.all(flat_idx[0, 2:6] == 77.0))

    def test_move_kv_cache_with_paged_scales_and_overlap(self):
        pool = self._paged_pool()
        pool.index_k_scale_buffer = torch.zeros(
            *pool.index_k_buffer.shape[:-2], 1, dtype=torch.float32
        )
        flat_scale = pool.index_k_scale_buffer.flatten(1, 2)
        flat_scale[0, 0] = 4.0
        flat_scale[0, 1] = 5.0
        flat_scale[0, 6] = 6.0
        pool.move_kv_cache(torch.tensor([1, 2, 7]), torch.tensor([0, 1, 6]))
        self.assertEqual(flat_scale[0, 1].item(), 4.0)
        self.assertEqual(flat_scale[0, 2].item(), 5.0)
        self.assertEqual(flat_scale[0, 7].item(), 6.0)

    def test_move_kv_cache_fia_nz_uses_owned_layers_and_element_tile(self):
        pool = self._paged_pool(
            use_fia_nz=True,
            store_dtype=torch.int8,
            rope_dtype=torch.bfloat16,
            kv_lora_rank=64,
            kv_cache_dim=64,
            qk_rope_head_dim=32,
            kr_cache_dim=32,
            size=16,
            page_size=4,
            index_head_dim=None,
            indexer_layer_ids=(),
        )
        self.assertEqual(pool.k_buffer.shape[0], OWNED_ROWS)
        self.assertLess(pool.k_buffer.shape[0], pool.layer_num)

        def _scatter(dst, indices, src):
            dst[indices.squeeze(-1).long()] = src

        loc = torch.tensor([0, 1, 5], dtype=torch.long)
        k_vals = (
            torch.arange(3 * 64, dtype=torch.int64)
            .reshape(3, 64)
            .remainder(127)
            .to(torch.int8)
        )
        v_vals = (
            torch.arange(3 * 32, dtype=torch.float32).reshape(3, 32).to(torch.bfloat16)
        )
        with patch.object(
            pool_mod, "scatter_nd_update_", side_effect=_scatter, create=True
        ):
            pool._set_fia_nz_kv_buffer(0, loc, k_vals, v_vals)

        pool.move_kv_cache(torch.tensor([1, 6]), torch.tensor([0, 5]))

        k_unpacked = (
            pool.k_buffer[0]
            .view(-1, 64 // 32, pool.physical_page_size, 32)
            .permute(0, 2, 1, 3)
            .reshape(-1, 64)
        )
        v_unpacked = (
            pool.v_buffer[0]
            .view(-1, 32 // 16, pool.physical_page_size, 16)
            .permute(0, 2, 1, 3)
            .reshape(-1, 32)
        )
        self.assertTrue(torch.equal(k_unpacked[1], k_vals[0]))
        self.assertTrue(torch.equal(k_unpacked[6], k_vals[2]))
        self.assertTrue(torch.equal(v_unpacked[1], v_vals[0]))
        self.assertTrue(torch.equal(v_unpacked[6], v_vals[2]))

    def test_move_kv_cache_finalizes_and_invalidates_remote_scratch(self):
        pool = self._paged_pool()
        kv_work = MagicMock()
        idx_work = MagicMock()
        kv_state = pool._split_state(KIND_KV)
        kv_state.remote_layer_id = 5
        kv_state.pending_remote_broadcast = True
        kv_state.pending_remote_layer_id = 6
        kv_state.works = [kv_work]
        idx_state = pool._split_state(KIND_INDEX)
        idx_state.remote_layer_id = 5
        idx_state.pending_remote_broadcast = True
        idx_state.pending_remote_layer_id = 6
        idx_state.works = [idx_work]

        pool.move_kv_cache(torch.tensor([1]), torch.tensor([0]))

        kv_work.wait.assert_called_once()
        idx_work.wait.assert_called_once()
        self.assertFalse(kv_state.pending_remote_broadcast)
        self.assertFalse(idx_state.pending_remote_broadcast)
        self.assertIsNone(kv_state.remote_layer_id)
        self.assertIsNone(idx_state.remote_layer_id)

    def test_move_kv_cache_rejects_kpool_without_mutating_kv(self):
        pool = self._paged_pool(
            size=32,
            page_size=16,
            index_size=32,
            index_page_size=4,
            index_kpool=4,
            kpool_use_compress=True,
        )
        pool.k_buffer.flatten(1, 2)[0, 0] = 7.0
        before_k = pool.k_buffer.clone()
        with self.assertRaisesRegex(NotImplementedError, "pooled index keys"):
            pool.move_kv_cache(torch.tensor([5]), torch.tensor([0]))
        self.assertTrue(torch.equal(pool.k_buffer, before_k))

    def test_move_kv_cache_zero_owned_layers_and_zero_indexer_layers(self):
        # Rank owns 0 layers (layer_num=2, shard_size=4, rank=3): no-op for kpool=1,
        # consistent NotImplementedError across ranks for kpool=4.
        zero_layer_pool = self._paged_pool(
            layer_num=2,
            layer_shard_size=4,
            layer_shard_rank=3,
            indexer_layer_ids=(0, 1),
        )
        self.assertEqual(zero_layer_pool.k_buffer.shape[0], 0)
        self.assertEqual(zero_layer_pool.index_k_buffer.shape[0], 0)
        zero_layer_pool.move_kv_cache(torch.tensor([5]), torch.tensor([0]))

        zero_layer_kpool = self._paged_pool(
            layer_num=2,
            layer_shard_size=4,
            layer_shard_rank=3,
            indexer_layer_ids=(0, 1),
            size=32,
            page_size=16,
            index_size=32,
            index_page_size=4,
            index_kpool=4,
            kpool_use_compress=True,
        )
        with self.assertRaisesRegex(NotImplementedError, "pooled index keys"):
            zero_layer_kpool.move_kv_cache(torch.tensor([5]), torch.tensor([0]))

        # Rank owns KV layers [0, 4) but 0 indexer layers (all indexers on [4, 8)).
        zero_idx_pool = self._paged_pool(indexer_layer_ids=(4, 5))
        self.assertEqual(zero_idx_pool.k_buffer.shape[0], OWNED_ROWS)
        self.assertEqual(zero_idx_pool.index_k_buffer.shape[0], 0)
        flat_k = zero_idx_pool.k_buffer.flatten(1, 2)
        flat_k[0, 1] = 15.0
        zero_idx_pool.move_kv_cache(torch.tensor([6]), torch.tensor([1]))
        self.assertTrue(torch.all(flat_k[0, 6] == 15.0))

        zero_idx_kpool = self._paged_pool(
            indexer_layer_ids=(4, 5),
            size=32,
            page_size=16,
            index_size=32,
            index_page_size=4,
            index_kpool=4,
            kpool_use_compress=True,
        )
        with self.assertRaisesRegex(NotImplementedError, "pooled index keys"):
            zero_idx_kpool.move_kv_cache(torch.tensor([6]), torch.tensor([1]))

    def test_transfer_layer_span_groups(self):
        pool = _make_pool()
        # Only attention KV contributes groups, regardless of indexer state.
        self.assertEqual(pool.get_kv_transfer_layer_span(4), 2)
        pool.index_k_scale_buffer = torch.zeros(1)
        self.assertEqual(pool.get_kv_transfer_layer_span(4), 2)
        with self.assertRaises(AssertionError):
            pool.get_kv_transfer_layer_span(3)
        pool.dsa_kv_cache_store_c8 = True
        self.assertEqual(pool.get_kv_transfer_layer_span(2), 2)

    def test_native_buffers_use_owned_rows(self):
        pool = _make_pool()
        native = pool._mla_native_buffers()
        self.assertIs(native.k, pool.k_buffer)
        self.assertEqual(native.index_layer_indices, (0, 1, 2, 3))
        pool.index_k_buffer = None
        self.assertEqual(pool._mla_native_buffers().index_layer_indices, ())

    def test_buffer_info_uses_owned_layer_count(self):
        pool = _make_pool()
        base_info = SimpleNamespace(
            page_size=128,
            kv_lora_rank=4,
            qk_rope_head_dim=2,
            kv_cache_dim=6,
            dtype=torch.bfloat16,
            device="cpu",
            packed_fp8=False,
        )
        with patch.object(
            NPUMLATokenToKVPool, "_mla_buffer_info", MagicMock(return_value=base_info)
        ):
            info = pool._mla_buffer_info()
        self.assertEqual(info.device_layer_num, OWNED_ROWS)
        self.assertEqual(info.layer_indices, (0, 1, 2, 3))
        self.assertIsInstance(info.buffers, MLASplitBuffers)
        self.assertIs(info.buffers.k, pool.k_buffer)


class TestCpuCopy(CustomTestCase):
    def _torch_npu(self):
        return patch.object(
            torch, "npu", SimpleNamespace(synchronize=lambda: None), create=True
        )

    def test_get_cpu_copy_only_copies_owned_layers(self):
        pool = _make_pool()
        pool._chunk_copy_npu_to_cpu = MagicMock(return_value="copy")
        # k, v, index-k -> two rank-local groups plus one global-slot group.
        pool._get_cpu_offload_layer_buffers = MagicMock(return_value=["b"] * 3)
        with self._torch_npu():
            out = pool.get_cpu_copy(torch.tensor([0, 1]))
        self.assertEqual(out, "copy")
        buf_of_layers = pool._chunk_copy_npu_to_cpu.call_args.args[0]
        # Owners get buffers, non-owners stay empty.
        self.assertEqual(buf_of_layers[0], ["b"] * 3)
        self.assertEqual(buf_of_layers[5], [])
        slots = pool._chunk_copy_npu_to_cpu.call_args.args[2]
        self.assertEqual(slots[0], [False, False, True])

    def test_load_cpu_copy_scatters_owned_rows(self):
        pool = _make_pool()
        flat_k = pool.k_buffer[0].flatten(0, 1)
        pool._get_cpu_offload_layer_buffers = MagicMock(return_value=[flat_k, flat_k])
        pool._is_local_layer_owned = MagicMock(side_effect=lambda lid: lid == 0)
        self.assertIsNotNone(pool.kv_cache_dim)
        chunk = [torch.ones(2, pool.kv_cache_dim)] * 2
        kv_cpu = [[chunk]]
        with self._torch_npu():
            pool.load_cpu_copy(kv_cpu, torch.tensor([0, 1]))
        self.assertTrue(torch.all(flat_k[0] == 1.0))
        self.assertTrue(torch.all(flat_k[1] == 1.0))
        # Only the first (owned) layer ran.
        self.assertEqual(pool._get_cpu_offload_layer_buffers.call_count, 1)


if __name__ == "__main__":
    unittest.main()
