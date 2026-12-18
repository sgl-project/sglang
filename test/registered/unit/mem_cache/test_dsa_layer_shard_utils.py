import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.cp.utils import get_layer_owner, get_layer_shard_range
from sglang.srt.mem_cache.dsa_cache_layer_split import (
    LayerSplitDSATokenToKVPool,
    LayerSplitIndexKeyCache,
)
from sglang.srt.mem_cache.index_key_cache import IndexKeyCache
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, HybridLinearKVPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class TestDSALayerShardUtils(CustomTestCase):
    def test_balanced_layer_ranges_cover_all_layers_once(self):
        ranges = [get_layer_shard_range(rank, 4, 10) for rank in range(4)]
        self.assertEqual(ranges, [(0, 3), (3, 6), (6, 8), (8, 10)])

        covered = [layer_id for start, end in ranges for layer_id in range(start, end)]
        self.assertEqual(covered, list(range(10)))

    def test_owner_matches_uneven_layer_ranges(self):
        self.assertEqual(
            [get_layer_owner(i, 4, 10) for i in range(10)],
            [0, 0, 0, 1, 1, 1, 2, 2, 3, 3],
        )

    def test_empty_tail_shards_have_empty_ranges(self):
        ranges = [get_layer_shard_range(rank, 4, 2) for rank in range(4)]
        self.assertEqual(ranges, [(0, 1), (1, 2), (2, 2), (2, 2)])

    def test_prefetch_uses_sync_fallback_without_dedicated_communicator(self):
        broadcasts = []
        counter = SimpleNamespace(wait_until=lambda _: self.fail("unexpected wait"))
        pool = SimpleNamespace(
            remote_kv_layer_id=None,
            pending_remote_kv_broadcast=False,
            pending_remote_kv_layer_id=None,
            layer_broadcast_comm=None,
            remote_kv_buffer=object(),
            kv_buffer=[object()],
            start_layer=0,
            _local_layer_idx=lambda layer_id: layer_id,
            _is_layer_owned=lambda _: True,
        )

        def broadcast(tensor, layer_id, *, src_tensor, use_layer_broadcast_comm):
            broadcasts.append((tensor, layer_id, src_tensor, use_layer_broadcast_comm))

        pool._broadcast_tensor_from_owner = broadcast
        # Bind the real method against a lightweight stand-in so the sync
        # (no dedicated NCCL comm) fallback path can be exercised on CPU.
        LayerSplitDSATokenToKVPool.prefetch_kv_buffer(
            pool,
            layer_id=0,
            layer_transfer_counter=counter,
            layer_transfer_idx=3,
        )

        self.assertEqual(len(broadcasts), 1)
        self.assertEqual(pool.remote_kv_layer_id, 0)

    def test_finalize_pending_broadcast_promotes_layer_id(self):
        # After an async prefetch, finalizing must promote pending -> remote so a
        # subsequent read of the same layer reuses the broadcast result.
        pool = SimpleNamespace(
            pending_remote_kv_broadcast=True,
            pending_remote_kv_layer_id=7,
            remote_kv_layer_id=None,
            device_module=SimpleNamespace(
                current_stream=lambda: SimpleNamespace(wait_stream=lambda _stream: None)
            ),
            kv_broadcast_stream=object(),
        )
        LayerSplitDSATokenToKVPool._finalize_pending_kv_broadcast(
            pool, set_remote_layer_id=True
        )
        self.assertFalse(pool.pending_remote_kv_broadcast)
        self.assertEqual(pool.remote_kv_layer_id, 7)
        self.assertIsNone(pool.pending_remote_kv_layer_id)

    def test_get_broadcastable_kv_buffer_returns_owner_contents(self):
        # A non-owner read must return the *owner's* KV bytes, copied into the
        # remote scratch buffer by the broadcast. This checks prefetch_kv_buffer
        # + _get_broadcastable_kv_buffer surface the correct contents.
        layer_num = 4
        shard_size = 2
        owner_kv = {
            layer_id: torch.full((3, 1, 8), float(layer_id + 1))
            for layer_id in range(layer_num)
        }
        remote = torch.zeros((3, 1, 8))

        pool = SimpleNamespace(
            layer_num=layer_num,
            layer_shard_size=shard_size,
            start_layer=0,
            remote_kv_layer_id=None,
            pending_remote_kv_broadcast=False,
            pending_remote_kv_layer_id=None,
            remote_kv_buffer=remote,
        )
        pool._local_layer_idx = lambda layer_id: layer_id - pool.start_layer
        pool._is_layer_owned = lambda layer_id: True
        # kv_buffer holds this rank's owned layers; broadcast copies owner->remote.
        pool.kv_buffer = [owner_kv[i] for i in range(layer_num)]

        def broadcast(tensor, layer_id, *, src_tensor, use_layer_broadcast_comm=False):
            # Simulate the owner writing its layer into the remote scratch buffer.
            tensor.copy_(owner_kv[layer_id])

        pool._broadcast_tensor_from_owner = broadcast

        for layer_id in range(layer_num):
            buf = LayerSplitDSATokenToKVPool._get_broadcastable_kv_buffer(
                pool, layer_id
            )
            self.assertTrue(torch.equal(buf, owner_kv[layer_id]))
            self.assertEqual(pool.remote_kv_layer_id, layer_id)


class TestHybridDSALayerOwnership(CustomTestCase):
    """Hybrid indexers must not write the empty index-K buffers of other ranks."""

    def _make_pool(self, rank=None):
        # Use real pool accessors and index-cache allocation on CPU, without
        # constructing CUDA streams, communicators or the unused latent KV.
        pool_cls = LayerSplitDSATokenToKVPool if rank is not None else DSATokenToKVPool
        child = pool_cls.__new__(pool_cls)
        child.start_layer = 0
        child.layer_num = 3
        child.layer_transfer_counter = None
        child.page_size = 4
        child.index_kpool = 2
        child.index_page_size = 2
        child.index_head_dim = 128
        child.use_fp4_indexer = False
        child.index_bytes_per_token = 132
        child.quant_block_size = 128
        child.index_k_with_scale_buffer_dtype = torch.uint8
        child.device = "cpu"
        child.custom_mem_pool = None
        child.memory_saver_adapter = SimpleNamespace(region=lambda _: nullcontext())
        child.skip_topk_layers = [False] * 3
        child.kv_buffer = []
        child.kpool_use_compress = True
        child._compress_tail_k = [torch.zeros(1, 2, 128) for _ in range(3)]
        child._compress_tail_score = [torch.zeros(1, 2) for _ in range(3)]
        if rank is not None:
            child.layer_shard_rank = rank
            child.layer_shard_size = 4
            child.layer_shard_enabled = True
            child.index_key_cache = LayerSplitIndexKeyCache(child, index_buf_size=8)
        else:
            child.index_key_cache = IndexKeyCache(child, index_buf_size=8)
        return HybridLinearKVPool(
            size=8,
            dtype=torch.bfloat16,
            page_size=4,
            head_num=1,
            head_dim=128,
            full_attention_layer_ids=[3, 7, 11],
            device="cpu",
            mamba_pool=None,
            use_mla=True,
            use_dsa=True,
            full_kv_pool=child,
        )

    def test_global_layer_ownership_matches_allocated_buffers(self):
        for rank in (None, 0, 1, 2, 3):
            pool = self._make_pool(rank)
            for layer_id in (3, 7, 11):
                with self.subTest(rank=rank, layer_id=layer_id):
                    self.assertEqual(
                        pool._is_layer_owned(layer_id),
                        pool.get_index_k_with_scale_buffer(layer_id).numel() > 0,
                    )
            with self.assertRaisesRegex(ValueError, "not in full attention layers"):
                pool._is_layer_owned(0)

    def test_fused_indexer_writers_skip_empty_nonowner_buffers(self):
        from sglang.srt.layers.attention.dsa import dsa_indexer as module

        def store(key, buf, loc, *args, **kwargs):
            # A GPU kernel would write out of bounds here on an empty buffer.
            buf[loc.long(), 0] = key[:, 0].to(buf.dtype)

        indexer = SimpleNamespace(
            k_norm=SimpleNamespace(weight=None, bias=None, variance_epsilon=1e-6),
            _indexer_cos_sin_cache=None,
            skip_rope=False,
            fused_indexer_hadamard=False,
            is_neox_style=False,
        )
        indexer._write_index_k_cache = lambda *args: (
            module.Indexer._write_index_k_cache(indexer, *args)
        )
        key = torch.full((1, 128), 17, dtype=torch.bfloat16)
        batch = SimpleNamespace(out_cache_loc=torch.tensor([0], dtype=torch.int64))
        for rank in (None, 0, 1, 2, 3):
            pool = self._make_pool(rank)
            with (
                patch.object(module, "get_token_to_kv_pool", return_value=pool),
                patch.object(module, "_is_cuda", True),
                patch.object(module, "_is_fp8_fnuz", False),
                patch.object(module, "can_use_dsa_fused_store", return_value=True),
                patch.object(module, "fused_store_index_k_cache", side_effect=store),
                patch.object(
                    module,
                    "fused_k_indexer_norm_rope_store",
                    side_effect=store,
                    create=True,
                ),
            ):
                for layer_id in (3, 7, 11):
                    for fused_prepare in (False, True):
                        with self.subTest(
                            rank=rank, layer=layer_id, prepare=fused_prepare
                        ):
                            buf = pool.get_index_k_with_scale_buffer(layer_id)
                            buf.zero_()
                            if fused_prepare:
                                module.Indexer._fused_k_prepare_and_store(
                                    indexer,
                                    key,
                                    batch.out_cache_loc,
                                    batch,
                                    layer_id,
                                    None,
                                )
                            else:
                                module.Indexer._store_index_k_cache(
                                    indexer, batch, layer_id, key
                                )
                            self.assertEqual(int(buf.sum()), 17 if buf.numel() else 0)

    def test_kpool_nonowner_updates_tail_without_writing_cache(self):
        from sglang.srt.layers.attention.dsa import dsa_indexer_kpool as module
        from sglang.srt.layers.attention.dsa import kpool_fp8_index as kernels

        def store(*, buf, loc, chunk_k, **kwargs):
            buf[loc.long(), 0] = chunk_k[:, 0].to(buf.dtype)

        def scatter(*, tail_k, tail_score, chunk_k, chunk_score, **kwargs):
            tail_k[0, 0].copy_(chunk_k[0])
            tail_score[0, 0].copy_(chunk_score[0])

        slots = torch.tensor([0], dtype=torch.int64)
        writes = SimpleNamespace(
            is_empty=False,
            req=slots,
            n_from_tail=slots,
            chunk_src=slots,
            tail_logical_base=slots,
            write_loc=slots,
        )
        tails = SimpleNamespace(
            is_empty=False,
            req=slots,
            dst_logical_start=slots,
            chunk_src=slots,
            n_write=torch.ones_like(slots),
        )
        metadata = SimpleNamespace(
            attn_metadata=SimpleNamespace(
                kpool_extend_plan=SimpleNamespace(writes=writes, tails=tails)
            )
        )
        batch = SimpleNamespace(seq_lens_cpu=[1], extend_seq_lens_cpu=[1])
        indexer = SimpleNamespace(index_kpool_compress_ape=None, scale_fmt=None)
        key, score = torch.full((1, 128), 23.0), torch.tensor([7.0])
        for rank in (0, 1, 3):
            pool = self._make_pool(rank)
            # An invalidation must reach the child on non-owners as well.
            pool.full_kv_pool.index_key_cache.remote_layer_id = 0
            with (
                self.subTest(rank=rank),
                patch.object(module, "get_token_to_kv_pool", return_value=pool),
                patch.object(
                    kernels,
                    "kpool_assemble_softmax_rotate_write_cache",
                    side_effect=store,
                ),
                patch.object(
                    kernels, "scatter_kpool_tail_updates", side_effect=scatter
                ),
            ):
                module.IndexerKPool._compress_write_extend(
                    indexer, key, score, slots, batch, 3, metadata
                )
                buf = pool.get_index_k_with_scale_buffer(3)
                self.assertEqual(int(buf.sum()), 23 if rank == 0 else 0)
                tail_k, tail_score = pool.get_compress_tail_buffers(3)
                torch.testing.assert_close(tail_k[0, 0], key[0])
                torch.testing.assert_close(tail_score[0, 0], score[0])
                self.assertIsNone(pool.full_kv_pool.index_key_cache.remote_layer_id)

    def test_aiter_fast_path_preserved_for_unsharded_hybrid(self):
        from sglang.srt.layers.attention.dsa import dsa_indexer as module

        indexer = SimpleNamespace(use_aiter_fused_fp8_writer=True)
        batch = SimpleNamespace(attn_cp_metadata=None)
        for rank in (None, 0, 1):
            pool = self._make_pool(rank)
            for candidate in (pool, pool.full_kv_pool):
                with (
                    self.subTest(rank=rank, hybrid=candidate is pool),
                    patch.object(
                        module, "get_token_to_kv_pool", return_value=candidate
                    ),
                    patch.object(module, "is_cp_active", return_value=False),
                ):
                    self.assertEqual(
                        module.Indexer._aiter_fused_fp8_active(indexer, batch),
                        rank is None,
                    )


if __name__ == "__main__":
    unittest.main()
