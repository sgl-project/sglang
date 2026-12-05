"""Unit tests for the NPU MLA CPU offload and copy helpers."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.hardware_backend.npu import memory_pool_npu as pool_mod
from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMLATokenToKVPool
from sglang.srt.mem_cache.memory_pool import KVCache
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")


def _init_cache(self, **kwargs):
    self.__dict__.update(kwargs)
    self.start_layer = kwargs["start_layer"] or 0
    self.store_dtype = self.dtype
    self.layer_transfer_counter = None
    self.memory_saver_adapter = SimpleNamespace(region=lambda _: nullcontext())


def _make_mla(**overrides):
    args: dict[str, Any] = dict(
        size=256,
        page_size=128,
        dtype=torch.bfloat16,
        kv_lora_rank=64,
        qk_rope_head_dim=8,
        layer_num=2,
        device="cpu",
        enable_memory_saver=False,
        index_head_dim=32,
        index_size=256,
    )
    args.update(overrides)
    with (
        patch.object(KVCache, "__init__", _init_cache),
        patch.object(NPUMLATokenToKVPool, "_finalize_allocation_log", MagicMock()),
        patch.object(pool_mod, "get_bool_env_var", return_value=False),
        patch.object(
            pool_mod,
            "get_parallel",
            return_value=SimpleNamespace(attn_dcp_size=1, attn_dcp_rank=0),
        ),
        patch.object(
            pool_mod.envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD,
            "get",
            return_value=False,
        ),
    ):
        return NPUMLATokenToKVPool(**args)


def _torch_npu_ns():
    return patch.object(
        torch, "npu", SimpleNamespace(synchronize=lambda: None), create=True
    )


def _detach(obj):
    """Deep-copy a CPU snapshot (``tensor.to("cpu")`` is a no-op on CPU)."""
    if isinstance(obj, torch.Tensor):
        return obj.clone()
    if isinstance(obj, list):
        return [_detach(item) for item in obj]
    if isinstance(obj, dict):
        return {key: _detach(value) for key, value in obj.items()}
    return obj


class TestLayerBufferViews(CustomTestCase):
    def setUp(self):
        self.pool = _make_mla()
        self.pool.cpu_offloading_chunk_size = 2

    def test_kv_cache_layer_buffers_flatten_pages(self):
        buffers = self.pool._get_kv_cache_layer_buffers(0)
        self.assertEqual(len(buffers), 2)
        rows = (self.pool.size // self.pool.page_size + 1) * self.pool.page_size
        self.assertEqual(buffers[0].shape[0], rows)
        self.assertEqual(buffers[0].shape[-1], self.pool.kv_cache_dim)

    def test_kv_cache_layer_buffers_fp8_as_bytes(self):
        self.pool.dsa_kv_cache_store_c8 = True
        self.assertIsNotNone(self.pool.k_buffer)
        self.assertIsNotNone(self.pool.v_buffer)
        self.pool.k_buffer = self.pool.k_buffer.to(torch.uint8).view(
            torch.float8_e4m3fn
        )
        self.pool.v_buffer = self.pool.v_buffer.to(torch.uint8).view(torch.bfloat16)
        buffers = self.pool._get_kv_cache_layer_buffers(0)
        self.assertEqual(buffers[0].dtype, torch.uint8)
        # Non-fp8 buffers are left untouched.
        self.assertEqual(buffers[1].dtype, torch.bfloat16)

    def test_cpu_offload_buffers_include_index_and_scale(self):
        self.pool.index_k_scale_buffer = torch.zeros(2, 4, 1)
        buffers = self.pool._get_cpu_offload_layer_buffers(0)
        # k, v, index_k, index_scale
        self.assertEqual(len(buffers), 4)

    def test_cpu_offload_buffers_skip_index_for_non_indexer_layer(self):
        self.pool.indexer_layer_id_to_slot = {1: 0}
        buffers = self.pool._get_cpu_offload_layer_buffers(0)
        self.assertEqual(len(buffers), 2)

    def test_index_cache_layer_buffers_missing_slot(self):
        self.pool.indexer_layer_id_to_slot = {1: 0}
        self.assertEqual(self.pool._get_index_cache_layer_buffers(0), [])

    def test_index_cache_layer_buffers_with_scale(self):
        self.pool.index_k_scale_buffer = torch.zeros(2, 4, 1)
        buffers = self.pool._get_index_cache_layer_buffers(0)
        self.assertEqual(len(buffers), 2)


class TestChunkedCopies(CustomTestCase):
    def setUp(self):
        self.pool = _make_mla()
        self.pool.cpu_offloading_chunk_size = 2

    def test_chunk_copy_npu_to_cpu_uses_per_layer_slot_scope(self):
        k = torch.arange(4).view(4, 1)
        v = torch.arange(4).view(4, 1) + 10
        out = self.pool._chunk_copy_npu_to_cpu(
            [[k, v], [None, v]],
            torch.tensor([0, 2]),
            [[False, False], [True, True]],
        )
        self.assertEqual(len(out), 2)
        self.assertEqual(len(out[0]), 1)  # one chunk of two indices
        self.assertEqual(len(out[1][0]), 1)  # None dropped

    def test_kv_cache_copy_roundtrip(self):
        self.assertIsNotNone(self.pool.k_buffer)
        self.assertIsNotNone(self.pool.v_buffer)
        flat_k = self.pool.k_buffer[0].flatten(0, 1)
        flat_v = self.pool.v_buffer[0].flatten(0, 1)
        flat_k.fill_(3.0)
        flat_v.fill_(5.0)
        indices = torch.tensor([0, 1, 3])
        cpu = _detach(self.pool._get_kv_cache_cpu_copy(indices))
        flat_k.zero_()
        flat_v.zero_()
        self.pool._load_kv_cache_cpu_copy(cpu, indices)
        self.assertTrue(torch.all(flat_k[indices] == 3.0))
        self.assertTrue(torch.all(flat_v[indices] == 5.0))
        self.assertTrue(torch.all(flat_k[2] == 0))

    def test_index_cache_copy_roundtrip(self):
        self.assertIsNotNone(self.pool.index_k_buffer)
        flat_index = self.pool.index_k_buffer[0].flatten(0, 1)
        flat_index.fill_(7.0)
        indices = torch.tensor([0, 1, 2])
        cpu = _detach(self.pool._get_index_cache_cpu_copy(indices))
        self.assertEqual(len(cpu), self.pool.layer_num)
        flat_index.zero_()
        self.pool._load_index_cache_cpu_copy(cpu, indices)
        self.assertTrue(torch.all(flat_index[indices] == 7.0))

    def test_index_cache_copy_skips_layers_without_slot(self):
        self.pool.indexer_layer_id_to_slot = {0: 0}
        cpu = self.pool._get_index_cache_cpu_copy(torch.tensor([0]))
        # Layer 1 has no index buffer, so its chunk list stays empty.
        self.assertEqual(cpu[1], [])


class TestTailCopies(CustomTestCase):
    def setUp(self):
        self.pool = _make_mla()
        self.pool.kpool_use_compress = True
        self.pool._compress_tail_k = [torch.full((2, 4, 32), 1.0)]
        self.pool._compress_tail_score = [torch.full((2, 4, 32), 2.0)]

    def test_kpool_tail_rows_and_none_for_skipped(self):
        rows = self.pool._kpool_tail_rows(0)
        self.assertEqual(len(rows), 2)
        self.assertTrue(torch.all(rows[0] == 1.0))
        self.pool._compress_tail_k = [torch.zeros(0, 4, 32)]
        rows = self.pool._kpool_tail_rows(0)
        self.assertIsNone(rows[0])

    def test_tail_copy_roundtrip(self):
        self.assertIsNotNone(self.pool._compress_tail_k)
        self.assertIsNotNone(self.pool._compress_tail_score)
        cpu = _detach(self.pool._get_tail_cpu_copy(1))
        self.pool._compress_tail_k[0].zero_()
        self.pool._compress_tail_score[0].zero_()
        self.pool._load_tail_cpu_copy(cpu, 1)
        self.assertTrue(torch.all(self.pool._compress_tail_k[0][1] == 1.0))
        self.assertTrue(torch.all(self.pool._compress_tail_score[0][1] == 2.0))

    def test_tail_copy_skips_none_rows(self):
        self.pool._compress_tail_k = [torch.zeros(0, 4, 32)]
        cpu = self.pool._get_tail_cpu_copy(0)
        self.assertIsNone(cpu[0])
        self.pool._load_tail_cpu_copy(cpu, 0)


class TestPoolLevelCopies(CustomTestCase):
    def setUp(self):
        self.pool = _make_mla()
        self.pool.cpu_offloading_chunk_size = 2

    def test_get_cpu_copy_without_tail(self):
        assert self.pool.k_buffer is not None
        self.pool.k_buffer[0].fill_(4.0)
        with _torch_npu_ns():
            snapshot = self.pool.get_cpu_copy(torch.tensor([0, 1]))
        self.assertEqual(set(snapshot), {"kv", "index"})

    def test_get_and_load_cpu_copy_with_tail(self):
        self.pool.kpool_use_compress = True
        self.pool._compress_tail_k = [torch.full((2, 4, 32), 6.0)]
        self.pool._compress_tail_score = [torch.full((2, 4, 32), 7.0)]
        assert self.pool.k_buffer is not None
        flat_k = self.pool.k_buffer[0].flatten(0, 1)
        flat_k.fill_(4.0)
        indices = torch.tensor([0, 1])
        with _torch_npu_ns():
            snapshot = _detach(self.pool.get_cpu_copy(indices, req_pool_index=1))
            self.assertIn("tail", snapshot)
            flat_k.zero_()
            self.assertIsNotNone(self.pool.index_k_buffer)
            self.pool.index_k_buffer[0].zero_()
            self.pool._compress_tail_k[0].zero_()
            self.pool.load_cpu_copy(snapshot, indices, req_pool_index=1)
        self.assertTrue(torch.all(flat_k[indices] == 4.0))
        self.assertTrue(torch.all(self.pool._compress_tail_k[0][1] == 6.0))


if __name__ == "__main__":
    unittest.main()
