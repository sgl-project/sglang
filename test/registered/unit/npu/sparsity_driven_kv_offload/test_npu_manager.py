"""Unit tests for sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.manager."""

import unittest
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_modules
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")

# Stub the sgl-kernel-npu operator module the manager imports at module scope.
_mem_cache = ModuleType("sgl_kernel_npu.operators.mem_cache")
_mem_cache.create_shm_tensor = MagicMock(return_value=(torch.zeros(1), 1, 2))
_mem_cache.slot_map_lookup = MagicMock()
_mem_cache.unidex_copy_inplace = MagicMock()
maybe_stub_modules(
    "sgl_kernel_npu",
    modules={"sgl_kernel_npu.operators.mem_cache": _mem_cache},
)

from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload import (  # noqa: E402
    manager as m,
)
from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool  # noqa: E402


class TestStreamEvents(CustomTestCase):
    def test_record_prefers_stream_and_falls_back_to_event(self):
        calls = []

        class _Stream:
            def record_event(self, event):
                calls.append(("stream", event))

        class _Event:
            def record(self, stream):
                calls.append(("event", stream))

        event = _Event()
        m._record_stream_event(_Stream(), event)
        m._record_stream_event("plain-stream", event)
        self.assertEqual(calls, [("stream", event), ("event", "plain-stream")])

    def test_wait_prefers_stream_and_falls_back_to_event(self):
        calls = []

        class _Stream:
            def wait_event(self, event):
                calls.append(("stream", event))

        class _Event:
            def wait(self, stream):
                calls.append(("event", stream))

        event = _Event()
        m._wait_stream_event(_Stream(), event)
        m._wait_stream_event("plain-stream", event)
        self.assertEqual(calls, [("stream", event), ("event", "plain-stream")])


class TestNormalizeTopk(CustomTestCase):
    def test_2d(self):
        x = torch.zeros(2, 4)
        self.assertIs(m.normalize_batch_topk_indices(x), x)

    def test_3d(self):
        x = torch.arange(8).reshape(2, 1, 4)
        out = m.normalize_batch_topk_indices(x)
        self.assertEqual(out.shape, (2, 4))
        self.assertEqual(out[1].tolist(), [4, 5, 6, 7])

    def test_4d(self):
        x = torch.arange(8).reshape(2, 1, 1, 4)
        out = m.normalize_batch_topk_indices(x)
        self.assertEqual(out.shape, (2, 4))

    def test_invalid_raises(self):
        with self.assertRaises(RuntimeError):
            m.normalize_batch_topk_indices(torch.zeros(2, 2, 2))


def _npu_ns():
    return SimpleNamespace(
        Stream=MagicMock(side_effect=lambda: MagicMock()),
        Event=MagicMock(side_effect=lambda: MagicMock()),
        current_device=MagicMock(return_value=0),
    )


def _mkv_pool():
    pool = object.__new__(MLATokenToKVPool)
    pool.start_layer = 0
    pool.kv_lora_rank = 8
    pool.qk_rope_head_dim = 4
    pool.store_dtype = torch.bfloat16
    pool.layer_num = 2
    return pool


class TestInit(CustomTestCase):
    def _inputs(self, **overrides) -> dict[str, Any]:
        req_pool = SimpleNamespace(
            req_to_token=torch.zeros(4, 8),
            row_width=16,
            device="cpu",
        )
        allocator = MagicMock()
        allocator.get_kvcache.return_value = _mkv_pool()
        base = dict(
            req_to_token_pool=req_pool,
            token_to_kv_pool_allocator=allocator,
            sparse_context_len=8,
        )
        base.update(overrides)
        return base

    def test_builds_buffers(self):
        with (
            patch.object(torch, "npu", _npu_ns(), create=True),
            patch.object(m, "create_shm_tensor", return_value=(torch.zeros(2), 10, 20)),
            patch.object(m.SparseKVCacheManager, "_install_req_alloc_hook"),
        ):
            mgr = m.SparseKVCacheManager(**self._inputs())
        self.assertEqual(mgr.size, 4)
        self.assertEqual(mgr.head_num, 1)
        self.assertEqual(mgr.head_dim, 12)
        self.assertEqual(mgr.layer_num, 2)
        self.assertEqual(len(mgr.device_kv_buffer), 2)
        self.assertEqual(len(mgr.device_slot_map), 2)
        # slot map width aligned to 8: (16//8 + 1)*8 = 24
        self.assertEqual(mgr._slot_map_width, 24)
        self.assertEqual(len(mgr.host_kv_buffer), 2)
        self.assertEqual(mgr.host_ptr_list, [10, 10])

    def test_bad_sparse_context_len_raises(self):
        with patch.object(torch, "npu", _npu_ns(), create=True):
            with self.assertRaises(ValueError):
                m.SparseKVCacheManager(**self._inputs(sparse_context_len=0))

    def test_non_mla_pool_raises(self):
        allocator = MagicMock()
        allocator.get_kvcache.return_value = SimpleNamespace()
        with patch.object(torch, "npu", _npu_ns(), create=True):
            with self.assertRaises(TypeError):
                m.SparseKVCacheManager(
                    **self._inputs(token_to_kv_pool_allocator=allocator)
                )

    def test_allocation_error_wrapped(self):
        with (
            patch.object(torch, "npu", _npu_ns(), create=True),
            patch.object(m, "create_shm_tensor", side_effect=RuntimeError("oom")),
            patch.object(m.SparseKVCacheManager, "_install_req_alloc_hook"),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                m.SparseKVCacheManager(**self._inputs())
        self.assertIn("host_kv_buffer", str(ctx.exception))
        self.assertIsInstance(ctx.exception.__cause__, RuntimeError)


class TestBuildIndex(CustomTestCase):
    def test_hit_index(self):
        token_on_device = torch.tensor([[True, False], [True, True]])
        device_pos = torch.tensor([[0, 1], [2, 3]])
        req_indices = torch.tensor([5, 7])
        src, dst, valid = m._build_hit_src_dst_index(
            token_on_device, device_pos, req_indices, sparse_context_len=8
        )
        # src = req * 8 + pos
        self.assertEqual(src.tolist(), [40, 41, 58, 59])
        self.assertEqual(dst.tolist(), [0, 1, 2, 3])
        self.assertEqual(valid.tolist(), [True, False, True, True])

    def test_hit_invalid_inputs_raise(self):
        cases = [
            ("shape_mismatch", torch.zeros(2, 2), torch.zeros(2, 3), torch.zeros(2), 8),
            ("non_2d", torch.zeros(2), torch.zeros(2), torch.zeros(2), 8),
            ("bad_req_dim", torch.zeros(2, 2), torch.zeros(2, 2), torch.zeros(2, 1), 8),
            (
                "req_len_mismatch",
                torch.zeros(2, 2),
                torch.zeros(2, 2),
                torch.zeros(3),
                8,
            ),
            (
                "bad_context_len",
                torch.zeros(2, 2),
                torch.zeros(2, 2),
                torch.zeros(2),
                0,
            ),
        ]
        for case, token_on_device, device_pos, req_indices, context_len in cases:
            with self.subTest(case=case):
                with self.assertRaises(RuntimeError):
                    m._build_hit_src_dst_index(
                        token_on_device, device_pos, req_indices, context_len
                    )

    def test_miss_index(self):
        token_from_host = torch.tensor([[True, True], [True, False]])
        topk = torch.tensor([[0, 5], [20, 3]])
        req_indices = torch.tensor([1, 2])
        src, dst, valid = m._build_miss_src_dst_index(
            token_from_host, topk, req_indices, req_to_token_row_width=16
        )
        # valid = from_host & 0<=topk<16
        self.assertEqual(valid.tolist(), [True, True, False, False])
        self.assertEqual(src.tolist(), [16, 21, 52, 35])

    def test_miss_invalid_inputs_raise(self):
        cases = [
            ("shape_mismatch", torch.zeros(2, 2), torch.zeros(2, 3), torch.zeros(2)),
            ("non_2d", torch.zeros(2), torch.zeros(2), torch.zeros(2)),
            ("req_len_mismatch", torch.zeros(2, 2), torch.zeros(2, 2), torch.zeros(3)),
        ]
        for case, token_from_host, topk, req_indices in cases:
            with self.subTest(case=case):
                with self.assertRaises(RuntimeError):
                    m._build_miss_src_dst_index(token_from_host, topk, req_indices, 16)


if __name__ == "__main__":
    unittest.main()
