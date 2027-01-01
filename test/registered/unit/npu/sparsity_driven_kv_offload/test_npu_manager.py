"""Unit tests for sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.manager."""

import importlib
import unittest
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_modules
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=10, suite="extra-a-test-npu")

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


_mem_cache_ops: Any = importlib.import_module("sgl_kernel_npu.operators.mem_cache")


_KV_LORA_RANK = 8


_ROPE_DIM = 4


_HEAD_DIM = _KV_LORA_RANK + _ROPE_DIM


class _CopyRecorder:
    def __init__(self):
        self.calls = []

    def __call__(self, src, dst, src_index, dst_index, valid_mask, *args, **kwargs):
        self.calls.append(
            {
                "src": src,
                "dst": dst,
                "src_index": src_index,
                "dst_index": dst_index,
                "valid_mask": valid_mask,
                "args": args,
                "kwargs": kwargs,
            }
        )

    @property
    def last(self):
        return self.calls[-1]


def _offload_npu_ns():
    return SimpleNamespace(
        Stream=MagicMock(side_effect=lambda: MagicMock()),
        Event=MagicMock(side_effect=lambda: MagicMock()),
        current_device=MagicMock(return_value=0),
        current_stream=MagicMock(side_effect=lambda: MagicMock()),
        stream=lambda _stream: nullcontext(),
    )


class _SparseManagerTestCase(CustomTestCase):
    def setUp(self):
        super().setUp()
        patcher = patch.object(torch, "npu", _offload_npu_ns(), create=True)
        patcher.start()
        self.addCleanup(patcher.stop)


def _fake_shm(shape, dtype, device_id, name):
    return torch.zeros(shape, dtype=dtype), 1234 + len(name), 5678


def _new_manager(*, sparse_context_len=4, max_context_len=16, size=4, layer_num=2):
    pool = object.__new__(MLATokenToKVPool)
    pool.start_layer = 0
    pool.kv_lora_rank = _KV_LORA_RANK
    pool.qk_rope_head_dim = _ROPE_DIM
    pool.store_dtype = torch.bfloat16
    pool.layer_num = layer_num
    req_pool = SimpleNamespace(
        req_to_token=torch.zeros(size, max_context_len),
        row_width=max_context_len,
        max_context_len=max_context_len,
        device="cpu",
    )
    allocator = SimpleNamespace(get_kvcache=lambda: pool)
    with (
        patch.object(m, "create_shm_tensor", side_effect=_fake_shm),
        patch.object(m.SparseKVCacheManager, "_install_req_alloc_hook"),
    ):
        return m.SparseKVCacheManager(
            req_to_token_pool=req_pool,
            token_to_kv_pool_allocator=allocator,
            sparse_context_len=sparse_context_len,
        )


def _layer(layer_id=0) -> Any:
    return SimpleNamespace(layer_id=layer_id)


def _decode_batch(*, out_cache_loc, req_ids, seq_lens) -> Any:
    return SimpleNamespace(
        forward_mode=SimpleNamespace(is_decode=lambda: True),
        out_cache_loc=torch.tensor(out_cache_loc, dtype=torch.long),
        req_pool_indices=torch.tensor(req_ids, dtype=torch.long),
        seq_lens=torch.tensor(seq_lens, dtype=torch.long),
    )


def _prefill_batch(
    *, out_cache_loc, req_ids, extend_seq_lens, extend_prefix_lens
) -> Any:
    return SimpleNamespace(
        forward_mode=SimpleNamespace(is_decode=lambda: False),
        out_cache_loc=torch.tensor(out_cache_loc, dtype=torch.long),
        req_pool_indices=torch.tensor(req_ids, dtype=torch.long),
        extend_seq_lens=torch.tensor(extend_seq_lens, dtype=torch.long),
        extend_prefix_lens=torch.tensor(extend_prefix_lens, dtype=torch.long),
        extend_seq_lens_cpu=list(extend_seq_lens),
    )


def _kv(num_rows, dim):
    return torch.zeros(num_rows, 1, dim, dtype=torch.bfloat16)


class TestOffload(_SparseManagerTestCase):
    def test_decode_builds_request_scoped_slots(self):
        manager = _new_manager()
        recorder = _CopyRecorder()
        batch = _decode_batch(out_cache_loc=[5, 6], req_ids=[1, 2], seq_lens=[3, 1])

        with patch.object(m, "unidex_copy_inplace", recorder):
            manager.offload(
                _kv(2, _KV_LORA_RANK),
                _kv(2, _ROPE_DIM),
                _layer(),
                batch,
                None,
            )

        call = recorder.last
        self.assertEqual(call["src"].shape, (2, 1, _HEAD_DIM))
        self.assertEqual(call["dst_index"].tolist(), [18, 32])
        self.assertEqual(call["valid_mask"].tolist(), [True, False])
        self.assertEqual(call["src_index"].tolist(), [5, 6])
        self.assertEqual(call["args"][:2], (1, 2))
        self.assertEqual(call["kwargs"]["block_dim"], 48)
        self.assertEqual(call["kwargs"]["dst_ptr"], manager.dev_ptr_list[0])

    def test_prefill_builds_row_major_slots(self):
        manager = _new_manager()
        recorder = _CopyRecorder()
        batch = _prefill_batch(
            out_cache_loc=[7, 8, 9, 10],
            req_ids=[1, 2],
            extend_seq_lens=[2, 1],
            extend_prefix_lens=[3, 0],
        )

        with patch.object(m, "unidex_copy_inplace", recorder):
            manager.offload(
                _kv(4, _KV_LORA_RANK),
                _kv(4, _ROPE_DIM),
                _layer(layer_id=1),
                batch,
                None,
            )

        call = recorder.last
        self.assertEqual(call["dst_index"].tolist(), [19, 20, 32, 33])
        self.assertEqual(call["valid_mask"].tolist(), [True, True, True, False])
        self.assertEqual(call["kwargs"]["dst_ptr"], manager.dev_ptr_list[1])

    def test_prefill_requires_extend_metadata(self):
        manager = _new_manager()
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_decode=lambda: False),
            out_cache_loc=torch.tensor([1]),
            req_pool_indices=torch.tensor([1]),
            extend_seq_lens=None,
            extend_prefix_lens=None,
        )
        with self.assertRaisesRegex(RuntimeError, "extend_seq_lens"):
            manager.offload(
                _kv(1, _KV_LORA_RANK), _kv(1, _ROPE_DIM), _layer(), batch, None
            )

    def test_prefill_rejects_ragged_static_layout(self):
        manager = _new_manager()
        batch = _prefill_batch(
            out_cache_loc=[1, 2, 3],
            req_ids=[1, 2],
            extend_seq_lens=[1, 1],
            extend_prefix_lens=[0, 0],
        )
        with self.assertRaisesRegex(RuntimeError, "not divisible by"):
            manager.offload(
                _kv(3, _KV_LORA_RANK), _kv(3, _ROPE_DIM), _layer(), batch, None
            )


class TestOffloadV2(_SparseManagerTestCase):
    def test_decode_copies_compact_rows(self):
        manager = _new_manager()
        recorder = _CopyRecorder()
        batch = _decode_batch(out_cache_loc=[5, 6], req_ids=[1, 2], seq_lens=[3, 2])

        with patch.object(m, "unidex_copy_inplace", recorder):
            manager.offload_v2(
                _kv(2, _KV_LORA_RANK),
                _kv(2, _ROPE_DIM),
                _layer(),
                batch,
                None,
            )

        call = recorder.last
        self.assertEqual(call["src_index"].tolist(), [0, 1])
        self.assertEqual(call["dst_index"].tolist(), [18, 33])
        self.assertEqual(call["valid_mask"].tolist(), [True, True])

    def test_decode_rejects_row_count_mismatch(self):
        manager = _new_manager()
        batch = _decode_batch(out_cache_loc=[5], req_ids=[1, 2], seq_lens=[3, 2])
        with self.assertRaisesRegex(RuntimeError, "match batch size"):
            manager.offload_v2(
                _kv(1, _KV_LORA_RANK), _kv(1, _ROPE_DIM), _layer(), batch, None
            )

    def test_prefill_compact_ragged_layout(self):
        manager = _new_manager()
        recorder = _CopyRecorder()
        batch = _prefill_batch(
            out_cache_loc=[7, 8, 9],
            req_ids=[1, 2],
            extend_seq_lens=[2, 1],
            extend_prefix_lens=[3, 0],
        )

        with patch.object(m, "unidex_copy_inplace", recorder):
            manager.offload_v2(
                _kv(3, _KV_LORA_RANK), _kv(3, _ROPE_DIM), _layer(), batch, None
            )

        call = recorder.last
        self.assertEqual(call["dst_index"].tolist(), [19, 20, 32])
        self.assertEqual(call["valid_mask"].tolist(), [True, True, True])

    def test_prefill_graph_row_major_layout(self):
        manager = _new_manager()
        recorder = _CopyRecorder()
        batch = _prefill_batch(
            out_cache_loc=[7, 8, 9, 10],
            req_ids=[1, 2],
            extend_seq_lens=[2, 1],
            extend_prefix_lens=[3, 0],
        )
        batch.extend_seq_lens_cpu = None

        with patch.object(m, "unidex_copy_inplace", recorder):
            manager.offload_v2(
                _kv(4, _KV_LORA_RANK), _kv(4, _ROPE_DIM), _layer(), batch, None
            )

        call = recorder.last
        self.assertEqual(call["dst_index"].tolist(), [19, 20, 32, 33])
        self.assertEqual(call["valid_mask"].tolist(), [True, True, True, False])

    def test_prefill_rejects_unpadded_prefix_lens(self):
        manager = _new_manager()
        batch = _prefill_batch(
            out_cache_loc=[7, 8],
            req_ids=[1, 2],
            extend_seq_lens=[1, 1],
            extend_prefix_lens=[0],
        )
        batch.extend_prefix_lens = torch.tensor([0, 1, 2])

        with self.assertRaisesRegex(RuntimeError, "extend_prefix_lens length"):
            manager.offload_v2(
                _kv(2, _KV_LORA_RANK), _kv(2, _ROPE_DIM), _layer(), batch, None
            )


class TestGetForwardKv(_SparseManagerTestCase):
    def _batch(self, req_ids, seq_lens) -> Any:
        return SimpleNamespace(
            req_pool_indices=torch.tensor(req_ids, dtype=torch.long),
            seq_lens=torch.tensor(seq_lens, dtype=torch.long),
        )

    def test_gathers_request_kv(self):
        manager = _new_manager()
        recorder = _CopyRecorder()
        batch = self._batch([1, 2], [3, 2])

        with patch.object(m, "unidex_copy_inplace", recorder):
            k_nope, k_pe = manager.get_forward_kv(_layer(), batch)

        self.assertEqual(tuple(k_nope.shape), (5, 1, _KV_LORA_RANK))
        self.assertEqual(tuple(k_pe.shape), (5, 1, _ROPE_DIM))
        call = recorder.last
        self.assertEqual(call["src_index"].tolist(), [16, 17, 18, 32, 33])
        self.assertEqual(call["dst_index"].tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(call["kwargs"]["src_ptr"], manager.dev_ptr_list[0])

    def test_invalid_layer_raises(self):
        manager = _new_manager()
        with self.assertRaisesRegex(RuntimeError, "Invalid sparse KV layer id"):
            manager.get_forward_kv(_layer(layer_id=7), self._batch([1], [2]))

    def test_missing_batch_fields_raise(self):
        manager = _new_manager()
        with self.assertRaisesRegex(RuntimeError, "requires req_pool_indices"):
            manager.get_forward_kv(
                _layer(),
                SimpleNamespace(req_pool_indices=None, seq_lens=None),
            )

    def test_length_mismatch_raises(self):
        manager = _new_manager()
        with self.assertRaisesRegex(RuntimeError, "same length"):
            manager.get_forward_kv(_layer(), self._batch([1, 2], [3]))

    def test_empty_selection_returns_empty_buffers(self):
        manager = _new_manager()
        with patch.object(m, "unidex_copy_inplace", _CopyRecorder()):
            k_nope, k_pe = manager.get_forward_kv(_layer(), self._batch([-1], [0]))

        self.assertEqual(tuple(k_nope.shape), (0, 1, _KV_LORA_RANK))
        self.assertEqual(tuple(k_pe.shape), (0, 1, _ROPE_DIM))

    def test_request_out_of_range_raises(self):
        manager = _new_manager()
        with self.assertRaisesRegex(RuntimeError, "outside sparse pool size"):
            manager.get_forward_kv(_layer(), self._batch([4], [2]))

    def test_seq_len_over_context_raises(self):
        manager = _new_manager()
        with self.assertRaisesRegex(RuntimeError, "larger than req_to_token_row_width"):
            manager.get_forward_kv(_layer(), self._batch([1], [99]))


class TestMaterializeSelectedKv(_SparseManagerTestCase):
    def _selected(self):
        return torch.zeros(2, 3, 1, _HEAD_DIM, dtype=torch.bfloat16)

    def _batch(self, req_ids) -> Any:
        return SimpleNamespace(req_pool_indices=torch.tensor(req_ids, dtype=torch.long))

    def test_materializes_hits_misses_and_refills(self):
        manager = _new_manager()
        recorder = _CopyRecorder()
        topk = torch.tensor([[0, 1, -1], [2, 3, 4]], dtype=torch.long)

        def _lookup(slot_map, rows, indices):
            token_on_device = torch.tensor([[True, False, False], [False, True, False]])
            device_pos = torch.zeros_like(indices)
            return token_on_device, device_pos

        with (
            patch.object(m, "unidex_copy_inplace", recorder),
            patch.object(m, "slot_map_lookup", side_effect=_lookup),
        ):
            manager.materialize_selected_kv(
                _layer(), self._batch([1, 2]), topk, self._selected(), None
            )

        # hit, miss, refill, slot-map
        self.assertEqual(len(recorder.calls), 4)
        self.assertEqual(recorder.calls[0]["kwargs"]["block_dim"], 24)
        self.assertEqual(
            recorder.calls[1]["kwargs"]["src_ptr"], manager.dev_ptr_list[0]
        )
        self.assertEqual(recorder.calls[2]["dst_index"].numel(), 6)
        # Slot map rows are the request ids; the width is aligned to 8 int32s.
        self.assertEqual(
            recorder.calls[3]["dst_index"].tolist(),
            [24, 25, 40, 50, 51, 52],
        )
        self.assertTrue(manager.device_slot_map[0].eq(-1).all().item())

    def test_topk_larger_than_sparse_context_raises(self):
        manager = _new_manager(sparse_context_len=2)
        topk = torch.zeros(1, 3, dtype=torch.long)
        with patch.object(m, "slot_map_lookup") as lookup:
            with self.assertRaisesRegex(RuntimeError, "exceeds sparse KV"):
                manager.materialize_selected_kv(
                    _layer(), self._batch([1]), topk, self._selected(), None
                )
        lookup.assert_not_called()


if __name__ == "__main__":
    unittest.main()
