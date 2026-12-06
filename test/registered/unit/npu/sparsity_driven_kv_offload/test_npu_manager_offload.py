"""Unit tests for SparseKVCacheManager offload and gather paths."""

import importlib
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")

maybe_stub_npu()

# Resolved through importlib so the file type-checks where sgl-kernel-npu is
# not installed; ``maybe_stub_npu()`` above makes the import resolve on CPU.
_mem_cache_ops: Any = importlib.import_module("sgl_kernel_npu.operators.mem_cache")


def _unsupported_kernel(*args, **kwargs):
    raise RuntimeError("sparse KV mem-cache kernel is not available in this build")


# The manager imports three mem-cache kernels at module scope. Older
# sgl-kernel-npu builds do not ship them, so install a loud placeholder to keep
# the module importable; every case below replaces them with a recorder.
for _kernel_name in ("create_shm_tensor", "slot_map_lookup", "unidex_copy_inplace"):
    if not hasattr(_mem_cache_ops, _kernel_name):
        setattr(_mem_cache_ops, _kernel_name, _unsupported_kernel)

from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload import (  # noqa: E402
    manager as mod,
)
from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool  # noqa: E402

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


def _npu_ns():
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
        patcher = patch.object(torch, "npu", _npu_ns(), create=True)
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
        patch.object(mod, "create_shm_tensor", side_effect=_fake_shm),
        patch.object(mod.SparseKVCacheManager, "_install_req_alloc_hook"),
    ):
        return mod.SparseKVCacheManager(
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

        with patch.object(mod, "unidex_copy_inplace", recorder):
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

        with patch.object(mod, "unidex_copy_inplace", recorder):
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

        with patch.object(mod, "unidex_copy_inplace", recorder):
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

        with patch.object(mod, "unidex_copy_inplace", recorder):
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

        with patch.object(mod, "unidex_copy_inplace", recorder):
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

        with patch.object(mod, "unidex_copy_inplace", recorder):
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
        with patch.object(mod, "unidex_copy_inplace", _CopyRecorder()):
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
            patch.object(mod, "unidex_copy_inplace", recorder),
            patch.object(mod, "slot_map_lookup", side_effect=_lookup),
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
        with patch.object(mod, "slot_map_lookup") as lookup:
            with self.assertRaisesRegex(RuntimeError, "exceeds sparse KV"):
                manager.materialize_selected_kv(
                    _layer(), self._batch([1]), topk, self._selected(), None
                )
        lookup.assert_not_called()


if __name__ == "__main__":
    unittest.main()
