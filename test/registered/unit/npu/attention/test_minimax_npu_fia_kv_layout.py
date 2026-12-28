"""CPU layout tests for MiniMax NPU sparse KV and index cache views.

Covers 3D NHD slot-major, 4D paged [pages, page_size, heads, dim], and 4D FIA
[pages * page_size, 1, heads, dim] inputs to _kv_cache_to_bnsd and
_idx_cache_to_bnsd, including zero-copy alias checks. Treating every 4D cache
as already paged leaves the FIA view at block_size=1, which the decode kernel
rejects when the configured page size is 128.
"""

from __future__ import annotations

import importlib.util
import itertools
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=2, suite="extra-a-test-npu")

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is None:
    CustomTestCase = unittest.TestCase
else:
    from sglang.test.test_utils import CustomTestCase

_HERE = Path(__file__).resolve()
_PAGE_SIZE = 128
_PAGES = 3
_HEADS = 4
_HEAD_DIM = 16
_IDX_HEADS = 2
_IDX_DIM = 8


class _FakeStorage:
    _counter = itertools.count()

    def __init__(self):
        self.id = next(self._counter)


class _FakeTensor:
    """Minimal tensor stand-in for torch-less local validation runs."""

    def __init__(self, shape, storage=None, contiguous=True):
        self.shape = tuple(shape)
        self._storage = storage or _FakeStorage()
        self._contiguous = contiguous
        numel = 1
        for dim in self.shape:
            numel *= dim
        self._numel = numel

    def dim(self):
        return len(self.shape)

    def numel(self):
        return self._numel

    def is_contiguous(self):
        return self._contiguous

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        shape = list(shape)
        if shape.count(-1) > 1:
            raise RuntimeError("only one -1 dimension is allowed")
        if -1 in shape:
            known = 1
            for dim in shape:
                if dim != -1:
                    known *= dim
            if self._numel % known != 0:
                raise RuntimeError(f"cannot view {self.shape} as {tuple(shape)}")
            shape[shape.index(-1)] = self._numel // known
        shape = tuple(shape)
        numel = 1
        for dim in shape:
            numel *= dim
        if numel != self._numel:
            raise RuntimeError(f"cannot view {self.shape} as {shape}")
        return _FakeTensor(shape, storage=self._storage)

    def data_ptr(self):
        return self._storage.id


def _make_cache(shape):
    if torch is not None:
        return torch.empty(shape, dtype=torch.bfloat16)
    return _FakeTensor(shape)


def _load_layout_functions():
    if torch is not None:
        from sglang.srt.layers.attention.minimax_sparse import npu_backend

        return npu_backend._kv_cache_to_bnsd, npu_backend._idx_cache_to_bnsd

    path = None
    for parent in _HERE.parents:
        candidate = (
            parent
            / "python"
            / "sglang"
            / "srt"
            / "layers"
            / "attention"
            / "minimax_sparse"
            / "npu_backend.py"
        )
        if candidate.is_file():
            path = candidate
            break
    if path is None:
        raise FileNotFoundError("cannot locate minimax_sparse/npu_backend.py")

    class MiniMaxSparseBaseBackend:
        pass

    stubs = {
        "torch": types.ModuleType("torch"),
        "sglang": types.ModuleType("sglang"),
        "sglang.srt": types.ModuleType("sglang.srt"),
        "sglang.srt.environ": types.ModuleType("sglang.srt.environ"),
        "sglang.srt.layers": types.ModuleType("sglang.srt.layers"),
        "sglang.srt.layers.attention": types.ModuleType(
            "sglang.srt.layers.attention"
        ),
        "sglang.srt.layers.attention.minimax_sparse": types.ModuleType(
            "sglang.srt.layers.attention.minimax_sparse"
        ),
        "sglang.srt.layers.attention.minimax_sparse.base": types.ModuleType(
            "sglang.srt.layers.attention.minimax_sparse.base"
        ),
        "sglang.srt.model_executor": types.ModuleType("sglang.srt.model_executor"),
        "sglang.srt.model_executor.cuda_graph_config": types.ModuleType(
            "sglang.srt.model_executor.cuda_graph_config"
        ),
        "sglang.srt.model_executor.forward_batch_info": types.ModuleType(
            "sglang.srt.model_executor.forward_batch_info"
        ),
    }
    stubs["sglang.srt.environ"].envs = types.SimpleNamespace()
    base_stub = stubs["sglang.srt.layers.attention.minimax_sparse.base"]
    base_stub.MiniMaxSparseBaseBackend = MiniMaxSparseBaseBackend
    stubs["sglang.srt.model_executor.cuda_graph_config"].Backend = object
    stubs["sglang.srt.model_executor.cuda_graph_config"].Phase = object
    stubs["sglang.srt.model_executor.cuda_graph_config"].check_cuda_graph_backend = (
        lambda *args, **kwargs: None
    )
    stubs["sglang.srt.model_executor.forward_batch_info"].ForwardBatch = object

    spec = importlib.util.spec_from_file_location(
        "_minimax_npu_backend_layout_under_test", path
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module._kv_cache_to_bnsd, module._idx_cache_to_bnsd


_kv_cache_to_bnsd, _idx_cache_to_bnsd = _load_layout_functions()


class TestMiniMaxNPUFiAKVLayout(CustomTestCase):
    def _assert_alias(self, view, source, shape):
        self.assertEqual(tuple(view.shape), shape)
        self.assertEqual(view.data_ptr(), source.data_ptr())

    def test_non_contiguous_cache_is_rejected_before_view(self):
        if torch is not None:
            cache = torch.empty(
                (_PAGES * _PAGE_SIZE, _HEAD_DIM, _HEADS),
                dtype=torch.bfloat16,
            ).transpose(1, 2)
        else:
            cache = _FakeTensor(
                (_PAGES * _PAGE_SIZE, _HEADS, _HEAD_DIM), contiguous=False
            )
        with self.assertRaisesRegex(ValueError, "contiguous"):
            _kv_cache_to_bnsd(cache, cache, _PAGE_SIZE)

    def test_kv_cache_3d_nhd_is_zero_copy_paged_view(self):
        shape = (_PAGES * _PAGE_SIZE, _HEADS, _HEAD_DIM)
        k_cache = _make_cache(shape)
        v_cache = _make_cache(shape)

        k_bnsd, v_bnsd, num_pages, num_kv_heads, head_dim = _kv_cache_to_bnsd(
            k_cache, v_cache, _PAGE_SIZE
        )

        self.assertEqual(
            (num_pages, num_kv_heads, head_dim),
            (_PAGES, _HEADS, _HEAD_DIM),
        )
        self._assert_alias(
            k_bnsd, k_cache, (_PAGES, _PAGE_SIZE, _HEADS, _HEAD_DIM)
        )
        self._assert_alias(
            v_bnsd, v_cache, (_PAGES, _PAGE_SIZE, _HEADS, _HEAD_DIM)
        )

    def test_kv_cache_4d_paged_passes_through(self):
        shape = (_PAGES, _PAGE_SIZE, _HEADS, _HEAD_DIM)
        k_cache = _make_cache(shape)
        v_cache = _make_cache(shape)

        k_bnsd, v_bnsd, num_pages, num_kv_heads, head_dim = _kv_cache_to_bnsd(
            k_cache, v_cache, _PAGE_SIZE
        )

        self.assertEqual(
            (num_pages, num_kv_heads, head_dim),
            (_PAGES, _HEADS, _HEAD_DIM),
        )
        self._assert_alias(k_bnsd, k_cache, shape)
        self._assert_alias(v_bnsd, v_cache, shape)

    def test_kv_cache_4d_fia_is_zero_copy_paged_view(self):
        shape = (_PAGES * _PAGE_SIZE, 1, _HEADS, _HEAD_DIM)
        k_cache = _make_cache(shape)
        v_cache = _make_cache(shape)

        k_bnsd, v_bnsd, num_pages, num_kv_heads, head_dim = _kv_cache_to_bnsd(
            k_cache, v_cache, _PAGE_SIZE
        )

        self.assertEqual(
            (num_pages, num_kv_heads, head_dim),
            (_PAGES, _HEADS, _HEAD_DIM),
        )
        expected = (_PAGES, _PAGE_SIZE, _HEADS, _HEAD_DIM)
        self._assert_alias(k_bnsd, k_cache, expected)
        self._assert_alias(v_bnsd, v_cache, expected)
        self.assertEqual(k_bnsd.shape[1], _PAGE_SIZE)
        self.assertEqual(v_bnsd.shape[1], _PAGE_SIZE)

    def test_kv_cache_rejects_ambiguous_4d_shape(self):
        shape = (_PAGES * _PAGE_SIZE, 32, _HEADS, _HEAD_DIM)
        k_cache = _make_cache(shape)
        v_cache = _make_cache(shape)

        with self.assertRaises(ValueError):
            _kv_cache_to_bnsd(k_cache, v_cache, _PAGE_SIZE)

    def test_kv_cache_rejects_mismatched_page_counts(self):
        k_cache = _make_cache((_PAGES * _PAGE_SIZE, 1, _HEADS, _HEAD_DIM))
        v_cache = _make_cache(((_PAGES + 1) * _PAGE_SIZE, 1, _HEADS, _HEAD_DIM))

        with self.assertRaises(ValueError):
            _kv_cache_to_bnsd(k_cache, v_cache, _PAGE_SIZE)

    def test_idx_cache_3d_nhd_is_zero_copy_paged_view(self):
        shape = (_PAGES * _PAGE_SIZE, _IDX_HEADS, _IDX_DIM)
        for with_value in (True, False):
            with self.subTest(with_value=with_value):
                idx_k = _make_cache(shape)
                idx_v = _make_cache(shape) if with_value else None

                k_bnsd, v_bnsd, idx_heads, idx_dim = _idx_cache_to_bnsd(
                    idx_k, idx_v, _PAGE_SIZE
                )

                self.assertEqual((idx_heads, idx_dim), (_IDX_HEADS, _IDX_DIM))
                self._assert_alias(
                    k_bnsd,
                    idx_k,
                    (_PAGES, _PAGE_SIZE, _IDX_HEADS, _IDX_DIM),
                )
                if with_value:
                    self._assert_alias(
                        v_bnsd,
                        idx_v,
                        (_PAGES, _PAGE_SIZE, _IDX_HEADS, _IDX_DIM),
                    )
                else:
                    self.assertIsNone(v_bnsd)

    def test_idx_cache_4d_paged_passes_through(self):
        shape = (_PAGES, _PAGE_SIZE, _IDX_HEADS, _IDX_DIM)
        idx_k = _make_cache(shape)
        idx_v = _make_cache(shape)

        k_bnsd, v_bnsd, idx_heads, idx_dim = _idx_cache_to_bnsd(
            idx_k, idx_v, _PAGE_SIZE
        )

        self.assertEqual((idx_heads, idx_dim), (_IDX_HEADS, _IDX_DIM))
        self._assert_alias(k_bnsd, idx_k, shape)
        self._assert_alias(v_bnsd, idx_v, shape)

    def test_idx_cache_4d_fia_is_zero_copy_paged_view(self):
        shape = (_PAGES * _PAGE_SIZE, 1, _IDX_HEADS, _IDX_DIM)
        expected = (_PAGES, _PAGE_SIZE, _IDX_HEADS, _IDX_DIM)
        for with_value in (True, False):
            with self.subTest(with_value=with_value):
                idx_k = _make_cache(shape)
                idx_v = _make_cache(shape) if with_value else None

                k_bnsd, v_bnsd, idx_heads, idx_dim = _idx_cache_to_bnsd(
                    idx_k, idx_v, _PAGE_SIZE
                )

                self.assertEqual((idx_heads, idx_dim), (_IDX_HEADS, _IDX_DIM))
                self._assert_alias(k_bnsd, idx_k, expected)
                self.assertEqual(k_bnsd.shape[1], _PAGE_SIZE)
                if with_value:
                    self._assert_alias(v_bnsd, idx_v, expected)
                    self.assertEqual(v_bnsd.shape[1], _PAGE_SIZE)
                else:
                    self.assertIsNone(v_bnsd)


if __name__ == "__main__":
    unittest.main()
