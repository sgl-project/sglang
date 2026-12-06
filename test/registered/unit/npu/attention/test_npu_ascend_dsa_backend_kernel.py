"""Unit tests for Ascend DSA KPool kernel dispatch and write paths."""

import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

import sglang.srt.hf_transformers  # noqa: F401
from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")

maybe_stub_npu()

from sglang.srt.hardware_backend.npu.attention import (  # noqa: E402
    ascend_dsa_backend as dsa_mod,
)
from sglang.srt.hardware_backend.npu.attention.ascend_dsa_backend import (  # noqa: E402
    AscendDSAForwardMetadata,
    AscendDSAIndexerMetadata,
    _compress_write_decode_npu,
    _compress_write_extend_npu,
    _compress_write_mtp_npu,
    _compress_write_npu,
    _get_topk_npu,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch  # noqa: E402
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402


def _module(name, **attrs):
    """Build a minimal module for scoped ``sys.modules`` patching."""
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _forward_batch(**attrs) -> ForwardBatch:
    """A ForwardBatch built without its dataclass ``__init__``.

    Fields are set by name, so a case only declares the ones the code reads.
    """
    forward_batch = object.__new__(ForwardBatch)
    for key, value in attrs.items():
        setattr(forward_batch, key, value)
    return forward_batch


class _FakePool:
    """Minimal layer router + KPool buffer provider."""

    def __init__(self, index_page_size=64):
        self.index_page_size = index_page_size
        self.indexer_quant = False
        self.indexer_kv_store_int8 = False
        self.layer_router = SimpleNamespace(read=self._read)
        self.index_k = torch.zeros(2, 4, 8)
        self.tail_k = torch.zeros(2, 4, 8)
        self.tail_score = torch.zeros(2, 4)
        self.read_layer_ids = []

    def _read(self, layer_id):
        self.read_layer_ids.append(layer_id)
        return SimpleNamespace(view=self, view_layer_id=layer_id + 1)

    def get_index_k_buffer(self, layer_id):
        return self.index_k

    def get_compress_tail_buffers(self, layer_id):
        return self.tail_k, self.tail_score


def _make_metadata(**overrides):
    metadata = AscendDSAForwardMetadata(
        page_size=1,
        cache_lens_int32=torch.tensor([4, 5], dtype=torch.int32),
        real_page_table=torch.tensor([[0, 1], [2, 3]], dtype=torch.int32),
        pool_query_ends=torch.tensor([4, 5], dtype=torch.int64),
        pool_key_lens=torch.tensor([1, 1], dtype=torch.int64),
        pool_tail_lens=torch.tensor([0, 1], dtype=torch.int64),
        pool_page_table=torch.tensor([[0], [1]], dtype=torch.int32),
    )
    for key, value in overrides.items():
        setattr(metadata, key, value)
    return metadata


def _indexer(metadata):
    return AscendDSAIndexerMetadata(attn_metadata=metadata)


class TestGetTopkNpu(CustomTestCase):
    def test_packs_pooled_indices(self):
        metadata = _indexer(_make_metadata())
        pool = _FakePool()
        prepared = [torch.zeros(2, 8)] * 6
        indices = torch.zeros(4, 2, dtype=torch.int32)
        packed = torch.zeros(4, 11, dtype=torch.int32)
        pool_indexer = MagicMock(return_value=(indices, None))
        pack = MagicMock(return_value=packed)
        indexer_mod = _module(
            "sgl_kernel_npu.operators.indexer",
            prepare_pool_key_indexer_inputs=MagicMock(return_value=prepared),
            pool_key_indexer=pool_indexer,
            pack_pool_key_indexer_indices=pack,
        )
        with (
            patch.dict(sys.modules, {"sgl_kernel_npu.operators.indexer": indexer_mod}),
            patch.object(dsa_mod, "get_token_to_kv_pool", MagicMock(return_value=pool)),
        ):
            result = _get_topk_npu(
                layer_id=3,
                query=torch.zeros(4, 8),
                weights=torch.zeros(4, 2),
                positions=torch.arange(4),
                metadata=metadata,
                index_topk=8,
                index_kpool=4,
            )

        self.assertIs(result, packed)
        self.assertEqual(pool.read_layer_ids, [3])
        kwargs = pool_indexer.call_args.kwargs
        self.assertEqual(kwargs["layout_k"], "PA_BBND")
        self.assertEqual(kwargs["pool_size"], 4)
        self.assertEqual(kwargs["topk"], 8)
        self.assertTrue(torch.equal(pack.call_args.kwargs["indices"], indices[:4]))


class TestCompressWriteDispatch(CustomTestCase):
    def _dispatch(self, mode):
        forward_batch = _forward_batch(forward_mode=mode)
        metadata = _indexer(_make_metadata())
        with (
            patch.object(dsa_mod, "_compress_write_mtp_npu") as mtp,
            patch.object(dsa_mod, "_compress_write_decode_npu") as decode,
            patch.object(dsa_mod, "_compress_write_extend_npu") as extend,
        ):
            _compress_write_npu(
                key=torch.zeros(4, 8),
                gate_score=torch.zeros(4, 2),
                positions=torch.arange(4),
                forward_batch=forward_batch,
                layer_id=0,
                metadata=metadata,
                compress_ape=torch.zeros(8),
                index_kpool=4,
            )
        return mtp, decode, extend

    def test_target_verify_dispatches_to_mtp(self):
        mtp, decode, extend = self._dispatch(ForwardMode.TARGET_VERIFY)
        mtp.assert_called_once()
        decode.assert_not_called()
        extend.assert_not_called()

    def test_draft_extend_v2_dispatches_to_mtp(self):
        mtp, decode, extend = self._dispatch(ForwardMode.DRAFT_EXTEND_V2)
        mtp.assert_called_once()

    def test_decode_dispatches_to_decode(self):
        mtp, decode, extend = self._dispatch(ForwardMode.DECODE)
        decode.assert_called_once()
        mtp.assert_not_called()

    def test_extend_dispatches_to_extend(self):
        mtp, decode, extend = self._dispatch(ForwardMode.EXTEND)
        extend.assert_called_once()
        decode.assert_not_called()

    def test_unsupported_mode_raises(self):
        with self.assertRaises(NotImplementedError):
            self._dispatch(ForwardMode.PREBUILT)


class TestCompressWriteMtp(CustomTestCase):
    def _plan(self):
        return SimpleNamespace(
            req=torch.tensor([0, 1]),
            write_start=torch.tensor([4, 5]),
            tail_logical_start=torch.tensor([0, 1]),
            write_loc=torch.tensor([0, 1]),
            num_draft_tokens=3,
            effective_n_per_batch=None,
        )

    def test_writes_tail_with_plan_fields(self):
        pool = _FakePool()
        metadata = _indexer(_make_metadata(kpool_write_plan=self._plan()))
        forward_batch = _forward_batch(out_cache_loc=torch.tensor([0, 1, 2]))
        kernel = MagicMock()
        mem_cache_mod = _module(
            "sgl_kernel_npu.operators.mem_cache",
            kpool_write_tail_and_maybe_compress=kernel,
        )
        with (
            patch.dict(
                sys.modules, {"sgl_kernel_npu.operators.mem_cache": mem_cache_mod}
            ),
            patch.object(dsa_mod, "get_token_to_kv_pool", MagicMock(return_value=pool)),
        ):
            _compress_write_mtp_npu(
                key=torch.zeros(4, 8),
                gate_score=torch.zeros(4, 2),
                forward_batch=forward_batch,
                layer_id=2,
                metadata=metadata,
                compress_ape=torch.zeros(8),
            )
        kwargs = kernel.call_args.kwargs
        self.assertIs(kwargs["index_k_cache"], pool.index_k)
        self.assertIs(kwargs["tail_k"], pool.tail_k)
        self.assertEqual(kwargs["num_draft_tokens"], 3)
        self.assertIs(kwargs["out_cache_loc"], forward_batch.out_cache_loc)

    def test_missing_plan_raises(self):
        metadata = _indexer(_make_metadata())
        with self.assertRaises(AssertionError):
            _compress_write_mtp_npu(
                key=torch.zeros(4, 8),
                gate_score=torch.zeros(4, 2),
                forward_batch=_forward_batch(out_cache_loc=torch.tensor([0])),
                layer_id=0,
                metadata=metadata,
                compress_ape=torch.zeros(8),
            )


class TestCompressWriteDecode(CustomTestCase):
    def test_updates_cache_with_metadata_lengths(self):
        pool = _FakePool(index_page_size=32)
        metadata = _indexer(_make_metadata())
        forward_batch = _forward_batch(
            req_pool_indices=torch.tensor([0, 1]), out_cache_loc=torch.tensor([0, 1])
        )
        kernel = MagicMock()
        mem_cache_mod = _module(
            "sgl_kernel_npu.operators.mem_cache",
            kpool_decode_update_and_maybe_write_cache=kernel,
        )
        with (
            patch.dict(
                sys.modules, {"sgl_kernel_npu.operators.mem_cache": mem_cache_mod}
            ),
            patch.object(dsa_mod, "get_token_to_kv_pool", MagicMock(return_value=pool)),
        ):
            _compress_write_decode_npu(
                key=torch.zeros(4, 8),
                gate_score=torch.zeros(4, 2),
                positions=torch.arange(4),
                forward_batch=forward_batch,
                layer_id=0,
                metadata=metadata,
                compress_ape=torch.zeros(8),
                index_kpool=4,
            )
        kwargs = kernel.call_args.kwargs
        real_page_table = metadata.attn_metadata.real_page_table
        self.assertIsNotNone(real_page_table)
        self.assertTrue(torch.equal(kwargs["block_tables"], real_page_table))
        self.assertTrue(
            torch.equal(kwargs["seq_lens"], torch.tensor([4, 5], dtype=torch.int32))
        )
        self.assertEqual(kwargs["pool_size"], 4)
        self.assertEqual(kwargs["slots_per_page"], 32)


class TestCompressWriteExtend(CustomTestCase):
    def _plan(self, writes_empty=False, tails_empty=False):
        writes = SimpleNamespace(
            is_empty=writes_empty,
            req=torch.tensor([0]),
            n_from_tail=torch.tensor([0]),
            chunk_src=torch.tensor([0]),
            tail_logical_base=torch.tensor([0]),
            write_loc=torch.tensor([0]),
        )
        tails = SimpleNamespace(
            is_empty=tails_empty,
            req=torch.tensor([1]),
            dst_logical_start=torch.tensor([0]),
            chunk_src=torch.tensor([0]),
            n_write=torch.tensor([1]),
        )
        return SimpleNamespace(writes=writes, tails=tails)

    def test_writes_and_tail_scatter_both_run(self):
        pool = _FakePool()
        metadata = _indexer(_make_metadata(kpool_extend_plan=self._plan()))
        assemble = MagicMock()
        scatter = MagicMock()
        mem_cache_mod = _module(
            "sgl_kernel_npu.operators.mem_cache",
            kpool_assemble_softmax_rotate_write_cache=assemble,
            scatter_kpool_tail_updates=scatter,
        )
        with (
            patch.dict(
                sys.modules, {"sgl_kernel_npu.operators.mem_cache": mem_cache_mod}
            ),
            patch.object(dsa_mod, "get_token_to_kv_pool", MagicMock(return_value=pool)),
        ):
            _compress_write_extend_npu(
                key=torch.zeros(4, 8),
                gate_score=torch.zeros(4, 2),
                layer_id=0,
                metadata=metadata,
                compress_ape=torch.zeros(8),
            )
        assemble.assert_called_once()
        scatter.assert_called_once()
        self.assertIs(assemble.call_args.kwargs["index_k_cache"], pool.index_k)
        self.assertIs(scatter.call_args.kwargs["pool"], pool)

    def test_empty_writes_and_tails_skip_kernels(self):
        metadata = _indexer(
            _make_metadata(
                kpool_extend_plan=self._plan(writes_empty=True, tails_empty=True)
            )
        )
        assemble = MagicMock()
        scatter = MagicMock()
        mem_cache_mod = _module(
            "sgl_kernel_npu.operators.mem_cache",
            kpool_assemble_softmax_rotate_write_cache=assemble,
            scatter_kpool_tail_updates=scatter,
        )
        with (
            patch.dict(
                sys.modules, {"sgl_kernel_npu.operators.mem_cache": mem_cache_mod}
            ),
            patch.object(
                dsa_mod, "get_token_to_kv_pool", MagicMock(return_value=_FakePool())
            ),
        ):
            _compress_write_extend_npu(
                key=torch.zeros(4, 8),
                gate_score=torch.zeros(4, 2),
                layer_id=0,
                metadata=metadata,
                compress_ape=torch.zeros(8),
            )
        assemble.assert_not_called()
        scatter.assert_not_called()

    def test_missing_plan_raises(self):
        with (
            patch.object(
                dsa_mod, "get_token_to_kv_pool", MagicMock(return_value=_FakePool())
            ),
            self.assertRaises(AssertionError),
        ):
            _compress_write_extend_npu(
                key=torch.zeros(4, 8),
                gate_score=torch.zeros(4, 2),
                layer_id=0,
                metadata=_indexer(_make_metadata()),
                compress_ape=torch.zeros(8),
            )


if __name__ == "__main__":
    unittest.main()
