"""Unit tests for AscendDSAAttnBackend."""

import sys
import types
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

import sglang.srt.hf_transformers  # noqa: F401
from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=10, suite="extra-a-test-npu")

maybe_stub_npu()

from sglang.srt.hardware_backend.npu.attention import (  # noqa: E402
    ascend_backend as ascend_mod,
    ascend_dsa_backend as dsa_mod,
)
from sglang.srt.hardware_backend.npu.attention.ascend_backend import (  # noqa: E402
    AscendAttnBackend,
)
from sglang.srt.hardware_backend.npu.attention.ascend_dsa_backend import (  # noqa: E402
    AscendDSAAttnBackend,
    AscendDSAAttnMultiStepDraftBackend,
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


class TestSparseAttentionDispatch(CustomTestCase):
    def test_bsnd_verify_dispatch(self):
        backend = object.__new__(AscendDSAAttnBackend)
        backend.qk_rope_head_dim = 0
        query = torch.zeros((8, 5, 8, 512), dtype=torch.bfloat16)
        key = torch.zeros((2, 128, 1, 512), dtype=torch.bfloat16)
        indices = torch.zeros((8, 5, 1, 2051), dtype=torch.int32)
        native, registered = MagicMock(), MagicMock()
        attention = _module(
            "sgl_kernel_npu.operators.attention", sparse_flash_attention=registered
        )

        with (
            patch.object(dsa_mod, "is_npu_arch35", return_value=True),
            patch.object(
                ascend_mod.torch_npu, "npu_sparse_flash_attention", native, create=True
            ),
            patch.dict(sys.modules, {attention.__name__: attention}),
        ):
            for enabled, op_available, layout, kv, expected in (
                (True, True, "BSND", key, registered),
                (False, True, "BSND", key, native),
                (True, False, "BSND", key, native),
                (True, True, "TND", key, native),
                (True, True, "BSND", key[:, :64], native),
            ):
                npu_ops = SimpleNamespace()
                if op_available:
                    npu_ops.sgl_sparse_flash_attention = object()
                with (
                    self.subTest(
                        enabled=enabled,
                        op_available=op_available,
                        layout=layout,
                        page=kv.shape[1],
                    ),
                    dsa_mod.envs.SGLANG_NPU_DSA_COALESCED_DMA.override(enabled),
                    patch.object(torch.ops, "npu", npu_ops),
                ):
                    self.assertIs(
                        backend._get_unquantized_sparse_attention(
                            query, kv, indices, layout
                        ),
                        expected,
                    )

    def test_kpool_provider_dispatch(self):
        native, registered = MagicMock(), MagicMock()
        attention = _module(
            "sgl_kernel_npu.operators.attention", sparse_flash_attention=registered
        )
        available = MagicMock()
        registry = _module(
            "sgl_kernel_npu.operators.utils.registry", list_impls=available
        )
        backend = object.__new__(AscendDSAAttnBackend)
        backend.qk_rope_head_dim = 0
        backend.dsa_index_kpool = 4
        key = torch.empty((5, 128, 1, 512), dtype=torch.bfloat16, device="meta")
        with (
            patch.object(dsa_mod, "is_npu_arch35", return_value=True),
            patch.object(
                ascend_mod.torch_npu, "npu_sparse_flash_attention", native, create=True
            ),
            patch.object(
                torch.ops, "npu", SimpleNamespace(sgl_sparse_flash_attention=object())
            ),
            dsa_mod.envs.SGLANG_NPU_DSA_COALESCED_DMA.override(True),
            patch.dict(sys.modules, {m.__name__: m for m in (attention, registry)}),
        ):
            for bucket, width, draft, enabled, provider_present, expected in (
                (1, 5, False, True, True, "ascendc_kpool_decode"),
                (8, 5, False, True, True, "ascendc_kpool_decode"),
                (32, 5, False, True, True, "ascendc_kpool_decode"),
                (128, 5, False, True, True, "ascendc_kpool_decode"),
                (16, 5, False, True, False, None),
                (16, 5, False, False, True, None),
                (8, 6, False, True, True, None),
                (16, 5, True, True, True, None),
                (1, 1, True, True, True, None),
                (1, 1, False, True, True, "native"),
            ):
                with (
                    self.subTest(
                        bucket=bucket, width=width, draft=draft, expected=expected
                    ),
                    dsa_mod.envs.SGLANG_NPU_DSA_KPOOL_STRIDED_DMA.override(enabled),
                ):
                    backend.is_draft_worker = draft
                    available.return_value = (
                        ("ascendc", "ascendc_kpool_decode")
                        if provider_present
                        else ("ascendc",)
                    )
                    query = torch.empty(
                        (bucket, width, 8, 512), dtype=torch.bfloat16, device="meta"
                    )
                    indices = torch.empty(
                        (bucket, width, 1, 2051), dtype=torch.int32, device="meta"
                    )
                    selected = backend._get_unquantized_sparse_attention(
                        query, key, indices, "BSND"
                    )
                    if expected == "native":
                        self.assertIs(selected, native)
                    elif expected is None:
                        self.assertIs(selected, registered)
                    else:
                        selected()
                        registered.assert_called_once_with(impl=expected)
                        registered.reset_mock()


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


def _make_backend(*, kpool=1, page_size=128, drafts=3, step=0, table_rows=8):
    backend = object.__new__(AscendDSAAttnBackend)
    backend.page_size = page_size
    backend.dsa_index_kpool = kpool
    backend.speculative_num_draft_tokens = drafts
    backend.speculative_step_id = step
    backend.forward_metadata = None
    backend.req_to_token_pool = SimpleNamespace(
        req_to_token=torch.arange(table_rows * 64, dtype=torch.int32).view(
            table_rows, 64
        )
    )
    backend.token_to_kv_pool = SimpleNamespace(index_page_size=64)
    # The base __init__ sizes this from the request table width.
    backend.max_kv_len = backend.req_to_token_pool.req_to_token.shape[1]
    return backend


def _make_forward_batch(mode, **overrides) -> Any:
    forward_batch = SimpleNamespace(
        batch_size=2,
        req_pool_indices=torch.tensor([0, 1]),
        forward_mode=mode,
        seq_lens=torch.tensor([4, 5], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([4, 5]),
        extend_seq_lens=torch.tensor([4, 1]),
        spec_info=None,
        out_cache_loc=torch.tensor([0, 1]),
        actual_forward_mode=mode,
        num_padding=0,
        attn_cp_metadata=None,
    )
    for key, value in overrides.items():
        setattr(forward_batch, key, value)
    return forward_batch


class TestInit(CustomTestCase):
    def _build(self, page_size, kpool):
        model_runner: Any = SimpleNamespace(
            model_config=SimpleNamespace(hf_config=SimpleNamespace(index_kpool=kpool))
        )

        def _base_init(self, model_runner, speculative_step_id=0):
            self.page_size = page_size

        with patch.object(AscendAttnBackend, "__init__", _base_init):
            return AscendDSAAttnBackend(model_runner)

    def test_kpool_one_keeps_page_size(self):
        backend = self._build(page_size=128, kpool=1)
        self.assertEqual(backend.page_size, 128)
        self.assertEqual(backend.dsa_index_kpool, 1)
        self.assertTrue(backend.needs_cpu_seq_lens)

    def test_kpool_divides_page_size(self):
        backend = self._build(page_size=128, kpool=4)
        self.assertEqual(backend.page_size, 32)
        self.assertEqual(backend.dsa_index_kpool, 4)

    def test_kpool_must_divide_page_size(self):
        with self.assertRaises(AssertionError):
            self._build(page_size=100, kpool=3)


class TestMetadataDataclasses(CustomTestCase):
    def test_forward_metadata_defaults(self):
        metadata = AscendDSAForwardMetadata()
        self.assertEqual(metadata.page_size, 0)
        self.assertIsNone(metadata.cache_lens_int32)
        self.assertIsNone(metadata.real_page_table)
        self.assertIsNone(metadata.kpool_extend_plan)
        self.assertIsNone(metadata.kpool_write_plan)

    def test_create_forward_metadata_uses_page_size(self):
        backend = _make_backend(page_size=32)
        metadata = backend._create_forward_metadata()
        self.assertIsInstance(metadata, AscendDSAForwardMetadata)
        self.assertEqual(metadata.page_size, 32)

    def test_indexer_metadata_getters(self):
        attn = AscendDSAForwardMetadata(
            page_size=1,
            cache_lens_int32=torch.tensor([4, 5], dtype=torch.int32),
            real_page_table=torch.tensor([[0], [1]], dtype=torch.int32),
        )
        indexer = AscendDSAIndexerMetadata(attn_metadata=attn)
        self.assertIs(indexer.get_seqlens_int32(), attn.cache_lens_int32)
        self.assertIs(indexer.get_page_table_64(), attn.real_page_table)

    def test_indexer_metadata_rejects_unsupported_api(self):
        indexer = AscendDSAIndexerMetadata(attn_metadata=AscendDSAForwardMetadata())
        with self.assertRaises(NotImplementedError):
            indexer.get_seqlens_expanded()
        with self.assertRaises(NotImplementedError):
            indexer.get_page_table_1()
        with self.assertRaises(NotImplementedError):
            indexer.get_token_to_batch_idx()
        with self.assertRaises(NotImplementedError):
            indexer.topk_transform(torch.zeros(1), 2)

    def test_indexer_metadata_getters_require_core_fields(self):
        indexer = AscendDSAIndexerMetadata(attn_metadata=AscendDSAForwardMetadata())
        with self.assertRaises(AssertionError):
            indexer.get_seqlens_int32()
        with self.assertRaises(AssertionError):
            indexer.get_page_table_64()

    def test_multi_step_draft_backend_uses_dsa_backend(self):
        self.assertIs(
            AscendDSAAttnMultiStepDraftBackend.backend_cls, AscendDSAAttnBackend
        )


class TestQueryLensDevice(CustomTestCase):
    def setUp(self):
        self.backend = _make_backend(drafts=3)

    def test_target_verify(self):
        lens = self.backend._query_lens_device(
            _make_forward_batch(ForwardMode.TARGET_VERIFY)
        )
        self.assertTrue(torch.equal(lens, torch.tensor([3, 3], dtype=torch.int32)))

    def test_draft_extend_v2(self):
        lens = self.backend._query_lens_device(
            _make_forward_batch(ForwardMode.DRAFT_EXTEND_V2)
        )
        self.assertTrue(torch.equal(lens, torch.tensor([3, 3], dtype=torch.int32)))

    def test_extend_uses_extend_seq_lens(self):
        lens = self.backend._query_lens_device(_make_forward_batch(ForwardMode.EXTEND))
        self.assertTrue(torch.equal(lens, torch.tensor([4, 1], dtype=torch.int32)))

    def test_decode_is_one_per_request(self):
        lens = self.backend._query_lens_device(_make_forward_batch(ForwardMode.DECODE))
        self.assertTrue(torch.equal(lens, torch.tensor([1, 1], dtype=torch.int32)))

    def test_decode_with_padding_zeroes_tail(self):
        lens = self.backend._query_lens_device(
            _make_forward_batch(ForwardMode.DECODE, num_padding=1)
        )
        self.assertTrue(torch.equal(lens, torch.tensor([1, 0], dtype=torch.int32)))

    def test_idle_zeroes_all_rows(self):
        lens = self.backend._query_lens_device(
            _make_forward_batch(ForwardMode.IDLE, actual_forward_mode=ForwardMode.IDLE)
        )
        self.assertTrue(torch.equal(lens, torch.tensor([0, 0], dtype=torch.int32)))


class TestCacheLensAndMaxKvLen(CustomTestCase):
    def setUp(self):
        self.backend = _make_backend(drafts=3, step=1)

    def test_target_verify_adds_draft_tokens(self):
        forward_batch = _make_forward_batch(ForwardMode.TARGET_VERIFY)
        self.assertTrue(
            torch.equal(
                self.backend._cache_lens_device(forward_batch),
                torch.tensor([7, 8], dtype=torch.int32),
            )
        )
        self.assertEqual(self.backend._batch_max_kv_len(forward_batch), 8)

    def test_decode_with_spec_info_adds_step(self):
        forward_batch = _make_forward_batch(
            ForwardMode.DECODE, spec_info=SimpleNamespace()
        )
        self.assertTrue(
            torch.equal(
                self.backend._cache_lens_device(forward_batch),
                torch.tensor([6, 7], dtype=torch.int32),
            )
        )
        self.assertEqual(self.backend._batch_max_kv_len(forward_batch), 7)

    def test_plain_decode_passes_through(self):
        forward_batch = _make_forward_batch(ForwardMode.DECODE)
        self.assertTrue(
            torch.equal(
                self.backend._cache_lens_device(forward_batch),
                torch.tensor([4, 5], dtype=torch.int32),
            )
        )
        self.assertEqual(self.backend._batch_max_kv_len(forward_batch), 5)


class TestInitializeDsaMetadata(CustomTestCase):
    def test_kpool_one_decode_sets_page_table_only(self):
        backend = _make_backend(kpool=1, page_size=1)
        backend.forward_metadata = AscendDSAForwardMetadata(page_size=1)
        backend._initialize_dsa_metadata(_make_forward_batch(ForwardMode.DECODE))

        metadata = backend.forward_metadata
        self.assertIsNotNone(metadata.cache_lens_int32)
        self.assertTrue(
            torch.equal(
                metadata.cache_lens_int32, torch.tensor([4, 5], dtype=torch.int32)
            )
        )
        # page_size=1, max_kv_len=5 -> one column per token.
        self.assertIsNotNone(metadata.real_page_table)
        self.assertEqual(metadata.real_page_table.shape, (2, 5))
        self.assertIsNone(metadata.kpool_extend_plan)
        self.assertIsNone(metadata.pool_query_ends)

    def test_capture_allocates_padded_page_table(self):
        backend = _make_backend(kpool=1, page_size=1)
        backend.forward_metadata = AscendDSAForwardMetadata(page_size=1)
        backend._initialize_dsa_metadata(
            _make_forward_batch(ForwardMode.DECODE), capture=True
        )
        # max_num_pages grows to the full request table width.
        metadata = backend.forward_metadata
        self.assertIsNotNone(metadata.real_page_table)
        self.assertEqual(metadata.real_page_table.shape, (2, 64))

    def test_extend_builds_kpool_extend_plan(self):
        backend = _make_backend(kpool=4, page_size=4)
        backend.forward_metadata = AscendDSAForwardMetadata(page_size=4)
        plan = SimpleNamespace(kpool_extend_plan="extend_plan")
        with patch.object(
            dsa_mod, "init_kpool_extend_metadata", MagicMock(return_value=plan)
        ) as build:
            backend._initialize_dsa_metadata(_make_forward_batch(ForwardMode.EXTEND))

        metadata = backend.forward_metadata
        self.assertEqual(metadata.kpool_extend_plan, "extend_plan")
        self.assertIsNone(metadata.kpool_write_plan)
        # Pooled-key metadata is derived from cache lengths.
        self.assertIsNotNone(metadata.pool_query_ends)
        self.assertIsNotNone(metadata.pool_key_lens)
        self.assertIsNotNone(metadata.pool_tail_lens)
        self.assertTrue(
            torch.equal(
                metadata.pool_query_ends, torch.tensor([4, 5], dtype=torch.int64)
            )
        )
        self.assertTrue(
            torch.equal(metadata.pool_key_lens, torch.tensor([1, 1], dtype=torch.int64))
        )
        self.assertTrue(
            torch.equal(
                metadata.pool_tail_lens, torch.tensor([0, 1], dtype=torch.int64)
            )
        )
        self.assertEqual(build.call_args.kwargs["kpool"], 4)

    def test_target_verify_builds_write_plan_and_updates_mtp(self):
        backend = _make_backend(kpool=4, page_size=4)
        backend.forward_metadata = AscendDSAForwardMetadata(page_size=4)
        plan = SimpleNamespace(kpool_write_plan="write_plan")
        backend._mtp_update_metadata = MagicMock()
        with patch.object(
            dsa_mod, "init_kpool_write_plan_capture", MagicMock(return_value=plan)
        ) as build:
            backend._initialize_dsa_metadata(
                _make_forward_batch(ForwardMode.TARGET_VERIFY)
            )
        self.assertEqual(backend.forward_metadata.kpool_write_plan, "write_plan")
        self.assertFalse(build.call_args.kwargs["is_v2"])
        backend._mtp_update_metadata.assert_called_once()

    def test_draft_extend_v2_marks_v2(self):
        backend = _make_backend(kpool=4, page_size=4)
        backend.forward_metadata = AscendDSAForwardMetadata(page_size=4)
        backend._mtp_update_metadata = MagicMock()
        with patch.object(
            dsa_mod,
            "init_kpool_write_plan_capture",
            MagicMock(return_value=SimpleNamespace(kpool_write_plan="p")),
        ) as build:
            backend._initialize_dsa_metadata(
                _make_forward_batch(ForwardMode.DRAFT_EXTEND_V2)
            )
        self.assertTrue(build.call_args.kwargs["is_v2"])

    def test_decode_with_kpool_skips_write_plans(self):
        backend = _make_backend(kpool=4, page_size=4)
        backend.forward_metadata = AscendDSAForwardMetadata(page_size=4)
        backend._mtp_update_metadata = MagicMock()
        with (
            patch.object(dsa_mod, "init_kpool_extend_metadata") as extend_build,
            patch.object(dsa_mod, "init_kpool_write_plan_capture") as write_build,
        ):
            backend._initialize_dsa_metadata(_make_forward_batch(ForwardMode.DECODE))
        extend_build.assert_not_called()
        write_build.assert_not_called()
        backend._mtp_update_metadata.assert_not_called()


class TestReplayDsaMetadata(CustomTestCase):
    def _captured_metadata(self, kpool):
        return AscendDSAForwardMetadata(
            page_size=1,
            cache_lens_int32=torch.zeros(2, dtype=torch.int32),
            real_page_table=torch.zeros(2, 8, dtype=torch.int32),
            pool_query_ends=torch.zeros(2, dtype=torch.int64),
            pool_key_lens=torch.zeros(2, dtype=torch.int64),
            pool_tail_lens=torch.zeros(2, dtype=torch.int64),
            pool_page_table=torch.zeros(2, 2, dtype=torch.int32),
        )

    def test_replay_refreshes_core_metadata(self):
        backend = _make_backend(kpool=1, page_size=1)
        backend.forward_metadata = self._captured_metadata(kpool=1)
        backend._replay_dsa_metadata(_make_forward_batch(ForwardMode.DECODE))
        metadata = backend.forward_metadata
        self.assertIsInstance(metadata, AscendDSAForwardMetadata)
        self.assertIsNotNone(metadata.cache_lens_int32)
        self.assertTrue(
            torch.equal(
                metadata.cache_lens_int32,
                torch.tensor([4, 5], dtype=torch.int32),
            )
        )

    def test_replay_refreshes_pool_metadata_for_target_verify(self):
        backend = _make_backend(kpool=4, page_size=1)
        backend.forward_metadata = self._captured_metadata(kpool=4)
        backend._mtp_update_metadata = MagicMock()
        backend._replay_dsa_metadata(_make_forward_batch(ForwardMode.TARGET_VERIFY))
        # cache_lens [4, 5] + 3 draft tokens -> [7, 8] // 4 -> [1, 2].
        metadata = backend.forward_metadata
        self.assertIsInstance(metadata, AscendDSAForwardMetadata)
        self.assertIsNotNone(metadata.pool_key_lens)
        self.assertTrue(
            torch.equal(
                metadata.pool_key_lens,
                torch.tensor([1, 2], dtype=torch.int64),
            )
        )
        backend._mtp_update_metadata.assert_called_once()

    def test_replay_extend_skips_mtp_update(self):
        backend = _make_backend(kpool=4, page_size=1)
        backend.forward_metadata = self._captured_metadata(kpool=4)
        backend._mtp_update_metadata = MagicMock()
        backend._replay_dsa_metadata(_make_forward_batch(ForwardMode.EXTEND))
        backend._mtp_update_metadata.assert_not_called()

    def test_page_starts_across_steps_and_replays(self):
        device = "npu" if hasattr(torch, "npu") and torch.npu.is_available() else "cpu"
        for page_size in (64, 128):
            backend = _make_backend(kpool=4, page_size=page_size, drafts=6)
            # Give each logical page a separate physical page ID. Slot 0 is
            # the padding slot and the live slots arrive in shuffled order.
            table = torch.arange(
                8 * 8 * page_size, dtype=torch.int32, device=device
            ).view(8, -1)
            backend.req_to_token_pool.req_to_token = table
            metadata = self._captured_metadata(kpool=4)
            backend.forward_metadata = metadata
            buffer_names = (
                "cache_lens_int32",
                "real_page_table",
                "pool_query_ends",
                "pool_key_lens",
                "pool_tail_lens",
                "pool_page_table",
            )
            for name in buffer_names:
                setattr(metadata, name, getattr(metadata, name).to(device))
            buffers = [getattr(metadata, name) for name in buffer_names]
            pointers = [buffer.data_ptr() for buffer in buffers]

            for slots, lens, padding, spec_step in (
                ([6, 2], [page_size - 1, page_size], 0, None),
                ([3, 7], [page_size + 1, 2 * page_size + 1], 0, None),
                ([5, 0], [page_size - 2, 1], 1, 0),
                ([5, 0], [page_size - 2, 1], 1, 1),
                ([5, 0], [page_size - 2, 1], 1, 2),
                ([5, 0], [page_size - 2, 1], 1, 3),
                ([5, 0], [page_size - 2, 1], 1, 4),
                ([2, 6], [1, page_size - 1], 0, None),
                ([0, 0], [0, 0], 2, None),
            ):
                with self.subTest(
                    page_size=page_size, lens=lens, slots=slots, step=spec_step
                ):
                    row_ids = torch.tensor(slots, device=device)
                    lens_cpu = torch.tensor(lens, dtype=torch.int32)
                    spec_info = None if spec_step is None else SimpleNamespace()
                    backend.speculative_step_id = spec_step or 0
                    lengths = lens_cpu.to(device)
                    effective_lengths = lengths + (
                        0 if spec_step is None else spec_step + 1
                    )
                    max_len = max(
                        1, max(lens) + (0 if spec_step is None else spec_step + 1)
                    )
                    selected_tokens = table[row_ids, :max_len]
                    expected_pages = (selected_tokens[:, ::page_size] // page_size).to(
                        torch.int32
                    )
                    expected_table = metadata.real_page_table.clone()
                    expected_table[:, : expected_pages.shape[1]] = expected_pages
                    backend._replay_dsa_metadata(
                        _make_forward_batch(
                            ForwardMode.DECODE,
                            req_pool_indices=row_ids,
                            seq_lens=lengths,
                            seq_lens_cpu=lens_cpu,
                            num_padding=padding,
                            spec_info=spec_info,
                        )
                    )
                    torch.testing.assert_close(metadata.real_page_table, expected_table)
                    torch.testing.assert_close(
                        metadata.pool_page_table, expected_table[:, ::4] // 4
                    )
                    torch.testing.assert_close(
                        metadata.cache_lens_int32, effective_lengths
                    )
                    torch.testing.assert_close(
                        metadata.pool_key_lens, (effective_lengths // 4).long()
                    )
                    torch.testing.assert_close(
                        metadata.pool_tail_lens, (effective_lengths % 4).long()
                    )
                    torch.testing.assert_close(
                        metadata.pool_query_ends,
                        torch.arange(1, 3, device=device).clamp_max(2 - padding),
                    )
                    self.assertEqual(
                        [getattr(metadata, name).data_ptr() for name in buffer_names],
                        pointers,
                    )


class TestMtpUpdateMetadata(CustomTestCase):
    def test_target_verify_write_start_is_seq_len(self):
        backend = _make_backend(kpool=4, page_size=4, drafts=3)
        backend.forward_metadata = AscendDSAForwardMetadata(
            page_size=4, real_page_table=torch.zeros(2, 2, dtype=torch.int32)
        )
        with patch.object(dsa_mod, "update_kpool_write_plan") as update:
            backend._mtp_update_metadata(_make_forward_batch(ForwardMode.TARGET_VERIFY))
        kwargs = update.call_args.kwargs
        self.assertTrue(
            torch.equal(kwargs["write_start"], torch.tensor([4, 5], dtype=torch.int32))
        )
        self.assertIsNone(kwargs["effective_n_per_batch"])

    def test_draft_extend_v2_shifts_write_start_and_passes_accepts(self):
        backend = _make_backend(kpool=4, page_size=4, drafts=3)
        backend.forward_metadata = AscendDSAForwardMetadata(
            page_size=4, real_page_table=torch.zeros(2, 2, dtype=torch.int32)
        )
        accepts = torch.tensor([3, 2], dtype=torch.int32)
        forward_batch = _make_forward_batch(
            ForwardMode.DRAFT_EXTEND_V2,
            spec_info=SimpleNamespace(num_accept_tokens=accepts),
        )
        with patch.object(dsa_mod, "update_kpool_write_plan") as update:
            backend._mtp_update_metadata(forward_batch)
        kwargs = update.call_args.kwargs
        self.assertTrue(
            torch.equal(kwargs["write_start"], torch.tensor([1, 2], dtype=torch.int32))
        )
        self.assertIs(kwargs["effective_n_per_batch"], accepts)


class TestInitAndGetIndexer(CustomTestCase):
    def test_eager_init_delegates_to_base_then_initializes(self):
        backend = _make_backend()
        backend._initialize_dsa_metadata = MagicMock()
        with patch.object(AscendAttnBackend, "init_forward_metadata") as base:
            backend.init_forward_metadata(_make_forward_batch(ForwardMode.DECODE))
        base.assert_called_once()
        backend._initialize_dsa_metadata.assert_called_once()

    def test_out_graph_capture_initializes(self):
        backend = _make_backend()
        backend._initialize_dsa_metadata = MagicMock()
        backend._replay_dsa_metadata = MagicMock()
        with patch.object(AscendAttnBackend, "init_forward_metadata_out_graph") as base:
            backend.init_forward_metadata_out_graph(
                _make_forward_batch(ForwardMode.DECODE), in_capture=True
            )
        base.assert_called_once()
        self.assertTrue(backend._initialize_dsa_metadata.call_args.kwargs["capture"])
        backend._replay_dsa_metadata.assert_not_called()

    def test_out_graph_replay_calls_replay(self):
        backend = _make_backend()
        backend._initialize_dsa_metadata = MagicMock()
        backend._replay_dsa_metadata = MagicMock()
        with patch.object(AscendAttnBackend, "init_forward_metadata_out_graph"):
            backend.init_forward_metadata_out_graph(
                _make_forward_batch(ForwardMode.DECODE), in_capture=False
            )
        backend._replay_dsa_metadata.assert_called_once()
        backend._initialize_dsa_metadata.assert_not_called()

    def test_cuda_graph_metadata_clones_seq_lens(self):
        backend = _make_backend()
        base_metadata = AscendDSAForwardMetadata(page_size=1)
        seq_lens = torch.tensor([4, 5], dtype=torch.int32)
        with patch.object(
            AscendAttnBackend,
            "_init_cuda_graph_metadata",
            MagicMock(return_value=base_metadata),
        ):
            metadata = backend._init_cuda_graph_metadata(
                2, ForwardMode.DECODE, seq_lens
            )
        self.assertIs(metadata, base_metadata)
        self.assertIsNotNone(metadata.seq_lens)
        self.assertTrue(torch.equal(metadata.seq_lens, seq_lens))
        self.assertIsNot(metadata.seq_lens, seq_lens)

    def test_bsnd_metadata_depends_on_layout_not_bucket(self):
        backend = _make_backend(kpool=4, page_size=128, drafts=5)
        backend.dsa_dcp_target = False
        backend.qk_rope_head_dim = 0
        backend.kv_cache_dtype = torch.bfloat16
        with (
            patch.object(dsa_mod, "is_npu_arch35", return_value=True),
            dsa_mod.envs.SGLANG_NPU_DSA_VERIFY_BSND.override(True),
            dsa_mod.envs.SGLANG_NPU_DSA_DRAFT_BSND.override(True),
        ):
            for bucket in (1, 4, 8, 32, 128):
                for draft, mode, width in (
                    (False, ForwardMode.TARGET_VERIFY, 5),
                    (True, ForwardMode.DECODE, 1),
                    (True, ForwardMode.DRAFT_EXTEND_V2, 5),
                    (False, ForwardMode.DECODE, None),
                ):
                    backend.is_draft_worker = draft
                    base = AscendDSAForwardMetadata(
                        actual_seq_lengths_q=torch.arange(
                            1, bucket + 1, dtype=torch.int32
                        )
                    )
                    with (
                        self.subTest(bucket=bucket, mode=mode),
                        patch.object(
                            AscendAttnBackend,
                            "_init_cuda_graph_metadata",
                            return_value=base,
                        ),
                    ):
                        meta = backend._init_cuda_graph_metadata(
                            bucket, mode, torch.ones(bucket, dtype=torch.int32)
                        )
                        if width is None:
                            self.assertIsNone(meta.dsa_verify_bsnd_query_lengths)
                        else:
                            self.assertTrue(
                                torch.equal(
                                    meta.dsa_verify_bsnd_query_lengths,
                                    torch.full((bucket,), width, dtype=torch.int32),
                                )
                            )

    def test_get_indexer_metadata_returns_adapter(self):
        backend = _make_backend()
        backend.forward_metadata = AscendDSAForwardMetadata(page_size=1)
        indexer = backend.get_indexer_metadata(
            0, _make_forward_batch(ForwardMode.DECODE)
        )
        self.assertIsInstance(indexer, AscendDSAIndexerMetadata)
        self.assertIs(indexer.attn_metadata, backend.forward_metadata)

    def test_get_indexer_metadata_requires_initialized_metadata(self):
        backend = _make_backend()
        backend.forward_metadata = None
        with self.assertRaises(RuntimeError):
            backend.get_indexer_metadata(0, _make_forward_batch(ForwardMode.DECODE))


class TestFusedDraftMetadataDispatch(CustomTestCase):
    def make_backend(self, steps, drafts, topk=1):
        model_runner = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(model_type="glm5_next_text")
            )
        )
        table = torch.zeros((9, 512), dtype=torch.int32)

        def make_attention(_, speculative_step_id):
            return SimpleNamespace(
                speculative_step_id=speculative_step_id,
                speculative_num_draft_tokens=drafts,
                needs_cpu_seq_lens=True,
                page_size=128,
                dsa_index_kpool=4,
                kv_cache_dtype=torch.bfloat16,
                qk_rope_head_dim=0,
                attn_cp_size=1,
                dsa_dcp_target=False,
                is_hybrid_swa=False,
                use_sliding_window_kv_pool=False,
                use_flash_mla=False,
                use_paged_mtp=False,
                use_quant_flash_attn=False,
                req_to_token_pool=SimpleNamespace(req_to_token=table),
                graph_metadata={},
                init_forward_metadata_out_graph=MagicMock(),
            )

        with (
            patch.object(
                AscendDSAAttnMultiStepDraftBackend,
                "backend_cls",
                MagicMock(side_effect=make_attention),
            ),
            patch.object(dsa_mod, "is_npu_arch35", return_value=True),
            dsa_mod.envs.SGLANG_NPU_DSA_FUSED_DRAFT_METADATA.override(True),
        ):
            return AscendDSAAttnMultiStepDraftBackend(model_runner, topk, steps)

    def test_capture_replay_uses_only_backends_with_draft_forward(self):
        refresh = MagicMock()
        module = _module(
            f"{dsa_mod.__package__}.dsa_draft_metadata",
            destination_buffers=lambda metadata: metadata.buffers,
            refresh_draft_metadata=refresh,
        )
        with patch.dict(sys.modules, {module.__name__: module}):
            for steps in (2, 4, 5, 7):
                for bucket in (1, 8):
                    with self.subTest(draft_width=steps + 1, bucket=bucket):
                        multi = self.make_backend(steps, steps + 1)
                        captured = []
                        for backend in multi.attn_backends[:-1]:
                            meta = SimpleNamespace(
                                buffers=(
                                    torch.zeros(bucket),
                                    torch.zeros(bucket),
                                    torch.zeros(bucket, 4),
                                    torch.zeros(bucket, 4),
                                )
                            )
                            backend.graph_metadata[bucket] = meta
                            captured.append(meta)

                        batch = _make_forward_batch(
                            ForwardMode.DECODE,
                            batch_size=bucket,
                            req_pool_indices=torch.arange(bucket - 1, -1, -1),
                            seq_lens=torch.full((bucket,), 127, dtype=torch.int32),
                            seq_lens_cpu=torch.full((bucket,), 127, dtype=torch.int32),
                            seq_lens_sum=127 * bucket,
                            spec_info=object(),
                            ragged_verify_layout=None,
                        )
                        multi.init_forward_metadata_out_graph(batch, in_capture=True)
                        multi.init_forward_metadata_out_graph(batch)
                        batch.forward_mode = ForwardMode.IDLE
                        multi.init_forward_metadata_out_graph(batch)

                        self.assertEqual(refresh.call_count, 2)
                        for call, active in zip(
                            refresh.call_args_list, (bucket, 0), strict=True
                        ):
                            buffers, slots, lengths, _, max_len, real_batch = call.args
                            self.assertEqual(len(buffers), steps - 1)
                            for row, meta in zip(buffers, captured, strict=True):
                                self.assertIs(row, meta.buffers)
                            torch.testing.assert_close(slots, batch.req_pool_indices)
                            torch.testing.assert_close(lengths, batch.seq_lens)
                            self.assertEqual((max_len, real_batch), (127, active))
                        refresh.reset_mock()

                        for backend, meta in zip(
                            multi.attn_backends[:-1], captured, strict=True
                        ):
                            backend.init_forward_metadata_out_graph.assert_called_once()
                            self.assertIs(backend.forward_metadata, meta)
                            self.assertTrue(backend.graph_mode)
                        multi.attn_backends[
                            -1
                        ].init_forward_metadata_out_graph.assert_not_called()

    def test_fuse_only_nonempty_single_chain(self):
        for steps, drafts, topk in ((1, 2, 1), (4, 6, 1), (5, 6, 2)):
            with self.subTest(steps=steps, drafts=drafts, topk=topk):
                self.assertFalse(
                    self.make_backend(steps, drafts, topk)._fused_draft_metadata
                )


if __name__ == "__main__":
    unittest.main()
