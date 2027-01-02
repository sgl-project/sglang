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


class TestGetTopkNpu(CustomTestCase):
    def test_fp8_query_descale_keeps_token_and_head_axes(self):
        from sglang.srt.mem_cache.kv_cache_dtype import QUANT_MODE_TOKEN_FP8

        pool = _FakePool()
        pool.indexer_quant_mode = QUANT_MODE_TOKEN_FP8
        pool.indexer_hadamard_128 = torch.eye(128, dtype=torch.bfloat16)
        pool.index_k_store_dtype = torch.float8_e4m3fn
        pool.index_k_scale_dtype = torch.float32
        pool.index_k = torch.zeros(2, 4, 1, 128, dtype=pool.index_k_store_dtype)
        k_scale = torch.ones(2, 4, 1)
        pool.get_index_k_scale_buffer = MagicMock(return_value=k_scale)
        # A single head must survive removal of the trailing scale dimension.
        query = torch.zeros(2, 1, 128, dtype=torch.bfloat16)
        weights = torch.ones(2, 1)
        scales = torch.tensor([0.5, 0.25])
        metadata = _indexer(_make_metadata(pool_query_ends=torch.tensor([1, 2])))
        indexer = MagicMock()
        indexer.prepare_pool_key_indexer_inputs.side_effect = lambda *args: args
        indexer.pool_key_indexer.return_value = (torch.zeros(2, 2), None)
        indexer.pack_pool_key_indexer_indices.return_value = torch.zeros(2, 11)
        with (
            patch.dict(sys.modules, {"sgl_kernel_npu.operators.indexer": indexer}),
            patch.object(dsa_mod, "get_token_to_kv_pool", return_value=pool),
            patch.object(
                torch.ops.npu,
                "npu_dynamic_quant",
                create=True,
                return_value=(query.to(torch.float8_e4m3fn), scales),
            ),
        ):
            _get_topk_npu(0, query, weights, torch.tensor([3, 4]), metadata, 8, 4)

        kwargs = indexer.pool_key_indexer.call_args.kwargs
        self.assertEqual(kwargs["quant_mode"], 0)
        torch.testing.assert_close(kwargs["q_descale"], scales.view(2, 1))
        self.assertIs(kwargs["k_descale"], k_scale)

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
        forward_batch = _forward_batch(out_cache_loc=torch.arange(8))
        key = torch.arange(8 * 8).reshape(8, 8)
        score = torch.arange(8 * 2).reshape(8, 2)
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
                key=key,
                gate_score=score,
                forward_batch=forward_batch,
                layer_id=2,
                metadata=metadata,
                compress_ape=torch.zeros(8),
            )
        kwargs = kernel.call_args.kwargs
        self.assertIs(kwargs["index_k_cache"], pool.index_k)
        self.assertIs(kwargs["tail_k"], pool.tail_k)
        self.assertEqual(kwargs["num_draft_tokens"], 3)
        self.assertTrue(torch.equal(kwargs["key"], key[:6]))
        self.assertTrue(torch.equal(kwargs["score"], score[:6]))
        self.assertTrue(torch.equal(kwargs["out_cache_loc"], torch.arange(6)))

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
            req_pool_indices=torch.tensor([0, 1]),
            req_pool_indices_cpu=None,
            out_cache_loc=torch.tensor([0, 1]),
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
    backend.req_to_token = backend.req_to_token_pool.req_to_token
    backend.token_to_kv_pool = SimpleNamespace(index_page_size=64)
    backend.graph_mode = False
    backend.graph_metadata = {}
    # The base __init__ sizes this from the request table width.
    backend.max_kv_len = backend.req_to_token_pool.req_to_token.shape[1]
    return backend


def _make_forward_batch(mode, **overrides) -> Any:
    forward_batch = SimpleNamespace(
        batch_size=2,
        req_pool_indices=torch.tensor([0, 1]),
        req_pool_indices_cpu=None,
        forward_mode=mode,
        seq_lens=torch.tensor([4, 5], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([4, 5]),
        extend_seq_lens=torch.tensor([4, 1]),
        extend_seq_lens_cpu=None,
        extend_prefix_lens_cpu=None,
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
    def _build(
        self,
        page_size,
        kpool,
        *,
        dsa_dcp_target=False,
        use_fias_v2_bsnd=False,
    ):
        model_runner: Any = SimpleNamespace(
            model_config=SimpleNamespace(hf_config=SimpleNamespace(index_kpool=kpool))
        )

        def _base_init(self, model_runner, speculative_step_id=0):
            self.page_size = page_size
            self.dsa_dcp_target = dsa_dcp_target
            self.use_fias_v2_bsnd = use_fias_v2_bsnd
            self.needs_cpu_seq_lens = True

        with patch.object(AscendAttnBackend, "__init__", _base_init):
            return AscendDSAAttnBackend(model_runner)

    def test_kpool_one_keeps_page_size(self):
        backend = self._build(page_size=128, kpool=1)
        self.assertEqual(backend.page_size, 128)
        self.assertEqual(backend.dsa_index_kpool, 1)
        self.assertFalse(backend.needs_cpu_seq_lens)

    def test_kpool_divides_page_size(self):
        backend = self._build(page_size=128, kpool=4)
        self.assertEqual(backend.page_size, 32)
        self.assertEqual(backend.dsa_index_kpool, 4)
        self.assertFalse(backend.needs_cpu_seq_lens)

    def test_kpool_must_divide_page_size(self):
        with self.assertRaises(AssertionError):
            self._build(page_size=100, kpool=3)

    def test_dspark_fias_flag_allows_init_and_rejects_dense_mtp(self):
        backend = self._build(page_size=128, kpool=4, use_fias_v2_bsnd=True)
        self.assertFalse(backend.needs_cpu_seq_lens)
        with self.assertRaises(NotImplementedError):
            backend.forward_mtp(
                None,
                None,
                None,
                None,
                _forward_batch(),
                save_kv_cache=False,
            )

    def test_dcp_target_rejected(self):
        with self.assertRaises(NotImplementedError):
            self._build(page_size=128, kpool=4, dsa_dcp_target=True)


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
        self.backend = _make_backend(kpool=4, page_size=4, drafts=3)

    def _query_ends(self, forward_batch):
        with (
            patch.object(
                dsa_mod,
                "init_kpool_extend_metadata",
                MagicMock(return_value=SimpleNamespace(kpool_extend_plan="ext")),
            ),
            patch.object(
                dsa_mod,
                "init_kpool_write_plan_capture",
                MagicMock(return_value=SimpleNamespace(kpool_write_plan="wr")),
            ),
            patch.object(dsa_mod, "update_kpool_write_plan"),
        ):
            self.backend.init_forward_metadata(forward_batch)
        return self.backend.forward_metadata.pool_query_ends

    def test_target_verify(self):
        ends = self._query_ends(_make_forward_batch(ForwardMode.TARGET_VERIFY))
        self.assertTrue(torch.equal(ends, torch.tensor([3, 6], dtype=torch.int64)))

    def test_draft_extend_v2(self):
        ends = self._query_ends(
            _make_forward_batch(
                ForwardMode.DRAFT_EXTEND_V2,
                spec_info=SimpleNamespace(
                    num_accept_tokens=torch.tensor([3, 2], dtype=torch.int32)
                ),
            )
        )
        self.assertTrue(torch.equal(ends, torch.tensor([3, 6], dtype=torch.int64)))

    def test_extend_uses_extend_seq_lens(self):
        ends = self._query_ends(_make_forward_batch(ForwardMode.EXTEND))
        self.assertTrue(torch.equal(ends, torch.tensor([4, 5], dtype=torch.int64)))

    def test_decode_is_one_per_request(self):
        ends = self._query_ends(_make_forward_batch(ForwardMode.DECODE))
        self.assertTrue(torch.equal(ends, torch.tensor([1, 2], dtype=torch.int64)))

    def test_decode_with_padding_zeroes_tail(self):
        ends = self._query_ends(_make_forward_batch(ForwardMode.DECODE, num_padding=1))
        self.assertTrue(torch.equal(ends, torch.tensor([1, 1], dtype=torch.int64)))

    def test_idle_zeroes_all_rows(self):
        ends = self._query_ends(
            _make_forward_batch(ForwardMode.IDLE, actual_forward_mode=ForwardMode.IDLE)
        )
        self.assertTrue(torch.equal(ends, torch.tensor([0, 0], dtype=torch.int64)))


class TestCacheLensAndMaxKvLen(CustomTestCase):
    def setUp(self):
        self.backend = _make_backend(kpool=1, page_size=1, drafts=3, step=1)

    def test_target_verify_adds_draft_tokens(self):
        forward_batch = _make_forward_batch(ForwardMode.TARGET_VERIFY)
        self.backend.init_forward_metadata(forward_batch)
        metadata = self.backend.forward_metadata
        self.assertTrue(
            torch.equal(
                metadata.cache_lens_int32, torch.tensor([7, 8], dtype=torch.int32)
            )
        )
        self.assertEqual(metadata.real_page_table.shape[1], 8)

    def test_decode_with_spec_info_adds_step(self):
        forward_batch = _make_forward_batch(
            ForwardMode.DECODE, spec_info=SimpleNamespace()
        )
        self.backend.init_forward_metadata(forward_batch)
        metadata = self.backend.forward_metadata
        self.assertTrue(
            torch.equal(
                metadata.cache_lens_int32, torch.tensor([6, 7], dtype=torch.int32)
            )
        )
        self.assertEqual(metadata.real_page_table.shape[1], 7)

    def test_plain_decode_passes_through(self):
        forward_batch = _make_forward_batch(ForwardMode.DECODE)
        self.backend.init_forward_metadata(forward_batch)
        metadata = self.backend.forward_metadata
        self.assertTrue(
            torch.equal(
                metadata.cache_lens_int32, torch.tensor([4, 5], dtype=torch.int32)
            )
        )
        self.assertEqual(metadata.real_page_table.shape[1], 5)


class TestInitializeDsaMetadata(CustomTestCase):
    def test_kpool_one_decode_sets_page_table_only(self):
        backend = _make_backend(kpool=1, page_size=1)
        backend.init_forward_metadata(_make_forward_batch(ForwardMode.DECODE))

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
        backend.graph_metadata["block_tables"] = torch.full(
            (8, 64), -99, dtype=torch.int32
        )
        backend.init_forward_metadata_out_graph(
            _make_forward_batch(ForwardMode.DECODE), in_capture=True
        )
        metadata = backend.forward_metadata
        self.assertTrue(backend.graph_mode)
        self.assertIs(backend.graph_metadata[2], metadata)
        self.assertIs(metadata.real_page_table, metadata.block_tables)
        self.assertEqual(metadata.block_tables.shape, (2, 64))
        self.assertTrue(
            torch.equal(
                metadata.block_tables[:, :5],
                backend.req_to_token[:2, :5],
            )
        )
        self.assertTrue(
            torch.equal(
                metadata.block_tables[:, 5:],
                torch.zeros(2, 59, dtype=torch.int32),
            )
        )
        self.assertTrue(
            torch.equal(
                metadata.actual_seq_lengths_q,
                torch.tensor([1, 2], dtype=torch.int32),
            )
        )
        self.assertIs(metadata.seq_lens, metadata.cache_lens_int32)

    def test_mirrorless_uses_max_seq_len_host_bound(self):
        backend = _make_backend(kpool=1, page_size=1)
        backend.init_forward_metadata(
            _make_forward_batch(
                ForwardMode.DECODE,
                seq_lens_cpu=None,
                max_seq_len_host=6,
            )
        )
        metadata = backend.forward_metadata
        self.assertEqual(metadata.real_page_table.shape, (2, 6))
        self.assertTrue(
            torch.equal(
                metadata.cache_lens_int32, torch.tensor([4, 5], dtype=torch.int32)
            )
        )

    def test_extend_builds_kpool_extend_plan(self):
        backend = _make_backend(kpool=4, page_size=4)
        plan = SimpleNamespace(kpool_extend_plan="extend_plan")
        with patch.object(
            dsa_mod, "init_kpool_extend_metadata", MagicMock(return_value=plan)
        ) as build:
            backend.init_forward_metadata(_make_forward_batch(ForwardMode.EXTEND))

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
        plan = SimpleNamespace(kpool_write_plan="write_plan")
        with (
            patch.object(
                dsa_mod, "init_kpool_write_plan_capture", MagicMock(return_value=plan)
            ) as build,
            patch.object(dsa_mod, "update_kpool_write_plan") as update,
        ):
            backend.init_forward_metadata(
                _make_forward_batch(ForwardMode.TARGET_VERIFY)
            )
        self.assertEqual(backend.forward_metadata.kpool_write_plan, "write_plan")
        self.assertFalse(build.call_args.kwargs["is_v2"])
        update.assert_called_once()


class TestReplayDsaMetadata(CustomTestCase):
    def _captured_metadata(self, query_ends=None):
        block_tables = torch.zeros(2, 8, dtype=torch.int32)
        return AscendDSAForwardMetadata(
            page_size=1,
            block_tables=block_tables,
            cache_lens_int32=torch.zeros(2, dtype=torch.int32),
            actual_seq_lengths_q=(
                query_ends
                if query_ends is not None
                else torch.tensor([1, 2], dtype=torch.int32)
            ),
            real_page_table=block_tables,
            pool_query_ends=torch.zeros(2, dtype=torch.int64),
            pool_key_lens=torch.zeros(2, dtype=torch.int64),
            pool_tail_lens=torch.zeros(2, dtype=torch.int64),
            pool_page_table=torch.zeros(2, 2, dtype=torch.int32),
        )

    def test_replay_refreshes_core_metadata(self):
        backend = _make_backend(kpool=1, page_size=1)
        metadata = self._captured_metadata()
        backend.forward_metadata = metadata
        backend.graph_mode = True
        backend._update_dsa_metadata(
            _make_forward_batch(ForwardMode.DECODE), metadata, in_capture=False
        )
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
        metadata = self._captured_metadata(
            query_ends=torch.tensor([3, 6], dtype=torch.int32)
        )
        backend.forward_metadata = metadata
        backend.graph_mode = True
        with patch.object(dsa_mod, "update_kpool_write_plan") as update:
            backend._update_dsa_metadata(
                _make_forward_batch(ForwardMode.TARGET_VERIFY),
                metadata,
                in_capture=False,
            )
        # cache_lens [4, 5] + 3 draft tokens -> [7, 8] // 4 -> [1, 2].
        self.assertIsInstance(metadata, AscendDSAForwardMetadata)
        self.assertIsNotNone(metadata.pool_key_lens)
        self.assertTrue(
            torch.equal(
                metadata.pool_key_lens,
                torch.tensor([1, 2], dtype=torch.int64),
            )
        )
        update.assert_called_once()


class TestMtpUpdateMetadata(CustomTestCase):
    def test_target_verify_write_start_is_seq_len(self):
        backend = _make_backend(kpool=4, page_size=4, drafts=3)
        metadata = AscendDSAForwardMetadata(
            page_size=4, real_page_table=torch.zeros(2, 2, dtype=torch.int32)
        )
        forward_batch = _make_forward_batch(ForwardMode.TARGET_VERIFY)
        metadata.cache_lens_int32 = forward_batch.seq_lens + 3
        with (
            patch.object(
                dsa_mod,
                "init_kpool_write_plan_capture",
                MagicMock(return_value=SimpleNamespace(kpool_write_plan="p")),
            ),
            patch.object(dsa_mod, "update_kpool_write_plan") as update,
        ):
            backend._update_kpool_metadata(
                forward_batch,
                metadata,
                torch.tensor([3, 6], dtype=torch.int32),
                forward_batch.seq_lens,
                width=3,
                is_prefill=False,
                is_verify=True,
                is_draft_extend=False,
                in_capture=False,
            )
        kwargs = update.call_args.kwargs
        self.assertTrue(
            torch.equal(kwargs["write_start"], torch.tensor([4, 5], dtype=torch.int32))
        )
        self.assertIsNone(kwargs["effective_n_per_batch"])

    def test_draft_extend_v2_shifts_write_start_and_passes_accepts(self):
        backend = _make_backend(kpool=4, page_size=4, drafts=3)
        metadata = AscendDSAForwardMetadata(
            page_size=4, real_page_table=torch.zeros(2, 2, dtype=torch.int32)
        )
        accepts = torch.tensor([3, 2], dtype=torch.int32)
        forward_batch = _make_forward_batch(
            ForwardMode.DRAFT_EXTEND_V2,
            spec_info=SimpleNamespace(num_accept_tokens=accepts),
        )
        metadata.cache_lens_int32 = forward_batch.seq_lens
        with (
            patch.object(
                dsa_mod,
                "init_kpool_write_plan_capture",
                MagicMock(return_value=SimpleNamespace(kpool_write_plan="p")),
            ),
            patch.object(dsa_mod, "update_kpool_write_plan") as update,
        ):
            backend._update_kpool_metadata(
                forward_batch,
                metadata,
                torch.tensor([3, 6], dtype=torch.int32),
                forward_batch.seq_lens,
                width=3,
                is_prefill=False,
                is_verify=False,
                is_draft_extend=True,
                in_capture=False,
            )
        kwargs = update.call_args.kwargs
        self.assertTrue(
            torch.equal(kwargs["write_start"], torch.tensor([1, 2], dtype=torch.int32))
        )
        self.assertIs(kwargs["effective_n_per_batch"], accepts)


class TestInitAndGetIndexer(CustomTestCase):
    def test_cuda_graph_metadata_clones_seq_lens(self):
        backend = _make_backend(kpool=1, page_size=1)
        backend.graph_metadata["block_tables"] = torch.zeros(8, 8, dtype=torch.int32)
        seq_lens = torch.tensor([4, 5], dtype=torch.int32)
        backend.init_forward_metadata_out_graph(
            _make_forward_batch(ForwardMode.DECODE, seq_lens=seq_lens),
            in_capture=True,
        )
        metadata = backend.forward_metadata
        self.assertIs(metadata, backend.graph_metadata[2])
        self.assertIsNotNone(metadata.seq_lens)
        self.assertIs(metadata.seq_lens, metadata.cache_lens_int32)
        self.assertTrue(torch.equal(metadata.seq_lens, seq_lens))
        self.assertIsNot(metadata.seq_lens, seq_lens)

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


if __name__ == "__main__":
    unittest.main()
