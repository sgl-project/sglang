"""Unit tests for DeepseekV4AscendAttnBackend."""

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

import sglang.srt.hf_transformers  # noqa: F401
from sglang.srt.speculative.ragged_verify import RaggedVerifyMode
from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=25, suite="extra-a-test-npu")

maybe_stub_npu()

from sglang.srt.hardware_backend.npu.attention import (  # noqa: E402
    ascend_dsv4_backend as dsv4,
)
from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import (  # noqa: E402
    C4IndexerAscendBackendMixin,
    CompressorAscendBackendMixin,
    DeepseekV4AscendAttnBackend,
    DeepseekV4AscendMultiStepDraftBackend,
    LowRatioCompressAscendBackendMixin,
    _build_cycle_state_block_table,
    _loc_pad_value,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import (  # noqa: E402
    NPUDSV4KVLayout,
)
from sglang.srt.model_executor.forward_batch_info import DSV4OutCacheLoc  # noqa: E402
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402


def _pool(backend: DeepseekV4AscendAttnBackend) -> Any:
    """The mocked KV cache the compressor and low-ratio paths access."""
    return backend.token_to_kv_pool


_TOKENS = 4


_HEADS = 1


_DIM = 4


_UNSET = object()


def _cp_mode(*, cp_extend=True, target_verify=False):
    return type(
        "_Mode",
        (),
        {
            "is_context_parallel_extend": lambda self: cp_extend,
            "is_target_verify": lambda self: target_verify,
        },
    )()


def _forward_metadata():
    fm = SimpleNamespace(
        actual_seq_lengths_q=torch.arange(1, _TOKENS + 1, dtype=torch.int32),
        actual_seq_lengths_q_pa=torch.arange(0, _TOKENS + 1, dtype=torch.int32),
        actual_seq_lengths_kv=torch.full((2,), 4, dtype=torch.int32),
        block_tables=torch.zeros(2, 3, dtype=torch.int32),
        swa_page_table=torch.zeros(2, 3, dtype=torch.int32),
        c4_page_table=torch.zeros(2, 2, dtype=torch.int32),
        c128_page_table=None,
        c4_state_page_table=None,
        kernel_metadata={"c1a_metadata": object()},
        c4_topk_indices=None,
        positions_cmp_padding_c4=None,
        positions_cmp_padding_c128=None,
        ori_mask_mode=4,
        ori_win_left=3,
        ori_win_right=0,
        ori_sparse_indices=None,
        ori_topk_length=None,
    )
    return fm


class _Strategy:
    """CP strategy: keep the first and third global rows."""

    cp_size = 2

    def local_q_indices(self, num_tokens, forward_batch):
        return torch.tensor([0, 2], dtype=torch.long)


def _cp_backend(**attrs):
    backend = object.__new__(DeepseekV4AscendAttnBackend)
    backend.forward_metadata = _forward_metadata()
    backend._dsv4_has_c4 = True
    backend._dsv4_has_c128 = False
    backend._dsv4_index_topk = 2
    backend._dsv4_sliding_window_size = 4
    backend._kernel_metadata_from_parts = MagicMock(return_value={"c1a": 1})
    for key, value in attrs.items():
        setattr(backend, key, value)
    return backend


def _forward_batch(*, positions=None, extend_lens=(2, 2), total_seq_lens=4) -> Any:
    return SimpleNamespace(
        forward_mode=_cp_mode(),
        attn_cp_metadata=SimpleNamespace(total_seq_lens=total_seq_lens),
        positions=positions,
        extend_seq_lens_cpu=list(extend_lens),
        out_cache_loc=torch.arange(_TOKENS, dtype=torch.int64),
    )


class TestPrepareDsv4CpMetadata(CustomTestCase):
    def _run(self, backend, batch, strategy=_UNSET):
        if strategy is _UNSET:
            strategy = _Strategy()
        with (
            patch.object(dsv4, "get_cp_strategy", return_value=strategy),
            patch(
                "sglang.srt.layers.cp.padding.pad_local_rows",
                side_effect=lambda positions, meta, dim=0: positions,
            ),
        ):
            backend.prepare_dsv4_cp_metadata(batch)
        return batch

    def test_selects_local_rows_and_records_metadata(self):
        backend = _cp_backend()
        positions = torch.arange(_TOKENS, dtype=torch.int64)
        batch = self._run(backend, _forward_batch(positions=positions))

        fm = backend.forward_metadata
        self.assertEqual(tuple(fm.block_tables.shape), (2, 3))
        self.assertEqual(tuple(fm.swa_page_table.shape), (2, 3))
        self.assertEqual(tuple(fm.c4_page_table.shape), (2, 2))
        self.assertEqual(fm.actual_seq_lengths_q.tolist(), [1, 2])
        self.assertEqual(fm.actual_seq_lengths_q_pa.tolist(), [0, 1, 2])
        self.assertEqual(tuple(fm.c4_topk_indices.shape), (2, 2))
        self.assertTrue(fm.c4_topk_indices.eq(-1).all().item())
        self.assertTrue(batch.dsv4_cp_metadata_prepared)
        self.assertTrue(torch.equal(batch.dsv4_cp_local_positions, positions[[0, 2]]))

    def test_empty_local_selection_keeps_empty_tables(self):
        class _EmptyStrategy(_Strategy):
            def local_q_indices(self, num_tokens, forward_batch):
                return torch.zeros(0, dtype=torch.long)

        backend = _cp_backend()
        batch = self._run(
            backend,
            _forward_batch(positions=torch.arange(_TOKENS)),
            strategy=_EmptyStrategy(),
        )

        self.assertEqual(tuple(backend.forward_metadata.block_tables.shape), (0, 3))
        self.assertTrue(batch.dsv4_cp_metadata_prepared)

    def test_short_circuits(self):
        backend = _cp_backend()
        batch = _forward_batch(positions=torch.arange(_TOKENS))
        batch.dsv4_cp_metadata_prepared = True
        self._run(backend, batch)
        self.assertFalse(hasattr(backend.forward_metadata, "dsv4_cp_full_fields"))

        backend = _cp_backend()
        batch = _forward_batch(positions=torch.arange(_TOKENS))
        batch.attn_cp_metadata = None
        self._run(backend, batch)
        self.assertFalse(hasattr(backend.forward_metadata, "dsv4_cp_full_fields"))

        backend = _cp_backend()
        batch = _forward_batch(positions=torch.arange(_TOKENS))
        batch.forward_mode = _cp_mode(cp_extend=False)
        self._run(backend, batch)
        self.assertFalse(hasattr(backend.forward_metadata, "dsv4_cp_full_fields"))

        backend = _cp_backend()
        batch = _forward_batch(positions=torch.arange(_TOKENS))
        batch.forward_mode = _cp_mode(target_verify=True)
        self._run(backend, batch)
        self.assertFalse(hasattr(backend.forward_metadata, "dsv4_cp_full_fields"))

        backend = _cp_backend()
        batch = _forward_batch(positions=torch.arange(_TOKENS))
        self._run(backend, batch, strategy=None)
        self.assertFalse(hasattr(backend.forward_metadata, "dsv4_cp_full_fields"))

        backend = _cp_backend()
        self._run(backend, _forward_batch(positions=None))
        self.assertFalse(hasattr(backend.forward_metadata, "dsv4_cp_full_fields"))


class TestForwardSwa(CustomTestCase):
    def test_runs_sparse_attention_on_the_swa_buffer(self):
        backend = _cp_backend()
        backend.token_to_kv_pool = SimpleNamespace(
            get_swa_buffer=MagicMock(return_value=_zeros_kv())
        )
        attn_op = MagicMock(return_value=("out", None))
        layer: Any = SimpleNamespace(layer_id=0, scaling=0.125)

        with patch.object(dsv4, "_sparse_attn_ops", return_value=(None, attn_op)):
            out = backend._forward_swa(
                q=torch.zeros(_TOKENS, _HEADS, _DIM, dtype=torch.bfloat16),
                layer=layer,
                forward_batch=_forward_batch(),
                attn_sink=None,
            )

        self.assertEqual(out, "out")
        kwargs = attn_op.call_args.kwargs
        self.assertEqual(kwargs["cmp_ratio"], 1)
        self.assertEqual(
            kwargs["ori_mask_mode"],
            backend.forward_metadata.ori_mask_mode,
        )
        self.assertEqual(kwargs["softmax_scale"], 0.125)
        self.assertNotIn("ori_sparse_indices", kwargs)

    def test_sparse_indices_are_forwarded(self):
        backend = _cp_backend()
        backend.token_to_kv_pool = SimpleNamespace(
            get_swa_buffer=MagicMock(return_value=_zeros_kv())
        )
        metadata = backend.forward_metadata
        metadata.ori_sparse_indices = torch.zeros(_TOKENS, 2, dtype=torch.int32)
        metadata.ori_topk_length = 2
        attn_op = MagicMock(return_value=("out", None))
        layer: Any = SimpleNamespace(layer_id=1, scaling=0.125)

        with patch.object(dsv4, "_sparse_attn_ops", return_value=(None, attn_op)):
            backend._forward_swa(
                q=torch.zeros(_TOKENS, _HEADS, _DIM, dtype=torch.bfloat16),
                layer=layer,
                forward_batch=_forward_batch(),
                attn_sink=None,
            )

        kwargs = attn_op.call_args.kwargs
        self.assertEqual(kwargs["ori_topk_length"], 2)
        self.assertIn("ori_sparse_indices", kwargs)


def _zeros_kv():
    return torch.zeros(2, 8, _HEADS, _DIM, dtype=torch.bfloat16)


class TestForwardCompressed(CustomTestCase):
    def _cp_backend(self, metadata=True, cmp_kv=True):
        backend = _cp_backend()
        backend._dsv4_has_c128 = True
        backend.token_to_kv_pool = SimpleNamespace(
            get_swa_buffer=MagicMock(return_value=_zeros_kv()),
            get_compress_buffer=MagicMock(
                return_value=(
                    torch.zeros(2, 2, _HEADS, _DIM, dtype=torch.bfloat16)
                    if cmp_kv
                    else None
                )
            ),
            c128_kv_pool=SimpleNamespace(kernel_page_size=2),
        )
        fm = backend.forward_metadata
        if metadata:
            fm.kernel_metadata["c4a_metadata"] = "c4-metadata"
        # C4 attends through the indexer top-k.
        fm.c4_topk_indices = torch.zeros(_TOKENS, 2, dtype=torch.int32)
        return backend

    def test_runs_compressed_attention(self):
        backend = self._cp_backend()
        attn_op = MagicMock(return_value=("out", None))
        layer: Any = SimpleNamespace(layer_id=0, scaling=0.125)

        with patch.object(dsv4, "_sparse_attn_ops", return_value=(None, attn_op)):
            out = backend._forward_compressed(
                q=torch.zeros(_TOKENS, _HEADS, _DIM, dtype=torch.bfloat16),
                layer=layer,
                forward_batch=_forward_batch(),
                attn_sink=None,
                compress_ratio=4,
            )

        self.assertEqual(out, "out")
        kwargs = attn_op.call_args.kwargs
        self.assertEqual(kwargs["cmp_ratio"], 4)
        self.assertEqual(kwargs["cmp_mask_mode"], 3)
        self.assertEqual(kwargs["metadata"], "c4-metadata")
        # C4 compresses by 4, so the compressed page size is a quarter.
        self.assertEqual(kwargs["cmp_kv"].shape[1], 2)
        self.assertEqual(kwargs["ori_win_left"], backend._dsv4_sliding_window_size - 1)
        self.assertEqual(tuple(kwargs["cmp_sparse_indices"].shape), (_TOKENS, 1, 2))

    def test_missing_metadata_raises(self):
        backend = self._cp_backend(metadata=False)
        with self.assertRaisesRegex(RuntimeError, "missing"):
            backend._forward_compressed(
                q=torch.zeros(_TOKENS, _HEADS, _DIM, dtype=torch.bfloat16),
                layer=SimpleNamespace(layer_id=0, scaling=0.125),
                forward_batch=_forward_batch(),
                attn_sink=None,
                compress_ratio=4,
            )

    def test_mismatched_page_size_raises(self):
        backend = self._cp_backend()
        backend.token_to_kv_pool.get_compress_buffer = MagicMock(
            return_value=torch.zeros(2, 4, _HEADS, _DIM, dtype=torch.bfloat16)
        )
        with self.assertRaisesRegex(AssertionError, "page_size"):
            backend._forward_compressed(
                q=torch.zeros(_TOKENS, _HEADS, _DIM, dtype=torch.bfloat16),
                layer=SimpleNamespace(layer_id=0, scaling=0.125),
                forward_batch=_forward_batch(),
                attn_sink=None,
                compress_ratio=4,
            )


def _fb(**attrs) -> Any:
    """A ForwardBatch-shaped namespace holding the fields a case reads."""
    return SimpleNamespace(**attrs)


def _fm(backend: DeepseekV4AscendAttnBackend) -> Any:
    """The backend's ForwardMetadata; the mixins add timing fields at runtime."""
    return backend.forward_metadata


def _methods_backend(**attrs) -> DeepseekV4AscendAttnBackend:
    """A DeepseekV4AscendAttnBackend built without its device-bound __init__."""
    backend = object.__new__(DeepseekV4AscendAttnBackend)
    backend._dsv4_has_c4 = False
    backend._dsv4_has_c128 = False
    backend._dsv4_has_low_ratio = True
    backend._dsv41_low_ratios = lambda: [1, 2]
    backend._dsv4_unique_compress_ratios = [1, 2]
    backend._dsv4_compress_ratios = (1, 2)
    backend._dsv4_sliding_window_size = 4
    backend.page_size = 128
    backend.forward_metadata = dsv4.ForwardMetadata()
    for key, value in attrs.items():
        setattr(backend, key, value)
    return backend


class TestSupportsPrefillGraphCapture(CustomTestCase):
    def test_backend_off(self):
        backend = _methods_backend()
        with patch.object(dsv4, "check_cuda_graph_backend", return_value=False):
            self.assertFalse(backend._supports_dsv4_prefill_graph_capture())

    def test_draft_worker_returns_false(self):
        backend = _methods_backend(is_draft_worker=True)
        with patch.object(dsv4, "check_cuda_graph_backend", return_value=True):
            self.assertFalse(backend._supports_dsv4_prefill_graph_capture())

    def test_cp_dcp_raises(self):
        backend = _methods_backend(is_draft_worker=False)
        parallel = SimpleNamespace(attn_cp_size=2, attn_dcp_size=1)
        with (
            patch.object(dsv4, "check_cuda_graph_backend", return_value=True),
            patch.object(dsv4, "is_npu_arch35", return_value=True),
            patch.object(dsv4, "get_parallel", return_value=parallel),
        ):
            with self.assertRaises(ValueError):
                backend._supports_dsv4_prefill_graph_capture()

    def test_supported(self):
        backend = _methods_backend(
            is_draft_worker=False,
            _dsv4_is_v41_model=True,
            _dsv41_candidate_source_layer=-1,
        )
        parallel = SimpleNamespace(attn_cp_size=1, attn_dcp_size=1, pp_size=1)
        with (
            patch.object(dsv4, "check_cuda_graph_backend", return_value=True),
            patch.object(dsv4, "is_npu_arch35", return_value=True),
            patch.object(dsv4, "get_parallel", return_value=parallel),
        ):
            self.assertTrue(backend._supports_dsv4_prefill_graph_capture())


class TestValidateSpecSupport(CustomTestCase):
    def test_none_spec_returns(self):
        backend = _methods_backend(_dsv4_is_v41_model=True)
        backend._validate_spec_support(None)

    def test_is_none_returns(self):
        backend = _methods_backend(_dsv4_is_v41_model=True)
        backend._validate_spec_support(SimpleNamespace(is_none=lambda: True))

    def test_non_v41_returns(self):
        backend = _methods_backend(_dsv4_is_v41_model=False)
        backend._validate_spec_support(SimpleNamespace(is_none=lambda: False))

    def test_v41_non_dspark_raises(self):
        backend = _methods_backend(_dsv4_is_v41_model=True)
        with self.assertRaises(ValueError):
            backend._validate_spec_support(
                SimpleNamespace(is_none=lambda: False, is_dspark=lambda: False)
            )

    def test_v41_ragged_non_static_raises(self):
        backend = _methods_backend(_dsv4_is_v41_model=True)
        with patch.object(
            dsv4, "read_ragged_verify_mode", return_value=RaggedVerifyMode.CAP_ACCEPT
        ):
            with self.assertRaises(ValueError):
                backend._validate_spec_support(
                    SimpleNamespace(is_none=lambda: False, is_dspark=lambda: True)
                )

    def test_v41_dspark_static_ok(self):
        backend = _methods_backend(_dsv4_is_v41_model=True)
        with patch.object(
            dsv4, "read_ragged_verify_mode", return_value=RaggedVerifyMode.STATIC
        ):
            backend._validate_spec_support(
                SimpleNamespace(is_none=lambda: False, is_dspark=lambda: True)
            )


class TestValidateDraftWindowRows(CustomTestCase):
    def test_not_arch35_returns(self):
        backend = _methods_backend()
        with patch.object(dsv4, "is_npu_arch35", return_value=False):
            backend._validate_draft_window_rows()

    def test_no_swa_pool_returns(self):
        backend = _methods_backend(token_to_kv_pool=SimpleNamespace())
        with patch.object(dsv4, "is_npu_arch35", return_value=True):
            backend._validate_draft_window_rows()

    def test_wrong_layout_raises(self):
        swa_pool = SimpleNamespace(
            dsv4_arch35_packed_kv_dim=640,
            layout=NPUDSV4KVLayout.V4_FP8,
            kv_cache_total_dim=128,
        )
        backend = _methods_backend(
            token_to_kv_pool=SimpleNamespace(swa_kv_pool=swa_pool)
        )
        with patch.object(dsv4, "is_npu_arch35", return_value=True):
            with self.assertRaises(ValueError):
                backend._validate_draft_window_rows()

    def test_correct_layout_passes(self):
        swa_pool = SimpleNamespace(
            dsv4_arch35_packed_kv_dim=640,
            layout=NPUDSV4KVLayout.V4_FP8,
            kv_cache_total_dim=640,
        )
        backend = _methods_backend(
            token_to_kv_pool=SimpleNamespace(swa_kv_pool=swa_pool)
        )
        with patch.object(dsv4, "is_npu_arch35", return_value=True):
            backend._validate_draft_window_rows()


class TestIsDsparkDraftBlock(CustomTestCase):
    def _fb(self, mode, spec) -> Any:
        return SimpleNamespace(forward_mode=mode, spec_algorithm=spec)

    def test_true(self):
        backend = _methods_backend(_is_dspark_draft_worker=True)
        fb = self._fb(
            ForwardMode.TARGET_VERIFY, SimpleNamespace(is_dspark=lambda: True)
        )
        self.assertTrue(backend._is_dspark_draft_block(fb))

    def test_not_worker(self):
        backend = _methods_backend(_is_dspark_draft_worker=False)
        fb = self._fb(
            ForwardMode.TARGET_VERIFY, SimpleNamespace(is_dspark=lambda: True)
        )
        self.assertFalse(backend._is_dspark_draft_block(fb))

    def test_wrong_mode(self):
        backend = _methods_backend(_is_dspark_draft_worker=True)
        fb = self._fb(ForwardMode.DECODE, SimpleNamespace(is_dspark=lambda: True))
        self.assertFalse(backend._is_dspark_draft_block(fb))

    def test_no_spec(self):
        backend = _methods_backend(_is_dspark_draft_worker=True)
        self.assertFalse(
            backend._is_dspark_draft_block(self._fb(ForwardMode.TARGET_VERIFY, None))
        )


class TestInitDsparkSparseMetadata(CustomTestCase):
    def test_non_dspark_sets_defaults(self):
        backend = _methods_backend()
        backend._is_dspark_draft_block = MagicMock(return_value=False)
        backend._init_dspark_sparse_metadata(_fb())
        fm = _fm(backend)
        self.assertIsNone(fm.ori_sparse_indices)
        self.assertEqual(fm.ori_mask_mode, 4)
        self.assertEqual(fm.ori_win_left, 3)

    def test_dspark_pads_rows(self):
        backend = _methods_backend()
        backend._is_dspark_draft_block = MagicMock(return_value=True)
        backend._build_dspark_sparse_metadata = MagicMock(
            return_value=(
                torch.zeros(2, 4, dtype=torch.int64),
                torch.ones(2, dtype=torch.int64),
            )
        )
        fb = _fb(
            spec_info=SimpleNamespace(draft_token_num=2),
            seq_lens=torch.tensor([4], dtype=torch.int32),
            out_cache_loc=torch.zeros(4, dtype=torch.int64),
        )
        backend._init_dspark_sparse_metadata(fb)
        fm = _fm(backend)
        self.assertEqual(fm.ori_sparse_indices.shape, (4, 1, 4))
        self.assertEqual(fm.ori_mask_mode, 0)
        # padding rows are -1
        self.assertTrue(torch.all(fm.ori_sparse_indices[2:] == -1))


class TestSeqLensCpuIntView(CustomTestCase):
    def test_allocates_persistent_buffer(self):
        backend = _methods_backend()
        view = backend._seq_lens_cpu_int_view(4)
        self.assertEqual(view.shape, (4,))
        self.assertEqual(backend._dsv41_seq_lens_cpu_buf.numel(), 512)

    def test_reuses_buffer(self):
        backend = _methods_backend()
        first = backend._seq_lens_cpu_int_view(4)
        second = backend._seq_lens_cpu_int_view(8)
        self.assertEqual(first.data_ptr(), second.data_ptr())

    def test_grows_beyond_default(self):
        backend = _methods_backend()
        backend._seq_lens_cpu_int_view(4)
        grown = backend._seq_lens_cpu_int_view(600)
        self.assertEqual(grown.shape, (600,))
        self.assertEqual(backend._dsv41_seq_lens_cpu_buf.numel(), 1024)


class TestRefreshCycleStateBlockTable(CustomTestCase):
    def test_arch35_copies_requests(self):
        backend = _methods_backend()
        fm = _fm(backend)
        fm.dsv4_cycle_state_block_table = torch.zeros(2, dtype=torch.int32)
        ctx = SimpleNamespace(
            fm=fm,
            bs=2,
            forward_batch=SimpleNamespace(
                req_pool_indices=torch.tensor([3, 4], dtype=torch.int32)
            ),
        )
        with patch.object(dsv4, "is_npu_arch35", return_value=True):
            backend._refresh_cycle_state_block_table(ctx)
        self.assertEqual(fm.dsv4_cycle_state_block_table.tolist(), [3, 4])

    def test_missing_table_noop(self):
        backend = _methods_backend()
        fm = _fm(backend)
        fm.dsv4_cycle_state_block_table = None
        ctx = SimpleNamespace(
            fm=fm,
            bs=2,
            forward_batch=SimpleNamespace(req_pool_indices=torch.tensor([3, 4])),
        )
        backend._refresh_cycle_state_block_table(ctx)
        self.assertIsNone(fm.dsv4_cycle_state_block_table)


class TestClearV4VerifyMetadata(CustomTestCase):
    def test_neutralizes(self):
        backend = _methods_backend()
        fm: Any = dsv4.ForwardMetadata()
        fm.positions_cmp_padding_c4 = torch.ones(2, dtype=torch.int64)
        fm.positions_cmp_padding_c128 = torch.ones(2, dtype=torch.int64)
        fm.c4_loc = torch.ones(2, dtype=torch.int32)
        fm.c128_loc = torch.ones(2, dtype=torch.int32)
        fm.start_pos = torch.ones(2, dtype=torch.int32)
        fm.seqused = torch.ones(2, dtype=torch.int32)
        with patch.object(dsv4, "_loc_pad_value", return_value=-1):
            backend._clear_v4_verify_metadata(SimpleNamespace(fm=fm))
        self.assertEqual(fm.positions_cmp_padding_c4.tolist(), [0, 0])
        self.assertEqual(fm.c4_loc.tolist(), [-1, -1])
        self.assertEqual(fm.start_pos.tolist(), [0, 0])


class TestUseDsv4CpFullMetadata(CustomTestCase):
    def test_no_full_fields_yields(self):
        backend = _methods_backend()
        fb = _fb(positions=torch.tensor([1]))
        with backend.use_dsv4_cp_full_metadata(fb):
            pass
        self.assertTrue(torch.equal(fb.positions, torch.tensor([1])))

    def test_swaps_and_restores(self):
        backend = _methods_backend()
        fm = _fm(backend)
        fm.actual_seq_lengths_q = "local_q"
        fm.dsv4_cp_full_fields = {"actual_seq_lengths_q": "full_q"}
        fb = _fb(positions="local_pos", dsv4_cp_global_positions="global_pos")
        with backend.use_dsv4_cp_full_metadata(fb):
            self.assertEqual(fm.actual_seq_lengths_q, "full_q")
            self.assertEqual(fb.positions, "global_pos")
        self.assertEqual(fm.actual_seq_lengths_q, "local_q")
        self.assertEqual(fb.positions, "local_pos")

    def test_full_fields_without_global_positions(self):
        backend = _methods_backend()
        fm = _fm(backend)
        fm.dsv4_cp_full_fields = {"block_tables": "full_bt"}
        fb = _fb(positions="local_pos")
        with backend.use_dsv4_cp_full_metadata(fb):
            self.assertEqual(fm.block_tables, "full_bt")
        self.assertEqual(fb.positions, "local_pos")


class TestGetSwaOutCacheLoc(CustomTestCase):
    def test_cached_used(self):
        backend = _methods_backend()
        cached = torch.arange(3)
        _fm(backend).swa_loc = cached
        fb = _fb(
            out_cache_loc=torch.zeros(3),
            forward_mode=ForwardMode.DECODE,
        )
        self.assertIs(backend.get_swa_out_cache_loc(fb), cached)

    def test_idle_falls_back(self):
        backend = _methods_backend()
        _fm(backend).swa_loc = torch.arange(3)
        pool = MagicMock()
        backend.token_to_kv_pool = pool
        pool.translate_loc_from_full_to_swa.return_value = torch.tensor([7, 8, 9])
        fb = _fb(
            out_cache_loc=torch.zeros(3),
            forward_mode=ForwardMode.IDLE,
        )
        out = backend.get_swa_out_cache_loc(fb)
        self.assertEqual(out.tolist(), [7, 8, 9])

    def test_shape_mismatch_falls_back(self):
        backend = _methods_backend()
        _fm(backend).swa_loc = torch.arange(2)
        pool = MagicMock()
        backend.token_to_kv_pool = pool
        pool.translate_loc_from_full_to_swa.return_value = torch.tensor([1, 2, 3])
        fb = _fb(
            out_cache_loc=torch.zeros(3),
            forward_mode=ForwardMode.DECODE,
        )
        out = backend.get_swa_out_cache_loc(fb)
        self.assertEqual(out.tolist(), [1, 2, 3])


class TestStoreCache(CustomTestCase):
    def test_writes_swa_buffer(self):
        backend = _methods_backend()
        backend.get_swa_out_cache_loc = MagicMock(return_value="loc")
        pool = MagicMock()
        backend.token_to_kv_pool = pool
        backend.store_cache(layer_id=3, swa_k="k", forward_batch=_fb())
        pool.set_swa_buffer.assert_called_once_with(
            layer_id=3, loc="loc", cache="k", cp_gathered_full=False
        )


class TestCopyPageTableIntoGraph(CustomTestCase):
    def test_grows_high_water(self):
        backend = _methods_backend()
        backend.graph_metadata = {"c4_page_table": torch.full((2, 4), -1)}
        backend._graph_table_high_water = {}
        src = torch.tensor([[1, 2]], dtype=torch.int32)
        backend._copy_page_table_into_graph("c4_page_table", src)
        self.assertEqual(backend._graph_table_high_water["c4_page_table"], 2)
        self.assertEqual(
            backend.graph_metadata["c4_page_table"][0].tolist(), [1, 2, -1, -1]
        )

    def test_shrinks_fills_tail(self):
        backend = _methods_backend()
        backend.graph_metadata = {
            "c4_page_table": torch.zeros((2, 4), dtype=torch.int32)
        }
        backend._graph_table_high_water = {"c4_page_table": 4}
        src = torch.tensor([[5]], dtype=torch.int32)
        backend._copy_page_table_into_graph("c4_page_table", src)
        self.assertEqual(
            backend.graph_metadata["c4_page_table"][:, 1:].tolist(),
            [[-1, -1, -1], [-1, -1, -1]],
        )
        self.assertEqual(backend._graph_table_high_water["c4_page_table"], 1)

    def test_shrinks_lowers_high_water_and_skips_repeat_fill(self):
        backend = _methods_backend()
        full = torch.zeros((2, 4), dtype=torch.int32)
        backend.graph_metadata = {"c4_page_table": full}
        backend._graph_table_high_water = {"c4_page_table": 4}

        backend._copy_page_table_into_graph(
            "c4_page_table", torch.tensor([[5]], dtype=torch.int32)
        )
        self.assertEqual(backend._graph_table_high_water["c4_page_table"], 1)
        self.assertEqual(full[:, 1:].tolist(), [[-1, -1, -1], [-1, -1, -1]])

        # Plant a sentinel in the already-cleared tail: a second c=1 replay must
        # not re-fill columns [1:4] because the high-water mark was lowered to 1.
        full[:, 2] = 77
        backend._copy_page_table_into_graph(
            "c4_page_table", torch.tensor([[6]], dtype=torch.int32)
        )
        self.assertEqual(full[0, 0].item(), 6)
        self.assertEqual(full[:, 2].tolist(), [77, 77])


class TestBuildPrefillGraphStateTable(CustomTestCase):
    def test_delegates_with_coff(self):
        backend = _methods_backend()
        backend._dsv4_state_pools_by_ratio = {4: "state4", 128: "state128"}
        backend.token_to_kv_pool = "pool"
        backend.req_to_token = "req_to_token"
        with patch.object(
            dsv4, "_build_explicit_state_block_table", return_value="table"
        ) as build:
            out = backend._build_dsv4_prefill_graph_state_table(
                ratio=4,
                req_pool_indices="req",
                start_pos="start",
                cu_seqlens="cu",
                seqused="seqused",
                max_input_capacity=2,
            )
        self.assertEqual(out, "table")
        self.assertEqual(build.call_args.kwargs["coff"], 2)

    def test_ratio_non_four_uses_coff_one(self):
        backend = _methods_backend()
        backend._dsv4_state_pools_by_ratio = {128: "state128"}
        backend.token_to_kv_pool = "pool"
        backend.req_to_token = "req_to_token"
        with patch.object(
            dsv4, "_build_explicit_state_block_table", return_value="table"
        ) as build:
            backend._build_dsv4_prefill_graph_state_table(
                ratio=128,
                req_pool_indices="req",
                start_pos="start",
                cu_seqlens="cu",
                seqused="seqused",
                max_input_capacity=2,
            )
        self.assertEqual(build.call_args.kwargs["coff"], 1)


class TestComputeKernelMetadata(CustomTestCase):
    def test_low_ratio_path(self):
        backend = _methods_backend(_dsv4_has_low_ratio=True)
        backend._dsv41_attention_kernel_metadata = MagicMock(
            return_value={"win_metadata": 1}
        )
        backend._dsv41_index_kernel_metadata = MagicMock(
            return_value={"c1a_qli_metadata": 2}
        )
        out = backend._compute_kernel_metadata(_fb(batch_size=1))
        self.assertEqual(out, {"win_metadata": 1, "c1a_qli_metadata": 2})

    def test_v4_path(self):
        backend = _methods_backend(_dsv4_has_low_ratio=False)
        backend._kernel_metadata_from_parts = MagicMock(return_value={"k": 1})
        out = backend._compute_kernel_metadata(_fb(batch_size=1))
        self.assertEqual(out, {"k": 1})


class _FakeDraftBackend:
    def __init__(self):
        self.calls = []
        self.replay = []
        self._replay_forward_batch = None

    def init_forward_metadata(self, fb):
        self.calls.append(("init", fb))

    def init_forward_metadata_in_graph(self, fb):
        self.calls.append(("in_graph", fb))

    def init_forward_metadata_out_graph(self, fb, in_capture=False):
        self.calls.append(("out_graph", fb, in_capture))

    def init_cuda_graph_state(self, max_bs, max_num_tokens):
        self.calls.append(("cuda_graph", max_bs, max_num_tokens))

    def init_forward_metadata_replay_cuda_graph(self, *args, **kwargs):
        self.replay.append((args, kwargs))


def _multi(steps=2, topk=2) -> DeepseekV4AscendMultiStepDraftBackend:
    """A multi-step wrapper whose per-step backends are :class:`_FakeDraftBackend`."""
    backend = object.__new__(DeepseekV4AscendMultiStepDraftBackend)
    backend.topk = topk
    backend.speculative_num_steps = steps
    backend.attn_backends = [_FakeDraftBackend() for _ in range(steps)]
    return backend


def _draft_backends(
    backend: DeepseekV4AscendMultiStepDraftBackend,
) -> "list[_FakeDraftBackend]":
    """The per-step stand-ins installed by :func:`_multi`."""
    return backend.attn_backends


class TestMultiStepCommonTemplate(CustomTestCase):
    def test_visits_all_but_last(self):
        backend = _multi(3)
        seen = []
        backend.common_template(_fb(spec_info=object()), lambda i, fb: seen.append(i))
        self.assertEqual(seen, [0, 1])

    def test_requires_spec_info(self):
        backend = _multi(2)
        with self.assertRaises(AssertionError):
            backend.common_template(_fb(spec_info=None), lambda i, fb: None)


class TestMultiStepStepOutCacheLoc(CustomTestCase):
    def test_none(self):
        backend = _multi(2)
        self.assertIsNone(backend._step_out_cache_loc(_fb(out_cache_loc=None), 0))

    def test_short_passthrough(self):
        backend = _multi(2, topk=2)
        oc = torch.arange(4)
        fb = _fb(out_cache_loc=oc, batch_size=2)
        self.assertIs(backend._step_out_cache_loc(fb, 0), oc)

    def test_bad_divisor_passthrough(self):
        backend = _multi(2, topk=2)
        oc = torch.arange(5)
        fb = _fb(out_cache_loc=oc, batch_size=1)
        self.assertIs(backend._step_out_cache_loc(fb, 0), oc)

    def test_splits_per_step(self):
        backend = _multi(2, topk=1)
        # batch 2, topk 1, steps 2 -> 4 locs
        oc = torch.arange(4)
        fb = _fb(out_cache_loc=oc, batch_size=2)
        step0 = backend._step_out_cache_loc(fb, 0)
        step1 = backend._step_out_cache_loc(fb, 1)
        self.assertIsNotNone(step0)
        self.assertIsNotNone(step1)
        self.assertEqual(step0.tolist(), [0, 2])
        self.assertEqual(step1.tolist(), [1, 3])


class TestMultiStepStepOutCacheLocDsv4(CustomTestCase):
    def test_none_bundle(self):
        backend = _multi(2)
        fb = _fb(out_cache_loc_dsv4=None, out_cache_loc=torch.zeros(1))
        self.assertIsNone(backend._step_out_cache_loc_dsv4(fb, 0))

    def test_none_out_cache_loc(self):
        backend = _multi(2)
        bundle = DSV4OutCacheLoc(torch.zeros(1), torch.zeros(1), None, None)
        fb = _fb(out_cache_loc_dsv4=bundle, out_cache_loc=None)
        self.assertIsNone(backend._step_out_cache_loc_dsv4(fb, 0))

    def test_zero_step_width_returns_bundle(self):
        backend = _multi(2, topk=0)
        bundle = DSV4OutCacheLoc(torch.zeros(2), torch.zeros(2), None, None)
        fb = _fb(out_cache_loc_dsv4=bundle, out_cache_loc=torch.zeros(2), batch_size=1)
        self.assertIs(backend._step_out_cache_loc_dsv4(fb, 0), bundle)

    def test_reshapes_per_step(self):
        backend = _multi(2, topk=2)
        full = torch.arange(8)
        swa = torch.arange(8) + 100
        bundle = DSV4OutCacheLoc(full, swa, torch.tensor([1, 2]), torch.tensor([3]))
        fb = _fb(out_cache_loc_dsv4=bundle, out_cache_loc=full, batch_size=2)
        step0 = backend._step_out_cache_loc_dsv4(fb, 0)
        self.assertIsNotNone(step0)
        # (batch=2, topk=2, steps=2) permuted to steps-major
        self.assertEqual(step0.out_full_loc.numel(), 4)
        self.assertEqual(step0.out_c4_loc.numel(), 0)
        self.assertEqual(step0.out_c128_loc.numel(), 0)


class TestMultiStepWithCacheLocs(CustomTestCase):
    def test_restores_after_call(self):
        backend = _multi(2, topk=1)
        oc = torch.arange(2)
        bundle = DSV4OutCacheLoc(torch.zeros(2), torch.zeros(2), None, None)
        fb = _fb(out_cache_loc=oc, out_cache_loc_dsv4=bundle, batch_size=2)
        seen = {}
        backend._step_out_cache_loc = MagicMock(return_value="step_oc")
        backend._step_out_cache_loc_dsv4 = MagicMock(return_value="step_bundle")

        def call():
            seen["oc"] = fb.out_cache_loc
            seen["bundle"] = fb.out_cache_loc_dsv4
            return "result"

        out = backend._with_step_cache_locs(fb, 1, call)
        self.assertEqual(out, "result")
        self.assertEqual(seen["oc"], "step_oc")
        self.assertEqual(seen["bundle"], "step_bundle")
        self.assertIs(fb.out_cache_loc, oc)
        self.assertIs(fb.out_cache_loc_dsv4, bundle)


class TestMultiStepBuildStepForwardBatch(CustomTestCase):
    def _fb(self) -> Any:
        return SimpleNamespace(
            batch_size=2,
            forward_mode=ForwardMode.DECODE,
            req_pool_indices=torch.tensor([0, 1]),
            seq_lens=torch.tensor([4, 4]),
            seq_lens_sum=8,
            seq_lens_cpu=torch.tensor([4, 4]),
            spec_info=object(),
            ragged_verify_layout=None,
            out_cache_loc=torch.zeros(2),
            out_cache_loc_dsv4=None,
            global_forward_mode=ForwardMode.DECODE,
        )

    def test_bundle_path(self):
        backend = _multi(2, topk=1)
        backend._step_out_cache_loc = MagicMock(return_value=None)
        bundle = DSV4OutCacheLoc(torch.arange(2), torch.arange(2), None, None)
        backend._step_out_cache_loc_dsv4 = MagicMock(return_value=bundle)
        fb = self._fb()
        fb.out_cache_loc_dsv4 = None
        step_fb = backend._build_step_forward_batch(fb, 0)
        self.assertIs(step_fb.out_cache_loc, bundle.out_full_loc)
        self.assertIs(step_fb.out_cache_loc_dsv4, bundle)

    def test_out_cache_loc_path(self):
        backend = _multi(2, topk=1)
        backend._step_out_cache_loc = MagicMock(return_value="step_oc")
        backend._step_out_cache_loc_dsv4 = MagicMock(return_value=None)
        step_fb = backend._build_step_forward_batch(self._fb(), 0)
        self.assertEqual(step_fb.out_cache_loc, "step_oc")


class TestMultiStepInitMethods(CustomTestCase):
    def test_init_cuda_graph_state(self):
        backend = _multi(2)
        backend.init_cuda_graph_state(8, 64)
        for b in _draft_backends(backend):
            self.assertEqual(b.calls, [("cuda_graph", 8, 64)])

    def test_init_forward_metadata(self):
        backend = _multi(2)
        fb = _fb(spec_info=object(), out_cache_loc=None, out_cache_loc_dsv4=None)
        backend.init_forward_metadata(fb)
        fakes = _draft_backends(backend)
        self.assertEqual(fakes[0].calls[0][0], "init")
        self.assertEqual(fakes[1].calls, [])

    def test_init_forward_metadata_in_graph(self):
        backend = _multi(2)
        fb = _fb(spec_info=object())
        backend.init_forward_metadata_in_graph(fb)
        self.assertEqual(_draft_backends(backend)[0].calls[0][0], "in_graph")

    def test_init_forward_metadata_out_graph(self):
        backend = _multi(2)
        backend._build_step_forward_batch = MagicMock(return_value="step_fb")
        fb = _fb(spec_info=object())
        backend.init_forward_metadata_out_graph(fb, in_capture=True)
        fakes = _draft_backends(backend)
        self.assertEqual(fakes[0].calls[0][0], "out_graph")
        self.assertTrue(fakes[0].calls[0][2])

    def test_replay_cuda_graph(self):
        backend = _multi(2)
        backend._step_out_cache_loc_dsv4 = MagicMock(return_value=None)
        fb = _fb(
            spec_info=object(),
            out_cache_loc=torch.zeros(2),
            out_cache_loc_dsv4=None,
            req_pool_indices=torch.tensor([0, 1]),
            seq_lens=torch.tensor([4, 4]),
            seq_lens_cpu=torch.tensor([4, 4]),
        )
        backend.init_forward_metadata_replay_cuda_graph(fb, bs=2)
        fakes = _draft_backends(backend)
        self.assertEqual(len(fakes[0].replay), 1)
        self.assertIsNone(fakes[0]._replay_forward_batch)


def _c4_backend(**attrs):
    backend = DeepseekV4AscendAttnBackend.__new__(DeepseekV4AscendAttnBackend)
    backend._dsv4_index_topk = 2
    backend.page_size = 16
    backend.forward_metadata = dsv4.ForwardMetadata()
    for key, value in attrs.items():
        setattr(backend, key, value)
    return backend


def _metadata(backend: DeepseekV4AscendAttnBackend) -> Any:
    """The backend's metadata, typed loosely as the template keeps it."""
    return backend.forward_metadata


class TestInitForwardMetadataIndexer(CustomTestCase):
    def test_returns_none(self):
        self.assertIsNone(
            C4IndexerAscendBackendMixin.init_forward_metadata_indexer(
                _c4_backend(), MagicMock()
            )
        )


class TestCpLocalPositions(CustomTestCase):
    def test_uses_cp_local_when_present(self):
        backend = _c4_backend()
        local = torch.tensor([1, 2])
        fb = _fb(dsv4_cp_local_positions=local, positions=torch.tensor([9]))
        self.assertIs(backend._cp_local_positions(fb), local)

    def test_falls_back_to_positions(self):
        backend = _c4_backend()
        pos = torch.tensor([9])
        fb = _fb(positions=pos)
        self.assertIs(backend._cp_local_positions(fb), pos)


class TestCanUseIndexerMultiStream(CustomTestCase):
    def test_reads_env(self):
        backend = _c4_backend()
        with patch.object(
            dsv4.envs.SGLANG_NPU_USE_MULTI_STREAM, "get", return_value=True
        ):
            self.assertTrue(backend._can_use_indexer_multi_stream())
        with patch.object(
            dsv4.envs.SGLANG_NPU_USE_MULTI_STREAM, "get", return_value=False
        ):
            self.assertFalse(backend._can_use_indexer_multi_stream())


class TestGetNpuIndexerQStream(CustomTestCase):
    def test_caches_stream(self):
        backend = _c4_backend()
        sentinel = object()
        with patch.object(
            torch,
            "npu",
            SimpleNamespace(Stream=MagicMock(return_value=sentinel)),
            create=True,
        ):
            first = backend._get_npu_indexer_q_stream()
            second = backend._get_npu_indexer_q_stream()
        self.assertIs(first, sentinel)
        self.assertIs(second, sentinel)


class TestEnsureNpuC4Indexer(CustomTestCase):
    def test_arch35_sets_float8_and_registers_hadamard(self):
        backend = _c4_backend()
        indexer = SimpleNamespace(
            compressor=SimpleNamespace(li_kv_dtype=None),
            hadamard_matrix=None,
            head_dim=4,
        )
        indexer.register_buffer = lambda name, tensor, persistent=False: setattr(
            indexer, name, tensor
        )
        with patch.object(dsv4, "is_npu_arch35", return_value=True):
            backend._ensure_npu_c4_indexer(indexer, torch.device("cpu"))
        self.assertEqual(indexer.compressor.li_kv_dtype, "float8")
        self.assertEqual(indexer.hadamard_matrix.shape, (4, 4))

    def test_pre_arch35_sets_int8(self):
        backend = _c4_backend()
        existing = torch.eye(4)
        indexer = SimpleNamespace(
            compressor=SimpleNamespace(li_kv_dtype=None),
            hadamard_matrix=existing,
            head_dim=4,
        )
        with patch.object(dsv4, "is_npu_arch35", return_value=False):
            backend._ensure_npu_c4_indexer(indexer, torch.device("cpu"))
        self.assertEqual(indexer.compressor.li_kv_dtype, "int8")
        self.assertIs(indexer.hadamard_matrix, existing)


class TestForwardPrepare(CustomTestCase):
    def test_calls_compute_q_and_compressor(self):
        backend = _c4_backend()
        backend._compute_q_npu = MagicMock(return_value=torch.zeros(2, 1, 4))
        indexer = SimpleNamespace(
            weights_proj=MagicMock(return_value=(torch.ones(2, 1), None)),
            softmax_scale=0.5,
            n_heads=2,
            compressor=MagicMock(),
        )
        q, weights = backend._forward_prepare(
            indexer, torch.zeros(2, 4), torch.zeros(2, 4), _fb()
        )
        self.assertEqual(q.shape, (2, 1, 4))
        self.assertTrue(torch.equal(weights, torch.ones(2, 1) * 0.5 * 2**-0.5))
        indexer.compressor.assert_called_once()

    def test_skip_compressor(self):
        backend = _c4_backend()
        backend._compute_q_npu = MagicMock(return_value=torch.zeros(2, 1, 4))
        indexer = SimpleNamespace(
            weights_proj=MagicMock(return_value=(torch.ones(2, 1), None)),
            softmax_scale=0.5,
            n_heads=2,
            compressor=MagicMock(),
        )
        backend._forward_prepare(
            indexer,
            torch.zeros(2, 4),
            torch.zeros(2, 4),
            _fb(),
            skip_compressor=True,
        )
        indexer.compressor.assert_not_called()


class _FakeStream:
    def wait_stream(self, other):
        pass

    def wait_event(self, event):
        pass

    def record_stream(self, stream):
        pass


class TestForwardPrepareMultiStream(CustomTestCase):
    def test_runs_on_streams(self):
        backend = _c4_backend()
        backend._npu_indexer_q_stream_obj = _FakeStream()
        backend._compute_q_npu = MagicMock(return_value=torch.zeros(2, 1, 4))
        indexer = SimpleNamespace(
            weights_proj=MagicMock(return_value=(torch.ones(2, 1), None)),
            softmax_scale=0.5,
            n_heads=2,
            compressor=MagicMock(),
        )
        ctx = MagicMock()
        npu_ns = SimpleNamespace(
            current_stream=MagicMock(return_value=_FakeStream()),
            stream=MagicMock(return_value=ctx),
        )
        with (
            patch.object(torch, "npu", npu_ns, create=True),
            patch(
                "sglang.srt.hardware_backend.npu.utils.get_indexer_weight_stream",
                return_value=_FakeStream(),
            ),
            patch.object(torch.Tensor, "record_stream", lambda self, s: None),
        ):
            q, weights = backend._forward_prepare_multi_stream(
                indexer,
                torch.zeros(2, 4),
                torch.zeros(2, 4),
                _fb(),
                q_lora_ready=None,
            )
        self.assertEqual(q.shape, (2, 1, 4))
        indexer.compressor.assert_called_once()

    def test_waits_for_q_lora_event(self):
        backend = _c4_backend()
        backend._npu_indexer_q_stream_obj = _FakeStream()
        backend._compute_q_npu = MagicMock(return_value=torch.zeros(2, 1, 4))
        indexer = SimpleNamespace(
            weights_proj=MagicMock(return_value=(torch.ones(2, 1), None)),
            softmax_scale=0.5,
            n_heads=2,
            compressor=MagicMock(),
        )
        ctx = MagicMock()
        npu_ns = SimpleNamespace(
            current_stream=MagicMock(return_value=_FakeStream()),
            stream=MagicMock(return_value=ctx),
        )
        event = object()
        with (
            patch.object(torch, "npu", npu_ns, create=True),
            patch(
                "sglang.srt.hardware_backend.npu.utils.get_indexer_weight_stream",
                return_value=_FakeStream(),
            ),
            patch.object(torch.Tensor, "record_stream", lambda self, s: None),
        ):
            backend._forward_prepare_multi_stream(
                indexer,
                torch.zeros(2, 4),
                torch.zeros(2, 4),
                _fb(),
                q_lora_ready=event,
                skip_compressor=True,
            )
        indexer.compressor.assert_not_called()


class TestComputeQNpu(CustomTestCase):
    def test_projects_rotates_and_hashes(self):
        backend = _c4_backend()
        backend._cp_local_positions = MagicMock(return_value=torch.zeros(2))
        indexer = SimpleNamespace(
            wq_b=MagicMock(return_value=(torch.ones(2, 8), None)),
            n_local_heads=2,
            head_dim=4,
            rope_head_dim=2,
            freqs_cis=torch.zeros(2),
            rotary_emb=None,
            hadamard_matrix=torch.eye(4),
        )
        with (
            patch.object(
                dsv4, "rope_cos_sin", return_value=(torch.ones(2, 1), torch.ones(2, 1))
            ),
            patch.object(dsv4.Dsv4NpuRoPE, "apply_rotary_mul_inplace") as rotate,
        ):
            q = backend._compute_q_npu(indexer, torch.zeros(2, 8), _fb())
        self.assertEqual(q.shape, (2, 2, 4))
        rotate.assert_called_once()

    def test_projects_with_rotary_emb_attr(self):
        backend = _c4_backend()
        backend._cp_local_positions = MagicMock(return_value=torch.zeros(2))
        indexer = SimpleNamespace(
            wq_b=MagicMock(return_value=(torch.ones(2, 8), None)),
            n_local_heads=2,
            head_dim=4,
            rope_head_dim=2,
            freqs_cis=torch.zeros(2),
            rotary_emb=object(),
            hadamard_matrix=torch.eye(4),
        )
        with (
            patch.object(
                dsv4, "rope_cos_sin", return_value=(torch.ones(2, 1), torch.ones(2, 1))
            ) as rope,
            patch.object(dsv4.Dsv4NpuRoPE, "apply_rotary_mul_inplace"),
        ):
            backend._compute_q_npu(indexer, torch.zeros(2, 8), _fb())
        # rotary_emb passed through
        self.assertIsNotNone(rope.call_args.args[1])


class TestForwardIndexer(CustomTestCase):
    def _indexer(self, li_kv_dtype):
        return SimpleNamespace(
            layer_id=0,
            compressor=SimpleNamespace(ratio=4, li_kv_dtype=li_kv_dtype),
        )

    def test_quant_empty_batch_returns_neg_ones(self):
        backend = _c4_backend()
        x = torch.zeros(0, 4)
        out = backend._forward_indexer(
            self._indexer("int8"),
            x,
            torch.zeros(0, 1, 4),
            torch.zeros(0, 1),
            _fb(forward_mode=ForwardMode.EXTEND),
        )
        self.assertEqual(out.shape, (0, 2))
        self.assertEqual(out.dtype, torch.int32)

    def test_quant_idle_returns_neg_ones(self):
        backend = _c4_backend()
        out = backend._forward_indexer(
            self._indexer("float8"),
            torch.zeros(2, 4),
            torch.zeros(2, 1, 4),
            torch.zeros(2, 1),
            _fb(forward_mode=ForwardMode.IDLE),
        )
        self.assertTrue(torch.all(out == -1))

    def test_quant_uses_fused(self):
        backend = _c4_backend()
        backend._forward_npu_fused = MagicMock(return_value="topk")
        backend.token_to_kv_pool = MagicMock()
        out = backend._forward_indexer(
            self._indexer("int8"),
            torch.zeros(2, 4),
            torch.zeros(2, 1, 4),
            torch.zeros(2, 1),
            _fb(forward_mode=ForwardMode.EXTEND),
        )
        self.assertEqual(out, "topk")
        backend._forward_npu_fused.assert_called_once()

    def _bf16_setup(self, mode):
        backend = _c4_backend()
        _metadata(backend).c4_page_table = torch.zeros(1, 4, dtype=torch.int32)
        backend.token_to_kv_pool = MagicMock()
        # kv_indices selects two compressed rows per request.
        backend.token_to_kv_pool.get_compress_buffer.return_value = torch.zeros(2, 1, 4)
        return backend

    def test_bf16_prefill_topk(self):
        backend = self._bf16_setup(ForwardMode.EXTEND)
        q = torch.randn(8, 2, 4)
        weights = torch.randn(8, 2)
        fb = _fb(
            seq_lens_cpu=[8],
            seq_lens=torch.tensor([8], dtype=torch.int32),
            forward_mode=ForwardMode.EXTEND,
        )
        with patch.object(
            dsv4, "get_parallel", return_value=SimpleNamespace(attn_tp_size=1)
        ):
            out = backend._forward_indexer(self._indexer("bf16"), q, q, weights, fb)
        self.assertEqual(out.shape, (8, 2))
        self.assertEqual(out.dtype, torch.int32)

    def test_bf16_decode_topk(self):
        backend = self._bf16_setup(ForwardMode.DECODE)
        q = torch.randn(1, 2, 4)
        weights = torch.randn(1, 2)
        fb = _fb(
            seq_lens_cpu=[8],
            seq_lens=torch.tensor([8], dtype=torch.int32),
            forward_mode=ForwardMode.DECODE,
        )
        with patch.object(
            dsv4, "get_parallel", return_value=SimpleNamespace(attn_tp_size=1)
        ):
            out = backend._forward_indexer(self._indexer("bf16"), q, q, weights, fb)
        self.assertEqual(out.shape, (1, 2))


class TestForwardNpuFused(CustomTestCase):
    def _c4_backend(self):
        backend = _c4_backend()
        metadata = _metadata(backend)
        metadata.kernel_metadata = {"li_quant_metadata": object()}
        metadata.actual_seq_lengths_kv = torch.tensor([8], dtype=torch.int32)
        metadata.actual_seq_lengths_q_pa = torch.tensor([0, 8], dtype=torch.int32)
        metadata.c4_page_table = torch.zeros(1, 4, dtype=torch.int32)
        return backend

    def test_fp8_k_uses_block_quant(self):
        backend = self._c4_backend()
        indexer = SimpleNamespace(
            n_heads=2, head_dim=4, compressor=SimpleNamespace(ratio=4)
        )
        q = torch.randn(8, 2, 4)
        k = torch.zeros(4, 1, 4, dtype=torch.float8_e4m3fn)
        k_scale = torch.ones(1, 1)
        with (
            patch.object(
                dsv4.npu_quant_ops,
                "dynamic_block_quant",
                return_value=(
                    torch.zeros(32, 4, dtype=torch.float8_e4m3fn),
                    torch.ones(16, 2),
                ),
            ) as block_quant,
            patch.object(
                dsv4.npu_indexer_ops,
                "quant_lightning_indexer",
                return_value=(torch.zeros(8, 2, dtype=torch.int32), None),
            ) as kernel,
        ):
            out = backend._forward_npu_fused(
                indexer, q, k, k_scale, torch.zeros(8, 2), _fb()
            )
        block_quant.assert_called_once()
        kernel.assert_called_once()
        self.assertEqual(out.shape, (8, 2))

    def test_int8_k_uses_dynamic_quant(self):
        backend = self._c4_backend()
        indexer = SimpleNamespace(
            n_heads=2, head_dim=4, compressor=SimpleNamespace(ratio=4)
        )
        q = torch.randn(8, 2, 4)
        k = torch.zeros(4, 1, 4, dtype=torch.int8)
        k_scale = torch.ones(1, 1)
        with (
            patch.object(
                dsv4.npu_quant_ops,
                "dynamic_quant",
                return_value=(torch.zeros(8, 2, 4, dtype=torch.int8), torch.ones(8, 2)),
            ) as quant,
            patch.object(
                dsv4.npu_indexer_ops,
                "quant_lightning_indexer",
                return_value=(torch.zeros(8, 2, dtype=torch.int32), None),
            ),
        ):
            backend._forward_npu_fused(indexer, q, k, k_scale, torch.zeros(8, 2), _fb())
        quant.assert_called_once()


class TestForwardC4Indexer(CustomTestCase):
    def _c4_backend(self):
        backend = _c4_backend()
        backend._ensure_npu_c4_indexer = MagicMock()
        backend._forward_prepare = MagicMock(
            return_value=(torch.zeros(2, 1, 4), torch.zeros(2, 1))
        )
        backend._forward_indexer = MagicMock(return_value="topk")
        return backend

    def test_idle_returns(self):
        backend = self._c4_backend()
        backend.forward_c4_indexer(
            x=torch.zeros(2, 4),
            q_lora=torch.zeros(2, 4),
            forward_batch=_fb(forward_mode=ForwardMode.IDLE),
        )
        backend._forward_prepare.assert_not_called()

    def test_normal_path_captures_topk(self):
        backend = self._c4_backend()
        backend.token_to_kv_pool = MagicMock()
        backend.token_to_kv_pool.layer_mapping = {
            0: SimpleNamespace(compress_layer_id=5)
        }
        with patch.object(dsv4, "maybe_capture_indexer_topk") as capture:
            backend.forward_c4_indexer(
                x=torch.zeros(2, 4),
                q_lora=torch.zeros(2, 4),
                forward_batch=_fb(forward_mode=ForwardMode.EXTEND),
                c4_indexer=SimpleNamespace(layer_id=0),
            )
        capture.assert_called_once_with(5, "topk")
        self.assertEqual(_metadata(backend).c4_topk_indices, "topk")

    def test_multi_stream_path(self):
        backend = self._c4_backend()
        backend._can_use_indexer_multi_stream = MagicMock(return_value=True)
        backend._forward_prepare_multi_stream = MagicMock(
            return_value=(torch.zeros(2, 1, 4), torch.zeros(2, 1))
        )
        backend.token_to_kv_pool = MagicMock()
        backend.token_to_kv_pool.layer_mapping = {
            0: SimpleNamespace(compress_layer_id=5)
        }
        with patch.object(dsv4, "maybe_capture_indexer_topk"):
            backend.forward_c4_indexer(
                x=torch.zeros(2, 4),
                q_lora=torch.zeros(2, 4),
                forward_batch=_fb(forward_mode=ForwardMode.EXTEND),
                c4_indexer=SimpleNamespace(layer_id=0),
                enable_multi_stream=True,
            )
        backend._forward_prepare_multi_stream.assert_called_once()

    def test_graph_state_stages_topk(self):
        backend = self._c4_backend()
        stage = MagicMock(return_value="staged")
        _metadata(backend).dsv4_prefill_graph_state = SimpleNamespace(stage_topk=stage)
        backend.forward_c4_indexer(
            x=torch.zeros(2, 4),
            q_lora=torch.zeros(2, 4),
            forward_batch=_fb(forward_mode=ForwardMode.EXTEND),
            c4_indexer=SimpleNamespace(layer_id=0),
        )
        stage.assert_called_once_with(0, "topk")
        self.assertEqual(_metadata(backend).c4_topk_indices, "staged")


class _Comp(SimpleNamespace):
    """Compressor stand-in carrying only the buffers a case reads."""

    def register_buffer(self, name, tensor, persistent=False):
        setattr(self, name, tensor)


def _comp_backend(**attrs) -> DeepseekV4AscendAttnBackend:
    """A DeepseekV4AscendAttnBackend built without its device-bound __init__."""
    backend = object.__new__(DeepseekV4AscendAttnBackend)
    backend._dsv4_compress_ratios = (4, 128)
    backend._dsv4_unique_compress_ratios = [4, 128]
    backend._dsv4_has_c4 = True
    backend._dsv4_has_c128 = True
    backend._is_dspark_algorithm = False
    backend.page_size = 16
    for key, value in attrs.items():
        setattr(backend, key, value)
    return backend


class TestToCpuIntList(CustomTestCase):
    def test_none(self):
        self.assertIsNone(CompressorAscendBackendMixin._to_cpu_int_list(None))

    def test_tensor(self):
        out = CompressorAscendBackendMixin._to_cpu_int_list(
            torch.tensor([1, 2, 3], dtype=torch.int32)
        )
        self.assertEqual(out, [1, 2, 3])

    def test_sequence_of_floats_is_cast_to_int(self):
        self.assertEqual(
            CompressorAscendBackendMixin._to_cpu_int_list([1.9, 2.1]), [1, 2]
        )


class TestExtendPrefixLensCpu(CustomTestCase):
    def test_prefers_explicit_prefix_lens(self):
        backend = _comp_backend()
        fb = _fb(extend_prefix_lens_cpu=[3, 0])
        self.assertEqual(backend._extend_prefix_lens_cpu(fb), [3, 0])

    def test_computes_from_seq_and_extend(self):
        backend = _comp_backend()
        fb = _fb(
            seq_lens_cpu=torch.tensor([10, 5]),
            extend_seq_lens_cpu=torch.tensor([4, 5]),
        )
        self.assertEqual(backend._extend_prefix_lens_cpu(fb), [6, 0])

    def test_length_mismatch_falls_back_to_device_prefix(self):
        backend = _comp_backend()
        fb = _fb(
            seq_lens_cpu=torch.tensor([10, 5]),
            extend_seq_lens_cpu=torch.tensor([4]),
            extend_prefix_lens=torch.tensor([1, 2]),
        )
        self.assertEqual(backend._extend_prefix_lens_cpu(fb), [1, 2])

    def test_missing_everything_returns_none(self):
        backend = _comp_backend()
        self.assertIsNone(backend._extend_prefix_lens_cpu(_fb()))


class TestBuildCycleStateBlockTable(CustomTestCase):
    def test_one_dim(self):
        out = _build_cycle_state_block_table(torch.tensor([3, 4], dtype=torch.int64))
        self.assertEqual(out.dtype, torch.int32)
        self.assertEqual(out.tolist(), [3, 4])

    def test_two_dim_raises(self):
        with self.assertRaises(ValueError):
            _build_cycle_state_block_table(torch.zeros(2, 2, dtype=torch.int32))


class TestLocPadValue(CustomTestCase):
    def tearDown(self):
        _loc_pad_value.cache_clear()

    def test_arch35_is_minus_one(self):
        _loc_pad_value.cache_clear()
        with patch.object(dsv4, "is_npu_arch35", return_value=True):
            self.assertEqual(_loc_pad_value(), -1)

    def test_pre_arch35_is_zero(self):
        _loc_pad_value.cache_clear()
        with patch.object(dsv4, "is_npu_arch35", return_value=False):
            self.assertEqual(_loc_pad_value(), 0)


class TestDsparkRaggedVerifyLayout(CustomTestCase):
    def test_non_dspark_returns_none(self):
        backend = _comp_backend(_is_dspark_algorithm=False)
        self.assertIsNone(
            backend._dspark_ragged_verify_layout(_fb(ragged_verify_layout=1))
        )

    def test_none_layout_returns_none(self):
        backend = _comp_backend(_is_dspark_algorithm=True)
        fb = _fb(ragged_verify_layout=None)
        self.assertIsNone(backend._dspark_ragged_verify_layout(fb))

    def test_matching_layout_returned(self):
        backend = _comp_backend(_is_dspark_algorithm=True)
        layout = SimpleNamespace(bs=2, cap=8)
        fb = _fb(ragged_verify_layout=layout, batch_size=2)
        self.assertIs(backend._dspark_ragged_verify_layout(fb), layout)

    def test_padding_uses_cache(self):
        backend = _comp_backend(_is_dspark_algorithm=True)
        layout = SimpleNamespace(bs=2, cap=None)
        padded = SimpleNamespace(name="padded")
        layout.padded_to_bucket = MagicMock(return_value=padded)
        spec_info = SimpleNamespace(draft_token_num=4)
        fb = _fb(ragged_verify_layout=layout, batch_size=3, spec_info=spec_info)
        first = backend._dspark_ragged_verify_layout(fb)
        self.assertIs(first, padded)
        # Second call hits the cache and skips padded_to_bucket.
        second = backend._dspark_ragged_verify_layout(fb)
        self.assertIs(second, padded)
        layout.padded_to_bucket.assert_called_once_with(padded_bs=3, cap=4)


class TestBuildSeqMetadata(CustomTestCase):
    def test_decode(self):
        backend = _comp_backend(forward_metadata=dsv4.ForwardMetadata())
        fm = _fm(backend)
        backend._build_seq_metadata_decode(torch.tensor([5, 0], dtype=torch.int32))
        self.assertEqual(fm.start_pos.tolist(), [4, 0])
        self.assertEqual(fm.seqused.tolist(), [1, 0])

    def test_prefill_with_device_prefix(self):
        backend = _comp_backend(forward_metadata=dsv4.ForwardMetadata())
        fm = _fm(backend)
        fm.actual_seq_lengths_q_pa = torch.tensor([0, 2, 5], dtype=torch.int32)
        fb = _fb(
            seq_lens=torch.zeros(2, dtype=torch.int32),
            batch_size=2,
            extend_prefix_lens=torch.tensor([3, 1], dtype=torch.int32),
            extend_prefix_lens_cpu=[3, 1],
        )
        cu_cpu, prefix_cpu = backend._build_seq_metadata_prefill(fb)
        self.assertEqual(cu_cpu, [0, 2, 5])
        self.assertEqual(prefix_cpu, [3, 1])
        self.assertEqual(fm.start_pos.tolist(), [3, 1])
        self.assertEqual(fm.seqused.tolist(), [2, 3])
        self.assertEqual(fm.dsv4_max_input_capacity, 3)

    def test_prefill_prefix_from_cpu(self):
        backend = _comp_backend(forward_metadata=dsv4.ForwardMetadata())
        fm = _fm(backend)
        fm.actual_seq_lengths_q_pa = torch.tensor([0, 2], dtype=torch.int32)
        fb = _fb(
            seq_lens=torch.zeros(1, dtype=torch.int32),
            batch_size=1,
            extend_prefix_lens=None,
            extend_prefix_lens_cpu=[7],
        )
        backend._build_seq_metadata_prefill(fb)
        self.assertEqual(fm.start_pos.tolist(), [7])

    def test_prefill_no_prefix(self):
        backend = _comp_backend(forward_metadata=dsv4.ForwardMetadata())
        fm = _fm(backend)
        fm.actual_seq_lengths_q_pa = torch.tensor([0, 2], dtype=torch.int32)
        fb = _fb(
            seq_lens=torch.zeros(1, dtype=torch.int32),
            batch_size=1,
            extend_prefix_lens=None,
        )
        cu_cpu, prefix_cpu = backend._build_seq_metadata_prefill(fb)
        self.assertIsNone(prefix_cpu)
        self.assertEqual(fm.start_pos.tolist(), [0])

    def test_verify_uniform(self):
        backend = _comp_backend(forward_metadata=dsv4.ForwardMetadata())
        fm = _fm(backend)
        fb = _fb(
            batch_size=2,
            seq_lens=torch.tensor([6, 0], dtype=torch.int32),
            spec_info=SimpleNamespace(draft_token_num=3),
        )
        backend._build_seq_metadata_verify(fb)
        self.assertEqual(fm.start_pos.tolist(), [6, 0])
        self.assertEqual(fm.seqused.tolist(), [3, 0])
        self.assertEqual(fm.dsv4_max_input_capacity, 3)


class TestComputeCompressLocs(CustomTestCase):
    def _comp_backend(self):
        return _comp_backend(forward_metadata=dsv4.ForwardMetadata())

    def _args(self, **overrides) -> Any:
        base = dict(
            pool=MagicMock(),
            req_to_token=torch.arange(0, 4 * 64, dtype=torch.int32).reshape(4, 64),
            req_pool_indices=torch.tensor([0, 1]),
            seq_lens=torch.tensor([32, 16], dtype=torch.int32),
            out_cache_loc=torch.zeros(4, dtype=torch.int32),
            is_decode=True,
            bs=2,
            device="cpu",
            req_to_token_pool=SimpleNamespace(
                c128_page_size=2,
                req_to_c128_sidecar=torch.arange(0, 4 * 8, dtype=torch.int32).reshape(
                    4, 8
                ),
            ),
            out_cache_loc_dsv4=SimpleNamespace(
                out_c4_loc=torch.tensor([10, 11], dtype=torch.int32),
                out_c128_loc=torch.tensor([20], dtype=torch.int32),
            ),
        )
        base.update(overrides)
        return base

    def test_decode_builds_locs_and_page_tables(self):
        backend = self._comp_backend()
        result = backend._compute_compress_locs(**self._args())
        self.assertEqual(result["c4_loc"].tolist(), [10, 11])
        self.assertEqual(result["c128_loc"].tolist(), [20, 0])
        # c4 page table: two decode slots (0, 16) per request
        self.assertEqual(result["c4_page_table"].shape, (2, 2))
        self.assertEqual(result["c128_page_table"].shape, (2, 1))
        self.assertEqual(result["positions_cmp_padding_c4"].shape, (2,))
        self.assertEqual(result["positions_cmp_padding_c128"].tolist(), [0, 0])

    def test_decode_positions_compact_boundaries(self):
        backend = self._comp_backend()
        args = self._args(
            seq_lens=torch.tensor([8, 4], dtype=torch.int32),
            out_cache_loc_dsv4=None,
        )
        result = backend._compute_compress_locs(**args)
        # last position + 1 - ratio: 8-1+1-4=4, 4-1+1-4=0
        self.assertEqual(result["positions_cmp_padding_c4"].tolist(), [4, 0])

    def test_decode_without_bundle_uses_pad_sentinel(self):
        backend = self._comp_backend()
        result = backend._compute_compress_locs(**self._args(out_cache_loc_dsv4=None))
        pad = result["c4_loc"][0].item()
        self.assertIn(pad, (-1, 0))

    def test_prefill_builds_only_page_tables(self):
        backend = self._comp_backend()
        result = backend._compute_compress_locs(**self._args(is_decode=False))
        self.assertIn("c4_page_table", result)
        self.assertIn("c128_page_table", result)
        self.assertNotIn("c4_loc", result)
        self.assertNotIn("positions_cmp_padding_c4", result)

    def test_graph_clamps_differently(self):
        backend = self._comp_backend()
        result = backend._compute_compress_locs(
            **self._args(is_decode=False, seq_lens_max_override=2, is_graph=True)
        )
        # ratio 4, eager would use max(1, 2//4)=1; graph uses 2//4=0
        self.assertEqual(result["c4_page_table"].shape, (2, 0))
        eager = backend._compute_compress_locs(
            **self._args(is_decode=False, seq_lens_max_override=2, is_graph=False)
        )
        self.assertEqual(eager["c4_page_table"].shape, (2, 1))


class TestBuildNpuCompressMetadataV41(CustomTestCase):
    def _comp_backend(self, **overrides):
        attrs = dict(
            forward_metadata=dsv4.ForwardMetadata(),
            _dsv4_has_c4=False,
            _dsv4_has_c128=False,
            _dsv4_compress_ratios=(1, 2),
            _dsv4_unique_compress_ratios=[1, 2],
        )
        attrs.update(overrides)
        return _comp_backend(**attrs)

    def _fb(self, mode, **overrides) -> Any:
        attrs = dict(
            req_pool_indices=torch.tensor([0, 1]),
            forward_mode=mode,
            seq_lens=torch.tensor([4, 4], dtype=torch.int32),
            batch_size=2,
            out_cache_loc=torch.zeros(2, dtype=torch.int32),
            out_cache_loc_dsv4=None,
        )
        attrs.update(overrides)
        return SimpleNamespace(**attrs)

    def test_decode_branch(self):
        backend = self._comp_backend()
        with (
            patch.object(
                DeepseekV4AscendAttnBackend, "_build_seq_metadata_decode"
            ) as decode,
            patch.object(
                DeepseekV4AscendAttnBackend, "_build_low_ratio_compress_metadata"
            ) as low,
        ):
            backend._build_npu_compress_metadata(self._fb(ForwardMode.DECODE))
        decode.assert_called_once()
        low.assert_called_once()
        fm = _fm(backend)
        self.assertEqual(fm.dsv4_cycle_state_block_table.tolist(), [0, 1])
        self.assertEqual(fm.dsv4_explicit_state_block_tables, {})
        self.assertEqual(fm.dsv4_max_input_capacity, 1)

    def test_extend_branch(self):
        backend = self._comp_backend()
        with (
            patch.object(
                DeepseekV4AscendAttnBackend, "_build_seq_metadata_prefill"
            ) as prefill,
            patch.object(
                DeepseekV4AscendAttnBackend, "_build_low_ratio_compress_metadata"
            ),
        ):
            backend._build_npu_compress_metadata(self._fb(ForwardMode.EXTEND))
        prefill.assert_called_once()
        self.assertEqual(_fm(backend).dsv4_cycle_state_block_table.tolist(), [0, 1])

    def test_verify_branch(self):
        backend = self._comp_backend()
        with (
            patch.object(
                DeepseekV4AscendAttnBackend, "_build_seq_metadata_verify"
            ) as verify,
            patch.object(
                DeepseekV4AscendAttnBackend, "_build_low_ratio_compress_metadata"
            ),
        ):
            backend._build_npu_compress_metadata(self._fb(ForwardMode.TARGET_VERIFY))
        verify.assert_called_once()


class TestBuildNpuCompressMetadataV4(CustomTestCase):
    def _comp_backend(self):
        return _comp_backend(
            forward_metadata=dsv4.ForwardMetadata(),
            token_to_kv_pool=MagicMock(),
            req_to_token=torch.zeros(4, 64, dtype=torch.int32),
            req_to_token_pool=SimpleNamespace(
                c128_page_size=1,
                req_to_c128_sidecar=torch.zeros(4, 4, dtype=torch.int32),
            ),
        )

    def _fb(self, mode, **overrides) -> Any:
        attrs = dict(
            req_pool_indices=torch.tensor([0, 1]),
            forward_mode=mode,
            seq_lens=torch.tensor([4, 4], dtype=torch.int32),
            batch_size=2,
            out_cache_loc=torch.zeros(2, dtype=torch.int32),
            out_cache_loc_dsv4=None,
            spec_info=SimpleNamespace(draft_token_num=1),
        )
        attrs.update(overrides)
        return SimpleNamespace(**attrs)

    def test_decode_sets_locs(self):
        backend = self._comp_backend()
        with (
            patch.object(
                DeepseekV4AscendAttnBackend,
                "_compute_compress_locs",
                return_value={"c4_loc": "x"},
            ),
            patch.object(
                DeepseekV4AscendAttnBackend, "_build_seq_metadata_decode"
            ) as decode,
            patch.object(dsv4, "is_npu_arch35", return_value=False),
        ):
            backend._build_npu_compress_metadata(self._fb(ForwardMode.DECODE))
        decode.assert_called_once()
        self.assertEqual(_fm(backend).c4_loc, "x")
        self.assertFalse(hasattr(_fm(backend), "c128_loc"))

    def test_extend_runs_prefill_builder(self):
        backend = self._comp_backend()
        with (
            patch.object(
                DeepseekV4AscendAttnBackend,
                "_compute_compress_locs",
                return_value={},
            ),
            patch.object(
                DeepseekV4AscendAttnBackend, "_build_npu_compress_metadata_prefill"
            ) as prefill,
            patch.object(dsv4, "is_npu_arch35", return_value=False),
        ):
            backend._build_npu_compress_metadata(self._fb(ForwardMode.EXTEND))
        prefill.assert_called_once()

    def test_verify_runs_verify_builder(self):
        backend = self._comp_backend()
        with (
            patch.object(
                DeepseekV4AscendAttnBackend,
                "_compute_compress_locs",
                return_value={},
            ),
            patch.object(
                DeepseekV4AscendAttnBackend, "_build_npu_compress_metadata_verify"
            ) as verify,
            patch.object(dsv4, "is_npu_arch35", return_value=False),
        ):
            backend._build_npu_compress_metadata(self._fb(ForwardMode.TARGET_VERIFY))
        verify.assert_called_once()


class TestBuildCompressMetadataPrefill(CustomTestCase):
    def test_positions_and_bundle_locs(self):
        backend = _comp_backend(forward_metadata=dsv4.ForwardMetadata())
        fm = _fm(backend)
        fb = _fb(
            seq_lens=torch.zeros(2, dtype=torch.int32),
            positions=torch.zeros(6, dtype=torch.int64),
            batch_size=2,
            out_cache_loc_dsv4=SimpleNamespace(
                out_c4_loc=torch.tensor([7, 8], dtype=torch.int32),
                out_c128_loc=torch.tensor([9], dtype=torch.int32),
            ),
        )
        with patch.object(
            DeepseekV4AscendAttnBackend,
            "_build_seq_metadata_prefill",
            return_value=([0, 4, 6], [4, 0]),
        ):
            backend._build_npu_compress_metadata_prefill(fb)
        # request 0: prefix 4 -> total 8 -> c4 groups [4]; request 1: prefix 0 -> total 2 -> none
        self.assertEqual(fm.positions_cmp_padding_c4[0].item(), 4)
        self.assertEqual(fm.c4_loc.tolist(), [7, 8])
        self.assertEqual(fm.c128_loc.tolist(), [9])

    def test_no_bundle_sets_none_locs(self):
        backend = _comp_backend(forward_metadata=dsv4.ForwardMetadata())
        fm = _fm(backend)
        fb = _fb(
            seq_lens=torch.zeros(1, dtype=torch.int32),
            positions=torch.zeros(4, dtype=torch.int64),
            batch_size=1,
            out_cache_loc_dsv4=None,
        )
        with patch.object(
            DeepseekV4AscendAttnBackend,
            "_build_seq_metadata_prefill",
            return_value=([0, 4], [0]),
        ):
            backend._build_npu_compress_metadata_prefill(fb)
        self.assertIsNone(fm.c4_loc)
        self.assertIsNone(fm.c128_loc)


class TestBuildCompressMetadataVerify(CustomTestCase):
    def _comp_backend(self):
        return _comp_backend(forward_metadata=dsv4.ForwardMetadata())

    def test_builds_positions_and_locs(self):
        backend = self._comp_backend()
        fm = _fm(backend)
        fm.seq_lens_cpu_int = torch.tensor([7, 9], dtype=torch.int32)
        fb = _fb(
            seq_lens=torch.zeros(2, dtype=torch.int32),
            positions=torch.arange(6, dtype=torch.int64),
            batch_size=2,
            spec_info=SimpleNamespace(draft_token_num=3),
            out_cache_loc_dsv4=SimpleNamespace(
                out_c4_loc=torch.tensor([5, 6], dtype=torch.int32),
                out_c128_loc=torch.tensor([], dtype=torch.int32),
            ),
        )
        with (
            patch.object(DeepseekV4AscendAttnBackend, "_build_seq_metadata_verify"),
            patch.object(dsv4, "is_npu_arch35", return_value=False),
        ):
            backend._build_npu_compress_metadata_verify(fb)
        self.assertIn("positions_cmp_padding_c4", fm.__dict__)
        self.assertEqual(fm.c4_loc[:2].tolist(), [5, 6])
        # c128_loc exists (ratio in compress ratios) and holds the pad sentinel.
        self.assertIn(fm.c128_loc[0].item(), (-1, 0))

    def test_none_bundle_loc_sets_none(self):
        backend = self._comp_backend()
        fm = _fm(backend)
        fm.seq_lens_cpu_int = torch.tensor([4], dtype=torch.int32)
        fb = _fb(
            seq_lens=torch.zeros(1, dtype=torch.int32),
            positions=torch.arange(3, dtype=torch.int64),
            batch_size=1,
            spec_info=SimpleNamespace(draft_token_num=3),
            out_cache_loc_dsv4=SimpleNamespace(out_c4_loc=None, out_c128_loc=None),
        )
        with patch.object(DeepseekV4AscendAttnBackend, "_build_seq_metadata_verify"):
            backend._build_npu_compress_metadata_verify(fb)
        self.assertIsNone(fm.c4_loc)
        self.assertIsNone(fm.c128_loc)


class TestBuildNpuCompressMetadataVerifyRagged(CustomTestCase):
    def test_ragged_uses_fill_ragged(self):
        backend = _comp_backend(forward_metadata=dsv4.ForwardMetadata())
        _fm(backend).seq_lens_cpu_int = torch.tensor([3], dtype=torch.int32)
        layout = SimpleNamespace(
            verify_lens=torch.tensor([4], dtype=torch.int32),
        )
        backend._is_dspark_algorithm = True
        fb = _fb(
            seq_lens=torch.zeros(1, dtype=torch.int32),
            positions=torch.arange(4, dtype=torch.int64),
            batch_size=1,
            spec_info=SimpleNamespace(
                draft_token_num=4,
                live_seq_lens_cpu=torch.tensor([0], dtype=torch.int32),
                _npu_ragged_verify_bucket_cache=None,
            ),
            ragged_verify_layout=None,
            out_cache_loc_dsv4=None,
        )
        backend._dspark_ragged_verify_layout = MagicMock(return_value=layout)
        with (
            patch.object(DeepseekV4AscendAttnBackend, "_build_seq_metadata_verify"),
            patch.object(
                DeepseekV4AscendAttnBackend,
                "_fill_ragged_verify_positions_cmp_padding_one",
            ) as fill_ragged,
        ):
            backend._build_npu_compress_metadata_verify(fb)
        self.assertEqual(fill_ragged.call_count, 2)


class TestFillRaggedVerifyPositions(CustomTestCase):
    def _comp_backend(self):
        return _comp_backend()

    def test_zero_lengths_returns_after_zeroing(self):
        backend = self._comp_backend()
        dst = torch.full((3,), 5, dtype=torch.int64)
        backend._fill_ragged_verify_positions_cmp_padding_one(
            positions=torch.tensor([1, 2], dtype=torch.int64),
            dst=dst,
            ratio=4,
            final_seq_lens_cpu=torch.tensor([0], dtype=torch.int32),
            verify_lens_cpu=torch.tensor([0], dtype=torch.int32),
        )
        self.assertEqual(dst.tolist(), [0, 0, 0])

    def test_unsupported_ratio_zeroes(self):
        backend = self._comp_backend()
        dst = torch.full((2,), 5, dtype=torch.int64)
        backend._fill_ragged_verify_positions_cmp_padding_one(
            positions=torch.tensor([1, 2], dtype=torch.int64),
            dst=dst,
            ratio=8,
            final_seq_lens_cpu=torch.tensor([4], dtype=torch.int32),
            verify_lens_cpu=torch.tensor([4], dtype=torch.int32),
        )
        self.assertEqual(dst.tolist(), [0, 0])

    def test_selects_completed_group_rows(self):
        backend = self._comp_backend()
        dst = torch.full((2,), -1, dtype=torch.int64)
        # verify rows 4..8; final len 8 completes a c4 group at seq number 8
        backend._fill_ragged_verify_positions_cmp_padding_one(
            positions=torch.tensor([4, 5, 6, 7], dtype=torch.int64),
            dst=dst,
            ratio=4,
            final_seq_lens_cpu=torch.tensor([8], dtype=torch.int32),
            verify_lens_cpu=torch.tensor([4], dtype=torch.int32),
        )
        self.assertEqual(dst.tolist(), [7, 0])


class TestForwardCoreCompressor(CustomTestCase):
    def test_idle_skips(self):
        backend = _comp_backend()
        compressor = MagicMock()
        backend.forward_core_compressor(
            torch.zeros(1),
            _fb(forward_mode=ForwardMode.IDLE),
            0,
            compressor,
        )
        compressor.assert_not_called()

    def test_non_idle_calls_compressor(self):
        backend = _comp_backend()
        compressor = MagicMock()
        x = torch.zeros(1)
        fb = _fb(forward_mode=ForwardMode.EXTEND)
        backend.forward_core_compressor(x, fb, 0, compressor)
        compressor.assert_called_once_with(x, fb)

    def test_indexer_alias_is_same_function(self):
        self.assertIs(
            CompressorAscendBackendMixin.forward_indexer_compressor,
            CompressorAscendBackendMixin.forward_core_compressor,
        )


class TestEnsureCompressorHadamard(CustomTestCase):
    def test_registers_when_missing(self):
        backend = _comp_backend()
        compressor = _Comp(hadamard_matrix=None, head_dim=4)
        backend._ensure_compressor_hadamard(compressor, torch.device("cpu"))
        self.assertEqual(compressor.hadamard_matrix.shape, (4, 4))

    def test_noop_when_present(self):
        backend = _comp_backend()
        existing = torch.eye(4)
        compressor = _Comp(hadamard_matrix=existing, head_dim=4)
        backend._ensure_compressor_hadamard(compressor, torch.device("cpu"))
        self.assertIs(compressor.hadamard_matrix, existing)


class TestEnsureFusedCaches(CustomTestCase):
    def test_returns_when_present(self):
        backend = _comp_backend()
        existing = object()
        compressor = _Comp(_fused_wkv_w=existing)
        backend._ensure_fused_caches(compressor)
        self.assertIs(compressor._fused_wkv_w, existing)
        self.assertFalse(hasattr(compressor, "_fused_wgate_w"))

    def test_splits_weight(self):
        backend = _comp_backend()
        compressor = _Comp(
            _fused_wkv_w=None,
            overlap=0,
            head_dim=4,
            wkv_gate=SimpleNamespace(weight=torch.arange(8 * 4).reshape(8, 4).float()),
            norm=SimpleNamespace(weight=torch.ones(4)),
        )
        backend._ensure_fused_caches(compressor)
        self.assertEqual(compressor._fused_wkv_w.shape, (4, 4))
        self.assertEqual(compressor._fused_wgate_w.shape, (4, 4))
        self.assertEqual(compressor._fused_norm_weight_fp32.dtype, torch.float32)

    def test_bad_weight_shape_raises(self):
        backend = _comp_backend()
        compressor = _Comp(
            _fused_wkv_w=None,
            overlap=0,
            head_dim=4,
            wkv_gate=SimpleNamespace(weight=torch.zeros(6, 4)),
            norm=SimpleNamespace(weight=torch.ones(4)),
        )
        with self.assertRaises(AssertionError):
            backend._ensure_fused_caches(compressor)


class TestCompressorEpilogNpu(CustomTestCase):
    def _comp_backend(self, **overrides):
        attrs = dict(
            forward_metadata=dsv4.ForwardMetadata(),
            token_to_kv_pool=MagicMock(),
            graph_mode=False,
        )
        attrs.update(overrides)
        return _comp_backend(**attrs)

    def _comp(self, **overrides) -> Any:
        base = dict(ratio=4, layer_id=0, is_in_indexer=False, li_kv_dtype="bf16")
        base.update(overrides)
        return SimpleNamespace(**base)

    def test_writes_buffer_when_loc_matches(self):
        backend = self._comp_backend()
        fm = _fm(backend)
        fm.c4_loc = torch.tensor([1, 2], dtype=torch.int32)
        backend._compressor_epilog_npu(
            self._comp(),
            torch.zeros(2, 8),
            _fb(forward_mode=ForwardMode.EXTEND),
        )
        _pool(backend).set_compress_buffer.assert_called_once()

    def test_int8_quantizes(self):
        backend = self._comp_backend()
        fm = _fm(backend)
        fm.c4_loc = torch.tensor([1, 2], dtype=torch.int32)
        quant = MagicMock(
            return_value=(torch.zeros(2, 8, dtype=torch.int8), torch.ones(2))
        )
        with patch.object(dsv4.npu_quant_ops, "dynamic_quant", quant):
            backend._compressor_epilog_npu(
                self._comp(is_in_indexer=True, li_kv_dtype="int8"),
                torch.zeros(2, 8),
                _fb(forward_mode=ForwardMode.EXTEND),
            )
        quant.assert_called_once()

    def test_override_loc(self):
        backend = self._comp_backend()
        override = torch.tensor([5, 6], dtype=torch.int32)
        backend._compressor_epilog_npu(
            self._comp(),
            torch.zeros(2, 8),
            _fb(forward_mode=ForwardMode.EXTEND),
            override_loc=override,
        )
        args = _pool(backend).set_compress_buffer.call_args.args
        self.assertIs(args[1], override)

    def test_mismatch_raises(self):
        backend = self._comp_backend()
        _fm(backend).c4_loc = torch.tensor([1], dtype=torch.int32)
        with self.assertRaises(RuntimeError):
            backend._compressor_epilog_npu(
                self._comp(),
                torch.zeros(2, 8),
                _fb(forward_mode=ForwardMode.EXTEND),
            )

    def test_empty_kv_returns_early(self):
        backend = self._comp_backend()
        _fm(backend).c4_loc = torch.tensor([], dtype=torch.int32)
        backend._compressor_epilog_npu(
            self._comp(),
            torch.zeros(0, 8),
            _fb(forward_mode=ForwardMode.EXTEND),
        )
        _pool(backend).set_compress_buffer.assert_not_called()

    def test_target_verify_filters_invalid_rows(self):
        backend = self._comp_backend()
        _fm(backend).c4_loc = torch.tensor([0, 7], dtype=torch.int32)
        with patch.object(dsv4, "is_npu_arch35", return_value=False):
            backend._compressor_epilog_npu(
                self._comp(),
                torch.ones(2, 8),
                _fb(forward_mode=ForwardMode.TARGET_VERIFY),
            )
        args = _pool(backend).set_compress_buffer.call_args.args
        self.assertEqual(args[1].tolist(), [7])
        self.assertEqual(args[2].shape[0], 1)

    def test_target_verify_graph_masks_rows(self):
        backend = self._comp_backend(graph_mode=True)
        _fm(backend).c4_loc = torch.tensor([0, 7], dtype=torch.int32)
        with patch.object(dsv4, "is_npu_arch35", return_value=False):
            backend._compressor_epilog_npu(
                self._comp(),
                torch.ones(2, 8),
                _fb(forward_mode=ForwardMode.TARGET_VERIFY),
            )
        args = _pool(backend).set_compress_buffer.call_args.args
        # graph keeps shape, masks the invalid row to zero
        self.assertEqual(args[2].shape[0], 2)
        self.assertEqual(args[2][0].abs().sum().item(), 0)

    def test_fused_fp8_indexer_write(self):
        backend = self._comp_backend()
        _fm(backend).c4_loc = torch.tensor([1, 2], dtype=torch.int32)
        with patch.object(dsv4.npu_cache_ops, "indexer_quant_cache") as quant_cache:
            backend._compressor_epilog_npu(
                self._comp(is_in_indexer=True, li_kv_dtype="float8"),
                torch.zeros(2, 8),
                _fb(forward_mode=ForwardMode.EXTEND),
            )
        quant_cache.assert_called_once()
        _pool(backend).set_compress_buffer.assert_not_called()

    def test_fused_fp8_missing_loc_raises(self):
        backend = self._comp_backend()
        _fm(backend).c4_loc = None
        with self.assertRaises(RuntimeError):
            backend._compressor_epilog_npu(
                self._comp(is_in_indexer=True, li_kv_dtype="float8"),
                torch.zeros(2, 8),
                _fb(forward_mode=ForwardMode.EXTEND),
                override_loc=None,
            )


class TestForwardCompress(CustomTestCase):
    def _comp_backend(self, **overrides):
        attrs = dict(
            forward_metadata=dsv4.ForwardMetadata(),
            token_to_kv_pool=MagicMock(),
            req_to_token=torch.zeros(4, 4, dtype=torch.int32),
            graph_mode=False,
        )
        attrs.update(overrides)
        backend = _comp_backend(**attrs)
        pool = _pool(backend)
        pool._get_state_pool.return_value = SimpleNamespace(
            state_cache_3d=torch.zeros(2)
        )
        _fm(backend).dsv4_explicit_state_block_tables = {}
        return backend

    def _comp(self) -> Any:
        return SimpleNamespace(
            ratio=4,
            overlap=0,
            layer_id=0,
            is_in_indexer=False,
            freqs_cis=torch.zeros(2),
            rotary_emb=None,
            _fused_wkv_w=torch.zeros(4, 4),
            _fused_wgate_w=torch.zeros(4, 4),
            _fused_norm_weight_fp32=torch.ones(4),
            ape=torch.zeros(4),
            rope_head_dim=4,
            norm=SimpleNamespace(variance_epsilon=1e-6),
            rotate=False,
            hadamard_matrix=torch.eye(4),
        )

    def _run(self, backend, cmp_rows, loc, mode=ForwardMode.EXTEND):
        fm = _fm(backend)
        fm.actual_seq_lengths_q_pa = torch.tensor([0, 2], dtype=torch.int32)
        fm.seqused = torch.tensor([2], dtype=torch.int32)
        fm.start_pos = torch.tensor([0], dtype=torch.int32)
        fm.dsv4_max_input_capacity = 2
        fm.c4_loc = loc
        fm.positions_cmp_padding_c4 = torch.zeros(max(1, cmp_rows), dtype=torch.int64)
        fb = _fb(
            forward_mode=mode,
            req_pool_indices=torch.tensor([0]),
        )
        rope = SimpleNamespace(get_cos_sin=MagicMock(return_value=(None, None)))
        with (
            patch.object(
                dsv4,
                "_build_explicit_state_block_table",
                return_value=torch.zeros(1, 1),
            ),
            patch.object(dsv4.Dsv4NpuRoPE, "for_freqs", return_value=rope),
            patch.object(
                dsv4.npu_attention_ops,
                "compressor",
                return_value=torch.zeros(cmp_rows, 4),
            ),
            patch.object(
                DeepseekV4AscendAttnBackend, "_compressor_epilog_npu"
            ) as epilog,
        ):
            backend.forward_compress(self._comp(), torch.zeros(2, 4), fb)
        return epilog

    def test_prefill_trims_to_loc(self):
        backend = self._comp_backend()
        epilog = self._run(backend, cmp_rows=4, loc=torch.zeros(2, dtype=torch.int32))
        kwargs = epilog.call_args.args
        self.assertEqual(kwargs[1].shape[0], 2)

    def test_exact_match_writes_all(self):
        backend = self._comp_backend()
        epilog = self._run(backend, cmp_rows=2, loc=torch.zeros(2, dtype=torch.int32))
        self.assertEqual(epilog.call_args.args[1].shape[0], 2)

    def test_mismatch_outside_prefill_raises(self):
        backend = self._comp_backend(graph_mode=True)
        with self.assertRaises(RuntimeError):
            self._run(
                backend,
                cmp_rows=5,
                loc=torch.zeros(2, dtype=torch.int32),
                mode=ForwardMode.DECODE,
            )

    def test_rotate_applies_hadamard(self):
        backend = self._comp_backend()
        fm = _fm(backend)
        fm.positions_cmp_padding_c4 = torch.zeros(2)
        comp = self._comp()
        comp.rotate = True
        comp.hadamard_matrix = torch.eye(4)
        fm.actual_seq_lengths_q_pa = torch.tensor([0, 2], dtype=torch.int32)
        fm.seqused = torch.tensor([2], dtype=torch.int32)
        fm.start_pos = torch.tensor([0], dtype=torch.int32)
        fm.c4_loc = torch.zeros(2, dtype=torch.int32)
        fm.dsv4_max_input_capacity = 2
        fb = _fb(forward_mode=ForwardMode.EXTEND, req_pool_indices=torch.tensor([0]))
        rope = SimpleNamespace(get_cos_sin=MagicMock(return_value=(None, None)))
        with (
            patch.object(
                dsv4,
                "_build_explicit_state_block_table",
                return_value=torch.zeros(1, 1),
            ),
            patch.object(dsv4.Dsv4NpuRoPE, "for_freqs", return_value=rope),
            patch.object(
                dsv4.npu_attention_ops, "compressor", return_value=torch.ones(2, 4)
            ),
            patch.object(
                DeepseekV4AscendAttnBackend, "_compressor_epilog_npu"
            ) as epilog,
        ):
            backend.forward_compress(comp, torch.zeros(2, 4), fb)
        # rotated through identity -> same values
        self.assertTrue(torch.equal(epilog.call_args.args[1], torch.ones(2, 4)))


class TestUpdateVerifyBuffers(CustomTestCase):
    def test_v41_returns_early(self):
        backend = _comp_backend(
            _dsv4_has_c4=False,
            _dsv4_has_c128=False,
            forward_metadata=dsv4.ForwardMetadata(),
        )
        with patch.object(backend, "_fill_verify_positions_cmp_padding_one") as fill:
            backend.update_verify_buffers_to_fill_after_draft(_fb(), cuda_graph_bs=1)
        fill.assert_not_called()

    def test_missing_positions_returns(self):
        backend = _comp_backend(forward_metadata=dsv4.ForwardMetadata())
        with patch.object(backend, "_fill_verify_positions_cmp_padding_one") as fill:
            backend.update_verify_buffers_to_fill_after_draft(
                _fb(positions=torch.zeros(2)), cuda_graph_bs=1
            )
        fill.assert_not_called()

    def test_mirrorless_returns(self):
        backend = _comp_backend(
            forward_metadata=dsv4.ForwardMetadata(),
            needs_cpu_seq_lens=False,
        )
        fm = _fm(backend)
        fm.positions_cmp_padding_c4 = torch.full((2,), 9, dtype=torch.int64)
        fm.positions_cmp_padding_c128 = torch.full((2,), 9, dtype=torch.int64)
        backend.update_verify_buffers_to_fill_after_draft(
            _fb(positions=torch.zeros(2), draft_token_num=2),
            cuda_graph_bs=1,
        )
        self.assertEqual(fm.positions_cmp_padding_c4.tolist(), [9, 9])
        self.assertEqual(fm.positions_cmp_padding_c128.tolist(), [9, 9])

    def test_fills_buffers(self):
        backend = _comp_backend(forward_metadata=dsv4.ForwardMetadata())
        backend.needs_cpu_seq_lens = True
        fm = _fm(backend)
        fm.seq_lens_cpu_int = torch.tensor([8], dtype=torch.int32)
        c4 = torch.full((2,), 9, dtype=torch.int64)
        c128 = torch.full((2,), 9, dtype=torch.int64)
        fm.positions_cmp_padding_c4 = c4
        fm.positions_cmp_padding_c128 = c128
        backend.update_verify_buffers_to_fill_after_draft(
            _fb(
                positions=torch.tensor([5, 6, 7], dtype=torch.int64), draft_token_num=3
            ),
            cuda_graph_bs=1,
        )
        self.assertEqual(c4.tolist(), [4, 0])
        self.assertEqual(c128.tolist(), [0, 0])

    def test_missing_seq_lens_raises(self):
        backend = _comp_backend(forward_metadata=dsv4.ForwardMetadata())
        backend.needs_cpu_seq_lens = True
        fm = _fm(backend)
        fm.positions_cmp_padding_c4 = torch.zeros(2)
        fm.positions_cmp_padding_c128 = torch.zeros(2)
        with self.assertRaises(RuntimeError):
            backend.update_verify_buffers_to_fill_after_draft(
                _fb(positions=torch.zeros(2), draft_token_num=2),
                cuda_graph_bs=1,
            )


def _i32(values):
    return torch.tensor(values, dtype=torch.int32)


def _replay_backend(**attrs):
    backend = object.__new__(DeepseekV4AscendAttnBackend)
    backend.device = torch.device("cpu")
    backend.page_size = 4
    backend.speculative_num_draft_tokens = 2
    backend.speculative_step_id = 0
    backend.is_hybrid_swa = False
    backend.is_draft_worker = False
    backend._dsv4_has_c4 = True
    backend._dsv4_has_c128 = False
    backend._dsv4_has_low_ratio = False
    backend._dsv4_index_topk = 2
    backend._dsv4_kv_head_num = 1
    backend._dsv4_sliding_window_size = 8
    backend._is_dspark_draft_worker = False
    backend._is_eagle_algorithm = False
    backend._dsv4_compress_ratios = (4, 128)
    backend._dsv4_unique_compress_ratios = (4, 128)
    backend._dsv4_state_pools_by_ratio = {}
    backend.graph_metadata = {}
    for key, value in attrs.items():
        setattr(backend, key, value)
    return backend


def _replay_mode(*, target_verify=False, decode=True, idle=False):
    return type(
        "_Mode",
        (),
        {
            "is_target_verify": lambda self: target_verify,
            "is_decode": lambda self: decode,
            "is_decode_or_idle": lambda self: decode,
            "is_idle": lambda self: idle,
            "is_extend": lambda self: False,
            "is_draft_extend_v2": lambda self: False,
        },
    )()


class TestRefreshGraphSeqMetadata(CustomTestCase):
    def _fm(self, live_mask=None):
        return SimpleNamespace(
            actual_seq_lengths_q_pa=_i32([0, 1, 2]),
            seq_lens_cpu_int=None,
            dsv41_live_mask_buf=live_mask,
            actual_seq_lengths_kv=_i32([0, 0]),
        )

    def test_decode_writes_seq_lens_and_live_mask(self):
        backend = _replay_backend()
        backend._seq_lens_cpu_int_view = lambda rows: torch.zeros(
            rows, dtype=torch.int32
        )
        live_mask = torch.zeros(2, dtype=torch.bool)
        fm = self._fm(live_mask)
        ctx = SimpleNamespace(
            fm=fm,
            ragged_layout=None,
            live_seq_lens=_i32([3, 0]),
            graph_mode=_replay_mode(),
            final_seq_lens_cpu=torch.tensor([4, 1]),
            live_seq_lens_cpu=torch.tensor([3, 0]),
            bs=2,
            tokens_per_bs=1,
        )

        backend._refresh_graph_seq_metadata(ctx)

        self.assertEqual(fm.seq_lens_cpu_int.tolist(), [4, 1])
        self.assertEqual(fm.actual_seq_lengths_kv.tolist(), [3, 1])
        self.assertEqual(live_mask.tolist(), [True, False])

    def test_verify_uses_final_lengths_and_ragged_indptr(self):
        backend = _replay_backend()
        backend._seq_lens_cpu_int_view = lambda rows: torch.zeros(
            rows, dtype=torch.int32
        )
        live_mask = torch.zeros(4, dtype=torch.bool)
        fm = self._fm(live_mask)
        ctx = SimpleNamespace(
            fm=fm,
            ragged_layout=SimpleNamespace(
                qo_indptr_device=_i32([0, 2, 4]),
                graph_num_tokens=4,
            ),
            live_seq_lens=_i32([3, 0]),
            graph_mode=_replay_mode(target_verify=True),
            final_seq_lens_cpu=torch.tensor([5, 2]),
            live_seq_lens_cpu=torch.tensor([3, 0]),
            bs=2,
            raw_bs=2,
            is_idle_replay=False,
            forward_batch=SimpleNamespace(out_cache_loc=_i32([10, 11, 12, 13])),
            tokens_per_bs=1,
            device=torch.device("cpu"),
        )

        backend._refresh_graph_seq_metadata(ctx)

        self.assertEqual(fm.actual_seq_lengths_q_pa.tolist(), [0, 2, 4])
        self.assertEqual(fm.seq_lens_cpu_int.tolist(), [5, 0])
        self.assertEqual(fm.actual_seq_lengths_kv.tolist(), [5, 1])
        self.assertEqual(live_mask.tolist(), [True, True, False, False])


class TestRefreshCompressPageTables(CustomTestCase):
    def test_copies_computed_tables_into_the_graph(self):
        backend = _replay_backend()
        backend.token_to_kv_pool = "pool"
        backend.req_to_token = "req_to_token"
        backend.req_to_token_pool = "req_to_token_pool"
        backend._compute_compress_locs = MagicMock(
            return_value={"c4_page_table": "t4", "c128_page_table": "t128"}
        )
        backend._copy_page_table_into_graph = MagicMock()
        ctx = SimpleNamespace(
            has_compress=True,
            forward_batch=SimpleNamespace(
                req_pool_indices=_i32([0]), out_cache_loc=_i32([1])
            ),
            bs=1,
            compress_seq_lens=_i32([4]),
            compress_seq_lens_max=8,
            device=torch.device("cpu"),
        )

        backend._refresh_v4_compress_page_tables(ctx)

        keys = [
            call.args[0] for call in backend._copy_page_table_into_graph.call_args_list
        ]
        self.assertEqual(keys, ["c4_page_table", "c128_page_table"])
        self.assertTrue(backend._compute_compress_locs.call_args.kwargs["is_graph"])

    def test_skips_when_there_is_no_compression(self):
        backend = _replay_backend()
        backend._compute_compress_locs = MagicMock()
        backend._copy_page_table_into_graph = MagicMock()

        backend._refresh_v4_compress_page_tables(SimpleNamespace(has_compress=False))

        backend._compute_compress_locs.assert_not_called()


class TestRefreshDecodeCompress1d(CustomTestCase):
    def test_writes_slots_and_compression_paddings(self):
        backend = _replay_backend()
        backend._copy_1d_with_zero_tail = MagicMock()
        backend._stable_compact_1d = MagicMock()
        fm = SimpleNamespace(
            c4_loc=torch.zeros(2, dtype=torch.int32),
            c128_loc=torch.zeros(2, dtype=torch.int32),
            positions_cmp_padding_c4=torch.zeros(2, dtype=torch.int32),
            positions_cmp_padding_c128=torch.zeros(2, dtype=torch.int32),
        )
        ctx = SimpleNamespace(
            fm=fm,
            forward_batch=SimpleNamespace(
                out_cache_loc_dsv4=SimpleNamespace(
                    out_c4_loc="c4-loc", out_c128_loc="c128-loc"
                )
            ),
            live_seq_lens=_i32([4, 5]),
        )

        backend._refresh_v4_decode_compress_1d(
            ctx,
            torch.tensor([True, True]),
            torch.tensor([3, 4], dtype=torch.int32),
        )

        copied = [
            call.args[1] for call in backend._copy_1d_with_zero_tail.call_args_list
        ]
        self.assertEqual(copied, ["c4-loc", "c128-loc"])
        c4_call = backend._stable_compact_1d.call_args_list[0]
        self.assertIs(c4_call.args[0], fm.positions_cmp_padding_c4)
        self.assertEqual(c4_call.args[1].tolist(), [0, 1])
        self.assertEqual(c4_call.args[2].tolist(), [True, False])


class TestRefreshVerifyCompress1d(CustomTestCase):
    def test_mirrorless_path_fills_device_paddings(self):
        backend = _replay_backend()
        backend._fill_verify_positions_cmp_padding_one_device = MagicMock()
        backend._copy_1d_with_zero_tail = MagicMock()
        fm = SimpleNamespace(
            positions_cmp_padding_c4=torch.zeros(2, dtype=torch.int32),
            positions_cmp_padding_c128=torch.zeros(2, dtype=torch.int32),
            c4_loc=torch.zeros(2, dtype=torch.int32),
            c128_loc=torch.zeros(2, dtype=torch.int32),
        )
        ctx = SimpleNamespace(
            fm=fm,
            forward_batch=SimpleNamespace(
                positions=_i32([0, 1]), out_cache_loc_dsv4=None
            ),
            live_seq_lens=_i32([2, 2]),
            tokens_per_bs=1,
            mirrorless=True,
            ragged_layout=None,
        )

        backend._refresh_v4_verify_compress_1d(ctx)

        ratios = [
            call.args[2]
            for call in backend._fill_verify_positions_cmp_padding_one_device.call_args_list
        ]
        self.assertEqual(ratios, [4, 128])
        # A missing allocator bundle must clear the previous replay's slots.
        copied = [
            call.args[1] for call in backend._copy_1d_with_zero_tail.call_args_list
        ]
        self.assertEqual(copied, [None, None])


class TestRefreshGraphKernelMetadata(CustomTestCase):
    def _fm(self):
        return SimpleNamespace(
            actual_seq_lengths_q_pa=_i32([0, 1, 2]),
            actual_seq_lengths_kv=_i32([2, 2]),
            kernel_metadata={
                "c1a_metadata": torch.zeros(3, dtype=torch.int32),
                "c4a_metadata": torch.zeros(3, dtype=torch.int32),
                "c128a_metadata": torch.zeros(3, dtype=torch.int32),
                "li_quant_metadata": torch.zeros(3, dtype=torch.int32),
            },
            c4_topk_indices=torch.zeros(2, 2, dtype=torch.int32),
        )

    def test_v4_refreshes_v4_kernel_metadata(self):
        backend = _replay_backend()
        fm = self._fm()
        backend._kernel_metadata_from_parts = MagicMock(
            return_value={
                "c1a_metadata": torch.ones(3, dtype=torch.int32),
                "c4a_metadata": torch.ones(3, dtype=torch.int32),
            }
        )

        backend._refresh_graph_kernel_metadata(SimpleNamespace(fm=fm, bs=2))

        self.assertTrue(fm.kernel_metadata["c1a_metadata"].eq(1).all().item())
        self.assertTrue(fm.kernel_metadata["c4a_metadata"].eq(1).all().item())
        # Keys the new metadata does not carry keep their previous contents.
        self.assertTrue(fm.kernel_metadata["c128a_metadata"].eq(0).all().item())
        self.assertTrue(fm.c4_topk_indices.eq(-1).all().item())

    def test_v41_refreshes_in_place_through_ds41_ops(self):
        backend = _replay_backend(_dsv4_has_low_ratio=True)
        fm = self._fm()
        backend.forward_metadata = "previous"
        backend._dsv41_attention_kernel_metadata = MagicMock()
        backend._dsv41_index_kernel_metadata = MagicMock()
        forward_batch = SimpleNamespace()

        backend._refresh_graph_kernel_metadata(
            SimpleNamespace(fm=fm, bs=2, forward_batch=forward_batch)
        )

        backend._dsv41_attention_kernel_metadata.assert_called_once_with(forward_batch)
        backend._dsv41_index_kernel_metadata.assert_called_once_with(forward_batch)
        self.assertEqual(backend.forward_metadata, "previous")


class TestApplyDsv4GraphMetadata(CustomTestCase):
    def test_capture_fills_page_tables(self):
        block_tables = torch.zeros(4, 3, dtype=torch.int32)
        block_tables_swa = torch.zeros(4, 3, dtype=torch.int32)
        metadata = SimpleNamespace(
            block_tables=block_tables, block_tables_swa=block_tables_swa
        )
        backend = _replay_backend(
            is_hybrid_swa=True,
            graph_metadata={"2": metadata},
            req_to_token=torch.arange(32, dtype=torch.int32).view(4, 8),
            full_to_swa_index_mapping=torch.arange(32, dtype=torch.int64),
        )
        forward_batch: Any = SimpleNamespace(
            batch_size=2,
            req_pool_indices=_i32([0, 1]),
            seq_lens=torch.tensor([3, 5], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([3, 5], dtype=torch.int32),
            spec_info=None,
            forward_mode=_replay_mode(target_verify=False, decode=True),
        )

        backend._apply_dsv4_graph_metadata(
            metadata_key="2", forward_batch=forward_batch, in_capture=True
        )

        # max_len = 5 -> ceil(5 / 4) = 2 pages, read at stride page_size.
        self.assertEqual(block_tables[:2, :2].tolist(), [[0, 1], [2, 3]])
        self.assertTrue(block_tables[:2, 2:].eq(0).all().item())
        self.assertEqual(block_tables_swa[:2, :2].tolist(), [[0, 1], [2, 3]])
        self.assertTrue(block_tables_swa[:2, 2:].eq(0).all().item())
        self.assertIs(backend.forward_metadata, metadata)
        self.assertTrue(backend.graph_mode)


class TestInitDsv4GraphBuffers(CustomTestCase):
    def test_allocates_page_tables_and_kernel_metadata(self):
        backend = _replay_backend(
            graph_metadata={"block_tables": torch.zeros(4, 3, dtype=torch.int32)}
        )

        with patch.object(
            dsv4.npu_attention_ops, "get_sparse_flash_mla_metadata_size", return_value=3
        ):
            backend._init_dsv4_graph_buffers(max_bs=4, max_num_tokens=8)

        gm = backend.graph_metadata
        self.assertEqual(tuple(gm["swa_page_table"].shape), (4, 3))
        self.assertTrue(gm["swa_page_table"].eq(-1).all().item())
        self.assertEqual(tuple(gm["c4_page_table"].shape), (4, 3))
        self.assertEqual(tuple(gm["c128_page_table"].shape), (4, 3))
        self.assertEqual(tuple(gm["c4_topk_indices"].shape), (8, 2))
        self.assertTrue(gm["c4_topk_indices"].eq(-1).all().item())
        for key in (
            "kernel_metadata_c1a",
            "kernel_metadata_c4a",
            "kernel_metadata_c128a",
            "kernel_metadata_li_quant",
        ):
            self.assertIn(key, gm)
        self.assertEqual(gm["kernel_metadata_c1a"].dtype, torch.int32)


class TestInitForwardMetadataOutGraph(CustomTestCase):
    def test_capture_initialises_then_applies(self):
        backend = _replay_backend()
        backend._dspark_ragged_verify_layout = MagicMock(return_value=None)
        backend._init_dsv4_graph_metadata = MagicMock()
        backend._apply_dsv4_graph_metadata = MagicMock()
        forward_batch: Any = SimpleNamespace(batch_size=2)

        backend.init_forward_metadata_out_graph(forward_batch, in_capture=True)

        backend._init_dsv4_graph_metadata.assert_called_once_with(
            metadata_key=2, forward_batch=forward_batch, ragged_layout=None
        )
        backend._apply_dsv4_graph_metadata.assert_called_once_with(
            metadata_key=2, forward_batch=forward_batch, in_capture=True
        )

    def test_replay_skips_initialisation(self):
        backend = _replay_backend()
        backend._dspark_ragged_verify_layout = MagicMock(return_value=None)
        backend._init_dsv4_graph_metadata = MagicMock()
        backend._apply_dsv4_graph_metadata = MagicMock()

        backend.init_forward_metadata_out_graph(
            SimpleNamespace(batch_size=3), in_capture=False
        )

        backend._init_dsv4_graph_metadata.assert_not_called()
        backend._apply_dsv4_graph_metadata.assert_called_once()


class TestInitForwardMetadata(CustomTestCase):
    def _replay_backend(self, base_metadata):
        backend = _replay_backend()
        backend._seq_lens_cpu_int_view = lambda rows: torch.zeros(
            rows, dtype=torch.int32
        )
        backend._dspark_ragged_verify_layout = MagicMock(return_value=None)
        backend._init_dspark_sparse_metadata = MagicMock()
        backend._compute_kernel_metadata = MagicMock(return_value={})
        backend._dsv4_compress_ratios = []
        backend.token_to_kv_pool = SimpleNamespace()
        setattr(backend, "_base_metadata", base_metadata)
        return backend

    def _run_base(self, backend):
        def _base_init(this, forward_batch):
            this.forward_metadata = backend._base_metadata

        return patch.object(dsv4.AscendAttnBackend, "init_forward_metadata", _base_init)

    def test_decode_fills_query_lengths(self):
        base_metadata = SimpleNamespace(
            block_tables="block-tables",
            block_tables_swa=None,
            seq_lens_cpu_int=torch.tensor([3, 4], dtype=torch.int32),
            actual_seq_lengths_kv=None,
        )
        backend = self._replay_backend(base_metadata)
        forward_batch: Any = SimpleNamespace(
            batch_size=2,
            seq_lens=torch.tensor([3, 4], dtype=torch.int32),
            forward_mode=_replay_mode(decode=True),
        )

        with self._run_base(backend):
            backend.init_forward_metadata(forward_batch)

        fm = backend.forward_metadata
        self.assertEqual(fm.seq_lens_cpu_int.tolist(), [3, 4])
        self.assertEqual(fm.actual_seq_lengths_q.tolist(), [1, 2])
        self.assertEqual(fm.actual_seq_lengths_q_pa.tolist(), [0, 1, 2])
        self.assertEqual(fm.actual_seq_lengths_q_pa_cpu.tolist(), [0, 1, 2])
        self.assertEqual(fm.swa_page_table, "block-tables")
        self.assertEqual(fm.actual_seq_lengths_kv.tolist(), [3, 4])
        self.assertEqual(fm.kernel_metadata, {})
        backend._compute_kernel_metadata.assert_called_once_with(forward_batch)

    def test_idle_clears_metadata_and_returns(self):
        base_metadata = SimpleNamespace(
            block_tables=None,
            block_tables_swa=None,
            seq_lens_cpu_int=None,
            actual_seq_lengths_kv=None,
        )
        backend = self._replay_backend(base_metadata)
        forward_batch: Any = SimpleNamespace(
            batch_size=0,
            seq_lens=torch.zeros(0, dtype=torch.int32),
            forward_mode=_replay_mode(decode=False, idle=True),
        )

        with self._run_base(backend):
            backend.init_forward_metadata(forward_batch)

        fm = backend.forward_metadata
        self.assertIsNone(fm.actual_seq_lengths_q)
        self.assertIsNone(fm.actual_seq_lengths_q_pa)
        self.assertEqual(fm.kernel_metadata, {})
        backend._compute_kernel_metadata.assert_not_called()


class TestBreakablePrefillGraphHooks(CustomTestCase):
    def test_capture_allocates_capacity_metadata(self):
        backend = _replay_backend()
        backend._dsv4_is_v41_model = False
        backend.init_forward_metadata = MagicMock()
        forward_batch: Any = SimpleNamespace(
            batch_size=dsv4.MAX_PREFILL_GRAPH_REQS,
            can_run_tbo=False,
            max_seq_len_override=None,
            positions=torch.zeros(4, 1, dtype=torch.int32),
        )

        with patch.object(
            dsv4.Dsv4PrefillGraphMetadata,
            "allocate",
            return_value=SimpleNamespace(metadata="captured"),
        ) as allocate:
            out = backend.init_forward_metadata_for_breakable_cuda_graph_capture(
                forward_batch
            )

        self.assertEqual(out, "captured")
        backend.init_forward_metadata.assert_called_once_with(forward_batch)
        self.assertEqual(allocate.call_args.kwargs["num_tokens"], 4)

    def test_capture_rejects_oversized_batch(self):
        backend = _replay_backend()
        backend.init_forward_metadata = MagicMock()
        forward_batch: Any = SimpleNamespace(
            batch_size=dsv4.MAX_PREFILL_GRAPH_REQS + 1, can_run_tbo=False
        )

        with self.assertRaisesRegex(RuntimeError, "capacity is"):
            backend.init_forward_metadata_for_breakable_cuda_graph_capture(
                forward_batch
            )

    def test_capture_rejects_tbo(self):
        backend = _replay_backend()
        backend.init_forward_metadata = MagicMock()
        forward_batch: Any = SimpleNamespace(batch_size=1, can_run_tbo=True)

        with self.assertRaisesRegex(RuntimeError, "does not support TBO"):
            backend.init_forward_metadata_for_breakable_cuda_graph_capture(
                forward_batch
            )

    def test_replay_refreshes_state_and_swaps_metadata(self):
        backend = _replay_backend()
        backend.init_forward_metadata = MagicMock()
        state = SimpleNamespace(refresh=MagicMock())
        capture_metadata: Any = SimpleNamespace(dsv4_prefill_graph_state=state)
        forward_batch: Any = SimpleNamespace(can_run_tbo=False)

        backend.prepare_forward_metadata_for_breakable_cuda_graph_replay(
            capture_metadata, forward_batch
        )

        backend.init_forward_metadata.assert_called_once_with(forward_batch)
        state.refresh.assert_called_once()
        self.assertIs(backend.forward_metadata, capture_metadata)

    def test_replay_requires_captured_metadata(self):
        backend = _replay_backend()
        with self.assertRaisesRegex(RuntimeError, "missing its captured metadata"):
            backend.prepare_forward_metadata_for_breakable_cuda_graph_replay(
                SimpleNamespace(),
                SimpleNamespace(can_run_tbo=False),
            )

    def test_replay_rejects_tbo(self):
        backend = _replay_backend()
        capture_metadata: Any = SimpleNamespace(
            dsv4_prefill_graph_state=SimpleNamespace(refresh=MagicMock())
        )
        with self.assertRaisesRegex(RuntimeError, "does not support TBO"):
            backend.prepare_forward_metadata_for_breakable_cuda_graph_replay(
                capture_metadata, SimpleNamespace(can_run_tbo=True)
            )


class TestInitDsv4GraphMetadata(CustomTestCase):
    def _graph_metadata(self):
        def _zeros(*shape):
            return torch.zeros(*shape, dtype=torch.int32)

        return {
            "block_tables": _zeros(4, 3),
            "swa_page_table": _zeros(4, 3),
            "c4_page_table": _zeros(4, 3),
            "c128_page_table": _zeros(4, 3),
            "kernel_metadata_c1a": _zeros(3),
            "kernel_metadata_c4a": _zeros(3),
            "kernel_metadata_c128a": _zeros(3),
            "kernel_metadata_li_quant": _zeros(3),
            "c4_topk_indices": _zeros(8, 2),
        }

    def test_builds_capture_sized_metadata(self):
        backend = _replay_backend(graph_metadata=self._graph_metadata())
        backend._dsv4_graph_tokens_per_req = 1
        forward_batch: Any = SimpleNamespace(
            batch_size=2, forward_mode=_replay_mode(decode=True)
        )

        backend._init_dsv4_graph_metadata(
            metadata_key="2", forward_batch=forward_batch, ragged_layout=None
        )

        metadata = backend.graph_metadata["2"]
        self.assertEqual(metadata.actual_seq_lengths_q_pa.tolist(), [0, 1, 2])
        self.assertEqual(metadata.actual_seq_lengths_q.tolist(), [1, 2])
        self.assertEqual(metadata.actual_seq_lengths_kv.tolist(), [1, 1])
        self.assertEqual(metadata.dsv4_max_input_capacity, 1)
        self.assertEqual(tuple(metadata.swa_loc.shape), (2,))
        self.assertIsNone(metadata.dsv4_cycle_state_block_table)
        self.assertEqual(metadata.dsv4_explicit_state_block_tables, {})
        self.assertEqual(metadata.ori_mask_mode, 4)
        self.assertEqual(metadata.ori_win_left, 7)
        self.assertIn("c1a_metadata", metadata.kernel_metadata)
        self.assertEqual(tuple(metadata.c4_topk_indices.shape), (2, 2))


class TestBackendInit(CustomTestCase):
    def test_reads_model_config(self):
        cfg = SimpleNamespace(
            num_attention_heads=8,
            head_dim=64,
            sliding_window_size=128,
            hf_config=SimpleNamespace(
                index_topk=4,
                index_n_heads=2,
                index_head_dim=32,
                compress_ratios=[4, 128],
            ),
        )
        runner: Any = SimpleNamespace(
            model_config=cfg,
            spec_algorithm=None,
            is_draft_worker=False,
            decode_num_tokens_per_req=lambda: 1,
        )

        def _base_init(self, model_runner, speculative_step_id=0):
            self.token_to_kv_pool = SimpleNamespace(compress_state_pools=[])

        with (
            patch.object(dsv4.AscendAttnBackend, "__init__", _base_init),
            patch.object(
                dsv4,
                "get_parallel",
                return_value=SimpleNamespace(
                    attn_tp_size=2, attn_cp_size=1, attn_dcp_size=1
                ),
            ),
            patch.object(dsv4, "check_cuda_graph_backend", return_value=False),
        ):
            backend = dsv4.DeepseekV4AscendAttnBackend(runner)

        self.assertFalse(backend.use_graph_swa_mask)
        self.assertEqual(backend._dsv4_q_head_num, 4)
        self.assertEqual(backend._dsv4_kv_head_num, 1)
        self.assertEqual(backend._dsv4_index_topk, 4)
        self.assertEqual(backend._dsv4_compress_ratios, [4, 128])
        self.assertTrue(backend._dsv4_has_c4)
        self.assertTrue(backend._dsv4_has_c128)
        self.assertFalse(backend._dsv4_has_low_ratio)
        self.assertEqual(backend._dsv4_sliding_window_size, 128)
        self.assertEqual(backend._dsv4_unique_compress_ratios, [4, 128])
        self.assertEqual(backend._dsv4_graph_tokens_per_req, 1)
        self.assertFalse(backend.use_captured_forward_metadata_for_breakable_cuda_graph)


class TestMultiStepDraftBackendInit(CustomTestCase):
    def test_builds_one_backend_per_step(self):
        with patch.object(dsv4, "DeepseekV4AscendAttnBackend") as backend_cls:
            backend = dsv4.DeepseekV4AscendMultiStepDraftBackend(
                model_runner="runner", topk=2, speculative_num_steps=3
            )

        self.assertEqual(backend.topk, 2)
        self.assertEqual(backend.speculative_num_steps, 3)
        self.assertEqual(backend_cls.call_count, 3)
        self.assertEqual(
            [call.kwargs["speculative_step_id"] for call in backend_cls.call_args_list],
            [0, 1, 2],
        )
        self.assertEqual(
            [call.args[0] for call in backend_cls.call_args_list],
            ["runner", "runner", "runner"],
        )


class TestRefreshGraphDsparkSparseMetadata(CustomTestCase):
    def _ctx(self, *, idle=False, live_seq_lens=(2, 2)):
        fm = SimpleNamespace(
            ori_sparse_indices=torch.full((4, 1, 3), -1, dtype=torch.int32),
            ori_topk_length=torch.zeros(4, 1, dtype=torch.int32),
        )
        return SimpleNamespace(
            fm=fm,
            graph_mode=_replay_mode(target_verify=True, decode=False),
            is_idle_replay=idle,
            live_seq_lens=_i32(list(live_seq_lens)),
            raw_bs=2,
            tokens_per_bs=2,
        ), fm

    def test_skips_non_dspark_workers(self):
        backend = _replay_backend()
        backend._build_dspark_sparse_metadata = MagicMock()
        ctx, _ = self._ctx()

        backend._refresh_graph_dspark_sparse_metadata(ctx)

        backend._build_dspark_sparse_metadata.assert_not_called()

    def test_idle_replay_neutralises_buffers(self):
        backend = _replay_backend(_is_dspark_draft_worker=True)
        ctx, fm = self._ctx(idle=True)

        backend._refresh_graph_dspark_sparse_metadata(ctx)

        self.assertTrue(fm.ori_sparse_indices[..., 0].eq(0).all().item())
        self.assertTrue(fm.ori_topk_length.eq(0).all().item())

    def test_live_replay_writes_live_prefix(self):
        backend = _replay_backend(_is_dspark_draft_worker=True)
        ctx, fm = self._ctx()
        src = torch.zeros(4, 3, dtype=torch.int32)
        src_len = torch.full((4,), 2, dtype=torch.int32)
        backend._build_dspark_sparse_metadata = MagicMock(return_value=(src, src_len))

        backend._refresh_graph_dspark_sparse_metadata(ctx)

        self.assertTrue(fm.ori_sparse_indices[:4, 0, :].eq(0).all().item())
        self.assertEqual(fm.ori_topk_length[:4, 0].tolist(), [2, 2, 2, 2])
        self.assertEqual(
            backend._build_dspark_sparse_metadata.call_args.kwargs["block_size"], 2
        )

    def test_missing_buffers_raise(self):
        backend = _replay_backend(_is_dspark_draft_worker=True)
        ctx, fm = self._ctx()
        fm.ori_sparse_indices = None

        with self.assertRaisesRegex(RuntimeError, "missing its captured"):
            backend._refresh_graph_dspark_sparse_metadata(ctx)

    def test_shape_mismatch_raises(self):
        backend = _replay_backend(_is_dspark_draft_worker=True)
        ctx, _ = self._ctx()
        src = torch.zeros(8, 3, dtype=torch.int32)
        src_len = torch.zeros(8, dtype=torch.int32)
        backend._build_dspark_sparse_metadata = MagicMock(return_value=(src, src_len))

        with self.assertRaisesRegex(RuntimeError, "shape mismatch"):
            backend._refresh_graph_dspark_sparse_metadata(ctx)


def _lr_backend(**attrs) -> DeepseekV4AscendAttnBackend:
    """A DeepseekV4AscendAttnBackend built without its device-bound __init__."""
    backend = object.__new__(DeepseekV4AscendAttnBackend)
    backend._dsv4_compress_ratios = (1, 2)
    backend._dsv4_unique_compress_ratios = [1, 2]
    backend._dsv4_has_c4 = False
    backend._dsv4_has_c128 = False
    backend._is_dspark_algorithm = False
    backend.page_size = 16
    backend._dsv4_index_topk = 4
    backend._dsv41_candidate_source_layer = -1
    backend._dsv41_index_source_layers = ()
    backend._dsv41_candidate_block_size = 8
    backend._dsv41_candidate_topk_blocks = 2
    backend._dsv4_sliding_window_size = 4
    backend._dsv4_q_head_num = 2
    backend._dsv4_head_dim = 8
    backend._dsv4_index_n_heads = 2
    backend._dsv4_index_head_dim = 8
    backend.tail_source_kv_layer_id = None
    backend.forward_metadata = dsv4.ForwardMetadata()
    for key, value in attrs.items():
        setattr(backend, key, value)
    return backend


class TestDs41LowRatios(CustomTestCase):
    def test_filters_one_and_two(self):
        backend = _lr_backend()
        self.assertEqual(backend._dsv41_low_ratios(), [1, 2])

    def test_empty(self):
        backend = _lr_backend(_dsv4_unique_compress_ratios=[4, 128])
        self.assertEqual(backend._dsv41_low_ratios(), [])


class TestCandidateRatio(CustomTestCase):
    def test_out_of_range_returns_none(self):
        backend = _lr_backend(_dsv41_candidate_source_layer=5)
        self.assertIsNone(backend._dsv41_candidate_ratio())

    def test_negative_returns_none(self):
        backend = _lr_backend(_dsv41_candidate_source_layer=-1)
        self.assertIsNone(backend._dsv41_candidate_ratio())

    def test_valid_returns_ratio(self):
        backend = _lr_backend(
            _dsv41_candidate_source_layer=1,
            _dsv4_compress_ratios=(1, 2),
        )
        self.assertEqual(backend._dsv41_candidate_ratio(), 2)

    def test_has_consumers(self):
        backend = _lr_backend(
            _dsv41_candidate_source_layer=0,
            _dsv4_compress_ratios=(1, 2),
            _dsv41_index_source_layers=[0, 1],
        )
        self.assertTrue(backend._dsv41_has_candidate_consumers())

    def test_no_consumers(self):
        backend = _lr_backend(
            _dsv41_candidate_source_layer=1,
            _dsv4_compress_ratios=(1, 2),
            _dsv41_index_source_layers=[0, 1],
        )
        self.assertFalse(backend._dsv41_has_candidate_consumers())


class TestForwardLowRatioSources(CustomTestCase):
    def _layer(self, **overrides) -> Any:
        base = dict(layer_id=0, compressor=MagicMock(), indexer=MagicMock())
        base.update(overrides)
        return SimpleNamespace(**base)

    def test_idle_returns(self):
        backend = _lr_backend()
        backend._low_ratio_compress = MagicMock()
        backend._low_ratio_index_topk = MagicMock()
        backend.forward_low_ratio_sources(
            layer=self._layer(),
            x=torch.zeros(1),
            q_lora=torch.zeros(1),
            positions=torch.zeros(1),
            forward_batch=_fb(forward_mode=ForwardMode.IDLE),
        )
        backend._low_ratio_compress.assert_not_called()

    def test_encoder_swa_replay_skips_compressor(self):
        backend = _lr_backend()
        backend._low_ratio_compress = MagicMock()
        backend._low_ratio_index_topk = MagicMock()
        with patch.object(dsv4, "is_npu_arch35", return_value=True):
            backend.forward_low_ratio_sources(
                layer=self._layer(),
                x=torch.zeros(1),
                q_lora=torch.zeros(1),
                positions=torch.zeros(1),
                forward_batch=_fb(
                    forward_mode=ForwardMode.EXTEND, encoder_swa_replay=True
                ),
            )
        backend._low_ratio_compress.assert_not_called()
        backend._low_ratio_index_topk.assert_called_once()

    def test_tail_layer_skips_compressor(self):
        backend = _lr_backend(tail_source_kv_layer_id=3)
        backend._low_ratio_compress = MagicMock()
        backend._low_ratio_index_topk = MagicMock()
        with patch.object(dsv4, "is_npu_arch35", return_value=True):
            backend.forward_low_ratio_sources(
                layer=self._layer(layer_id=3),
                x=torch.zeros(1),
                q_lora=torch.zeros(1),
                positions=torch.zeros(1),
                forward_batch=_fb(
                    forward_mode=ForwardMode.EXTEND, encoder_swa_replay=False
                ),
            )
        backend._low_ratio_compress.assert_not_called()
        backend._low_ratio_index_topk.assert_called_once()

    def test_runs_both_when_enabled(self):
        backend = _lr_backend()
        backend._low_ratio_compress = MagicMock(return_value="latent")
        backend._low_ratio_index_topk = MagicMock()
        with patch.object(dsv4, "is_npu_arch35", return_value=True):
            backend.forward_low_ratio_sources(
                layer=self._layer(),
                x=torch.zeros(1),
                q_lora=torch.zeros(1),
                positions=torch.zeros(1),
                forward_batch=_fb(
                    forward_mode=ForwardMode.EXTEND, encoder_swa_replay=False
                ),
            )
        backend._low_ratio_compress.assert_called_once()
        self.assertEqual(backend._low_ratio_index_topk.call_args.args[1], "latent")

    def test_none_modules_skip(self):
        backend = _lr_backend()
        backend._low_ratio_compress = MagicMock()
        backend._low_ratio_index_topk = MagicMock()
        with patch.object(dsv4, "is_npu_arch35", return_value=True):
            backend.forward_low_ratio_sources(
                layer=self._layer(compressor=None, indexer=None),
                x=torch.zeros(1),
                q_lora=torch.zeros(1),
                positions=torch.zeros(1),
                forward_batch=_fb(
                    forward_mode=ForwardMode.EXTEND, encoder_swa_replay=False
                ),
            )
        backend._low_ratio_compress.assert_not_called()
        backend._low_ratio_index_topk.assert_not_called()


class TestLowRatioIndexTopk(CustomTestCase):
    def _run(self, backend, indexer):
        layer = SimpleNamespace(indexer=indexer, compress_ratio=1, layer_id=0)
        backend._low_ratio_index_topk(
            layer, None, torch.zeros(2), torch.zeros(2, 4), torch.zeros(2), None
        )

    def test_owns_k_and_full_topk(self):
        backend = _lr_backend()
        backend._dsv41_index_k_store = MagicMock()
        backend._dsv41_index_full_topk = MagicMock(return_value=("topk", None))
        self._run(
            backend,
            SimpleNamespace(
                owns_k=True, is_candidate_source=False, uses_candidates=False
            ),
        )
        backend._dsv41_index_k_store.assert_called_once()
        self.assertEqual(_fm(backend).c1_topk_indices, "topk")

    def test_candidate_source_sets_blocks(self):
        backend = _lr_backend()
        backend._dsv41_index_k_store = MagicMock()
        backend._dsv41_index_full_topk = MagicMock(return_value=("topk", "blocks"))
        self._run(
            backend,
            SimpleNamespace(
                owns_k=False, is_candidate_source=True, uses_candidates=False
            ),
        )
        backend._dsv41_index_full_topk.assert_called_once()
        self.assertEqual(_fm(backend).dsv41_candidate_blocks, "blocks")

    def test_consumer_uses_qsli(self):
        backend = _lr_backend()
        backend._dsv41_index_qsli_topk = MagicMock(return_value="qsli")
        self._run(
            backend,
            SimpleNamespace(
                owns_k=False, is_candidate_source=False, uses_candidates=True
            ),
        )
        self.assertEqual(_fm(backend).c1_topk_indices, "qsli")


class TestDs41IndexKStore(CustomTestCase):
    def _layer(self, **overrides):
        base = dict(
            layer_id=0,
            compress_ratio=1,
            indexer=SimpleNamespace(
                wk=SimpleNamespace(weight=torch.zeros(4, 4)),
                k_norm=SimpleNamespace(weight=torch.ones(4), eps=1e-6),
                is_candidate_source=False,
                candidate_block_size=8,
            ),
            freqs_cis=torch.zeros(2),
            rotary_emb=None,
        )
        base.update(overrides)
        return SimpleNamespace(**base)

    def test_latent_none_raises(self):
        backend = _lr_backend()
        with self.assertRaises(RuntimeError):
            backend._dsv41_index_k_store(self._layer(), None)

    def test_missing_loc_raises(self):
        backend = _lr_backend()
        backend.token_to_kv_pool = MagicMock()
        with self.assertRaises(RuntimeError):
            backend._dsv41_index_k_store(self._layer(), torch.zeros(2, 4))

    def test_missing_positions_raises(self):
        backend = _lr_backend()
        backend.token_to_kv_pool = MagicMock()
        _fm(backend).c1_loc = torch.zeros(2, dtype=torch.int32)
        with self.assertRaises(RuntimeError):
            backend._dsv41_index_k_store(self._layer(), torch.zeros(2, 4))

    def _patch_ops(self):
        rope = SimpleNamespace(get_cos_sin=MagicMock(return_value=(None, None)))
        ops = SimpleNamespace(indexer_prologue_k_dsl=MagicMock())
        return rope, ops

    def test_normal_single_write(self):
        backend = _lr_backend()
        backend.token_to_kv_pool = MagicMock()
        fm = _fm(backend)
        fm.c1_loc = torch.zeros(2, dtype=torch.int32)
        fm.positions_cmp_padding_c1 = torch.zeros(2)
        rope, ops = self._patch_ops()
        with (
            patch.object(dsv4.Dsv4NpuRoPE, "for_freqs", return_value=rope),
            patch.object(dsv4, "_ds41_ops", return_value=ops),
            patch.object(dsv4, "is_npu_arch35", return_value=True),
            patch.object(
                dsv4.npu_data_move_ops, "format_cast", side_effect=lambda t, f: t
            ),
        ):
            backend._dsv41_index_k_store(self._layer(), torch.zeros(2, 4))
        self.assertEqual(ops.indexer_prologue_k_dsl.call_count, 1)

    def test_candidate_source_single_write(self):
        backend = _lr_backend()
        backend.token_to_kv_pool = MagicMock()
        fm = _fm(backend)
        fm.c1_loc = torch.zeros(2, dtype=torch.int32)
        fm.positions_cmp_padding_c1 = torch.zeros(2)
        layer = self._layer(
            indexer=SimpleNamespace(
                wk=SimpleNamespace(weight=torch.zeros(4, 4)),
                k_norm=SimpleNamespace(weight=torch.ones(4), eps=1e-6),
                is_candidate_source=True,
                candidate_block_size=8,
            )
        )
        rope, ops = self._patch_ops()
        with (
            patch.object(dsv4.Dsv4NpuRoPE, "for_freqs", return_value=rope),
            patch.object(dsv4, "_ds41_ops", return_value=ops),
            patch.object(dsv4, "is_npu_arch35", return_value=True),
            patch.object(
                dsv4.npu_data_move_ops, "format_cast", side_effect=lambda t, f: t
            ),
        ):
            backend._dsv41_index_k_store(layer, torch.zeros(2, 4))
        # QSLI shares the QLI index-K pool, so the source layer stores once.
        self.assertEqual(ops.indexer_prologue_k_dsl.call_count, 1)


class TestDs41IndexQ(CustomTestCase):
    def test_returns_packed_scales_and_weights(self):
        backend = _lr_backend()
        layer = SimpleNamespace(
            indexer=SimpleNamespace(
                index_head_dim=8,
                rope_head_dim=2,
                n_heads=2,
                wq_b=MagicMock(return_value=(torch.ones(2, 16), None)),
                head_weights=MagicMock(return_value=torch.ones(2, 2)),
            ),
            freqs_cis=torch.zeros(2),
            rotary_emb=None,
        )
        rope = SimpleNamespace(get_cos_sin=MagicMock(return_value=(None, None)))
        with (
            patch.object(dsv4.Dsv4NpuRoPE, "for_freqs", return_value=rope),
            patch.object(dsv4.Dsv4NpuRoPE, "apply_rotary_mul_inplace"),
            patch.object(dsv4, "is_npu_arch35", return_value=True),
            patch.object(
                dsv4.npu_quant_ops,
                "dynamic_mx_quant",
                return_value=(
                    torch.zeros(2, 2, 4, dtype=torch.uint8),
                    torch.zeros(2, 2, 4, dtype=torch.uint8),
                ),
            ),
        ):
            q_packed, descale_q, w = backend._dsv41_index_q(
                layer, torch.zeros(2, 4), torch.zeros(2, 4), torch.zeros(2)
            )
        self.assertEqual(q_packed.shape, (2, 2, 4))
        self.assertEqual(descale_q.shape, (2, 2, 2, 2))
        self.assertEqual(w.shape, (2, 2))


class TestDs41IndexFullTopk(CustomTestCase):
    def _layer(self, **overrides):
        base = dict(
            layer_id=0,
            compress_ratio=1,
            indexer=SimpleNamespace(
                index_head_dim=8,
                candidate_topk_blocks=2,
                candidate_block_size=8,
            ),
        )
        base.update(overrides)
        return SimpleNamespace(**base)

    def _lr_backend(self):
        backend = _lr_backend()
        backend._dsv41_index_q = MagicMock(
            return_value=(
                torch.zeros(2, 2, 4),
                torch.zeros(2, 2, 2, 2),
                torch.zeros(2, 2),
            )
        )
        backend._dsv41_qli_kv_lens = MagicMock(return_value=torch.tensor([8, 8]))
        pool = MagicMock()
        backend.token_to_kv_pool = pool
        pool.get_index_k.return_value = torch.zeros(2, 2, 4)
        pool.get_index_scale.return_value = torch.zeros(2, 2, 4, dtype=torch.uint8)
        return backend

    def test_missing_page_table_raises(self):
        backend = self._lr_backend()
        with patch.object(dsv4, "is_npu_arch35", return_value=True):
            with self.assertRaises(RuntimeError):
                backend._dsv41_index_full_topk(
                    self._layer(),
                    torch.zeros(2, 4),
                    torch.zeros(2, 4),
                    torch.zeros(2),
                    SimpleNamespace(),
                )

    def test_missing_metadata_raises(self):
        backend = self._lr_backend()
        fm = _fm(backend)
        fm.c1_index_page_table = torch.zeros(1, 1)
        fm.kernel_metadata = {}
        with patch.object(dsv4, "is_npu_arch35", return_value=True):
            with self.assertRaises(RuntimeError):
                backend._dsv41_index_full_topk(
                    self._layer(),
                    torch.zeros(2, 4),
                    torch.zeros(2, 4),
                    torch.zeros(2),
                    SimpleNamespace(),
                )

    def _ops(self):
        return SimpleNamespace(
            quant_lightning_indexer_dsl=MagicMock(
                return_value=(
                    torch.zeros(8, dtype=torch.int64),
                    None,
                    torch.zeros(2, 2, dtype=torch.int64),
                    torch.zeros(2, dtype=torch.int64),
                )
            )
        )

    def test_non_candidate(self):
        backend = self._lr_backend()
        fm = _fm(backend)
        fm.c1_index_page_table = torch.zeros(1, 1)
        fm.kernel_metadata = {"c1a_qli_metadata": object()}
        with (
            patch.object(dsv4, "_ds41_ops", return_value=self._ops()),
            patch.object(dsv4, "is_npu_arch35", return_value=True),
        ):
            scored, extra = backend._dsv41_index_full_topk(
                self._layer(),
                torch.zeros(2, 4),
                torch.zeros(2, 4),
                torch.zeros(2),
                SimpleNamespace(),
            )
        self.assertEqual(scored.shape, (2, 4))
        self.assertIsNone(extra)

    def test_candidate_returns_blocks(self):
        backend = self._lr_backend()
        fm = _fm(backend)
        fm.c1_index_page_table = torch.zeros(1, 1)
        fm.kernel_metadata = {"c1a_qli_candidate_metadata": object()}
        with (
            patch.object(dsv4, "_ds41_ops", return_value=self._ops()) as ops,
            patch.object(dsv4, "is_npu_arch35", return_value=True),
        ):
            scored, blocks = backend._dsv41_index_full_topk(
                self._layer(),
                torch.zeros(2, 4),
                torch.zeros(2, 4),
                torch.zeros(2),
                SimpleNamespace(),
                candidate=True,
            )
        self.assertEqual(scored.shape, (2, 4))
        self.assertIsNotNone(blocks)
        _, kwargs = ops.return_value.quant_lightning_indexer_dsl.call_args
        self.assertEqual(kwargs["candidate_topk_blocks"], 2)


class TestDs41IndexQsliTopk(CustomTestCase):
    def _layer(self):
        return SimpleNamespace(
            layer_id=0,
            compress_ratio=1,
            indexer=SimpleNamespace(candidate_block_size=8),
        )

    def _lr_backend(self):
        backend = _lr_backend()
        backend._dsv41_index_q = MagicMock(
            return_value=(
                torch.zeros(2, 2, 4),
                torch.zeros(2, 2, 2, 2),
                torch.zeros(2, 2),
            )
        )
        backend._dsv41_qli_kv_lens = MagicMock(return_value=torch.tensor([8, 8]))
        # QSLI reads the same index-K pool QLI writes.
        pool = MagicMock()
        backend.token_to_kv_pool = pool
        pool.get_index_k.return_value = torch.zeros(2, 2, 4)
        pool.get_index_scale.return_value = torch.zeros(2, 2, 4, dtype=torch.uint8)
        return backend

    def test_missing_blocks_raises(self):
        backend = self._lr_backend()
        with self.assertRaises(RuntimeError):
            backend._dsv41_index_qsli_topk(
                self._layer(),
                torch.zeros(2, 4),
                torch.zeros(2, 4),
                torch.zeros(2),
                SimpleNamespace(),
            )

    def test_stale_blocks_raises(self):
        backend = self._lr_backend()
        _fm(backend).dsv41_candidate_blocks = (
            torch.zeros(3, 2),
            torch.zeros(3),
        )
        with self.assertRaises(RuntimeError):
            backend._dsv41_index_qsli_topk(
                self._layer(),
                torch.zeros(2, 4),
                torch.zeros(2, 4),
                torch.zeros(2),
                SimpleNamespace(),
            )

    def test_normal(self):
        backend = self._lr_backend()
        fm = _fm(backend)
        fm.dsv41_candidate_blocks = (
            torch.zeros(2, 2, dtype=torch.int64),
            torch.zeros(2, dtype=torch.int64),
        )
        fm.c1_index_page_table = torch.zeros(1, 1)
        fm.kernel_metadata = {"c1a_qsli_metadata": object()}
        fm.actual_seq_lengths_q_pa = torch.tensor([0, 2], dtype=torch.int32)
        ops = SimpleNamespace(
            quant_sparse_lightning_indexer_dsl=MagicMock(
                return_value=(torch.zeros(8, dtype=torch.int64), None)
            )
        )
        with (
            patch.object(dsv4, "_ds41_ops", return_value=ops),
            patch.object(dsv4, "is_npu_arch35", return_value=True),
        ):
            out = backend._dsv41_index_qsli_topk(
                self._layer(),
                torch.zeros(2, 4),
                torch.zeros(2, 4),
                torch.zeros(2),
                SimpleNamespace(),
            )
        self.assertEqual(out.shape, (2, 4))


class TestDs41QliKvLens(CustomTestCase):
    def test_decode_uses_seq_lens(self):
        backend = _lr_backend()
        fb = _fb(
            forward_mode=ForwardMode.DECODE,
            seq_lens=torch.tensor([4, 5], dtype=torch.int32),
        )
        out = backend._dsv41_qli_kv_lens(fb)
        self.assertEqual(out.tolist(), [4, 5])
        self.assertEqual(out.dtype, torch.int64)

    def test_verify_prefers_cpu_mirror(self):
        backend = _lr_backend()
        _fm(backend).seq_lens_cpu_int = torch.tensor([7, 9], dtype=torch.int32)
        fb = _fb(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=2,
            seq_lens=torch.tensor([4, 4], dtype=torch.int32),
        )
        out = backend._dsv41_qli_kv_lens(fb)
        self.assertEqual(out.tolist(), [7, 9])

    def test_verify_falls_back_to_actual_kv(self):
        backend = _lr_backend()
        _fm(backend).actual_seq_lengths_kv = torch.tensor([6, 6], dtype=torch.int32)
        fb = _fb(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=2,
            seq_lens=torch.tensor([4, 4], dtype=torch.int32),
        )
        out = backend._dsv41_qli_kv_lens(fb)
        self.assertEqual(out.tolist(), [6, 6])

    def test_verify_falls_back_to_seq_lens(self):
        backend = _lr_backend()
        fb = _fb(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=2,
            seq_lens=torch.tensor([4, 4], dtype=torch.int32),
        )
        out = backend._dsv41_qli_kv_lens(fb)
        self.assertEqual(out.tolist(), [4, 4])


class TestDs41LiveRowMask(CustomTestCase):
    def _call(self, fb, t, final=None):
        return LowRatioCompressAscendBackendMixin._dsv41_live_row_mask(fb, t, final)

    def test_no_seq_lens_returns_none(self):
        self.assertIsNone(self._call(_fb(), 4))

    def test_matching_rows(self):
        fb = _fb(seq_lens=torch.tensor([4, 0]))
        out = self._call(fb, 2)
        self.assertIsNotNone(out)
        self.assertEqual(out.tolist(), [True, False])

    def test_verify_expands_final_lengths(self):
        fb = _fb(
            seq_lens=torch.tensor([1, 1]),
            forward_mode=ForwardMode.TARGET_VERIFY,
            spec_info=SimpleNamespace(draft_token_num=2),
        )
        final = torch.tensor([5, 0])
        out = self._call(fb, 4, final)
        self.assertIsNotNone(out)
        # final > w(2): request0 live, request1 dead; each repeated twice
        self.assertEqual(out.tolist(), [True, True, False, False])

    def test_verify_without_final_uses_seq_lens(self):
        fb = _fb(
            seq_lens=torch.tensor([2, 0]),
            forward_mode=ForwardMode.TARGET_VERIFY,
            spec_info=SimpleNamespace(draft_token_num=2),
        )
        out = self._call(fb, 4)
        self.assertIsNotNone(out)
        self.assertEqual(out.tolist(), [True, True, False, False])

    def test_shape_mismatch_returns_none(self):
        fb = _fb(
            seq_lens=torch.tensor([2]),
            forward_mode=ForwardMode.DECODE,
        )
        self.assertIsNone(self._call(fb, 4))


class TestDs41LiveRowsFor(CustomTestCase):
    def test_precomputed_buffer(self):
        backend = _lr_backend()
        fm = _fm(backend)
        fm.dsv41_live_mask_buf = torch.tensor([True, False])
        buf = backend._dsv41_live_rows_for(fm, _fb(), 2)
        self.assertIs(buf, fm.dsv41_live_mask_buf)

    def test_falls_back_to_mask(self):
        backend = _lr_backend()
        backend._dsv41_live_row_mask = MagicMock(return_value="mask")
        out = backend._dsv41_live_rows_for(
            _fm(backend),
            _fb(seq_lens=torch.tensor([1])),
            1,
        )
        self.assertEqual(out, "mask")


class TestDs41WindowIndices(CustomTestCase):
    def test_builds_buffers(self):
        backend = _lr_backend()
        backend._dsv41_live_rows_for = MagicMock(return_value=None)
        fb = _fb(positions=torch.tensor([0, 1, 5]))
        indices, lengths = backend._dsv41_window_indices(fb)
        self.assertIsNotNone(lengths)
        self.assertEqual(indices.shape, (3, 1, 4))
        self.assertEqual(lengths.tolist(), [[1], [2], [4]])
        # position 5 with window 4 -> [2,3,4,5]
        self.assertEqual(indices[2].tolist(), [[2, 3, 4, 5]])
        # position 1 with window 4 -> valid len 2 -> [0, 1, -1, -1]
        self.assertEqual(indices[1].tolist(), [[0, 1, -1, -1]])

    def test_reuses_buffers(self):
        backend = _lr_backend()
        backend._dsv41_live_rows_for = MagicMock(return_value=None)
        fb = _fb(positions=torch.tensor([0, 1]))
        indices1, _ = backend._dsv41_window_indices(fb)
        indices2, _ = backend._dsv41_window_indices(fb)
        self.assertIs(indices1, indices2)

    def test_dead_rows_zero_length(self):
        backend = _lr_backend()
        backend._dsv41_live_rows_for = MagicMock(
            return_value=torch.tensor([True, False])
        )
        fb = _fb(positions=torch.tensor([0, 1]))
        _, lengths = backend._dsv41_window_indices(fb)
        self.assertIsNotNone(lengths)
        self.assertEqual(lengths.tolist(), [[1], [0]])


class TestDs41CmpTopkLength(CustomTestCase):
    def test_builds_and_clamps(self):
        backend = _lr_backend()
        backend._dsv41_live_rows_for = MagicMock(return_value=None)
        fb = _fb(positions=torch.tensor([1, 3, 9]))
        buf = backend._dsv41_cmp_topk_length(fb, 2)
        # (p+1)//2: 1, 2, 5 clamped to topk=4
        self.assertEqual(buf.tolist(), [[1], [2], [4]])

    def test_dead_rows_zero(self):
        backend = _lr_backend()
        backend._dsv41_live_rows_for = MagicMock(
            return_value=torch.tensor([True, False])
        )
        fb = _fb(positions=torch.tensor([1, 3]))
        buf = backend._dsv41_cmp_topk_length(fb, 1)
        self.assertEqual(buf.tolist(), [[2], [0]])


class TestDs41AttentionSinks(CustomTestCase):
    def test_none_allocates_and_caches(self):
        backend = _lr_backend()
        first = backend._dsv41_attention_sinks(None, "cpu", 2)
        second = backend._dsv41_attention_sinks(None, "cpu", 2)
        self.assertIs(first, second)
        self.assertEqual(first.shape, (2,))
        self.assertEqual(first.dtype, torch.float32)

    def test_present_reshaped(self):
        backend = _lr_backend()
        sinks = torch.ones(2, dtype=torch.bfloat16)
        out = backend._dsv41_attention_sinks(sinks, "cpu", 2)
        self.assertEqual(out.dtype, torch.float32)

    def test_reallocates_on_head_change(self):
        backend = _lr_backend()
        first = backend._dsv41_attention_sinks(None, "cpu", 2)
        second = backend._dsv41_attention_sinks(None, "cpu", 4)
        self.assertIsNot(first, second)
        self.assertEqual(second.shape, (4,))


class TestDs41RatioRowValues(CustomTestCase):
    def test_ratio_one_identity(self):
        positions = torch.tensor([0, 1, 2])
        out_loc = torch.tensor([16, 32, 4])
        keep, pos, slot = LowRatioCompressAscendBackendMixin._dsv41_ratio_row_values(
            positions, out_loc, 1, 16
        )
        # every row closes a group; only the dummy-page slot is dropped
        self.assertEqual(keep.tolist(), [True, True, False])
        self.assertTrue(torch.equal(pos, positions))
        self.assertTrue(torch.equal(slot, out_loc))

    def test_ratio_two_group_and_slot(self):
        positions = torch.tensor([0, 1, 3])
        out_loc = torch.tensor([16, 32, 48])
        keep, pos, slot = LowRatioCompressAscendBackendMixin._dsv41_ratio_row_values(
            positions, out_loc, 2, 16
        )
        # only odd positions close a group
        self.assertEqual(keep.tolist(), [False, True, True])
        self.assertEqual(pos.tolist(), [0, 0, 2])
        self.assertEqual(slot.tolist(), [8, 16, 24])

    def test_row_live_masks(self):
        positions = torch.tensor([1, 3])
        out_loc = torch.tensor([16, 32])
        keep, _, _ = LowRatioCompressAscendBackendMixin._dsv41_ratio_row_values(
            positions, out_loc, 2, 16, row_live=torch.tensor([1, 0])
        )
        self.assertEqual(keep.tolist(), [True, False])

    def test_dummy_page_slot_rejected(self):
        positions = torch.tensor([1])
        out_loc = torch.tensor([4])
        keep, _, _ = LowRatioCompressAscendBackendMixin._dsv41_ratio_row_values(
            positions, out_loc, 2, 16
        )
        self.assertEqual(keep.tolist(), [False])


class TestBuildLowRatioCompressMetadata(CustomTestCase):
    def test_no_ratios_returns(self):
        backend = _lr_backend(_dsv4_unique_compress_ratios=[4, 128])
        backend._build_dsv41_ratio_metadata = MagicMock()
        backend._build_low_ratio_compress_metadata(_fb(forward_mode=ForwardMode.DECODE))
        backend._build_dsv41_ratio_metadata.assert_not_called()

    def test_decode_builds_each_ratio(self):
        backend = _lr_backend()
        backend._build_dsv41_ratio_metadata = MagicMock()
        backend._build_low_ratio_compress_metadata(_fb(forward_mode=ForwardMode.DECODE))
        self.assertEqual(backend._build_dsv41_ratio_metadata.call_count, 2)

    def test_unsupported_mode_skips(self):
        backend = _lr_backend()
        backend._build_dsv41_ratio_metadata = MagicMock()
        backend._build_low_ratio_compress_metadata(
            _fb(forward_mode=ForwardMode.DRAFT_EXTEND_V2)
        )
        backend._build_dsv41_ratio_metadata.assert_not_called()


class TestBuildDs41RatioMetadata(CustomTestCase):
    def _fb(self) -> Any:
        return SimpleNamespace(
            positions=torch.tensor([0, 1, 2, 3], dtype=torch.int64),
            out_cache_loc=torch.tensor([16, 32, 48, 64], dtype=torch.int64),
            batch_size=1,
        )

    def test_ratio_one_masks_in_place(self):
        backend = _lr_backend()
        fm = _fm(backend)
        fm.block_tables = None
        backend._build_dsv41_ratio_metadata(self._fb(), 1)
        self.assertEqual(fm.positions_cmp_padding_c1.shape, (4,))
        # keep = (pos % 1 == 0) & (loc >= 16) -> all kept for ratio 1
        self.assertEqual(fm.c1_loc.tolist(), [16, 32, 48, 64])
        self.assertIsNone(fm.c1_page_table)
        self.assertIsNone(fm.c1_index_page_table)

    def test_ratio_two_compacts(self):
        backend = _lr_backend()
        fm = _fm(backend)
        fm.block_tables = None
        backend._build_dsv41_ratio_metadata(self._fb(), 2)
        # keep rows where pos % 2 == 1 -> positions 1 and 3; slots 32//2, 64//2
        self.assertEqual(fm.c2_loc.tolist()[0], 16)
        self.assertEqual(fm.positions_cmp_padding_c2.tolist()[0], 0)

    def test_with_block_tables_expands_index(self):
        backend = _lr_backend(page_size=128)
        fm = _fm(backend)
        fm.block_tables = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32)
        fb = _fb(
            positions=torch.tensor([0, 1, 2, 3], dtype=torch.int64),
            out_cache_loc=torch.tensor([128, 256, 384, 512], dtype=torch.int64),
            batch_size=1,
        )
        backend._build_dsv41_ratio_metadata(fb, 2)
        self.assertIs(fm.c2_page_table, fm.block_tables)
        self.assertIsNotNone(fm.c2_index_page_table)


class TestInitDs41GraphMetadata(CustomTestCase):
    def _lr_backend(self):
        backend = _lr_backend()
        backend.graph_metadata = {
            "dsv41_index_page_table_c1": torch.zeros(4, 8, dtype=torch.int32),
            "dsv41_index_page_table_c2": torch.zeros(4, 8, dtype=torch.int32),
        }
        return backend

    def test_allocates_without_candidates(self):
        backend = self._lr_backend()
        metadata = SimpleNamespace(
            block_tables=torch.zeros(2, 4),
            actual_seq_lengths_q_pa=torch.tensor([0, 2, 4], dtype=torch.int32),
        )
        ops = SimpleNamespace(
            mixed_quant_sparse_flash_mla_metadata_dsl=MagicMock(
                return_value=torch.zeros(4, dtype=torch.int32)
            ),
            quant_lightning_indexer_metadata_dsl=MagicMock(
                return_value=torch.zeros(4, dtype=torch.int32)
            ),
        )
        with (
            patch.object(dsv4, "_ds41_ops", return_value=ops),
            patch.object(dsv4, "is_npu_arch35", return_value=True),
        ):
            backend._init_dsv41_graph_metadata(
                metadata, bs=2, tokens_per_req=2, device="cpu", num_tokens=4
            )
        self.assertTrue(hasattr(metadata, "positions_cmp_padding_c1"))
        self.assertIn("win_metadata", metadata.kernel_metadata)
        self.assertIn("c1a_metadata", metadata.kernel_metadata)
        self.assertIn("c1a_qli_metadata", metadata.kernel_metadata)

    def test_bad_candidate_block_raises(self):
        backend = self._lr_backend()
        backend._dsv41_candidate_source_layer = 0
        backend._dsv41_candidate_block_size = 0
        metadata = SimpleNamespace(
            block_tables=None,
            actual_seq_lengths_q_pa=torch.tensor([0, 2, 4], dtype=torch.int32),
        )
        ops = SimpleNamespace(
            mixed_quant_sparse_flash_mla_metadata_dsl=MagicMock(
                return_value=torch.zeros(4, dtype=torch.int32)
            ),
            quant_lightning_indexer_metadata_dsl=MagicMock(
                return_value=torch.zeros(4, dtype=torch.int32)
            ),
        )
        with (
            patch.object(dsv4, "_ds41_ops", return_value=ops),
            patch.object(dsv4, "is_npu_arch35", return_value=True),
        ):
            with self.assertRaises(RuntimeError):
                backend._init_dsv41_graph_metadata(
                    metadata, bs=2, tokens_per_req=2, device="cpu", num_tokens=4
                )


class TestClearGraphDs41VerifyMetadata(CustomTestCase):
    def test_neutralizes_buffers(self):
        backend = _lr_backend()
        fm: Any = dsv4.ForwardMetadata()
        fm.positions_cmp_padding_c1 = torch.ones(2, dtype=torch.int64)
        fm.c1_loc = torch.zeros(2, dtype=torch.int32)
        fm.dsv41_cmp_topk_length_c1 = torch.ones(2, 1, dtype=torch.int32)
        fm.dsv41_win_sparse_indices = torch.ones(2, 1, 4, dtype=torch.int32)
        fm.dsv41_win_topk_length = torch.ones(2, 1, dtype=torch.int32)
        fm.start_pos = torch.ones(2, dtype=torch.int32)
        fm.seqused = torch.ones(2, dtype=torch.int32)
        backend._clear_graph_dsv41_verify_metadata(SimpleNamespace(fm=fm))
        self.assertEqual(fm.positions_cmp_padding_c1.tolist(), [0, 0])
        self.assertEqual(fm.c1_loc.tolist(), [-1, -1])
        self.assertEqual(fm.dsv41_win_sparse_indices[:, :, 0].tolist(), [[0], [0]])
        self.assertEqual(fm.start_pos.tolist(), [0, 0])
        self.assertEqual(fm.seqused.tolist(), [0, 0])


class TestRefreshGraphDs41(CustomTestCase):
    def test_verify_refresh_matches_rows(self):
        backend = _lr_backend()
        fm: Any = dsv4.ForwardMetadata()
        fm.positions_cmp_padding_c1 = torch.zeros(2, dtype=torch.int64)
        fm.c1_loc = torch.zeros(2, dtype=torch.int32)
        fm.positions_cmp_padding_c2 = torch.zeros(2, dtype=torch.int64)
        fm.c2_loc = torch.zeros(2, dtype=torch.int32)
        fm.dsv41_live_mask_buf = torch.tensor([True, False])
        ctx = SimpleNamespace(
            fm=fm,
            ragged_layout=None,
            bs=2,
            tokens_per_bs=1,
            live_seq_lens=torch.tensor([4, 0], dtype=torch.int32),
            forward_batch=SimpleNamespace(
                positions=torch.tensor([3, 0], dtype=torch.int64),
                out_cache_loc=torch.tensor([64, 80], dtype=torch.int64),
            ),
            device="cpu",
        )
        with patch.object(dsv4, "is_npu_arch35", return_value=True):
            backend._refresh_graph_dsv41_verify_1d(ctx)
        self.assertEqual(fm.c1_loc.tolist(), [64, -1])

    def test_verify_refresh_shape_mismatch_raises(self):
        backend = _lr_backend()
        fm: Any = dsv4.ForwardMetadata()
        ctx = SimpleNamespace(
            fm=fm,
            ragged_layout=None,
            bs=2,
            tokens_per_bs=2,
            live_seq_lens=torch.zeros(2, dtype=torch.int32),
            forward_batch=SimpleNamespace(
                positions=torch.zeros(3, dtype=torch.int64),
                out_cache_loc=torch.zeros(3, dtype=torch.int64),
            ),
            device="cpu",
        )
        with self.assertRaises(RuntimeError):
            backend._refresh_graph_dsv41_verify_1d(ctx)

    def test_index_page_tables_no_block_tables(self):
        backend = _lr_backend()
        fm: Any = dsv4.ForwardMetadata()
        with patch(
            "sglang.srt.layers.attention.dsv4.metadata.expand_index_page_table"
        ) as expand:
            backend._refresh_graph_dsv41_index_page_tables(fm)
        expand.assert_not_called()

    def test_index_page_tables_with_skip(self):
        backend = _lr_backend()
        fm: Any = dsv4.ForwardMetadata()
        fm.block_tables = torch.zeros(1, 2, dtype=torch.int32)
        # no c1_index_page_table attr -> both skipped
        with patch(
            "sglang.srt.layers.attention.dsv4.metadata.expand_index_page_table"
        ) as expand:
            backend._refresh_graph_dsv41_index_page_tables(fm)
        expand.assert_not_called()


class TestForwardLowRatioAttention(CustomTestCase):
    def _lr_backend(self):
        backend = _lr_backend()
        pool = MagicMock()
        pool.get_swa_buffer.return_value = torch.zeros(2, 8)
        backend.token_to_kv_pool = pool
        fm = _fm(backend)
        fm.swa_page_table = torch.zeros(1, 2, dtype=torch.int32)
        fm.actual_seq_lengths_q_pa = torch.tensor([0, 2], dtype=torch.int32)
        fm.actual_seq_lengths_kv = torch.tensor([2], dtype=torch.int32)
        fm.dsv41_win_sparse_indices = torch.zeros(2, 1, 4, dtype=torch.int32)
        fm.dsv41_win_topk_length = torch.zeros(2, 1, dtype=torch.int32)
        return backend

    def test_missing_metadata_raises(self):
        backend = self._lr_backend()
        _fm(backend).kernel_metadata = {}
        with self.assertRaises(RuntimeError):
            backend._forward_low_ratio_attention(
                torch.zeros(2, 2, 8),
                SimpleNamespace(layer_id=0, scaling=0.1),
                _fb(seq_lens=torch.tensor([2], dtype=torch.int32)),
                None,
                0,
            )

    def test_win_only(self):
        backend = self._lr_backend()
        _fm(backend).kernel_metadata = {"win_metadata": object()}
        ops = SimpleNamespace(mixed_quant_sparse_flash_mla_dsl=MagicMock())
        with (
            patch.object(dsv4, "_ds41_ops", return_value=ops),
            patch.object(dsv4, "is_npu_arch35", return_value=True),
        ):
            out = backend._forward_low_ratio_attention(
                torch.zeros(2, 2, 8),
                SimpleNamespace(layer_id=0, scaling=0.1),
                _fb(seq_lens=torch.tensor([2], dtype=torch.int32)),
                None,
                0,
            )
        self.assertEqual(out.shape, (2, 2, 8))
        ops.mixed_quant_sparse_flash_mla_dsl.assert_called_once()

    def test_compressed_requires_topk(self):
        backend = self._lr_backend()
        _fm(backend).kernel_metadata = {"c2a_metadata": object()}
        with patch.object(dsv4, "is_npu_arch35", return_value=True):
            with self.assertRaises(RuntimeError):
                backend._forward_low_ratio_attention(
                    torch.zeros(2, 2, 8),
                    SimpleNamespace(layer_id=0, scaling=0.1),
                    _fb(seq_lens=torch.tensor([2], dtype=torch.int32)),
                    None,
                    2,
                )

    def test_compressed_path(self):
        backend = self._lr_backend()
        fm = _fm(backend)
        fm.kernel_metadata = {"c2a_metadata": object()}
        fm.c2_topk_indices = torch.zeros(2, 2, dtype=torch.int32)
        fm.c2_page_table = torch.zeros(1, 2, dtype=torch.int32)
        fm.dsv41_cmp_topk_length_c2 = torch.zeros(2, 1, dtype=torch.int32)
        _pool(backend).get_compress_buffer.return_value = torch.zeros(2, 8)
        ops = SimpleNamespace(mixed_quant_sparse_flash_mla_dsl=MagicMock())
        with (
            patch.object(dsv4, "_ds41_ops", return_value=ops),
            patch.object(dsv4, "is_npu_arch35", return_value=True),
        ):
            out = backend._forward_low_ratio_attention(
                torch.zeros(2, 2, 8),
                SimpleNamespace(layer_id=0, scaling=0.1),
                _fb(seq_lens=torch.tensor([2], dtype=torch.int32)),
                None,
                2,
            )
        self.assertEqual(out.shape, (2, 2, 8))


class _LowRatioStub(LowRatioCompressAscendBackendMixin):
    pass


class TestDSV41A3KwargsHelpers(CustomTestCase):
    def test_a3_kv_lengths_verify_vs_decode(self):
        backend = _LowRatioStub()
        fm = SimpleNamespace(
            actual_seq_lengths_kv=torch.tensor([12, 16], dtype=torch.int64)
        )
        backend.forward_metadata = fm
        batch_verify = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            seq_lens=torch.tensor([9, 10], dtype=torch.int64),
        )
        out_verify = backend._dsv41_a3_kv_lengths(batch_verify)
        self.assertEqual(out_verify.dtype, torch.int32)
        torch.testing.assert_close(
            out_verify, torch.tensor([12, 16], dtype=torch.int32)
        )

        # Explicit metadata override takes precedence over self.forward_metadata
        alt_fm = SimpleNamespace(
            actual_seq_lengths_kv=torch.tensor([20, 24], dtype=torch.int64)
        )
        torch.testing.assert_close(
            backend._dsv41_a3_kv_lengths(batch_verify, metadata=alt_fm),
            torch.tensor([20, 24], dtype=torch.int32),
        )

        # Non-verify and None forward_mode read forward_batch.seq_lens
        for mode in (ForwardMode.DECODE, None):
            batch_other = SimpleNamespace(
                forward_mode=mode,
                seq_lens=torch.tensor([9, 10], dtype=torch.int64),
            )
            out_other = backend._dsv41_a3_kv_lengths(batch_other)
            self.assertEqual(out_other.dtype, torch.int32)
            torch.testing.assert_close(
                out_other, torch.tensor([9, 10], dtype=torch.int32)
            )

    def test_a3_index_and_attention_kwargs(self):
        backend = _LowRatioStub()
        backend._dsv4_sliding_window_size = 512
        q_pa = torch.tensor([1, 2], dtype=torch.int32)
        c4_table = torch.tensor([[0, 1], [2, 3]], dtype=torch.int64)
        c1_table = torch.tensor([[4, 5], [6, 7]], dtype=torch.int64)
        backend.forward_metadata = SimpleNamespace(
            actual_seq_lengths_q_pa=q_pa,
            actual_seq_lengths_kv=torch.tensor([10, 8], dtype=torch.int32),
            c4_index_page_table=c4_table,
            c1_index_page_table=c1_table,
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            seq_lens=torch.tensor([10, 8], dtype=torch.int64),
        )

        idx_c4 = backend._dsv41_a3_index_kwargs(batch, ratio=4)
        self.assertIs(idx_c4["cu_seqlens_q"], q_pa)
        torch.testing.assert_close(
            idx_c4["seqused_k"], torch.tensor([2, 2], dtype=torch.int32)
        )
        torch.testing.assert_close(
            idx_c4["cmp_residual_k"], torch.tensor([2, 0], dtype=torch.int32)
        )
        self.assertEqual(idx_c4["block_table"].dtype, torch.int32)
        self.assertEqual(idx_c4["mask_mode"], 3)
        self.assertEqual(idx_c4["cmp_ratio"], 4)

        idx_c1 = backend._dsv41_a3_index_kwargs(batch, ratio=1)
        self.assertIsNone(idx_c1["cmp_residual_k"])
        torch.testing.assert_close(
            idx_c1["seqused_k"], torch.tensor([10, 8], dtype=torch.int32)
        )
        torch.testing.assert_close(idx_c1["block_table"], c1_table.to(torch.int32))

        attn_c4 = backend._dsv41_a3_attention_kwargs(batch, ratio=4)
        torch.testing.assert_close(
            attn_c4["seqused_ori_kv"], torch.tensor([10, 8], dtype=torch.int32)
        )
        torch.testing.assert_close(
            attn_c4["seqused_cmp_kv"], torch.tensor([2, 2], dtype=torch.int32)
        )
        torch.testing.assert_close(
            attn_c4["cmp_residual_kv"], torch.tensor([2, 0], dtype=torch.int32)
        )
        self.assertEqual(attn_c4["cmp_ratio"], 4)
        self.assertEqual(attn_c4["ori_mask_mode"], 4)
        self.assertEqual(attn_c4["cmp_mask_mode"], 3)
        self.assertEqual(attn_c4["ori_win_left"], 511)
        self.assertEqual(attn_c4["ori_win_right"], 0)

        attn_none = backend._dsv41_a3_attention_kwargs(batch, ratio=0)
        self.assertIsNone(attn_none["seqused_cmp_kv"])
        self.assertIsNone(attn_none["cmp_residual_kv"])
        self.assertEqual(attn_none["cmp_ratio"], 1)
        self.assertEqual(attn_none["cmp_mask_mode"], 0)

    def test_a3_draft_attention_kwargs_and_kernel_metadata(self):
        backend = object.__new__(DeepseekV4AscendAttnBackend)
        backend._dsv4_sliding_window_size = 512
        backend._dsv4_q_head_num = 64
        backend._dsv4_head_dim = 192

        fm_dense = SimpleNamespace(
            actual_seq_lengths_q_pa=torch.tensor([1, 2], dtype=torch.int32),
            actual_seq_lengths_kv=torch.tensor([10, 20], dtype=torch.int32),
            ori_sparse_indices=None,
        )
        backend.forward_metadata = fm_dense
        dense_kw = backend._dsv41_a3_draft_attention_kwargs()
        self.assertEqual(dense_kw["ori_mask_mode"], 4)
        self.assertEqual(dense_kw["ori_win_left"], 511)
        self.assertNotIn("ori_topk_length", dense_kw)

        topk_len = torch.tensor([8, 12], dtype=torch.int32)
        fm_sparse = SimpleNamespace(
            actual_seq_lengths_q_pa=torch.tensor([1, 2], dtype=torch.int32),
            actual_seq_lengths_kv=torch.tensor([10, 20], dtype=torch.int32),
            ori_sparse_indices=torch.zeros((2, 16), dtype=torch.int32),
            ori_topk_length=topk_len,
            ori_win_left=127,
        )
        sparse_kw = backend._dsv41_a3_draft_attention_kwargs(metadata=fm_sparse)
        self.assertEqual(sparse_kw["ori_mask_mode"], 0)
        self.assertEqual(sparse_kw["ori_win_left"], 127)
        self.assertIs(sparse_kw["ori_topk_length"], topk_len)

        meta_fn = MagicMock(side_effect=["dense-meta", "sparse-meta"])
        with patch(
            "sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend._dsv41_a3_ops",
            return_value=SimpleNamespace(metadata=meta_fn),
        ):
            res_dense = backend._dsv41_a3_draft_kernel_metadata(bs=2)
            res_sparse = backend._dsv41_a3_draft_kernel_metadata(
                bs=2, metadata=fm_sparse
            )

        self.assertEqual(res_dense, "dense-meta")
        self.assertEqual(res_sparse, "sparse-meta")
        self.assertEqual(meta_fn.call_args_list[0].args, (64, 1, 192))
        self.assertEqual(meta_fn.call_args_list[0].kwargs["ori_topk"], 0)
        self.assertFalse(meta_fn.call_args_list[0].kwargs["has_cmp_kv"])
        self.assertEqual(meta_fn.call_args_list[1].kwargs["ori_topk"], 16)
        self.assertIs(meta_fn.call_args_list[1].kwargs["ori_topk_length"], topk_len)


class TestGraphReplayFastMeta(CustomTestCase):
    def test_block_table_tail_hwm_shrink_grow_and_bs_switch(self):
        backend = _methods_backend()
        backing = torch.full((4, 5), 99, dtype=torch.int32)

        # First call on bs=2, used_cols=2 clears unseen rows [0..1, 2..4].
        view_bs2 = backing[:2, :]
        view_bs2[:, :2] = 7
        backend._fill_block_table_tail_zero("block_tables", view_bs2, bs=2, used_cols=2)
        self.assertEqual(backing[:2, 2:].tolist(), [[0, 0, 0], [0, 0, 0]])
        # Untouched rows 2..3 still hold initial sentinel until used.
        self.assertEqual(backing[2:, 2:].tolist(), [[99, 99, 99], [99, 99, 99]])

        # Steady-state replay with same used_cols=2 must skip tail fill.
        backing[:2, 3] = 55
        backend._fill_block_table_tail_zero("block_tables", view_bs2, bs=2, used_cols=2)
        self.assertEqual(backing[:2, 3].tolist(), [55, 55])

        # Growing used_cols=3 skips tail fill and advances HWM to 3.
        backing[:2, :3] = 8
        backend._fill_block_table_tail_zero("block_tables", view_bs2, bs=2, used_cols=3)
        self.assertEqual(backing[:2, 3].tolist(), [55, 55])

        # Shrinking on bs=1 to used_cols=1 clears row 0 cols [1:3] only.
        view_bs1 = backing[:1, :]
        view_bs1[:, :1] = 9
        backend._fill_block_table_tail_zero("block_tables", view_bs1, bs=1, used_cols=1)
        self.assertEqual(backing[0, 1:3].tolist(), [0, 0])
        self.assertEqual(backing[1, 1:3].tolist(), [8, 8])

        # Switching up to bs=4 with used_cols=1 clears stale cols across all 4 rows
        # (row 1 had HWM=3; unseen rows 2..3 had HWM=5).
        view_bs4 = backing[:4, :]
        view_bs4[:, :1] = 11
        backend._fill_block_table_tail_zero("block_tables", view_bs4, bs=4, used_cols=1)
        self.assertTrue(backing[:4, 1:].eq(0).all().item())

    def test_reinit_graph_buffers_resets_hwm_when_storage_address_reused(self):
        backing = torch.full((4, 5), 99, dtype=torch.int32)
        backend = _replay_backend(graph_metadata={"block_tables": backing})

        # Populate a short watermark (used_cols=2) on backing, plus page-table
        # HWM and pos_cmp clean tracking.
        backing[:2, :2] = 7
        backend._fill_block_table_tail_zero(
            "block_tables", backing[:2, :], bs=2, used_cols=2
        )
        self.assertEqual(backing[:2, 2:].tolist(), [[0, 0, 0], [0, 0, 0]])
        backend._graph_table_high_water["c4_page_table"] = 4
        pos_buf = torch.zeros(4, dtype=torch.int64)
        backend._register_graph_pos_cmp_buffer(pos_buf)

        # Simulate init_cuda_graph_state() reallocating block_tables via
        # torch.empty at the exact same storage address (filled with garbage).
        backing.fill_(99)
        backend.graph_metadata = {"block_tables": backing}
        with patch.object(
            dsv4.npu_attention_ops, "get_sparse_flash_mla_metadata_size", return_value=3
        ):
            backend._init_dsv4_graph_buffers(max_bs=4, max_num_tokens=8)

        self.assertEqual(backend._block_table_row_hwm, {})
        self.assertEqual(backend._graph_table_high_water, {})
        self.assertEqual(backend._graph_pos_cmp_clean, {})

        # First replay after reallocation must clear the uninitialized tail
        # even though (key, data_ptr, width) matches the previous short HWM.
        backing[:2, :2] = 8
        backend._fill_block_table_tail_zero(
            "block_tables", backing[:2, :], bs=2, used_cols=2
        )
        self.assertEqual(backing[:2, 2:].tolist(), [[0, 0, 0], [0, 0, 0]])

    def test_refresh_graph_decode_rows_skips_draft_worker(self):
        backend = _methods_backend()
        backend._dsv4_has_low_ratio = False
        fm = SimpleNamespace(
            start_pos=torch.full((2,), -7, dtype=torch.int32),
            seqused=torch.full((2,), -9, dtype=torch.int32),
        )
        ctx = SimpleNamespace(
            fm=fm,
            has_compress=False,
            live_seq_lens=torch.tensor([10, 20], dtype=torch.int32),
        )
        backend._refresh_graph_decode_rows(ctx)
        # Draft worker has no compress or low-ratio paths, so start_pos/seqused stay untouched.
        self.assertEqual(fm.start_pos.tolist(), [-7, -7])
        self.assertEqual(fm.seqused.tolist(), [-9, -9])

    def test_verify_positions_cmp_padding_clean_tracking(self):
        backend = _methods_backend()
        backend._dsv4_compress_ratios = [4, 128]
        dst = torch.zeros(4, dtype=torch.int64)
        backend._register_graph_pos_cmp_buffer(dst)

        # Clean buffer + no 128-boundary: zero_() must be skipped.
        positions = torch.tensor([10, 11, 12], dtype=torch.int64)
        with patch.object(
            torch.Tensor, "zero_", wraps=dst.zero_
        ) as zero_spy:
            backend._fill_verify_positions_cmp_padding_one(
                positions=positions,
                dst=dst,
                ratio=128,
                seq_lens_cpu=torch.tensor([13], dtype=torch.int32),
                n_draft=3,
            )
            self.assertEqual(zero_spy.call_count, 0)
            self.assertEqual(dst.tolist(), [0, 0, 0, 0])

            # Boundary hit at abs_pos=128 -> writes comp_pos=0 (127 + 1 - 128) and marks dirty.
            hit_positions = torch.tensor([125, 126, 127], dtype=torch.int64)
            backend._fill_verify_positions_cmp_padding_one(
                positions=hit_positions,
                dst=dst,
                ratio=128,
                seq_lens_cpu=torch.tensor([128], dtype=torch.int32),
                n_draft=3,
            )
            self.assertEqual(zero_spy.call_count, 0)
            self.assertEqual(dst.tolist(), [0, 0, 0, 0])
            self.assertFalse(backend._graph_pos_cmp_clean[id(dst)])

            # Non-zero boundary hit at abs_pos=256 -> comp_pos=128.
            hit2_positions = torch.tensor([253, 254, 255], dtype=torch.int64)
            backend._fill_verify_positions_cmp_padding_one(
                positions=hit2_positions,
                dst=dst,
                ratio=128,
                seq_lens_cpu=torch.tensor([256], dtype=torch.int32),
                n_draft=3,
            )
            self.assertEqual(zero_spy.call_count, 1)
            self.assertEqual(dst.tolist(), [128, 0, 0, 0])
            self.assertFalse(backend._graph_pos_cmp_clean[id(dst)])

            # Next non-boundary step zeros once and marks clean again.
            backend._fill_verify_positions_cmp_padding_one(
                positions=torch.tensor([256, 257, 258], dtype=torch.int64),
                dst=dst,
                ratio=128,
                seq_lens_cpu=torch.tensor([259], dtype=torch.int32),
                n_draft=3,
            )
            self.assertEqual(zero_spy.call_count, 2)
            self.assertEqual(dst.tolist(), [0, 0, 0, 0])
            self.assertTrue(backend._graph_pos_cmp_clean[id(dst)])

            # Subsequent non-boundary step skips zero_() again.
            backend._fill_verify_positions_cmp_padding_one(
                positions=torch.tensor([259, 260, 261], dtype=torch.int64),
                dst=dst,
                ratio=128,
                seq_lens_cpu=torch.tensor([262], dtype=torch.int32),
                n_draft=3,
            )
            self.assertEqual(zero_spy.call_count, 2)

        # Unregistered scratch buffer is always zeroed even if mutated externally.
        scratch = torch.full((4,), 42, dtype=torch.int64)
        backend._fill_verify_positions_cmp_padding_one(
            positions=positions,
            dst=scratch,
            ratio=128,
            seq_lens_cpu=torch.tensor([13], dtype=torch.int32),
            n_draft=3,
        )
        self.assertEqual(scratch.tolist(), [0, 0, 0, 0])

    def test_cached_seqused_q_reused_when_matching_bs(self):
        cu_q = torch.tensor([0, 3, 6], dtype=torch.int32)
        cached = torch.tensor([3, 3], dtype=torch.int32)
        kw = dsv4._seqused_q_kwargs(cu_q, cached_seqused_q=cached)
        self.assertIs(kw["seqused_q"], cached)

        # Mismatched batch size falls back to dynamic diff.
        wrong_bs = torch.tensor([3, 3, 3], dtype=torch.int32)
        kw_fallback = dsv4._seqused_q_kwargs(cu_q, cached_seqused_q=wrong_bs)
        self.assertIsNot(kw_fallback["seqused_q"], wrong_bs)
        self.assertEqual(kw_fallback["seqused_q"].tolist(), [3, 3])

    def test_use_graph_swa_mask_false_skips_swa_mask_allocation_and_update(self):
        from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
            AscendAttnBackend,
        )

        backend = object.__new__(AscendAttnBackend)
        backend.device = torch.device("cpu")
        backend.page_size = 4
        backend.max_context_len = 16
        backend.max_kv_len = 16
        backend.is_hybrid_swa = True
        backend.use_graph_swa_mask = False
        backend.use_sliding_window_kv_pool = False
        backend.use_flash_mla = False
        backend.use_paged_mtp = False
        backend.use_quant_flash_attn = False
        backend.use_fia = False
        backend.dense_mla_dcp_target = False
        backend.dsa_dcp_target = False
        backend.q_head_num_padding = None
        backend.is_draft_worker = False
        backend.enable_sparsity_driven_kv_offload = False
        backend.use_fused_sparse_kv = False
        backend.needs_cpu_seq_lens = False
        backend.speculative_num_draft_tokens = 1
        backend.speculative_step_id = 0
        backend.req_to_token = torch.arange(32, dtype=torch.int32).view(2, 16)
        backend.full_to_swa_index_mapping = torch.arange(32, dtype=torch.int64)
        backend._init_dsv4_graph_buffers = lambda **kwargs: None

        parallel = SimpleNamespace(dcp_enabled=False, dcp_size=1)
        with patch(
            "sglang.srt.hardware_backend.npu.attention.ascend_backend.get_parallel",
            return_value=parallel,
        ):
            backend.init_cuda_graph_state(max_bs=2, max_num_tokens=2)
            self.assertNotIn("swa_mask", backend.graph_metadata)
            self.assertNotIn("swa_indices", backend.graph_metadata)
            self.assertIn("block_tables_swa", backend.graph_metadata)

            seq_lens = torch.tensor([3, 5], dtype=torch.int32)
            metadata = backend._init_cuda_graph_metadata(
                bs=2,
                forward_mode=ForwardMode.DECODE,
                seq_lens=seq_lens,
            )
            self.assertIsNone(metadata.swa_mask)
            backend.graph_metadata[2] = metadata

            backend._apply_cuda_graph_metadata(
                bs=2,
                req_pool_indices=torch.tensor([0, 1], dtype=torch.int32),
                seq_lens=seq_lens,
                seq_lens_cpu=seq_lens,
                forward_mode=ForwardMode.DECODE,
                spec_info=None,
            )
            self.assertIsNone(backend.forward_metadata.swa_mask)
            self.assertEqual(
                backend.forward_metadata.block_tables_swa[:2, :2].tolist(),
                [[0, 1], [4, 5]],
            )


if __name__ == "__main__":
    unittest.main()
