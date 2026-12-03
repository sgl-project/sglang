"""Unit tests for Ascend DSv4 compressor metadata and forward helpers."""

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

import sglang.srt.hf_transformers  # noqa: F401
from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")

maybe_stub_npu()

from sglang.srt.hardware_backend.npu.attention import (  # noqa: E402
    ascend_dsv4_backend as dsv4,
)
from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import (  # noqa: E402
    CompressorAscendBackendMixin,
    DeepseekV4AscendAttnBackend,
    _build_cycle_state_block_table,
    _loc_pad_value,
)
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402


class _Comp(SimpleNamespace):
    """Compressor stand-in carrying only the buffers a case reads."""

    def register_buffer(self, name, tensor, persistent=False):
        setattr(self, name, tensor)


def _fb(**attrs) -> Any:
    """A ForwardBatch-shaped namespace holding the fields a case reads."""
    return SimpleNamespace(**attrs)


def _fm(backend: DeepseekV4AscendAttnBackend) -> Any:
    """The backend's ForwardMetadata; the mixins add timing fields at runtime."""
    return backend.forward_metadata


def _pool(backend: DeepseekV4AscendAttnBackend) -> Any:
    """The mocked KV cache the compressor paths write into."""
    return backend.token_to_kv_pool


def _backend(**attrs) -> DeepseekV4AscendAttnBackend:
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
        backend = _backend()
        fb = _fb(extend_prefix_lens_cpu=[3, 0])
        self.assertEqual(backend._extend_prefix_lens_cpu(fb), [3, 0])

    def test_computes_from_seq_and_extend(self):
        backend = _backend()
        fb = _fb(
            seq_lens_cpu=torch.tensor([10, 5]),
            extend_seq_lens_cpu=torch.tensor([4, 5]),
        )
        self.assertEqual(backend._extend_prefix_lens_cpu(fb), [6, 0])

    def test_length_mismatch_falls_back_to_device_prefix(self):
        backend = _backend()
        fb = _fb(
            seq_lens_cpu=torch.tensor([10, 5]),
            extend_seq_lens_cpu=torch.tensor([4]),
            extend_prefix_lens=torch.tensor([1, 2]),
        )
        self.assertEqual(backend._extend_prefix_lens_cpu(fb), [1, 2])

    def test_missing_everything_returns_none(self):
        backend = _backend()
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
        backend = _backend(_is_dspark_algorithm=False)
        self.assertIsNone(
            backend._dspark_ragged_verify_layout(_fb(ragged_verify_layout=1))
        )

    def test_none_layout_returns_none(self):
        backend = _backend(_is_dspark_algorithm=True)
        fb = _fb(ragged_verify_layout=None)
        self.assertIsNone(backend._dspark_ragged_verify_layout(fb))

    def test_matching_layout_returned(self):
        backend = _backend(_is_dspark_algorithm=True)
        layout = SimpleNamespace(bs=2, cap=8)
        fb = _fb(ragged_verify_layout=layout, batch_size=2)
        self.assertIs(backend._dspark_ragged_verify_layout(fb), layout)

    def test_padding_uses_cache(self):
        backend = _backend(_is_dspark_algorithm=True)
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
        backend = _backend(forward_metadata=dsv4.ForwardMetadata())
        fm = _fm(backend)
        backend._build_seq_metadata_decode(torch.tensor([5, 0], dtype=torch.int32))
        self.assertEqual(fm.start_pos.tolist(), [4, 0])
        self.assertEqual(fm.seqused.tolist(), [1, 0])

    def test_prefill_with_device_prefix(self):
        backend = _backend(forward_metadata=dsv4.ForwardMetadata())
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
        backend = _backend(forward_metadata=dsv4.ForwardMetadata())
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
        backend = _backend(forward_metadata=dsv4.ForwardMetadata())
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
        backend = _backend(forward_metadata=dsv4.ForwardMetadata())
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
    def _backend(self):
        return _backend(forward_metadata=dsv4.ForwardMetadata())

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
        backend = self._backend()
        result = backend._compute_compress_locs(**self._args())
        self.assertEqual(result["c4_loc"].tolist(), [10, 11])
        self.assertEqual(result["c128_loc"].tolist(), [20, 0])
        # c4 page table: two decode slots (0, 16) per request
        self.assertEqual(result["c4_page_table"].shape, (2, 2))
        self.assertEqual(result["c128_page_table"].shape, (2, 1))
        self.assertEqual(result["positions_cmp_padding_c4"].shape, (2,))
        self.assertEqual(result["positions_cmp_padding_c128"].tolist(), [0, 0])

    def test_decode_positions_compact_boundaries(self):
        backend = self._backend()
        args = self._args(
            seq_lens=torch.tensor([8, 4], dtype=torch.int32),
            out_cache_loc_dsv4=None,
        )
        result = backend._compute_compress_locs(**args)
        # last position + 1 - ratio: 8-1+1-4=4, 4-1+1-4=0
        self.assertEqual(result["positions_cmp_padding_c4"].tolist(), [4, 0])

    def test_decode_without_bundle_uses_pad_sentinel(self):
        backend = self._backend()
        result = backend._compute_compress_locs(**self._args(out_cache_loc_dsv4=None))
        pad = result["c4_loc"][0].item()
        self.assertIn(pad, (-1, 0))

    def test_prefill_builds_only_page_tables(self):
        backend = self._backend()
        result = backend._compute_compress_locs(**self._args(is_decode=False))
        self.assertIn("c4_page_table", result)
        self.assertIn("c128_page_table", result)
        self.assertNotIn("c4_loc", result)
        self.assertNotIn("positions_cmp_padding_c4", result)

    def test_graph_clamps_differently(self):
        backend = self._backend()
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
    def _backend(self, **overrides):
        attrs = dict(
            forward_metadata=dsv4.ForwardMetadata(),
            _dsv4_has_c4=False,
            _dsv4_has_c128=False,
            _dsv4_compress_ratios=(1, 2),
            _dsv4_unique_compress_ratios=[1, 2],
        )
        attrs.update(overrides)
        return _backend(**attrs)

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
        backend = self._backend()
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
        backend = self._backend()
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
        backend = self._backend()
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
    def _backend(self):
        return _backend(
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
        backend = self._backend()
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
        backend = self._backend()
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
        backend = self._backend()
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
        backend = _backend(forward_metadata=dsv4.ForwardMetadata())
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
        backend = _backend(forward_metadata=dsv4.ForwardMetadata())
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
    def _backend(self):
        return _backend(forward_metadata=dsv4.ForwardMetadata())

    def test_builds_positions_and_locs(self):
        backend = self._backend()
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
        backend = self._backend()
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
        backend = _backend(forward_metadata=dsv4.ForwardMetadata())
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
    def _backend(self):
        return _backend()

    def test_zero_lengths_returns_after_zeroing(self):
        backend = self._backend()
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
        backend = self._backend()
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
        backend = self._backend()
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
        backend = _backend()
        compressor = MagicMock()
        backend.forward_core_compressor(
            torch.zeros(1),
            _fb(forward_mode=ForwardMode.IDLE),
            0,
            compressor,
        )
        compressor.assert_not_called()

    def test_non_idle_calls_compressor(self):
        backend = _backend()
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
        backend = _backend()
        compressor = _Comp(hadamard_matrix=None, head_dim=4)
        backend._ensure_compressor_hadamard(compressor, torch.device("cpu"))
        self.assertEqual(compressor.hadamard_matrix.shape, (4, 4))

    def test_noop_when_present(self):
        backend = _backend()
        existing = torch.eye(4)
        compressor = _Comp(hadamard_matrix=existing, head_dim=4)
        backend._ensure_compressor_hadamard(compressor, torch.device("cpu"))
        self.assertIs(compressor.hadamard_matrix, existing)


class TestEnsureFusedCaches(CustomTestCase):
    def test_returns_when_present(self):
        backend = _backend()
        existing = object()
        compressor = _Comp(_fused_wkv_w=existing)
        backend._ensure_fused_caches(compressor)
        self.assertIs(compressor._fused_wkv_w, existing)
        self.assertFalse(hasattr(compressor, "_fused_wgate_w"))

    def test_splits_weight(self):
        backend = _backend()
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
        backend = _backend()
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
    def _backend(self, **overrides):
        attrs = dict(
            forward_metadata=dsv4.ForwardMetadata(),
            token_to_kv_pool=MagicMock(),
            graph_mode=False,
        )
        attrs.update(overrides)
        return _backend(**attrs)

    def _comp(self, **overrides) -> Any:
        base = dict(ratio=4, layer_id=0, is_in_indexer=False, li_kv_dtype="bf16")
        base.update(overrides)
        return SimpleNamespace(**base)

    def test_writes_buffer_when_loc_matches(self):
        backend = self._backend()
        fm = _fm(backend)
        fm.c4_loc = torch.tensor([1, 2], dtype=torch.int32)
        backend._compressor_epilog_npu(
            self._comp(),
            torch.zeros(2, 8),
            _fb(forward_mode=ForwardMode.EXTEND),
        )
        _pool(backend).set_compress_buffer.assert_called_once()

    def test_int8_quantizes(self):
        backend = self._backend()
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
        backend = self._backend()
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
        backend = self._backend()
        _fm(backend).c4_loc = torch.tensor([1], dtype=torch.int32)
        with self.assertRaises(RuntimeError):
            backend._compressor_epilog_npu(
                self._comp(),
                torch.zeros(2, 8),
                _fb(forward_mode=ForwardMode.EXTEND),
            )

    def test_empty_kv_returns_early(self):
        backend = self._backend()
        _fm(backend).c4_loc = torch.tensor([], dtype=torch.int32)
        backend._compressor_epilog_npu(
            self._comp(),
            torch.zeros(0, 8),
            _fb(forward_mode=ForwardMode.EXTEND),
        )
        _pool(backend).set_compress_buffer.assert_not_called()

    def test_target_verify_filters_invalid_rows(self):
        backend = self._backend()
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
        backend = self._backend(graph_mode=True)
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
        backend = self._backend()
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
        backend = self._backend()
        _fm(backend).c4_loc = None
        with self.assertRaises(RuntimeError):
            backend._compressor_epilog_npu(
                self._comp(is_in_indexer=True, li_kv_dtype="float8"),
                torch.zeros(2, 8),
                _fb(forward_mode=ForwardMode.EXTEND),
                override_loc=None,
            )


class TestForwardCompress(CustomTestCase):
    def _backend(self, **overrides):
        attrs = dict(
            forward_metadata=dsv4.ForwardMetadata(),
            token_to_kv_pool=MagicMock(),
            req_to_token=torch.zeros(4, 4, dtype=torch.int32),
            graph_mode=False,
        )
        attrs.update(overrides)
        backend = _backend(**attrs)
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
        backend = self._backend()
        epilog = self._run(backend, cmp_rows=4, loc=torch.zeros(2, dtype=torch.int32))
        kwargs = epilog.call_args.args
        self.assertEqual(kwargs[1].shape[0], 2)

    def test_exact_match_writes_all(self):
        backend = self._backend()
        epilog = self._run(backend, cmp_rows=2, loc=torch.zeros(2, dtype=torch.int32))
        self.assertEqual(epilog.call_args.args[1].shape[0], 2)

    def test_mismatch_outside_prefill_raises(self):
        backend = self._backend(graph_mode=True)
        with self.assertRaises(RuntimeError):
            self._run(
                backend,
                cmp_rows=5,
                loc=torch.zeros(2, dtype=torch.int32),
                mode=ForwardMode.DECODE,
            )

    def test_rotate_applies_hadamard(self):
        backend = self._backend()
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
        backend = _backend(
            _dsv4_has_c4=False,
            _dsv4_has_c128=False,
            forward_metadata=dsv4.ForwardMetadata(),
        )
        with patch.object(backend, "_fill_verify_positions_cmp_padding_one") as fill:
            backend.update_verify_buffers_to_fill_after_draft(_fb(), cuda_graph_bs=1)
        fill.assert_not_called()

    def test_missing_positions_returns(self):
        backend = _backend(forward_metadata=dsv4.ForwardMetadata())
        with patch.object(backend, "_fill_verify_positions_cmp_padding_one") as fill:
            backend.update_verify_buffers_to_fill_after_draft(
                _fb(positions=torch.zeros(2)), cuda_graph_bs=1
            )
        fill.assert_not_called()

    def test_mirrorless_returns(self):
        backend = _backend(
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
        backend = _backend(forward_metadata=dsv4.ForwardMetadata())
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
        backend = _backend(forward_metadata=dsv4.ForwardMetadata())
        backend.needs_cpu_seq_lens = True
        fm = _fm(backend)
        fm.positions_cmp_padding_c4 = torch.zeros(2)
        fm.positions_cmp_padding_c128 = torch.zeros(2)
        with self.assertRaises(RuntimeError):
            backend.update_verify_buffers_to_fill_after_draft(
                _fb(positions=torch.zeros(2), draft_token_num=2),
                cuda_graph_bs=1,
            )


if __name__ == "__main__":
    unittest.main()
