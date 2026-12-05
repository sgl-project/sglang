"""Unit tests for Ascend DSv4.1 low-ratio compression and indexer helpers."""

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
    DeepseekV4AscendAttnBackend,
    LowRatioCompressAscendBackendMixin,
)
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402


def _fb(**attrs) -> Any:
    """A ForwardBatch-shaped namespace holding the fields a case reads."""
    return SimpleNamespace(**attrs)


def _fm(backend: DeepseekV4AscendAttnBackend) -> Any:
    """The backend's ForwardMetadata; the mixins add timing fields at runtime."""
    return backend.forward_metadata


def _pool(backend: DeepseekV4AscendAttnBackend) -> Any:
    """The mocked KV cache the low-ratio paths read from."""
    return backend.token_to_kv_pool


def _backend(**attrs) -> DeepseekV4AscendAttnBackend:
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
        backend = _backend()
        self.assertEqual(backend._dsv41_low_ratios(), [1, 2])

    def test_empty(self):
        backend = _backend(_dsv4_unique_compress_ratios=[4, 128])
        self.assertEqual(backend._dsv41_low_ratios(), [])


class TestCandidateRatio(CustomTestCase):
    def test_out_of_range_returns_none(self):
        backend = _backend(_dsv41_candidate_source_layer=5)
        self.assertIsNone(backend._dsv41_candidate_ratio())

    def test_negative_returns_none(self):
        backend = _backend(_dsv41_candidate_source_layer=-1)
        self.assertIsNone(backend._dsv41_candidate_ratio())

    def test_valid_returns_ratio(self):
        backend = _backend(
            _dsv41_candidate_source_layer=1,
            _dsv4_compress_ratios=(1, 2),
        )
        self.assertEqual(backend._dsv41_candidate_ratio(), 2)

    def test_has_consumers(self):
        backend = _backend(
            _dsv41_candidate_source_layer=0,
            _dsv4_compress_ratios=(1, 2),
            _dsv41_index_source_layers=[0, 1],
        )
        self.assertTrue(backend._dsv41_has_candidate_consumers())

    def test_no_consumers(self):
        backend = _backend(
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
        backend = _backend()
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
        backend = _backend()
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
        backend = _backend(tail_source_kv_layer_id=3)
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
        backend = _backend()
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
        backend = _backend()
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
        backend = _backend()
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
        backend = _backend()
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
        backend = _backend()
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
        backend = _backend()
        with self.assertRaises(RuntimeError):
            backend._dsv41_index_k_store(self._layer(), None)

    def test_missing_loc_raises(self):
        backend = _backend()
        backend.token_to_kv_pool = MagicMock()
        with self.assertRaises(RuntimeError):
            backend._dsv41_index_k_store(self._layer(), torch.zeros(2, 4))

    def test_missing_positions_raises(self):
        backend = _backend()
        backend.token_to_kv_pool = MagicMock()
        _fm(backend).c1_loc = torch.zeros(2, dtype=torch.int32)
        with self.assertRaises(RuntimeError):
            backend._dsv41_index_k_store(self._layer(), torch.zeros(2, 4))

    def _patch_ops(self):
        rope = SimpleNamespace(get_cos_sin=MagicMock(return_value=(None, None)))
        ops = SimpleNamespace(indexer_prologue_k_dsl=MagicMock())
        return rope, ops

    def test_normal_single_write(self):
        backend = _backend()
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
        backend = _backend()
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
        backend = _backend()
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

    def _backend(self):
        backend = _backend()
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
        backend = self._backend()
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
        backend = self._backend()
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
        backend = self._backend()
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
        backend = self._backend()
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

    def _backend(self):
        backend = _backend()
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
        backend = self._backend()
        with self.assertRaises(RuntimeError):
            backend._dsv41_index_qsli_topk(
                self._layer(),
                torch.zeros(2, 4),
                torch.zeros(2, 4),
                torch.zeros(2),
                SimpleNamespace(),
            )

    def test_stale_blocks_raises(self):
        backend = self._backend()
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
        backend = self._backend()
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
        backend = _backend()
        fb = _fb(
            forward_mode=ForwardMode.DECODE,
            seq_lens=torch.tensor([4, 5], dtype=torch.int32),
        )
        out = backend._dsv41_qli_kv_lens(fb)
        self.assertEqual(out.tolist(), [4, 5])
        self.assertEqual(out.dtype, torch.int64)

    def test_verify_prefers_cpu_mirror(self):
        backend = _backend()
        _fm(backend).seq_lens_cpu_int = torch.tensor([7, 9], dtype=torch.int32)
        fb = _fb(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=2,
            seq_lens=torch.tensor([4, 4], dtype=torch.int32),
        )
        out = backend._dsv41_qli_kv_lens(fb)
        self.assertEqual(out.tolist(), [7, 9])

    def test_verify_falls_back_to_actual_kv(self):
        backend = _backend()
        _fm(backend).actual_seq_lengths_kv = torch.tensor([6, 6], dtype=torch.int32)
        fb = _fb(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=2,
            seq_lens=torch.tensor([4, 4], dtype=torch.int32),
        )
        out = backend._dsv41_qli_kv_lens(fb)
        self.assertEqual(out.tolist(), [6, 6])

    def test_verify_falls_back_to_seq_lens(self):
        backend = _backend()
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
        backend = _backend()
        fm = _fm(backend)
        fm.dsv41_live_mask_buf = torch.tensor([True, False])
        buf = backend._dsv41_live_rows_for(fm, _fb(), 2)
        self.assertIs(buf, fm.dsv41_live_mask_buf)

    def test_falls_back_to_mask(self):
        backend = _backend()
        backend._dsv41_live_row_mask = MagicMock(return_value="mask")
        out = backend._dsv41_live_rows_for(
            _fm(backend),
            _fb(seq_lens=torch.tensor([1])),
            1,
        )
        self.assertEqual(out, "mask")


class TestDs41WindowIndices(CustomTestCase):
    def test_builds_buffers(self):
        backend = _backend()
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
        backend = _backend()
        backend._dsv41_live_rows_for = MagicMock(return_value=None)
        fb = _fb(positions=torch.tensor([0, 1]))
        indices1, _ = backend._dsv41_window_indices(fb)
        indices2, _ = backend._dsv41_window_indices(fb)
        self.assertIs(indices1, indices2)

    def test_dead_rows_zero_length(self):
        backend = _backend()
        backend._dsv41_live_rows_for = MagicMock(
            return_value=torch.tensor([True, False])
        )
        fb = _fb(positions=torch.tensor([0, 1]))
        _, lengths = backend._dsv41_window_indices(fb)
        self.assertIsNotNone(lengths)
        self.assertEqual(lengths.tolist(), [[1], [0]])


class TestDs41CmpTopkLength(CustomTestCase):
    def test_builds_and_clamps(self):
        backend = _backend()
        backend._dsv41_live_rows_for = MagicMock(return_value=None)
        fb = _fb(positions=torch.tensor([1, 3, 9]))
        buf = backend._dsv41_cmp_topk_length(fb, 2)
        # (p+1)//2: 1, 2, 5 clamped to topk=4
        self.assertEqual(buf.tolist(), [[1], [2], [4]])

    def test_dead_rows_zero(self):
        backend = _backend()
        backend._dsv41_live_rows_for = MagicMock(
            return_value=torch.tensor([True, False])
        )
        fb = _fb(positions=torch.tensor([1, 3]))
        buf = backend._dsv41_cmp_topk_length(fb, 1)
        self.assertEqual(buf.tolist(), [[2], [0]])


class TestDs41AttentionSinks(CustomTestCase):
    def test_none_allocates_and_caches(self):
        backend = _backend()
        first = backend._dsv41_attention_sinks(None, "cpu", 2)
        second = backend._dsv41_attention_sinks(None, "cpu", 2)
        self.assertIs(first, second)
        self.assertEqual(first.shape, (2,))
        self.assertEqual(first.dtype, torch.float32)

    def test_present_reshaped(self):
        backend = _backend()
        sinks = torch.ones(2, dtype=torch.bfloat16)
        out = backend._dsv41_attention_sinks(sinks, "cpu", 2)
        self.assertEqual(out.dtype, torch.float32)

    def test_reallocates_on_head_change(self):
        backend = _backend()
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
        backend = _backend(_dsv4_unique_compress_ratios=[4, 128])
        backend._build_dsv41_ratio_metadata = MagicMock()
        backend._build_low_ratio_compress_metadata(_fb(forward_mode=ForwardMode.DECODE))
        backend._build_dsv41_ratio_metadata.assert_not_called()

    def test_decode_builds_each_ratio(self):
        backend = _backend()
        backend._build_dsv41_ratio_metadata = MagicMock()
        backend._build_low_ratio_compress_metadata(_fb(forward_mode=ForwardMode.DECODE))
        self.assertEqual(backend._build_dsv41_ratio_metadata.call_count, 2)

    def test_unsupported_mode_skips(self):
        backend = _backend()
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
        backend = _backend()
        fm = _fm(backend)
        fm.block_tables = None
        backend._build_dsv41_ratio_metadata(self._fb(), 1)
        self.assertEqual(fm.positions_cmp_padding_c1.shape, (4,))
        # keep = (pos % 1 == 0) & (loc >= 16) -> all kept for ratio 1
        self.assertEqual(fm.c1_loc.tolist(), [16, 32, 48, 64])
        self.assertIsNone(fm.c1_page_table)
        self.assertIsNone(fm.c1_index_page_table)

    def test_ratio_two_compacts(self):
        backend = _backend()
        fm = _fm(backend)
        fm.block_tables = None
        backend._build_dsv41_ratio_metadata(self._fb(), 2)
        # keep rows where pos % 2 == 1 -> positions 1 and 3; slots 32//2, 64//2
        self.assertEqual(fm.c2_loc.tolist()[0], 16)
        self.assertEqual(fm.positions_cmp_padding_c2.tolist()[0], 0)

    def test_with_block_tables_expands_index(self):
        backend = _backend(page_size=128)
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
    def _backend(self):
        backend = _backend()
        backend.graph_metadata = {
            "dsv41_index_page_table_c1": torch.zeros(4, 8, dtype=torch.int32),
            "dsv41_index_page_table_c2": torch.zeros(4, 8, dtype=torch.int32),
        }
        return backend

    def test_allocates_without_candidates(self):
        backend = self._backend()
        metadata = SimpleNamespace(block_tables=torch.zeros(2, 4))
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
                metadata, bs=2, tokens_per_req=2, device="cpu"
            )
        self.assertTrue(hasattr(metadata, "positions_cmp_padding_c1"))
        self.assertIn("win_metadata", metadata.kernel_metadata)
        self.assertIn("c1a_metadata", metadata.kernel_metadata)
        self.assertIn("c1a_qli_metadata", metadata.kernel_metadata)

    def test_bad_candidate_block_raises(self):
        backend = self._backend()
        backend._dsv41_candidate_source_layer = 0
        backend._dsv41_candidate_block_size = 0
        metadata = SimpleNamespace(block_tables=None)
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
                    metadata, bs=2, tokens_per_req=2, device="cpu"
                )


class TestClearGraphDs41VerifyMetadata(CustomTestCase):
    def test_neutralizes_buffers(self):
        backend = _backend()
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
        backend = _backend()
        fm: Any = dsv4.ForwardMetadata()
        fm.positions_cmp_padding_c1 = torch.zeros(2, dtype=torch.int64)
        fm.c1_loc = torch.zeros(2, dtype=torch.int32)
        fm.positions_cmp_padding_c2 = torch.zeros(2, dtype=torch.int64)
        fm.c2_loc = torch.zeros(2, dtype=torch.int32)
        ctx = SimpleNamespace(
            fm=fm,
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
        backend = _backend()
        fm: Any = dsv4.ForwardMetadata()
        ctx = SimpleNamespace(
            fm=fm,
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
        backend = _backend()
        fm: Any = dsv4.ForwardMetadata()
        with patch(
            "sglang.srt.layers.attention.dsv4.metadata.expand_index_page_table"
        ) as expand:
            backend._refresh_graph_dsv41_index_page_tables(fm)
        expand.assert_not_called()

    def test_index_page_tables_with_skip(self):
        backend = _backend()
        fm: Any = dsv4.ForwardMetadata()
        fm.block_tables = torch.zeros(1, 2, dtype=torch.int32)
        # no c1_index_page_table attr -> both skipped
        with patch(
            "sglang.srt.layers.attention.dsv4.metadata.expand_index_page_table"
        ) as expand:
            backend._refresh_graph_dsv41_index_page_tables(fm)
        expand.assert_not_called()


class TestForwardLowRatioAttention(CustomTestCase):
    def _backend(self):
        backend = _backend()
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
        backend = self._backend()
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
        backend = self._backend()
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
        backend = self._backend()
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
        backend = self._backend()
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


if __name__ == "__main__":
    unittest.main()
