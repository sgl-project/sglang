"""Unit tests for DeepSeek-V4-Flash-Vision-Exp NPU adaptation."""

import os
import tempfile
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

from sglang.srt.configs.deepseek_v4 import (
    DeepSeekV4Config,
    has_dsv4_vision,
    is_dsv4_flash_vision_config,
)
from sglang.srt.hardware_backend.npu.cann_version import (
    cann_version_at_least,
    get_cann_version,
    parse_cann_version,
)
from sglang.srt.layers.attention.dsv4.visible_window import (
    compute_visible_window_overrides,
    has_visible_window_span,
    image_span_aligned_extend_end,
    image_span_cut_point,
    image_span_end_at,
    iter_image_spans,
)
from sglang.srt.layers.attention.dsv4.visible_window_sparse import (
    build_visible_window_sparse_metadata,
    build_visible_window_sparse_rows,
)
from sglang.srt.models.deepseek_v4_flash_vit import (
    DeepseekV4FlashVisionAligner,
    DeepseekV4FlashVisionTower,
)
from sglang.srt.multimodal.dsv4_flash_vision_image_processing import (
    IMAGE,
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_PAD,
    IMAGE_START,
    build_image_block,
    grid_tokens,
    load_image,
    num_block_tokens,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="extra-a-test-npu")


class _FakeItem:
    def __init__(self, offsets):
        self.offsets = offsets
        self.model_specific_data = {"types": [1, 2], "perm": [0]}

    def is_image(self):
        return True


def _fake_mm(offsets):
    return SimpleNamespace(mm_items=[_FakeItem(offsets)])


class TestDsv4FlashVisionConfig(CustomTestCase):
    def test_flash_vision_detection(self):
        flash = SimpleNamespace(model_type="deepseek_v4", vision_n_layers=32)
        text = SimpleNamespace(model_type="deepseek_v4", vision_n_layers=0)
        v41 = SimpleNamespace(model_type="deepseek_v41", vision_n_layers=32)
        self.assertTrue(is_dsv4_flash_vision_config(flash))
        self.assertFalse(is_dsv4_flash_vision_config(text))
        self.assertFalse(is_dsv4_flash_vision_config(v41))
        self.assertTrue(has_dsv4_vision(flash))
        self.assertTrue(has_dsv4_vision(v41))
        self.assertFalse(has_dsv4_vision(text))

    def test_native_config_defaults_match_checkpoint(self):
        defaults = {f.name: f.default for f in fields(DeepSeekV4Config)}
        self.assertEqual(defaults["vision_max_n_token"], 384)
        self.assertEqual(defaults["vision_min_pixels"], 147456)
        self.assertEqual(defaults["vision_max_wh_ratio"], 8)

    def test_language_model_only_flag(self):
        cfg = SimpleNamespace(
            model_type="deepseek_v4",
            vision_n_layers=32,
            language_model_only=True,
        )
        self.assertTrue(has_dsv4_vision(cfg))
        self.assertFalse(has_dsv4_vision(cfg, respect_language_model_only=True))


class TestImageBlock(CustomTestCase):
    def test_even_grid_layout(self):
        types, perm = build_image_block(2, 3, start_pos=0)
        self.assertEqual(
            types,
            [IMAGE_PAD, IMAGE_PAD, IMAGE_PAD, IMAGE_START]
            + [IMAGE] * 6
            + [IMAGE_NEW_LINE, IMAGE_NEW_LINE, IMAGE_END],
        )
        self.assertEqual(perm, [0, 3, 1, 4, 2, 5])
        self.assertEqual(len(types), num_block_tokens(2, 3, 0))
        self.assertEqual(types.count(IMAGE), len(perm))

    def test_odd_grid_padding(self):
        types, perm = build_image_block(1, 2, start_pos=0)
        self.assertEqual(perm, [0, 1])
        self.assertEqual(types.count(IMAGE), 2)
        self.assertEqual(len(types), num_block_tokens(1, 2, 0))

    def test_compression_pad_tracks_start(self):
        for start in range(4):
            types, _ = build_image_block(2, 2, start)
            pad = 3 - start % 4
            self.assertEqual(types[:pad], [IMAGE_PAD] * pad)
            self.assertEqual(types[pad], IMAGE_START)
            self.assertEqual(types[-1], IMAGE_END)

    def test_grid_tokens_upper_bound(self):
        n_h, n_w, n = grid_tokens(14 * 3, 14 * 3, 14, 3)
        self.assertEqual((n_h, n_w), (1, 1))
        self.assertLessEqual(n, 384)


class TestLoadImage(CustomTestCase):
    def setUp(self):
        self.config = SimpleNamespace(
            vision_patch_size=14,
            vision_downsample_ratio=3,
            vision_max_n_token=384,
            vision_min_pixels=147456,
            vision_max_wh_ratio=8,
        )

    def test_small_image_shape(self):
        image = Image.new("RGB", (60, 40), color=(200, 100, 50))
        patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = load_image(
            image, self.config
        )
        self.assertEqual(
            tuple(patches.shape), (n_vit_h * n_vit_w, 3, 14, 14)
        )
        self.assertEqual(patches.dtype, torch.bfloat16)
        self.assertGreaterEqual(float(patches.min()), -1.0)
        self.assertLessEqual(float(patches.max()), 1.0)
        self.assertLessEqual(
            num_block_tokens(n_llm_h, n_llm_w, 0), self.config.vision_max_n_token
        )

    def test_wide_image_clamped(self):
        image = Image.new("RGB", (2000, 10), color=(10, 20, 30))
        patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = load_image(
            image, self.config
        )
        self.assertEqual(patches.shape[0], n_vit_h * n_vit_w)
        self.assertLessEqual(n_llm_h * (n_llm_w + 1) + 2, 384)


class TestVisionTower(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.config = SimpleNamespace(
            vision_dim=32,
            vision_n_heads=4,
            vision_inter_dim=64,
            vision_patch_size=2,
            vision_n_layers=2,
            vision_rope_theta=10000.0,
            vision_downsample_ratio=2,
            hidden_size=48,
        )

    def test_tower_and_aligner_shapes(self):
        tower = DeepseekV4FlashVisionTower(self.config)
        aligner = DeepseekV4FlashVisionAligner(self.config)
        patches = torch.randn(4 * 6, 3, 2, 2)
        hidden = tower(patches, 4, 6)
        self.assertEqual(tuple(hidden.shape), (24, 32))
        aligned = aligner(hidden, 4, 6)
        self.assertEqual(tuple(aligned.shape), (2 * 3, 48))

    def test_odd_grid_aligner_pads(self):
        aligner = DeepseekV4FlashVisionAligner(self.config)
        hidden = torch.randn(3 * 5, 32)
        aligned = aligner(hidden, 3, 5)
        self.assertEqual(tuple(aligned.shape), (2 * 3, 48))


class TestVisibleWindow(CustomTestCase):
    def test_span_iter_and_alignment(self):
        mm = _fake_mm([(10, 21)])
        self.assertEqual(list(iter_image_spans(mm)), [(10, 22)])
        self.assertEqual(image_span_aligned_extend_end(mm, 15), 10)
        self.assertEqual(image_span_aligned_extend_end(mm, 22), 22)
        self.assertEqual(image_span_cut_point(mm, 15), 10)
        self.assertIsNone(image_span_cut_point(mm, 25))
        # A chunk head landing on a block start can recover the whole block.
        self.assertEqual(image_span_end_at(mm, 10), 22)
        self.assertIsNone(image_span_end_at(mm, 15))
        self.assertIsNone(image_span_end_at(mm, 22))

    def test_overrides_for_image_span(self):
        mm = _fake_mm([(10, 21)])
        win_starts, win_lens = compute_visible_window_overrides(
            mm_inputs=[mm],
            extend_prefix_lens=[0],
            extend_seq_lens=[30],
            swa_window=4,
            padded_num_tokens=32,
        )
        # Block starts at 10; the visible span begins at IMAGE_START (offset 11).
        self.assertEqual((win_starts[10], win_lens[10]), (7, 4))
        self.assertEqual((win_starts[11], win_lens[11]), (8, 14))
        self.assertEqual((win_starts[21], win_lens[21]), (11, 11))
        self.assertEqual((win_starts[22], win_lens[22]), (19, 4))
        # Padding rows keep the seeded causal metadata.
        self.assertEqual((win_starts[30], win_lens[30]), (0, 1))

    def test_partial_span_rejected(self):
        mm = _fake_mm([(10, 21)])
        with self.assertRaises(ValueError):
            has_visible_window_span([mm], [0], [15])
        with self.assertRaises(ValueError):
            compute_visible_window_overrides(
                mm_inputs=[mm],
                extend_prefix_lens=[12],
                extend_seq_lens=[20],
                swa_window=4,
                padded_num_tokens=20,
            )

    def test_request_length_mismatch_rejected(self):
        mm = _fake_mm([(10, 21)])
        with self.assertRaises(ValueError):
            has_visible_window_span([mm], [0, 0], [30])
        with self.assertRaises(ValueError):
            has_visible_window_span([mm], [-1], [30])
        with self.assertRaises(ValueError):
            build_visible_window_sparse_metadata(
                mm_inputs=[mm],
                extend_prefix_lens=[0],
                extend_seq_lens=[30, 30],
                swa_window=4,
                sparse_width=16,
                num_tokens=60,
                device=torch.device("cpu"),
            )

    def test_text_chunk_has_no_span(self):
        mm = _fake_mm([(0, 9)])
        self.assertFalse(has_visible_window_span([mm], [20], [10]))
        self.assertIsNone(
            compute_visible_window_overrides(
                mm_inputs=[mm],
                extend_prefix_lens=[20],
                extend_seq_lens=[10],
                swa_window=4,
                padded_num_tokens=10,
            )
        )


class TestVisibleWindowSparseRows(CustomTestCase):
    def test_rows_pad_with_neg_one(self):
        indices, lengths = build_visible_window_sparse_rows(
            [2, 5],
            [3, 2],
            width=4,
            num_tokens=4,
            device=torch.device("cpu"),
        )
        self.assertEqual(tuple(indices.shape), (4, 1, 4))
        self.assertEqual(tuple(lengths.shape), (4, 1))
        self.assertEqual(indices[0, 0].tolist(), [2, 3, 4, -1])
        self.assertEqual(indices[1, 0].tolist(), [5, 6, -1, -1])
        self.assertEqual(indices[2].tolist(), [[-1, -1, -1, -1]])
        self.assertEqual(lengths[:, 0].tolist(), [3, 2, 0, 0])

    def test_width_overflow_rejected(self):
        with self.assertRaises(ValueError):
            build_visible_window_sparse_rows(
                [0], [5], width=4, num_tokens=1, device=torch.device("cpu")
            )

    def test_malformed_rows_rejected(self):
        cases = [
            ([0], [1, 2], 1, 4),
            ([0, 1], [1], 2, 4),
            ([0, 1], [1, 1], 1, 4),
            ([-1], [1], 1, 4),
            ([0], [-1], 1, 4),
            ([0], [1], 1, 0),
        ]
        for starts, lengths, num_tokens, width in cases:
            with self.subTest(
                starts=starts, lengths=lengths, num_tokens=num_tokens, width=width
            ):
                with self.assertRaises(ValueError):
                    build_visible_window_sparse_rows(
                        starts,
                        lengths,
                        width=width,
                        num_tokens=num_tokens,
                        device=torch.device("cpu"),
                    )

    def test_metadata_for_image_span_and_text(self):
        mm = _fake_mm([(10, 21)])
        device = torch.device("cpu")
        rows = build_visible_window_sparse_metadata(
            mm_inputs=[mm],
            extend_prefix_lens=[0],
            extend_seq_lens=[30],
            swa_window=4,
            sparse_width=16,
            num_tokens=32,
            device=device,
        )
        indices, lengths = rows
        self.assertEqual(tuple(indices.shape), (32, 1, 16))
        self.assertEqual(int(lengths[11, 0]), 14)
        self.assertEqual(int(indices[11, 0, 0]), 8)
        self.assertEqual(int(lengths[30, 0]), 0)
        self.assertEqual(int(indices[30, 0, 0]), -1)
        self.assertIsNone(
            build_visible_window_sparse_metadata(
                mm_inputs=[_fake_mm([(0, 9)])],
                extend_prefix_lens=[20],
                extend_seq_lens=[10],
                swa_window=4,
                sparse_width=16,
                num_tokens=10,
                device=device,
            )
        )


class TestCannVersion(CustomTestCase):
    def test_parse_version(self):
        self.assertEqual(parse_cann_version("9.2.0"), (9, 2))
        self.assertEqual(parse_cann_version("CANN=9.10.1"), (9, 10))
        self.assertIsNone(parse_cann_version(None))
        self.assertIsNone(parse_cann_version("no-version"))

    def test_detects_toolkit_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "version.cfg").write_text(
                "[version]\nCANN=9.1.0\n", encoding="utf-8"
            )
            env = {
                "ASCEND_HOME_PATH": tmp,
                "ASCEND_TOOLKIT_HOME": tmp,
                "ASCEND_INSTALL_PATH": tmp,
            }
            with patch.dict(os.environ, env):
                get_cann_version.cache_clear()
                try:
                    self.assertEqual(get_cann_version(), "9.1.0")
                    self.assertFalse(cann_version_at_least(9, 2))
                finally:
                    get_cann_version.cache_clear()


if __name__ == "__main__":
    import unittest

    unittest.main()
