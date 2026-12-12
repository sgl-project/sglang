"""Regression tests for Bailing multimodal rotary positions and config bounds."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.configs.bailing_hybrid import BailingMoeV3VLConfig
from sglang.srt.layers.rotary_embedding.bailing_mrope import BailingMRotaryEmbedding
from sglang.srt.model_executor.forward_batch_info import (
    compute_spec_mrope_positions,
)
from sglang.srt.multimodal.processors.bailing_mm import BailingMMMultimodalProcessor
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


def _position_config(max_position_embeddings=131072):
    return SimpleNamespace(
        vision_config=SimpleNamespace(spatial_merge_size=2),
        text_config=SimpleNamespace(
            image_patch_token=11,
            video_patch_token=12,
            image_start_token=10,
            video_start_token=13,
            use_interleaved_frame_timestamp=False,
            max_position_embeddings=max_position_embeddings,
        ),
    )


class TestBailingMRotaryEmbedding(CustomTestCase):
    def test_text_and_single_multimodal_position_shapes(self):
        """A singleton sequence must retain the [3, batch, seq] contract."""
        config = _position_config()
        text_positions, text_delta = (
            BailingMRotaryEmbedding.bailing_3drope_get_input_positions_tensor(
                torch.tensor([7]), config, None, None
            )
        )
        image_positions, image_delta = (
            BailingMRotaryEmbedding.bailing_3drope_get_input_positions_tensor(
                torch.tensor([10, 11]),
                config,
                image_grid_thw=torch.tensor([[1, 2, 2]]),
                video_grid_thw=None,
            )
        )

        self.assertEqual(text_positions.shape, (3, 1, 1))
        self.assertEqual(text_delta.shape, (1, 1))
        self.assertEqual(image_positions.shape, (3, 1, 2))
        self.assertEqual(image_delta.shape, (1, 1))

    def test_centered_height_positions_can_be_negative(self):
        """Tall images require negative H coordinates instead of clamping to zero."""
        config = _position_config()
        input_ids = torch.tensor([10] + [11] * 7 + [99])

        positions, _ = (
            BailingMRotaryEmbedding.bailing_3drope_get_input_positions_tensor(
                input_ids,
                config,
                image_grid_thw=torch.tensor([[1, 14, 2]]),
                video_grid_thw=None,
            )
        )

        self.assertEqual(positions.shape, (3, 1, 9))
        self.assertLess(int(positions[1].min()), 0)

    def test_checkpoint_position_bound_is_enforced(self):
        """Media positions at or beyond the checkpoint context must fail clearly."""
        config = _position_config(max_position_embeddings=4)
        input_ids = torch.tensor([10] + [11] * 7)

        with self.assertRaisesRegex(ValueError, "checkpoint bounds"):
            BailingMRotaryEmbedding.bailing_3drope_get_input_positions_tensor(
                input_ids,
                config,
                image_grid_thw=torch.tensor([[1, 14, 2]]),
                video_grid_thw=None,
            )

    def test_negative_start_cache_growth_preserves_phase(self):
        """Growing a negative-origin cache must append the next logical phase."""
        with mock.patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True):
            rotary = BailingMRotaryEmbedding(
                head_size=8,
                rotary_dim=8,
                max_position_embeddings=16,
                base=10000,
                is_neox_style=True,
                dtype=torch.float32,
                mrope_section=[2, 1, 1],
                video_rope=True,
            )
        self.assertEqual(rotary.position_start, -16)
        self.assertEqual(rotary.cos_sin_cache.shape[0], 32)

        rotary._ensure_cos_sin_cache_length(32)
        inv_freq = rotary._compute_inv_freq(rotary.base)
        expected = torch.cat(((16 * inv_freq).cos(), (16 * inv_freq).sin()))
        torch.testing.assert_close(rotary.cos_sin_cache[32], expected)


class TestBailingVLConfigNormalization(CustomTestCase):
    """Nested and top-level checkpoint forms must resolve to the same roles."""

    _NESTED_TOKENS = {
        "image_patch_token": 11,
        "video_patch_token": 12,
        "image_start_token": 10,
        "video_start_token": 13,
    }
    _INPUT_IDS = torch.tensor([10, 11, 11, 11, 11, 7, 13, 12, 12, 12, 12, 8])
    _GRIDS = {
        "image_grid_thw": torch.tensor([[1, 4, 4]]),
        "video_grid_thw": torch.tensor([[1, 4, 4]]),
    }

    def test_nested_fallback_and_top_level_override_agree(self):
        expected, _ = BailingMRotaryEmbedding.bailing_3drope_get_input_positions_tensor(
            self._INPUT_IDS, _position_config(), **self._GRIDS
        )
        nested = BailingMoeV3VLConfig(
            text_config={
                "max_position_embeddings": 131072,
                "mrope_section": [16, 8, 8],
                **self._NESTED_TOKENS,
            },
            vision_config={},
        )
        override = BailingMoeV3VLConfig(
            image_token_id=11,
            mrope_section=[8, 12, 12],
            text_config={
                "max_position_embeddings": 131072,
                "mrope_section": [16, 8, 8],
                **self._NESTED_TOKENS,
                "image_patch_token": 99,
            },
            vision_config={},
        )
        self.assertEqual(
            nested.text_config.rope_parameters["mrope_section"], [16, 8, 8]
        )
        self.assertEqual(
            override.text_config.rope_parameters["mrope_section"], [8, 12, 12]
        )
        resolve = BailingMMMultimodalProcessor._resolve_token_id
        for config in (nested, override):
            self.assertEqual(
                resolve(config, None, "image_token_id", "image_patch_token", ""), 11
            )
            self.assertEqual(
                resolve(config, None, "video_token_id", "video_patch_token", ""), 12
            )
            positions, _ = (
                BailingMRotaryEmbedding.bailing_3drope_get_input_positions_tensor(
                    self._INPUT_IDS, config, **self._GRIDS
                )
            )
            torch.testing.assert_close(positions, expected)


class TestDSparkMropePositions(CustomTestCase):
    def test_spec_positions_apply_per_request_delta_without_mutating_input(self):
        positions = torch.tensor([[4, 5], [7, 8]])
        result = compute_spec_mrope_positions(
            positions,
            [None, SimpleNamespace(mrope_position_delta=torch.tensor([3]))],
            batch_size=2,
            device=torch.device("cpu"),
        )
        torch.testing.assert_close(result, torch.tensor([4, 5, 10, 11]).expand(3, -1))
        torch.testing.assert_close(positions, torch.tensor([[4, 5], [7, 8]]))


class TestBailingPositionTokenSearch(CustomTestCase):
    def test_token_search_never_copies_the_prompt_tail(self):
        """Locating each media span must not slice the prompt token list."""
        original_tolist = torch.Tensor.tolist
        sliced = []

        class Recorder(list):
            def __getitem__(self, index):
                if isinstance(index, slice):
                    sliced.append(index)
                return super().__getitem__(index)

        def tolist(tensor):
            values = original_tolist(tensor)
            return Recorder(values) if tensor.dim() == 1 else values

        config = _position_config()
        config.text_config.use_interleaved_frame_timestamp = True
        input_ids = torch.tensor([7, 10, 11, 11, 11, 11, 7, 10, 12, 12, 12, 12, 7])
        with mock.patch.object(torch.Tensor, "tolist", tolist):
            positions, delta = (
                BailingMRotaryEmbedding.bailing_3drope_get_input_positions_tensor(
                    input_ids,
                    config,
                    image_grid_thw=torch.tensor([[1, 4, 4]]),
                    video_grid_thw=torch.tensor([[1, 4, 4]]),
                )
            )

        self.assertEqual(sliced, [])
        self.assertEqual(
            positions[:, 0].tolist(),
            [
                [0, 1, 2, 2, 2, 2, 3, 4, 5, 5, 5, 5, 6],
                [0, 1, 2, 2, 3, 3, 3, 4, 5, 5, 6, 6, 6],
                [0, 1, 2, 3, 2, 3, 3, 4, 5, 6, 5, 6, 6],
            ],
        )
        self.assertEqual(delta.tolist(), [[-6]])


if __name__ == "__main__":
    unittest.main()
