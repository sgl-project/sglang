"""Regression tests for Bailing multimodal rotary positions and config bounds."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.configs.bailing_hybrid import BailingMoeV3VLConfig
from sglang.srt.layers.rotary_embedding.bailing_mrope import BailingMRotaryEmbedding
from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    compute_spec_mrope_positions,
)
from sglang.srt.multimodal.processors.bailing_mm import BailingMMMultimodalProcessor
from sglang.srt.speculative.dspark_components.dspark_kv_inject import (
    TargetHiddenKvInjector,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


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
    def test_prefill_and_spec_mrope_positions(self):
        image = SimpleNamespace(
            mrope_positions=torch.tensor(
                [[0, 1, 1, 1, 1, 3], [0, 1, 1, 2, 2, 3], [0, 1, 2, 1, 2, 3]]
            ),
            mrope_position_delta=torch.tensor([[-2]]),
            mrope_position_delta_repeated_cache=None,
        )
        batch = SimpleNamespace(
            multimodal_inputs=[None, image, image],
            prefix_lens=[0, 0, 2],
            extend_lens=[3, 6, 3],
            seq_lens_cpu=torch.tensor([3, 6, 5]),
            reqs=[SimpleNamespace(session=None) for _ in range(3)],
            out_cache_loc=torch.arange(12),
            req_pool_indices=torch.arange(3),
        )
        cpu = torch.device("cpu")
        injector = TargetHiddenKvInjector(
            draft_model=SimpleNamespace(is_mrope_enabled=True),
            draft_model_runner=SimpleNamespace(
                token_to_kv_pool=SimpleNamespace(), runner_ids=None
            ),
            model_runner=SimpleNamespace(
                device=cpu,
                prefill_attention_backend_str="torch_native",
                runner_ids=SimpleNamespace(
                    own_plan=lambda b: SimpleNamespace(
                        write_ids=lambda _ids, cols=None, kind=None: b.out_cache_loc
                    )
                ),
            ),
            device=cpu,
            verify_num_draft_tokens=2,
            block_pos_offsets=torch.arange(2),
        )
        with mock.patch(
            "sglang.srt.model_executor.forward_batch_info.get_exec",
            return_value=SimpleNamespace(
                deterministic=SimpleNamespace(rl_on_policy_target=None)
            ),
        ):
            target = SimpleNamespace(seq_lens_cpu=batch.seq_lens_cpu)
            ForwardBatch._compute_mrope_positions_extend(
                target, SimpleNamespace(device=cpu), batch
            )
            placement = injector.place_prefill(batch)
        torch.testing.assert_close(placement.mrope_positions, target.mrope_positions)
        selected = placement.select(torch.tensor([3, 1]))
        torch.testing.assert_close(
            selected.mrope_positions, placement.mrope_positions[:, [3, 1]]
        )

        seq_positions = torch.tensor([[4, 5], [7, 8]])
        spec_pos = compute_spec_mrope_positions(
            seq_positions,
            [None, SimpleNamespace(mrope_position_delta=torch.tensor([3]))],
            batch_size=2,
            device=cpu,
        )
        torch.testing.assert_close(spec_pos, torch.tensor([4, 5, 10, 11]).expand(3, -1))
        torch.testing.assert_close(seq_positions, torch.tensor([[4, 5], [7, 8]]))


if __name__ == "__main__":
    unittest.main()
