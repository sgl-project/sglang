"""Rollout snapshots and unsharded conditioning for trainer replay."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.multimodal_gen.configs.pipeline_configs import zimage
from sglang.multimodal_gen.configs.pipeline_configs.qwen_image import (
    QwenImageEditPlusPipelineConfig,
)
from sglang.multimodal_gen.runtime.post_training.rollout_hooks import (
    init_rollout_env_if_enabled,
)


def _rollout_batch(*, collect_env: bool, collect_traj: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        rollout=True,
        rollout_return_denoising_env=collect_env,
        rollout_return_dit_trajectory=collect_traj,
    )


class TestInitRolloutEnv(unittest.TestCase):
    def test_pos_neg_cond_kwargs_are_kept_as_is_not_copied_to_cpu(self):
        """finalize_rollout_if_enabled always replaces these with its own CPU
        copy; init copying them too would be a wasted host sync with no
        effect on the value a trainer ever reads."""
        batch = _rollout_batch(collect_env=True)
        pos = {"prompt_embeds": torch.zeros(2, 2)}
        neg = {"prompt_embeds": torch.ones(2, 2)}

        env = init_rollout_env_if_enabled(
            batch=batch,
            image_kwargs={},
            pos_cond_kwargs=pos,
            neg_cond_kwargs=neg,
            guidance=None,
        )

        self.assertIs(env.pos_cond_kwargs, pos)
        self.assertIs(env.neg_cond_kwargs, neg)

    def test_empty_neg_cond_kwargs_stay_none(self):
        batch = _rollout_batch(collect_env=True)
        env = init_rollout_env_if_enabled(
            batch=batch,
            image_kwargs={},
            pos_cond_kwargs={"a": torch.zeros(1)},
            neg_cond_kwargs={},
            guidance=None,
        )
        self.assertIsNone(env.neg_cond_kwargs)

    def test_no_env_even_when_collecting_trajectory(self):
        for collect_traj in (False, True):
            env = init_rollout_env_if_enabled(
                batch=_rollout_batch(collect_env=False, collect_traj=collect_traj),
                image_kwargs={},
                pos_cond_kwargs={"a": torch.zeros(1)},
                neg_cond_kwargs={},
                guidance=None,
            )
            self.assertIsNone(env)


class TestReplayConditioning(unittest.TestCase):
    def test_zimage_width_shards_replay_as_full_padded_rows(self):
        config = zimage.ZImagePipelineConfig()
        config.vae_config.post_init()
        batch = SimpleNamespace(
            height=208,
            width=272,
            raw_latent_shape=(1, 16, 1, 26, 34),
            prompt_embeds=[torch.zeros(1, 7, 4)],
            prompt_seq_lens=[[7]],
        )

        def rope(ids):
            return ids, -ids

        with patch.object(zimage, "get_sp_world_size", return_value=1):
            full = config.prepare_pos_cond_kwargs(batch, "cpu", rope, None)
        with (
            patch.object(zimage, "get_sp_world_size", return_value=2),
            patch.object(zimage, "get_sp_parallel_rank", return_value=1),
        ):
            local = config.prepare_pos_cond_kwargs(batch, "cpu", rope, None)
            actual = config.prepare_rollout_cond_kwargs(batch, local, rope)
        self.assertIsNotNone(local["image_seq_len_target"])
        torch.testing.assert_close(actual, full)

    def test_qwen_edit_restores_both_caches_including_reference_tokens(self):
        config = QwenImageEditPlusPipelineConfig()
        shapes = [[(1, 2, 2), (1, 1, 2)]]

        def rope(img_shapes, txt_seq_lens, device):
            self.assertEqual(img_shapes, shapes)
            self.assertEqual(txt_seq_lens, [3])
            table = torch.arange(12, device=device).reshape(6, 2).to(torch.complex64)
            return table, table[:3]

        local = dict(img_shapes=shapes, txt_seq_lens=[3])
        expected = config.get_freqs_cis(shapes, [3], rope, "cpu", torch.float32)
        for key, (image, text) in zip(("freqs_cis", "freqs_complex"), expected):
            local[key] = (image[[0, 1, 4]], text)
        replay = config.prepare_rollout_cond_kwargs(None, local, rope)
        self.assertEqual(len(local["freqs_cis"][0]), 3)
        torch.testing.assert_close(
            (replay["freqs_cis"], replay["freqs_complex"]), expected
        )


if __name__ == "__main__":
    unittest.main()
