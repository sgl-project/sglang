"""Rollout snapshots and unsharded conditioning for trainer replay."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.multimodal_gen.configs.pipeline_configs import zimage
from sglang.multimodal_gen.configs.pipeline_configs.qwen_image import (
    QwenImageEditPlusPipelineConfig,
)
from sglang.multimodal_gen.runtime.post_training.rl_dataclasses import (
    RolloutDenoisingEnv,
    RolloutTrajectoryData,
    slice_rollout_trajectory_range,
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
    @staticmethod
    def _zimage_config():
        config = zimage.ZImagePipelineConfig()
        config.vae_config.post_init()
        return config

    @staticmethod
    def _identity_rope(ids):
        return ids, -ids

    @staticmethod
    def _zimage_batch(seq_lens, *, sharded: bool):
        max_len = max(seq_lens)
        batch_size = len(seq_lens)
        return SimpleNamespace(
            height=208,
            width=272,
            raw_latent_shape=(batch_size, 16, 1, 26, 34),
            did_sp_shard_latents=sharded,
            prompt_embeds=[torch.zeros(batch_size, max_len, 4)],
            prompt_seq_lens=[list(seq_lens)],
        )

    def test_zimage_width_shards_replay_as_full_padded_rows(self):
        config = self._zimage_config()
        batch = self._zimage_batch([7], sharded=True)

        with patch.object(zimage, "get_sp_world_size", return_value=1):
            full = config.prepare_pos_cond_kwargs(
                batch, "cpu", self._identity_rope, None
            )
        with (
            patch.object(zimage, "get_sp_world_size", return_value=2),
            patch.object(zimage, "get_sp_parallel_rank", return_value=1),
        ):
            local = config.prepare_pos_cond_kwargs(
                batch, "cpu", self._identity_rope, None
            )
            actual = config.prepare_rollout_cond_kwargs(
                batch, local, self._identity_rope
            )
        self.assertIsNotNone(local["image_seq_len_target"])
        torch.testing.assert_close(actual, full)

    def test_zimage_ragged_dynamic_batch_preserves_per_sample_rope_offsets(self):
        config = self._zimage_config()

        with patch.object(zimage, "get_sp_world_size", return_value=1):
            # Captions of 113 and 177 tokens pad to 128 and 192 -> image offsets 129 and 193.
            merged_batch = self._zimage_batch([113, 177], sharded=False)
            merged_cond = config.prepare_pos_cond_kwargs(
                merged_batch, "cpu", self._identity_rope, None
            )
            merged_cond["encoder_hidden_states"] = config.get_pos_prompt_embeds(
                merged_batch
            )
            replay_cond = config.prepare_rollout_cond_kwargs(
                merged_batch, merged_cond, self._identity_rope
            )
            self.assertIsInstance(replay_cond["freqs_cis"], list)

            merged_rtd = RolloutTrajectoryData(
                denoising_env=RolloutDenoisingEnv(pos_cond_kwargs=replay_cond)
            )
            for idx, (seq_len, expected_offset) in enumerate(((113, 129), (177, 193))):
                standalone_batch = self._zimage_batch([seq_len], sharded=False)
                expected = config.prepare_pos_cond_kwargs(
                    standalone_batch, "cpu", self._identity_rope, None
                )
                expected["encoder_hidden_states"] = config.get_pos_prompt_embeds(
                    standalone_batch
                )
                sliced = slice_rollout_trajectory_range(merged_rtd, idx, idx + 1)
                actual = sliced.denoising_env.pos_cond_kwargs
                self.assertIsInstance(actual["freqs_cis"], tuple)
                self.assertEqual(int(actual["freqs_cis"][1][0][0, 0]), expected_offset)
                torch.testing.assert_close(actual, expected)

            # Repeated lengths inside a ragged batch reuse one built table per bucket.
            repeated_batch = self._zimage_batch([113, 120, 177], sharded=False)
            repeated_cond = config.prepare_pos_cond_kwargs(
                repeated_batch, "cpu", self._identity_rope, None
            )
            rope_calls = 0

            def counting_rope(ids):
                nonlocal rope_calls
                rope_calls += 1
                return self._identity_rope(ids)

            repeated_replay = config.prepare_rollout_cond_kwargs(
                repeated_batch, repeated_cond, counting_rope
            )
            self.assertEqual(rope_calls, 2)
            self.assertIs(
                repeated_replay["freqs_cis"][0], repeated_replay["freqs_cis"][1]
            )
            same_pair = slice_rollout_trajectory_range(
                RolloutTrajectoryData(
                    denoising_env=RolloutDenoisingEnv(pos_cond_kwargs=repeated_replay)
                ),
                0,
                2,
            )
            self.assertIsInstance(
                same_pair.denoising_env.pos_cond_kwargs["freqs_cis"], tuple
            )

            # Same 32-token bucket keeps the shared-table shortcut.
            same_bucket_batch = self._zimage_batch([113, 120], sharded=False)
            same_cond = config.prepare_pos_cond_kwargs(
                same_bucket_batch, "cpu", self._identity_rope, None
            )
            same_replay = config.prepare_rollout_cond_kwargs(
                same_bucket_batch, same_cond, self._identity_rope
            )
            self.assertIs(same_replay, same_cond)
            self.assertIsInstance(same_replay["freqs_cis"], tuple)

    def test_zimage_ragged_dynamic_batch_sp2_keeps_shared_image_offset(self):
        config = self._zimage_config()
        merged_batch = self._zimage_batch([113, 177], sharded=True)

        # Standalone full tables at SP=1 give the reference caption prefixes (128, 192)
        # and the shared full image table built for the max padded caption length (offset 193).
        with patch.object(zimage, "get_sp_world_size", return_value=1):
            full_113 = config.prepare_pos_cond_kwargs(
                self._zimage_batch([113], sharded=False),
                "cpu",
                self._identity_rope,
                None,
            )
            full_177 = config.prepare_pos_cond_kwargs(
                self._zimage_batch([177], sharded=False),
                "cpu",
                self._identity_rope,
                None,
            )

        with (
            patch.object(zimage, "get_sp_world_size", return_value=2),
            patch.object(zimage, "get_sp_parallel_rank", return_value=1),
        ):
            local = config.prepare_pos_cond_kwargs(
                merged_batch, "cpu", self._identity_rope, None
            )
            local["encoder_hidden_states"] = config.get_pos_prompt_embeds(merged_batch)
            replay = config.prepare_rollout_cond_kwargs(
                merged_batch, local, self._identity_rope
            )
            self.assertIsInstance(replay["freqs_cis"], list)
            self.assertIsNone(replay["image_seq_len_target"])
            self.assertFalse(replay["image_sp_unpadded"])

            merged_rtd = RolloutTrajectoryData(
                denoising_env=RolloutDenoisingEnv(pos_cond_kwargs=replay)
            )
            for idx, (expected_cap, expected_cap_len) in enumerate(
                ((full_113["freqs_cis"][0], 128), (full_177["freqs_cis"][0], 192))
            ):
                sliced = slice_rollout_trajectory_range(merged_rtd, idx, idx + 1)
                actual = sliced.denoising_env.pos_cond_kwargs
                self.assertIsInstance(actual["freqs_cis"], tuple)
                cap_rope, img_rope = actual["freqs_cis"]
                self.assertEqual(cap_rope[0].shape[0], expected_cap_len)
                self.assertEqual(int(img_rope[0][0, 0]), 193)
                torch.testing.assert_close(cap_rope, expected_cap)
                torch.testing.assert_close(img_rope, full_177["freqs_cis"][1])

            # Same-bucket ragged captions at SP=2 still collapse to one shared tuple.
            same_bucket_batch = self._zimage_batch([113, 120], sharded=True)
            same_local = config.prepare_pos_cond_kwargs(
                same_bucket_batch, "cpu", self._identity_rope, None
            )
            same_replay = config.prepare_rollout_cond_kwargs(
                same_bucket_batch, same_local, self._identity_rope
            )
            self.assertIsInstance(same_replay["freqs_cis"], tuple)
            torch.testing.assert_close(same_replay["freqs_cis"], full_113["freqs_cis"])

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
