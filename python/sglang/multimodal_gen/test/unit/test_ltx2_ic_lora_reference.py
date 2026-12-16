"""IC-LoRA reference tokens in the one-stage LTX-2 denoising stage (CPU only)."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.multimodal_gen.runtime.models.dits.ltx_2 import (
    LTX2AudioVideoRotaryPosEmbed,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ltx_2.denoising import (
    LTX2_REFERENCE_KEY,
    LTX2DenoisingStage,
    LTX2ModelInputs,
)
from sglang.test.test_utils import CustomTestCase


def _model_inputs(latents, timestep):
    return LTX2ModelInputs(
        latent_model_input=latents,
        audio_latent_model_input=torch.zeros(latents.shape[0], 5, 4),
        audio_num_frames_latent=5,
        video_coords=None,
        audio_coords=None,
        timestep_video=timestep,
        timestep_audio=timestep,
        prompt_timestep_video=None,
        prompt_timestep_audio=None,
        video_self_attention_mask=None,
        audio_self_attention_mask=None,
        a2v_cross_attention_mask=None,
        v2a_cross_attention_mask=None,
    )


class TestLTX2ICLoRAReference(CustomTestCase):
    def setUp(self):
        self.rope = LTX2AudioVideoRotaryPosEmbed(dim=48)
        self.step = SimpleNamespace(current_model=SimpleNamespace(rope=self.rope))
        self.stage = object.__new__(LTX2DenoisingStage)
        # target: 3 latent frames of 4x6; references: a half-size video and a one-frame image
        self.ctx = SimpleNamespace(
            latent_num_frames_for_model=3, latent_height=4, latent_width=6, extra={}
        )
        self.batch = SimpleNamespace(fps=24)
        self.ref_latents = torch.randn(1, 3 * 2 * 3 + 1 * 2 * 3, 8)
        self.ctx.extra[LTX2_REFERENCE_KEY] = {
            "latents": self.ref_latents,
            "grids": [(3, 2, 3), (1, 2, 3)],
            "downscale_factors": [2, 2],
            "num_target_tokens": 3 * 4 * 6,
        }

    def test_appends_clean_tokens_after_target(self):
        target = torch.randn(1, 72, 8)
        out = self.stage._append_ltx2_reference_tokens(
            self.ctx,
            self.step,
            self.batch,
            _model_inputs(target, torch.tensor([700.0])),
        )
        self.assertEqual(tuple(out.latent_model_input.shape), (1, 72 + 24, 8))
        torch.testing.assert_close(out.latent_model_input[:, :72], target)
        torch.testing.assert_close(out.latent_model_input[:, 72:], self.ref_latents)
        # per-token timestep: the step's t on the target, 0 on every reference token
        self.assertEqual(tuple(out.timestep_video.shape), (1, 96))
        self.assertTrue(torch.all(out.timestep_video[:, :72] == 700.0))
        self.assertTrue(torch.all(out.timestep_video[:, 72:] == 0.0))

    def test_keeps_tokenwise_timestep_of_conditioned_target(self):
        timestep = torch.full((2, 72), 500.0)
        timestep[:, :24] = 0.0  # first-frame image conditioning
        out = self.stage._append_ltx2_reference_tokens(
            self.ctx,
            self.step,
            self.batch,
            _model_inputs(torch.randn(2, 72, 8), timestep),
        )
        torch.testing.assert_close(out.timestep_video[:, :72], timestep)
        self.assertEqual(tuple(out.latent_model_input.shape), (2, 96, 8))

    def test_reference_coords_on_target_grid(self):
        out = self.stage._append_ltx2_reference_tokens(
            self.ctx,
            self.step,
            self.batch,
            _model_inputs(torch.randn(1, 72, 8), torch.tensor([1.0])),
        )
        coords = out.video_coords
        self.assertEqual(tuple(coords.shape), (1, 3, 96, 2))
        target = self.rope.prepare_video_coords(1, 3, 4, 6, torch.device("cpu"), fps=24)
        torch.testing.assert_close(coords[:, :, :72], target)
        # the half-size reference spans the same pixels as the target: spatial x2, time unchanged
        ref = self.rope.prepare_video_coords(1, 3, 2, 3, torch.device("cpu"), fps=24)
        torch.testing.assert_close(coords[:, 0, 72:90], ref[:, 0])
        torch.testing.assert_close(coords[:, 1:, 72:90], ref[:, 1:] * 2)
        self.assertEqual(float(coords[:, 1, 72:90].max()), float(target[:, 1].max()))
        # the one-frame reference sits at the first frame's time
        image = self.rope.prepare_video_coords(1, 1, 2, 3, torch.device("cpu"), fps=24)
        torch.testing.assert_close(coords[:, 0, 90:], image[:, 0])

    def test_mixed_factors_per_reference(self):
        # pose-style conditioning: a full-size source video plus a half-size guide
        self.ctx.extra[LTX2_REFERENCE_KEY] = {
            "latents": torch.randn(1, 72 + 18, 8),
            "grids": [(3, 4, 6), (3, 2, 3)],
            "downscale_factors": [1, 2],
            "num_target_tokens": 72,
        }
        out = self.stage._append_ltx2_reference_tokens(
            self.ctx,
            self.step,
            self.batch,
            _model_inputs(torch.randn(1, 72, 8), torch.tensor([1.0])),
        )
        coords = out.video_coords
        self.assertEqual(tuple(coords.shape), (1, 3, 72 + 72 + 18, 2))
        # the full-size reference reuses the target's coords; the guide is scaled x2
        torch.testing.assert_close(coords[:, :, 72:144], coords[:, :, :72])
        guide = self.rope.prepare_video_coords(1, 3, 2, 3, torch.device("cpu"), fps=24)
        torch.testing.assert_close(coords[:, 1:, 144:], guide[:, 1:] * 2)
        torch.testing.assert_close(coords[:, 0, 144:], guide[:, 0])

    def test_drops_reference_tokens_from_output(self):
        video, audio = torch.randn(2, 96, 8), torch.randn(2, 5, 4)
        out_video, out_audio = self.stage._drop_ltx2_reference_tokens(
            self.ctx, (video, audio)
        )
        torch.testing.assert_close(out_video, video[:, :72])
        self.assertIs(out_audio, audio)

    def test_no_reference_is_a_no_op(self):
        ctx = SimpleNamespace(extra={})
        inputs = _model_inputs(torch.randn(1, 72, 8), torch.tensor([1.0]))
        self.assertIs(
            self.stage._append_ltx2_reference_tokens(
                ctx, self.step, self.batch, inputs
            ),
            inputs,
        )
        outputs = (torch.randn(1, 72, 8), None)
        self.assertIs(self.stage._drop_ltx2_reference_tokens(ctx, outputs), outputs)

    def test_rejects_sequence_parallel(self):
        module = LTX2DenoisingStage.__module__
        reference = self.ctx.extra[LTX2_REFERENCE_KEY]
        with mock.patch(f"{module}.get_sp_world_size", return_value=2):
            with self.assertRaisesRegex(ValueError, "sequence parallelism"):
                LTX2DenoisingStage._check_ltx2_reference_supported(reference)
            # requests without references are unaffected
            LTX2DenoisingStage._check_ltx2_reference_supported(None)
        with mock.patch(f"{module}.get_sp_world_size", return_value=1):
            LTX2DenoisingStage._check_ltx2_reference_supported(reference)


if __name__ == "__main__":
    unittest.main()
