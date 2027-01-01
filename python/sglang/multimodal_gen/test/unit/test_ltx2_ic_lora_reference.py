"""IC-LoRA reference conditioning for the one-stage LTX-2 pipeline (CPU only)."""

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from PIL import Image

from sglang.multimodal_gen.configs.pipeline_configs.ltx_2_5 import (
    LTX25PipelineConfig,
)
from sglang.multimodal_gen.runtime.loader.utils import get_param_names_mapping
from sglang.multimodal_gen.runtime.models.dits.ltx_2 import (
    LTX2AudioVideoRotaryPosEmbed,
)
from sglang.multimodal_gen.runtime.pipelines_core.lora.format_adapter import (
    normalize_lora_state_dict,
)
from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import (
    strip_diffusers_transformer_prefix,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ltx_2.denoising import (
    LTX2_REFERENCE_KEY,
    LTX2DenoisingStage,
    LTX2ModelInputs,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ltx_2.reference_encoding import (
    LTX2ReferenceEncodingStage,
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


class TestLTX2ReferencePreprocessing(CustomTestCase):
    def test_same_size_is_exact(self):
        frames = np.random.randint(0, 256, (9, 32, 64, 3), dtype=np.uint8)
        video = LTX2ReferenceEncodingStage._frames_to_video_tensor(
            frames, width=64, height=32, device=torch.device("cpu"), dtype=torch.float32
        )
        self.assertEqual(tuple(video.shape), (1, 3, 9, 32, 64))
        expected = torch.from_numpy(frames).permute(3, 0, 1, 2).float() / 127.5 - 1.0
        torch.testing.assert_close(video[0], expected)

    def test_cover_and_center_crop(self):
        frames = np.zeros((1, 72, 128, 3), dtype=np.uint8)
        video = LTX2ReferenceEncodingStage._frames_to_video_tensor(
            frames, width=64, height=32, device=torch.device("cpu"), dtype=torch.float32
        )
        self.assertEqual(tuple(video.shape), (1, 3, 1, 32, 64))

    def test_downscale_matches_pil_bilinear(self):
        # diffusers resizes references with PIL (antialiased when shrinking)
        rng = np.random.default_rng(0)
        frame = (rng.random((64, 128, 3)) * 255).astype(np.uint8)
        frame = np.asarray(Image.fromarray(frame).resize((128, 64), Image.BOX))
        video = LTX2ReferenceEncodingStage._frames_to_video_tensor(
            frame[None],
            width=64,
            height=32,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        got = (video[0, :, 0].permute(1, 2, 0) + 1.0) * 127.5
        want = np.asarray(
            Image.fromarray(frame).resize((64, 32), Image.BILINEAR), np.float32
        )
        self.assertLess(float(np.abs(got.numpy() - want).mean()), 1.0)

    def test_reference_size_rounds_down_to_vae_grid(self):
        size = LTX2ReferenceEncodingStage._reference_size
        self.assertEqual(size(960, 544, 1, 32), (960, 544))
        self.assertEqual(size(1024, 576, 2, 32), (512, 288))
        # 960x544 / 2 = 480x272: diffusers encodes a centre crop of 480x256
        self.assertEqual(size(960, 544, 2, 32), (480, 256))
        with self.assertRaises(ValueError):
            size(64, 32, 2, 32)

    @staticmethod
    def _stage(*metadata):
        stage = object.__new__(LTX2ReferenceEncodingStage)
        pipeline = SimpleNamespace(
            get_active_adapter_metadata=lambda module: list(metadata)
        )
        stage._pipeline = lambda: pipeline
        return stage

    def test_downscale_factor_from_lora_metadata(self):
        stage = self._stage({"reference_downscale_factor": "2"}, {})
        req = SimpleNamespace(reference_downscale_factor=None)
        self.assertEqual(stage._resolve_downscale_factors(req, 2), [2, 2])
        # an adapter without the metadata key (e.g. a PEFT-trained IC-LoRA) means 1
        self.assertEqual(self._stage({})._resolve_downscale_factors(req, 1), [1])

    def test_downscale_factor_from_request(self):
        stage = self._stage({"reference_downscale_factor": "2"})
        self.assertEqual(
            stage._resolve_downscale_factors(
                SimpleNamespace(reference_downscale_factor=1), 2
            ),
            [1, 1],
        )
        self.assertEqual(
            stage._resolve_downscale_factors(
                SimpleNamespace(reference_downscale_factor=[1, 2]), 2
            ),
            [1, 2],
        )
        with self.assertRaises(ValueError):
            stage._resolve_downscale_factors(
                SimpleNamespace(reference_downscale_factor=[1, 2]), 3
            )
        with self.assertRaises(ValueError):
            stage._resolve_downscale_factors(
                SimpleNamespace(reference_downscale_factor=0), 1
            )

    def test_conflicting_adapter_factors_need_the_request_field(self):
        stage = self._stage(
            {"reference_downscale_factor": "1"}, {"reference_downscale_factor": "2"}
        )
        with self.assertRaises(ValueError):
            stage._resolve_downscale_factors(
                SimpleNamespace(reference_downscale_factor=None), 1
            )
        self.assertEqual(
            stage._resolve_downscale_factors(
                SimpleNamespace(reference_downscale_factor=2), 1
            ),
            [2],
        )


class TestLTX2ICLoRAFiles(CustomTestCase):
    def test_diffusers_format_ic_lora_maps_to_ltx_dit(self):
        # PEFT / diffusers-trained IC-LoRA: `transformer.` keys on video attn1, attn2 and ff
        modules = [
            "transformer_blocks.0.attn1.to_q",
            "transformer_blocks.0.attn2.to_out.0",
            "transformer_blocks.0.ff.net.0.proj",
        ]
        sd = {
            f"transformer.{m}.lora_{ab}.weight": torch.randn(4, 4)
            for m in modules
            for ab in "AB"
        }
        out = strip_diffusers_transformer_prefix(normalize_lora_state_dict(sd))
        arch = LTX25PipelineConfig().dit_config.arch_config
        lora_fn = get_param_names_mapping(arch.lora_param_names_mapping)
        param_fn = get_param_names_mapping(arch.param_names_mapping)
        for m in modules:
            self.assertIn(f"{m}.lora_A.weight", out)
            name, _, _ = lora_fn(f"{m}.lora_A")
            self.assertTrue(param_fn(name)[0].startswith("transformer_blocks.0."), name)


class TestLTX2ReferenceRequestContract(CustomTestCase):
    def test_request_fields_and_validation(self):
        from sglang.multimodal_gen.configs.sample.ltx_2 import LTX2SamplingParams
        from sglang.multimodal_gen.configs.sample.ltx_2_5 import LTX25SamplingParams

        expected = {
            "reference_video_path",
            "reference_downscale_factor",
            "isolate_modalities",
        }
        for cls in (LTX2SamplingParams, LTX25SamplingParams):
            self.assertTrue(expected.issubset(cls.video_request_extra_fields()))
            spec = cls.request_media_fields()["reference_video_path"]
            self.assertTrue(spec.localize)

        sp = LTX25SamplingParams(
            prompt="test",
            reference_video_path=("a.mp4", "b.png"),
            reference_downscale_factor=(1, 2),
            isolate_modalities=True,
        )
        self.assertEqual(sp.reference_video_path, ["a.mp4", "b.png"])
        self.assertEqual(sp.reference_downscale_factor, [1, 2])
        self.assertTrue(sp.isolate_modalities)

        for bad_kwargs in (
            {"isolate_modalities": "yes"},
            {"reference_video_path": ""},
            {"reference_video_path": []},
            {"reference_video_path": ["ok.mp4", ""]},
            {"reference_video_path": 123},
            {"reference_downscale_factor": True},
            {"reference_downscale_factor": 0},
            {"reference_downscale_factor": []},
            {"reference_downscale_factor": [2, False]},
            {"reference_downscale_factor": [2, -1]},
        ):
            with self.assertRaises(ValueError, msg=str(bad_kwargs)):
                LTX25SamplingParams(prompt="test", **bad_kwargs)

    def test_media_admission_and_inline_localization(self):
        import base64
        import io
        import tempfile
        from contextlib import ExitStack
        from pathlib import Path

        from fastapi import HTTPException

        from sglang.multimodal_gen.configs.sample.ltx_2_5 import LTX25SamplingParams
        from sglang.multimodal_gen.runtime.entrypoints.local_media import (
            cleanup_request_media_fields,
            request_media_scope,
        )
        from sglang.multimodal_gen.runtime.entrypoints.openai.utils import (
            _validate_remote_media_paths,
            admit_media,
        )
        from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
        from sglang.srt.multimodal.media_io import configure_media_url_security

        buf = io.BytesIO()
        Image.new("RGB", (4, 4), (12, 34, 56)).save(buf, format="PNG")
        png_bytes = buf.getvalue()
        data_uri = "data:image/png;base64," + base64.b64encode(png_bytes).decode()

        media_fields = LTX25SamplingParams.request_media_fields()
        with tempfile.TemporaryDirectory() as root_str:
            root = Path(root_str)
            allowed = root / "allowed"
            allowed.mkdir()
            ref_clip = allowed / "guide.mp4"
            ref_clip.write_bytes(b"fake-mp4")
            denied = root / "secret.mp4"
            denied.write_bytes(b"secret")

            configure_media_url_security(allowed_local_media_paths=[str(allowed)])
            try:
                for bad in (
                    "http://127.0.0.1:8080/internal.mp4",
                    ["http://127.0.0.1:8080/internal.mp4"],
                    "file:///etc/passwd",
                ):
                    with self.assertRaises(HTTPException):
                        _validate_remote_media_paths(
                            {"reference_video_path": bad}, media_fields=media_fields
                        )

                with ExitStack() as resources, request_media_scope(resources):
                    with self.assertRaises(HTTPException):
                        admit_media([str(ref_clip), str(denied)])

                    admitted = admit_media([str(ref_clip), data_uri])
                    sp = LTX25SamplingParams(
                        prompt="test", reference_video_path=admitted
                    )
                    req = Req(sampling_params=sp)
                    sp.prepare_video_request_for_queue(req)
                    self.assertEqual(len(sp.reference_video_path), 2)
                    self.assertNotEqual(sp.reference_video_path[0], str(ref_clip))
                    self.assertTrue(sp.reference_video_path[0].endswith(".mp4"))
                    self.assertTrue(sp.reference_video_path[1].endswith(".png"))
                    self.assertEqual(
                        Path(sp.reference_video_path[1]).read_bytes(), png_bytes
                    )
                    cleanup_request_media_fields(req)
            finally:
                configure_media_url_security()


if __name__ == "__main__":
    unittest.main()
