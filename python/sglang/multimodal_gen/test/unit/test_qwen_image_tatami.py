# SPDX-License-Identifier: Apache-2.0
"""Single-step image-to-map pipeline for the Comfy Tatami Qwen-Image-Edit LoRAs.

The encoded input image is the sample, one step gives Marigold V2's
z_I - f(z_I, t) at t = 0.5, the prompt embedding is precomputed, and the map
post-process turns the decoded prediction into pixels.
"""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

from sglang.multimodal_gen.configs.pipeline_configs import qwen_image
from sglang.multimodal_gen.configs.pipeline_configs.qwen_image import (
    QwenImageEditPlusPipelineConfig,
    QwenImageTatamiPipelineConfig,
)
from sglang.multimodal_gen.configs.sample.qwenimage import (
    QwenImageTatamiSamplingParams,
)
from sglang.multimodal_gen.registry import get_pipeline_config_classes
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_image_to_image_velocity import (
    ImageToImageVelocityScheduler,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages import (
    qwen_image_tatami,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.qwen_image_tatami import (
    CleanImageLatentPreparationStage,
    PrecomputedPromptEmbedsStage,
    load_precomputed_prompt_embeds,
)
from sglang.multimodal_gen.runtime.postprocess.map_output import (
    format_map_pixels,
    marigold_postprocess,
)


def _run_schedule(sigmas: list[float], sample: torch.Tensor, velocity: torch.Tensor):
    scheduler = ImageToImageVelocityScheduler()
    scheduler.set_timesteps(sigmas=sigmas)
    scheduler.set_begin_index(0)
    for timestep in scheduler.timesteps:
        sample = scheduler.step(velocity, timestep, sample)[0]
    return scheduler, sample


def test_single_step_subtracts_the_whole_velocity():
    # denoised = x - v and x_next = x + (x - denoised) / s * (0 - s) = x - v,
    # where a flow-matching Euler step from sigma 0.5 would give x - 0.5 v.
    sample, velocity = torch.randn(1, 6, 4), torch.randn(1, 6, 4)

    scheduler, out = _run_schedule([0.5], sample, velocity)

    assert scheduler.timesteps.tolist() == [500.0]
    torch.testing.assert_close(out, sample - velocity)


def test_multi_step_matches_an_euler_loop():
    sample, velocity = torch.randn(1, 6, 4), torch.randn(1, 6, 4)
    sigmas = [0.5, 0.25, 0.1, 0.0]
    expected = sample
    for sigma, sigma_next in zip(sigmas, sigmas[1:]):
        denoised = expected - velocity
        expected = expected + (expected - denoised) / sigma * (sigma_next - sigma)

    _, out = _run_schedule(sigmas[:-1], sample, velocity)

    torch.testing.assert_close(out, expected)


def test_schedule_requires_explicit_positive_sigmas():
    scheduler = ImageToImageVelocityScheduler()
    with pytest.raises(ValueError, match="explicit sigmas"):
        scheduler.set_timesteps(num_inference_steps=1)
    with pytest.raises(ValueError, match="positive"):
        scheduler.set_timesteps(sigmas=[0.5, 0.0])


def _frames(*pixels: tuple[float, float, float]) -> torch.Tensor:
    """[1, 3, 1, 1, len(pixels)] decoded frames, one RGB triple per pixel."""
    return torch.tensor(pixels, dtype=torch.float32).T.reshape(1, 3, 1, 1, -1)


def test_albedo_postprocess_is_the_srgb_transfer_function():
    # IEC 61966-2-1 OETF, on both sides of the linear segment's end.
    linear = torch.tensor([0.0, 0.002, 0.0031308, 0.18, 0.5, 1.0])
    expected = torch.tensor([0.0, 0.02584, 0.04045, 0.46136, 0.73536, 1.0])

    torch.testing.assert_close(
        marigold_postprocess(linear, "albedo"), expected, atol=1e-5, rtol=0
    )


def test_normals_postprocess_renormalizes_the_decoded_vector():
    # (0.9, 0.5, 0.5) decodes to (0.8, 0, 0): +x, but not unit length
    frames = _frames((0.9, 0.5, 0.5), (0.5, 0.5, 0.75), (0.25, 0.5, 0.5))
    expected = _frames((1.0, 0.5, 0.5), (0.5, 0.5, 1.0), (0.0, 0.5, 0.5))

    torch.testing.assert_close(marigold_postprocess(frames, "normals"), expected)


def test_depth_postprocess_normalizes_each_image_with_near_as_bright():
    near_far = _frames((0.2, 0.3, 0.4), (0.6, 0.7, 0.8), (0.4, 0.5, 0.6))
    # a second image with its own range, and one with no range at all
    frames = torch.cat([near_far, near_far * 0.5, torch.full_like(near_far, 0.3)])

    out = marigold_postprocess(frames, "depth")

    assert out.shape == frames.shape
    expected = _frames((1.0, 1.0, 1.0), (0.0, 0.0, 0.0), (0.5, 0.5, 0.5))
    torch.testing.assert_close(out[0:1], expected, atol=1e-6, rtol=0)
    torch.testing.assert_close(out[1:2], expected, atol=1e-6, rtol=0)
    assert torch.count_nonzero(out[2]) == 0


def test_none_postprocess_keeps_the_decoded_frames():
    frames = _frames((0.9, 0.5, 0.1))

    assert marigold_postprocess(frames, "none") is frames


def test_grayscale_uses_rec601_luma_weights():
    frames = _frames((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

    gray = format_map_pixels(frames, channels="grayscale", bit_depth=8)

    assert gray.shape == (1, 1, 1, 1, 3)
    torch.testing.assert_close(gray.flatten(), torch.tensor([0.299, 0.587, 0.114]))


def test_16_bit_pixels_are_rounded_to_the_nearest_level():
    # 0.5 * 65535 = 32767.5 rounds half to even, 0.25 * 65535 = 16383.75 rounds up
    frames = torch.tensor([0.0, 0.5, 0.25, 1.0, 1.5, -0.2]).reshape(1, 1, 1, 1, 6)

    pixels = format_map_pixels(frames, channels="rgb", bit_depth=16)

    assert pixels.dtype == torch.uint16
    assert pixels.flatten().tolist() == [0, 32768, 16384, 65535, 65535, 0]


def test_8_bit_pixels_stay_float_for_the_default_output_path():
    frames = _frames((0.9, 0.5, 0.1))

    assert format_map_pixels(frames, channels="rgb", bit_depth=8) is frames


def test_height_map_config_emits_16_bit_grayscale():
    config = QwenImageTatamiPipelineConfig(
        marigold_prediction="depth", output_channels="grayscale", output_bit_depth=16
    )
    frames = _frames((0.2, 0.3, 0.4), (0.6, 0.7, 0.8))

    pixels = config.post_decoding(frames, server_args=None)

    assert pixels.dtype == torch.uint16
    assert pixels.flatten().tolist() == [65535, 0]


def test_decoded_frames_leave_bf16_before_the_unit_range_shift():
    # bf16 keeps 8 mantissa bits: x / 2 + 0.5 near 1 would land on a 1/256 grid,
    # about 9 bits of a 16-bit map
    raw = torch.tensor([0.9, 0.9001], dtype=torch.bfloat16)

    frames = _config().prepare_decoded_frames(raw)

    assert frames.dtype == torch.float32


def test_prompt_embeds_come_from_the_conditioning_tensor(tmp_path):
    embeds = torch.randn(1, 5, 8, dtype=torch.bfloat16)
    path = str(tmp_path / "conditioning.safetensors")
    save_file({"conditioning": embeds}, path)
    batch = SimpleNamespace(prompt_embeds=[])

    with mock.patch.object(PrecomputedPromptEmbedsStage, "device", torch.device("cpu")):
        stage = PrecomputedPromptEmbedsStage(path, dtype=torch.bfloat16)
        stage.forward(batch, server_args=None)

    assert len(batch.prompt_embeds) == 1
    assert torch.equal(batch.prompt_embeds[0], embeds)


@pytest.mark.parametrize(
    "state",
    (
        {"prompt_embeds": torch.zeros(1, 5, 8)},
        {"conditioning": torch.zeros(5, 8)},
        {"conditioning": torch.zeros(2, 5, 8)},
    ),
)
def test_malformed_conditioning_file_is_rejected(tmp_path, state):
    path = str(tmp_path / "conditioning.safetensors")
    save_file(state, path)

    with pytest.raises(ValueError):
        load_precomputed_prompt_embeds(path)


def _config() -> QwenImageTatamiPipelineConfig:
    config = QwenImageTatamiPipelineConfig()
    config.vae_config.arch_config.vae_scale_factor = 8
    return config


def test_image_latent_becomes_the_start_sample_without_noise():
    config = _config()
    # [B, tokens, 64] for a 64x48 image: packed 2x2 patches of 16 latent channels
    image_latent = torch.randn(1, (64 // 16) * (48 // 16), 64)
    batch = SimpleNamespace(
        image_latent=image_latent,
        latents=None,
        prompt_embeds=[torch.zeros(1, 5, 8)],
        batch_size=1,
        num_frames=1,
        height=48,
        width=64,
        generator=torch.Generator("cpu").manual_seed(0),
    )
    stage = CleanImageLatentPreparationStage(
        scheduler=ImageToImageVelocityScheduler(), transformer=None
    )

    with mock.patch(
        f"{qwen_image_tatami.LatentPreparationStage.__module__}.get_local_torch_device",
        return_value=torch.device("cpu"),
    ):
        stage.forward(batch, SimpleNamespace(pipeline_config=config))

    assert torch.equal(batch.latents, image_latent)
    assert batch.image_latent is None


def test_dit_sees_the_image_once_with_no_reference_tokens():
    config = _config()
    batch = SimpleNamespace(
        height=48,
        width=64,
        prompt_embeds=[torch.zeros(1, 5, 8)],
        # an edit request would add one reference grid per entry here
        vae_image_sizes=[(64, 48)],
    )

    cond_kwargs = config.prepare_pos_cond_kwargs(
        batch, device="cpu", rotary_emb=None, dtype=torch.float32
    )

    assert cond_kwargs["img_shapes"] == [[(1, 3, 4)]]
    assert cond_kwargs["txt_seq_lens"] == [5]
    assert cond_kwargs["encoder_hidden_states_mask"] is None


@pytest.mark.parametrize(
    ("explicit_fields", "expected_size"),
    (
        # the edit pipelines rescale to about one megapixel; this one keeps the input size
        ((), (2000, 1488)),
        (("width", "height"), (1024, 768)),
    ),
)
def test_output_keeps_the_input_size_unless_requested(explicit_fields, expected_size):
    config = _config()
    batch = SimpleNamespace(
        condition_image=[Image.new("RGB", (2001, 1500))],
        width=1024,
        height=768,
        extra={"explicit_fields": list(explicit_fields)},
    )

    with mock.patch.object(
        qwen_image, "get_local_torch_device", return_value=torch.device("cpu")
    ):
        config.preprocess_vae_image(batch, vae_image_processor=None)

    assert batch.vae_image_sizes == [expected_size]
    assert tuple(batch.vae_image[0].shape[-2:]) == expected_size[::-1]
    assert config.prepare_calculated_size(batch.condition_image[0]) == (2000, 1488)


def test_defaults_run_one_conditional_step_at_sigma_half():
    params = QwenImageTatamiSamplingParams()

    assert params.num_inference_steps == 1
    assert not params.should_use_classifier_free_guidance()
    assert _config().prepare_sigmas(None, params.num_inference_steps) == [0.5]


def test_maps_are_served_lossless_by_default():
    assert QwenImageTatamiSamplingParams.default_image_output_format() == "png"


def test_pipeline_name_selects_a_config_that_refines_the_edit_config():
    # --pipeline-class-name only swaps in a config that subclasses the one the
    # model path resolves to (Qwen-Image-Edit-2509 -> QwenImageEditPlusPipelineConfig).
    config_cls, sampling_params_cls = get_pipeline_config_classes(
        "QwenImageTatamiPipeline"
    )

    assert config_cls is QwenImageTatamiPipelineConfig
    assert issubclass(config_cls, QwenImageEditPlusPipelineConfig)
    assert sampling_params_cls is QwenImageTatamiSamplingParams


@pytest.mark.parametrize(
    "field",
    (
        {"marigold_prediction": "roughness"},
        {"output_channels": "rgba"},
        {"output_bit_depth": 32},
    ),
)
def test_unsupported_output_settings_are_rejected(field):
    with pytest.raises(ValueError, match=next(iter(field))):
        QwenImageTatamiPipelineConfig(**field)


def test_16_bit_output_must_be_grayscale():
    with pytest.raises(ValueError, match="grayscale"):
        QwenImageTatamiPipelineConfig(output_channels="rgb", output_bit_depth=16)


@pytest.mark.parametrize(
    "bit_depth, output_file_name, rejected",
    (
        (16, "map.jpg", True),
        (16, "map.webp", True),
        (16, "map.png", False),
        (8, "map.jpg", False),
    ),
)
def test_16_bit_request_for_a_non_png_format_is_rejected_before_generating(
    bit_depth, output_file_name, rejected
):
    config = QwenImageTatamiPipelineConfig(
        output_channels="grayscale", output_bit_depth=bit_depth
    )
    params = QwenImageTatamiSamplingParams(
        image_path=["texture.png"], output_file_name=output_file_name
    )

    if rejected:
        with pytest.raises(ValueError, match='output_format="png"'):
            params._validate_with_pipeline_config(config)
    else:
        params._validate_with_pipeline_config(config)
