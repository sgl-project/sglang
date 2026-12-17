# SPDX-License-Identifier: Apache-2.0
"""Single-step image-to-map pipeline for the Comfy Tatami Qwen-Image-Edit LoRAs.

The reference is ComfyUI's image_tatami_i2mat workflow: the encoded input image
is the sample, one Euler step in ``img_to_img_velocity`` sampling, a precomputed
prompt embedding, and the Marigold V2 albedo post-process.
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
    marigold_albedo_to_srgb,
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


def _run_schedule(sigmas: list[float], sample: torch.Tensor, velocity: torch.Tensor):
    scheduler = ImageToImageVelocityScheduler()
    scheduler.set_timesteps(sigmas=sigmas)
    scheduler.set_begin_index(0)
    for timestep in scheduler.timesteps:
        sample = scheduler.step(velocity, timestep, sample)[0]
    return scheduler, sample


def test_single_step_subtracts_the_whole_velocity():
    # ComfyUI: denoised = x - v and x_next = x + (x - denoised) / s * (0 - s) = x - v,
    # where a flow-matching Euler step from sigma 0.5 would give x - 0.5 v.
    sample, velocity = torch.randn(1, 6, 4), torch.randn(1, 6, 4)

    scheduler, out = _run_schedule([0.5], sample, velocity)

    assert scheduler.timesteps.tolist() == [500.0]
    torch.testing.assert_close(out, sample - velocity)


def test_multi_step_matches_the_comfyui_euler_loop():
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


def test_albedo_postprocess_is_the_srgb_transfer_function():
    # IEC 61966-2-1 OETF, on both sides of the linear segment's end.
    linear = torch.tensor([0.0, 0.002, 0.0031308, 0.18, 0.5, 1.0])
    expected = torch.tensor([0.0, 0.02584, 0.04045, 0.46136, 0.73536, 1.0])

    torch.testing.assert_close(
        marigold_albedo_to_srgb(linear), expected, atol=1e-5, rtol=0
    )


def test_prompt_embeds_come_from_the_comfyui_conditioning_tensor(tmp_path):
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


def test_unsupported_marigold_prediction_is_rejected():
    with pytest.raises(ValueError, match="marigold_prediction"):
        QwenImageTatamiPipelineConfig(marigold_prediction="depth")
