# SPDX-License-Identifier: Apache-2.0
import json
from types import SimpleNamespace

import numpy as np
import PIL.Image
import pytest
import torch

from sglang.multimodal_gen.configs.models.encoders import BaseEncoderOutput
from sglang.multimodal_gen.configs.pipeline_configs.hunyuan import (
    HunyuanConfig,
    HunyuanVideo15I2VPipelineConfig,
    HunyuanVideo15PipelineConfig,
    hunyuanvideo15_bucket_size,
    hunyuanvideo15_glyph_prompt,
    hunyuanvideo15_postprocess_glyph,
    hunyuanvideo15_postprocess_text,
)
from sglang.multimodal_gen.configs.sample.hunyuan import (
    HunyuanVideo15DistilledSamplingParams,
    HunyuanVideo15StepDistilledSamplingParams,
    HunyuanVideo15720pSamplingParams,
)
from sglang.multimodal_gen.registry import _get_config_info
from sglang.multimodal_gen.runtime.models.dits.hunyuanvideo import (
    MMDoubleStreamBlock,
    plan_joint_shard,
)
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from sglang.multimodal_gen.runtime.models.vaes.hunyuanvae import (
    _dcae_pack,
    _dcae_unpack,
)

REPO = "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-"


# Expected sizes come from diffusers' HunyuanVideo15ImageProcessor.
@pytest.mark.parametrize(
    "target,size,expected",
    [
        (640, (9, 16), (480, 848)),
        (640, (16, 9), (848, 480)),
        (640, (1, 1), (640, 640)),
        (640, (1024, 768), (720, 544)),
        (640, (500, 2000), (320, 1280)),
        (960, (9, 16), (720, 1280)),
        (960, (16, 9), (1264, 720)),
        (960, (480, 848), (720, 1264)),
        (960, (3, 4), (832, 1104)),
        (960, (2000, 500), (1920, 480)),
    ],
)
def test_bucket_size_matches_reference(target, size, expected):
    assert hunyuanvideo15_bucket_size(*size, target) == expected


def test_glyph_prompt_extracts_quoted_text():
    assert hunyuanvideo15_glyph_prompt("A cat on the grass") == ""
    assert (
        hunyuanvideo15_glyph_prompt('A sign reading "OPEN" and “24h”')
        == 'Text "OPEN". Text "24h". '
    )
    assert hunyuanvideo15_glyph_prompt('"hi" then "hi" again') == 'Text "hi". '


def test_text_conditioning_drops_the_system_turn():
    hidden_states = tuple(torch.randn(1, 1108, 8) for _ in range(29))
    mask = torch.zeros(1, 1108, dtype=torch.long)
    mask[:, :121] = 1
    out = hunyuanvideo15_postprocess_text(
        BaseEncoderOutput(hidden_states=hidden_states), {"attention_mask": mask}
    )
    assert torch.equal(out.prompt_embeds, hidden_states[-3][:, 108:])
    assert out.prompt_seq_lens == [13]


def test_empty_glyph_prompt_contributes_no_tokens():
    states = torch.randn(2, 256, 4)
    mask = torch.zeros(2, 256, dtype=torch.long)
    mask[0, :1] = 1  # end-of-sequence token of an empty glyph prompt
    mask[1, :23] = 1
    out = hunyuanvideo15_postprocess_glyph(
        BaseEncoderOutput(last_hidden_state=states), {"attention_mask": mask}
    )
    assert out.prompt_seq_lens == [0, 23]


@pytest.mark.parametrize("num_img,num_txt", [(14310, 13), (49290, 6), (111600, 760)])
@pytest.mark.parametrize("sp_size", [1, 2, 3, 4, 8])
def test_joint_shard_keeps_rows_contiguous_with_a_tail_pad(num_img, num_txt, sp_size):
    rows = []
    for rank in range(sp_size):
        shard, img, txt = plan_joint_shard(num_img, num_txt, sp_size, rank)
        local = list(range(img.start, img.stop))
        local += [num_img + i for i in range(txt.start, txt.stop)]
        assert len(local) + shard.local_pad == shard.local_len
        rows += local + [-1] * shard.local_pad
    total = num_img + num_txt
    assert rows[:total] == list(range(total))
    assert set(rows[total:]) <= {-1}


def test_joint_shard_rejects_padding_past_the_last_rank():
    with pytest.raises(ValueError):
        plan_joint_shard(7, 3, 8, 0)


def test_empty_stream_takes_the_projection_dtype():
    # an SP rank without text rows must build the same q/k/v dtype as its peers
    block = SimpleNamespace(local_num_attention_heads=2, num_attention_heads=2)
    txt = torch.zeros(1, 0, 8)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        q, k, v = MMDoubleStreamBlock._stream_qkv(block, txt, *([None] * 6))
    assert q.shape == (1, 0, 2, 4)
    assert {t.dtype for t in (q, k, v)} == {torch.bfloat16}
    q, _, _ = MMDoubleStreamBlock._stream_qkv(block, txt, *([None] * 6))
    assert q.dtype == torch.float32


@pytest.mark.parametrize("r1", [1, 2])
def test_dcae_pack_and_unpack_are_inverse(r1):
    x = torch.randn(1, 3, 2 * r1, 4, 6)
    packed = _dcae_pack(x, r1)
    assert packed.shape == (1, 3 * 4 * r1, 2, 2, 3)
    assert torch.equal(_dcae_unpack(packed, r1), x)


def test_image_condition_holds_the_first_frame_and_its_mask():
    config = HunyuanVideo15I2VPipelineConfig()
    latent = torch.randn(1, 32, 1, 4, 6)
    batch = type("Batch", (), {"num_frames": 33})()
    condition = config.postprocess_image_latent(latent, batch)
    assert condition.shape == (1, 33, 9, 4, 6)
    assert torch.equal(condition[:, :32, :1], latent)
    assert not condition[:, :32, 1:].any()
    assert condition[:, 32, 0].eq(1).all() and not condition[:, 32, 1:].any()


def test_text_to_video_skips_the_vae_encoder():
    assert not HunyuanVideo15PipelineConfig().vae_config.load_encoder
    assert HunyuanVideo15I2VPipelineConfig().vae_config.load_encoder


def test_registered_variants_resolve_to_their_configs():
    _get_config_info.cache_clear()
    info = _get_config_info(REPO + "720p_i2v")
    assert info.pipeline_config_cls is HunyuanVideo15I2VPipelineConfig
    assert info.sampling_param_cls is HunyuanVideo15720pSamplingParams
    _get_config_info.cache_clear()
    info = _get_config_info(REPO + "480p_i2v_step_distilled")
    assert info.sampling_param_cls is HunyuanVideo15StepDistilledSamplingParams
    _get_config_info.cache_clear()
    assert _get_config_info(REPO + "480p_t2v").pipeline_config_cls is (
        HunyuanVideo15PipelineConfig
    )
    _get_config_info.cache_clear()
    assert _get_config_info(
        "hunyuanvideo-community/HunyuanVideo"
    ).pipeline_config_cls is (HunyuanConfig)


@pytest.mark.parametrize(
    "class_name,config_cls",
    [
        ("HunyuanVideo15Pipeline", HunyuanVideo15PipelineConfig),
        ("HunyuanVideo15ImageToVideoPipeline", HunyuanVideo15I2VPipelineConfig),
    ],
)
def test_local_checkpoint_resolves_by_pipeline_class(tmp_path, class_name, config_cls):
    (tmp_path / "model_index.json").write_text(
        json.dumps({"_class_name": class_name, "_diffusers_version": "0.36.0"})
    )
    for component in ("transformer", "vae"):
        (tmp_path / component).mkdir()
    _get_config_info.cache_clear()
    assert _get_config_info(str(tmp_path)).pipeline_config_cls is config_cls
    _get_config_info.cache_clear()


def test_timesteps_follow_the_reference_grid():
    # the reference shifts linspace(1, 0, n + 1)[:-1] once (shift 5 for 480p)
    sigmas = HunyuanVideo15PipelineConfig().prepare_sigmas(None, 50)
    scheduler = FlowMatchEulerDiscreteScheduler(shift=5.0)
    scheduler.set_timesteps(sigmas=sigmas, device="cpu")
    grid = np.linspace(1.0, 0.0, 51)[:-1]
    expected = 1000 * 5 * grid / (1 + 4 * grid)
    np.testing.assert_allclose(scheduler.timesteps.numpy(), expected, rtol=1e-5)


def test_prompts_are_not_batched_together():
    assert not HunyuanVideo15PipelineConfig().supports_dynamic_batching()
    assert not HunyuanVideo15I2VPipelineConfig().supports_dynamic_batching()


def test_condition_image_crops_at_the_rounded_center():
    columns = np.tile(np.arange(851, dtype=np.uint8), (480, 1))
    image = PIL.Image.fromarray(np.stack([columns] * 3, axis=-1))
    cropped = HunyuanVideo15I2VPipelineConfig().resize_condition_image(image, 480, 848)
    # the reference crops the float box (1.5, 0, 849.5, 480), which PIL rounds to 2
    assert np.array_equal(np.asarray(cropped), np.asarray(image.crop((2, 0, 850, 480))))


@pytest.mark.parametrize(
    "dirname,class_name,target_size,meanflow,guidance,config_cls,sampling_cls",
    [
        (
            "HunyuanVideo-1.5-480p_t2v_distilled",
            "HunyuanVideo15Pipeline",
            640,
            False,
            1.0,
            HunyuanVideo15PipelineConfig,
            HunyuanVideo15DistilledSamplingParams,
        ),
        (
            "hunyuanvideo15_720p_i2v",
            "HunyuanVideo15ImageToVideoPipeline",
            960,
            False,
            6.0,
            HunyuanVideo15I2VPipelineConfig,
            HunyuanVideo15720pSamplingParams,
        ),
        (
            "HunyuanVideo-1.5-i2v-step",
            "HunyuanVideo15ImageToVideoPipeline",
            640,
            True,
            1.0,
            HunyuanVideo15I2VPipelineConfig,
            HunyuanVideo15StepDistilledSamplingParams,
        ),
    ],
)
def test_local_copy_resolves_to_its_variant_despite_the_v1_short_name(
    tmp_path,
    dirname,
    class_name,
    target_size,
    meanflow,
    guidance,
    config_cls,
    sampling_cls,
):
    root = tmp_path / dirname
    for component in ("transformer", "vae", "guider"):
        (root / component).mkdir(parents=True)
    (root / "model_index.json").write_text(
        json.dumps({"_class_name": class_name, "_diffusers_version": "0.36.0"})
    )
    (root / "transformer" / "config.json").write_text(
        json.dumps({"target_size": target_size, "use_meanflow": meanflow})
    )
    (root / "guider" / "guider_config.json").write_text(
        json.dumps({"guidance_scale": guidance})
    )
    _get_config_info.cache_clear()
    info = _get_config_info(str(root))
    _get_config_info.cache_clear()
    assert info.pipeline_config_cls is config_cls
    assert info.sampling_param_cls is sampling_cls
