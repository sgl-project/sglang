# SPDX-License-Identifier: Apache-2.0
"""Kandinsky S2V routing, checkpoint contract and pure helpers; no GPU, no weights."""

import argparse
import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import transformers

from sglang.multimodal_gen import registry
from sglang.multimodal_gen.configs.models.dits.kandinsky_s2v import KandinskyS2VConfig
from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.pipeline_configs.kandinsky_s2v import (
    KandinskyS2VPipelineConfig,
)
from sglang.multimodal_gen.configs.sample.kandinsky_s2v import (
    KandinskyS2VDistilledSamplingParams,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.protocol import (
    VideoGenerationsRequest,
)
from sglang.multimodal_gen.runtime.models.dits.kandinsky_s2v import (
    KandinskyS2VTransformer3DModel,
    _FrameAlignedPlan,
    audio_group_index,
    audio_group_lengths,
)
from sglang.multimodal_gen.runtime.models.schedulers.kandinsky6_piflow import (
    PiflowScheduler,
)
from sglang.multimodal_gen.runtime.pipelines.kandinsky_s2v_pipeline import (
    KandinskyS2VCLIPTextModel,
    KandinskyS2VDistilledPipeline,
    KandinskyS2VOmniThinker,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.kandinsky_s2v.helpers import (
    audio_rope_pos,
    init_memory,
    memory_rope_pos,
    plan_num_chunks,
    roll_memory,
    split_audio_embeds,
    trim_speech_to_frames,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs

pytestmark = pytest.mark.usefixtures("single_process_model_parallel")

LITE = dict(
    out_visual_dim=80,
    time_dim=512,
    model_dim=1792,
    ff_dim=7168,
    num_text_blocks=2,
    num_audio_blocks=2,
    num_visual_blocks=32,
    axes_dims=(16, 24, 24),
    audio_inject_layers=(0, 3, 6, 9, 12, 15, 18, 21, 23, 25, 27, 29, 31),
)
PRO = dict(
    out_visual_dim=80,
    time_dim=1024,
    model_dim=4096,
    ff_dim=16384,
    num_text_blocks=4,
    num_audio_blocks=4,
    num_visual_blocks=60,
    axes_dims=(32, 48, 48),
    audio_inject_layers=(
        0,
        4,
        8,
        12,
        16,
        20,
        24,
        28,
        32,
        35,
        38,
        41,
        44,
        47,
        50,
        53,
        56,
        59,
    ),
)
DISTILLED = (
    KandinskyS2VDistilledPipeline,
    KandinskyS2VPipelineConfig,
    KandinskyS2VDistilledSamplingParams,
)


def _meta_model(arch: dict) -> KandinskyS2VTransformer3DModel:
    config = KandinskyS2VConfig()
    config.update_model_arch(arch)
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            return KandinskyS2VTransformer3DModel(config, {})
    finally:
        torch.set_default_dtype(old)


@pytest.mark.parametrize("arch,fp32,total", [(LITE, 276, 1013), (PRO, 484, 1805)])
def test_checkpoint_dtype_contract(arch, fp32, total):
    # The released checkpoints store the time embedding and every normalisation
    # in fp32 (206 of 1013 tensors on Lite, 354 of 1805 on Pro). The AdaLN
    # modulation is stored in bf16 but held in fp32, as Diffusers'
    # `_keep_in_fp32_modules` does. The loader casts each tensor to the dtype
    # of the parameter it fills, so the model decides what runs in fp32.
    params = dict(_meta_model(arch).named_parameters())
    assert len(params) == total
    assert sum(p.dtype == torch.float32 for p in params.values()) == fp32
    assert (
        params["visual_transformer_blocks.0.visual_modulation.out_layer.weight"].dtype
        == torch.float32
    )
    assert params["time_embeddings.in_layer.weight"].dtype == torch.float32
    assert params["text_embeddings.in_layer.weight"].dtype == torch.bfloat16
    assert params["text_embeddings.norm.weight"].dtype == torch.float32
    assert (
        params["visual_transformer_blocks.0.cross_attention_v2a.key_norm.weight"].dtype
        == torch.float32
    )


@pytest.fixture
def clear_registry_cache():
    registry.get_model_info.cache_clear()
    registry._get_config_info.cache_clear()
    yield
    registry.get_model_info.cache_clear()
    registry._get_config_info.cache_clear()


@pytest.mark.parametrize(
    "model_path",
    [
        "kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers",
        "kandinskylab/Kandinsky-S2V-1.0-Pro-distill-Diffusers",
        "/hub/models--kandinskylab--Kandinsky-S2V-1.0-Lite-distill-Diffusers/snapshots/ed1a",
    ],
)
def test_model_routing(monkeypatch, clear_registry_cache, model_path):
    monkeypatch.setattr(
        registry,
        "maybe_download_model_index",
        lambda _path, revision=None: {
            "_class_name": KandinskyS2VDistilledPipeline.pipeline_name
        },
    )
    info = registry.get_model_info(model_path, backend="sglang")
    assert (
        info.pipeline_cls,
        info.pipeline_config_cls,
        info.sampling_param_cls,
    ) == DISTILLED


@pytest.mark.parametrize(
    "name",
    [
        "kandinskylab/Kandinsky-S2V-1.0-Pro-distill-Diffusers",
        "kandinskys2vdistilledmodularpipeline",
    ],
)
def test_detector_claims_alone(name):
    claimed = [
        registry._CONFIG_REGISTRY[model_id]
        for model_id, detector in registry._MODEL_NAME_DETECTORS
        if detector(name.lower())
    ]
    assert len(claimed) == 1
    assert claimed[0].pipeline_config_cls is KandinskyS2VPipelineConfig


def test_local_modular_bundle_routing(clear_registry_cache, tmp_path):
    bundle = tmp_path / "Kandinsky-S2V-1.0-Lite-distill-Diffusers"
    for component in ("transformer", "vae", "scheduler"):
        (bundle / component).mkdir(parents=True)
    spec = lambda lib, cls, sub: [lib, cls, {"subfolder": sub}]  # noqa: E731
    (bundle / "modular_model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "KandinskyS2VDistilledModularPipeline",
                "_diffusers_version": "0.40.0",
                "_blocks_class_name": "KandinskyS2VDistilledAutoBlocks",
                "transformer": spec(
                    "diffusers", "KandinskyS2VTransformer3DModel", "transformer"
                ),
                "vae": spec("diffusers", "AutoencoderKLHunyuanVideo", "vae"),
                "scheduler": spec("diffusers", "PiflowScheduler", "scheduler"),
            }
        )
    )
    info = registry.get_model_info(str(bundle), backend="sglang")
    assert info.pipeline_cls is KandinskyS2VDistilledPipeline


def test_pipeline_config_passes_base_contract():
    # two text encoders (Omni Thinker, CLIP-L): every per-encoder tuple must match
    KandinskyS2VPipelineConfig().check_pipeline_config()


@pytest.mark.parametrize(
    "argv,tile",
    [
        ([], 1 << 16),
        (["--vae-tiling", "false"], 1 << 16),
        (["--vae-tiling", "true"], 256),
        (["--vae-tiling", "true", "--vae-config.tile-sample-min-height", "384"], 384),
    ],
)
def test_vae_tiling_flag_sets_the_spatial_tile(monkeypatch, argv, tile):
    # The flag lands after __post_init__; validate_server_args runs before the VAE is built.
    monkeypatch.setattr(
        registry,
        "get_model_info",
        lambda *args, **kwargs: SimpleNamespace(
            pipeline_config_cls=KandinskyS2VPipelineConfig
        ),
    )
    parser = PipelineConfig.add_cli_args(argparse.ArgumentParser())
    args, unknown = parser.parse_known_args(argv)
    kwargs = ServerArgs.get_provided_args(args, unknown, argv=argv)
    kwargs["model_path"] = "kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers"
    config = PipelineConfig.from_kwargs(kwargs)
    config.validate_server_args(None)
    assert config.vae_config.tile_sample_min_height == tile
    assert config.vae_config.tile_sample_min_width == (256 if tile == 384 else tile)


@pytest.mark.parametrize(
    "model_cls,config_cls",
    [
        (KandinskyS2VOmniThinker, transformers.Qwen2_5OmniThinkerConfig),
        (KandinskyS2VCLIPTextModel, transformers.CLIPTextConfig),
    ],
)
def test_encoders_expose_their_blocks_to_layerwise_offload(model_cls, config_cls):
    # the transformers module paths; a rename upstream must fail here, not silently
    with torch.device("meta"):
        model = model_cls._from_config(config_cls())
    modules = dict(model.named_modules())
    for name in model.layer_names:
        assert isinstance(modules.get(name), torch.nn.ModuleList), name
        assert len(modules[name]) > 0, name


def test_spatial_shard_decode_is_rejected():
    config = KandinskyS2VPipelineConfig()
    config.vae_config.use_parallel_decode = True
    with pytest.raises(ValueError, match="spatial-shard"):
        config.validate_server_args(None)


def test_distilled_rejects_guidance():
    params = KandinskyS2VDistilledSamplingParams(
        image_path="reference.png", audio_path="speech.wav", guidance_scale=3.0
    )
    with pytest.raises(ValueError, match="guidance_scale"):
        params._validate_with_pipeline_config(KandinskyS2VPipelineConfig())


def test_speech_track_is_required():
    # the S2V task type makes the base contract demand the speech track
    params = KandinskyS2VDistilledSamplingParams(image_path="reference.png")
    with pytest.raises(ValueError, match="audio_path"):
        params._validate_with_pipeline_config(KandinskyS2VPipelineConfig())


@pytest.mark.parametrize("height, width", [(2064, 512), (512, 528)])
def test_size_outside_the_buckets_is_rejected(height, width):
    # past the RoPE tables a size would index out of range on the device
    with pytest.raises(ValueError, match="height x width"):
        KandinskyS2VDistilledSamplingParams(
            image_path="reference.png",
            audio_path="speech.wav",
            height=height,
            width=width,
        )


@pytest.mark.parametrize("num_latent_frames", [29, 129])
def test_chunk_length_is_bounded(num_latent_frames):
    # below the FramePack memory window, or past the temporal RoPE table
    params = KandinskyS2VDistilledSamplingParams(
        image_path="reference.png",
        audio_path="speech.wav",
        num_latent_frames=num_latent_frames,
    )
    with pytest.raises(ValueError, match="num_latent_frames"):
        params._validate_with_pipeline_config(KandinskyS2VPipelineConfig())


@pytest.mark.parametrize("chunks", [0, -1, 1.5, True, "2"])
def test_chunk_count_requires_positive_integer(chunks):
    with pytest.raises(ValueError, match="num_chunks"):
        KandinskyS2VDistilledSamplingParams(num_chunks=chunks)


def test_distilled_ignores_true_cfg_scale():
    params = KandinskyS2VDistilledSamplingParams(
        true_cfg_scale=3.0, negative_prompt="watermark"
    )
    assert not params.should_use_classifier_free_guidance()


def test_video_api_expands_independent_outputs():
    params = KandinskyS2VDistilledSamplingParams(seed=42, num_outputs_per_prompt=2)
    req = Req(sampling_params=params)
    outputs = params.expand_video_request_outputs_for_queue(req)
    assert [out.seed for out in outputs] == [42, 43]
    assert all(out.num_outputs_per_prompt == 1 for out in outputs)


def test_video_api_metadata_follows_rendered_frames(monkeypatch):
    from contextlib import nullcontext

    import av

    params = KandinskyS2VDistilledSamplingParams()
    assert params.project_video_queued_job_fields(None) == {"size": "", "seconds": ""}
    video = SimpleNamespace(width=768, height=512, frames=250, average_rate=25)
    container = SimpleNamespace(
        streams=SimpleNamespace(video=[video], audio=[object()])
    )
    monkeypatch.setattr(av, "open", lambda _: nullcontext(container))
    assert params.validate_video_final_outputs(["out.mp4"], None) == {
        "size": "768x512",
        "seconds": "10",
    }


def test_video_api_request_keeps_the_model_clock():
    # /v1/videos fills in its generic 24 fps and fps * seconds frames; the
    # speech features fix this model at 25 fps and the speech sets the length.
    request = VideoGenerationsRequest(prompt="", audio_path="speech.wav", num_chunks=2)
    kwargs = KandinskyS2VDistilledSamplingParams.lower_video_request_kwargs(
        request, {"fps": 24, "num_frames": 96}
    )
    assert kwargs == {"fps": 25, "audio_path": "speech.wav", "num_chunks": 2}
    with pytest.raises(ValueError, match="25 fps"):
        KandinskyS2VDistilledSamplingParams(
            image_path="reference.png", fps=24
        )._validate()


def test_default_quality_is_exact():
    # "lossless" would mount the VAE's fused GroupNorm+SiLU, whose rounding
    # shift grows through the FramePack memory; the default matches Diffusers.
    assert KandinskyS2VDistilledSamplingParams().quality == "exact"


def test_audio_groups_cover_frames():
    # first latent frame takes one token, the rest split the remainder
    assert audio_group_lengths(125, 32) == [1] + [4] * 31
    lengths = audio_group_lengths(61, 16)
    assert sum(lengths) == 61 and lengths[0] == 1 and min(lengths) >= 1
    pos = audio_rope_pos(61, 16, torch.device("cpu"))
    assert pos.tolist() == sum(([i] * n for i, n in enumerate(lengths)), [])
    with pytest.raises(ValueError):
        audio_group_lengths(10, 16)


def test_chunk_plan_and_speech_split():
    # 12 s at 25 fps, 125 frames per chunk
    assert plan_num_chunks(12.0, 32, 25) == 3
    assert plan_num_chunks(0.1, 32, 25) == 1
    chunks = split_audio_embeds(torch.arange(377 * 2.0).view(377, 2), 3)
    assert [c.shape[0] for c in chunks] == [125, 125, 125]


def test_speech_is_trimmed_to_the_rendered_frames():
    # 12 s at 24 kHz; one 125-frame chunk at 25 fps covers 5 s of it
    speech = torch.zeros(1, 1, 12 * 24000)
    trimmed = trim_speech_to_frames(speech, num_frames=125, fps=25, sample_rate=24000)
    assert trimmed.shape == (1, 1, 5 * 24000)
    # frames past the track are already trimmed off, so the track is never padded
    whole = trim_speech_to_frames(speech, num_frames=400, fps=25, sample_rate=24000)
    assert whole.shape == speech.shape


def test_memory_roll_and_positions():
    config = KandinskyS2VConfig().arch_config
    memory = init_memory(config, 64, 96, torch.float32, torch.device("cpu"))
    assert [m.shape for m in memory] == [
        (2, 64, 96, 16),
        (4, 64, 96, 16),
        (24, 64, 96, 16),
    ]
    latents = torch.randn(32, 64, 96, 16)
    rolled = roll_memory(config, latents)
    assert torch.equal(rolled[0], latents[-2:])
    assert torch.equal(rolled[1], latents[-6:-2])
    assert torch.equal(rolled[2], latents[-30:-6])
    pos = memory_rope_pos(config, rolled, torch.device("cpu"))
    assert pos[0][0].tolist() == [-2, -1]
    assert pos[2][0].tolist() == list(range(-30, -6, 4))


def _frame_aligned_reference(query, key, value, index, mask):
    q = query.reshape(index.shape[0], -1, *query.shape[1:]).transpose(1, 2)
    k, v = key[index].transpose(1, 2), value[index].transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
    return out.transpose(1, 2).flatten(0, 1)


@pytest.mark.parametrize("sp_size", [1, 2, 3, 4, 8])
def test_frame_aligned_plan_matches_full_attention_on_every_shard(sp_size):
    # A rank's slice of the packed [clean | noisy] sequence may start and end
    # mid-frame; its rows must get exactly the attention the full sequence gets.
    torch.manual_seed(0)
    duration, tokens_per_frame, num_clean, heads, dim = 6, 10, 23, 2, 8
    num_audio = 1 + 5 * 3
    index, mask = audio_group_index(num_audio, duration, torch.device("cpu"))
    noisy = duration * tokens_per_frame
    query = torch.randn(noisy, heads, dim)
    key, value = torch.randn(num_audio, heads, dim), torch.randn(num_audio, heads, dim)
    full = _frame_aligned_reference(query, key, value, index, mask)

    total = num_clean + noisy
    local_len = -(-total // sp_size)
    for rank in range(sp_size):
        start, end = rank * local_len, min((rank + 1) * local_len, total)
        plan = _FrameAlignedPlan(
            local_start=start,
            local_end=end,
            num_clean_tokens=num_clean,
            duration=duration,
            tokens_per_frame=tokens_per_frame,
            kv_index=index,
            kv_mask=mask,
        )
        lo, hi = max(start, num_clean) - num_clean, max(end, num_clean) - num_clean
        assert plan.num_rows == hi - lo
        if plan.num_rows == 0:
            continue
        grid = plan.to_grid(query[lo:hi])
        out = F.scaled_dot_product_attention(
            grid.transpose(1, 2),
            key[plan.kv_index].transpose(1, 2),
            value[plan.kv_index].transpose(1, 2),
            attn_mask=plan.kv_mask[:, None, None, :],
        ).transpose(1, 2)
        torch.testing.assert_close(plan.from_grid(out), full[lo:hi], rtol=0, atol=0)


def test_piflow_schedule_walks_segments():
    # Diffusers walks the raw grid one segment at a time and ends the final
    # segment at eps; `1 - i * segment` differs in the last bits.
    scheduler = PiflowScheduler(shift=10.0, n_grid=5)
    scheduler.set_timesteps(16)
    segment = 1.0 / (16 - 0.5)
    raw = torch.ones((), dtype=torch.float32)
    expected = []
    for step_segment in [segment] * 15 + [segment * 0.5]:
        expected.append(raw)
        raw = (raw - step_segment).clamp(min=1e-6)
    assert torch.equal(scheduler._piflow_raw_timesteps, torch.stack(expected))
    assert scheduler._piflow_segments[-1] == segment * 0.5


def test_vae_fused_group_norm_follows_the_gate(monkeypatch):
    # The fused GroupNorm+SiLU is bit-close, not bit-exact. The decoder's is
    # gated for every HunyuanVideo-VAE model; the encoder's always runs (as other
    # models use it) until the S2V pipeline gates it, so that only a "lossless"
    # request turns it on and "exact" matches Diffusers.
    from sglang.multimodal_gen.runtime.models.vaes import hunyuanvae
    from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
        use_vae_fast_path,
    )

    calls = []

    def fused(x, norm, act):
        calls.append(1)
        return act(norm(x))

    monkeypatch.setattr(hunyuanvae, "apply_group_norm_silu", fused)
    config = KandinskyS2VPipelineConfig().vae_config
    with torch.device("meta"):
        vae = hunyuanvae.AutoencoderKLHunyuanVideo(config)
    block = vae.encoder.down_blocks[0].resnets[0]
    x = torch.zeros(1, block.norm1.num_channels, 1, 2, 2, device="meta")

    def fused_calls():
        calls.clear()
        block(x)
        return len(calls)

    assert fused_calls() == 2
    vae.gate_encoder_group_norm_fast_path()
    assert fused_calls() == 0
    with use_vae_fast_path(vae, True):
        assert fused_calls() == 2
    assert fused_calls() == 0
    assert (
        vae.encoder.decode_fast_path_gate
        is block.decode_fast_path_gate
        is vae.decoder.decode_fast_path_gate
    )
