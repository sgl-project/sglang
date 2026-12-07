# SPDX-License-Identifier: Apache-2.0
import json
from types import SimpleNamespace

import pytest
import torch

from sglang.multimodal_gen.configs.pipeline_configs.vidu_s3 import ViduS3PipelineConfig
from sglang.multimodal_gen.configs.pipeline_configs.wan import Wan_Animate_2_14B_Config
from sglang.multimodal_gen.configs.sample.vidu_s3 import ViduS3SamplingParams
from sglang.multimodal_gen.configs.task_type import ModelTaskType
from sglang.multimodal_gen.registry import (
    get_model_info,
    is_registered_diffusion_model_path,
)
from sglang.multimodal_gen.runtime.managers.request_cancel_error import (
    RequestCancelledError,
)
from sglang.multimodal_gen.runtime.models.dits.vidu_s3.dense_backbone import (
    ViduS3DenseBackbone,
)
from sglang.multimodal_gen.runtime.models.dits.vidu_s3.layers import renoise_avatar_head
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3 import (
    denoising,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3.timeline import (
    parse_avatar_reference_timeline,
)


def test_swiglu_preserves_layout_and_output_precision(monkeypatch):
    from sglang.multimodal_gen.runtime.models.dits.vidu_s3 import layers

    gate = layers.BitExactFusionGate("test Vidu S3 SwiGLU", per_signature=True)
    monkeypatch.setattr(layers, "_SWIGLU", gate)
    use_cuda = torch.version.cuda is not None and torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    for width, offset, dtype in (
        (8, 0, torch.bfloat16),
        (16, 1, torch.bfloat16),
        (16, 0, torch.float32),
        (16, 0, torch.bfloat16),
    ):
        storage = torch.linspace(-4, 4, 4 * width + offset, device=device)
        packed = storage.to(torch.bfloat16)[offset:].reshape(2, 2 * width)
        lhs, rhs = packed.chunk(2, dim=-1)
        expected = (torch.nn.functional.silu(lhs.float()) * rhs.float()).to(dtype)
        actual = layers._swiglu(packed, dtype)
        assert actual.dtype == dtype
        assert torch.equal(actual, expected)
        assert not gate.disabled
        assert gate.verified == (
            use_cuda and width == 16 and offset == 0 and dtype == torch.bfloat16
        )


def test_refiner_qk_keeps_fp32_through_normalization(monkeypatch):
    from sglang.multimodal_gen.runtime.models.dits.vidu_s3 import refiner

    gate = refiner.BitExactFusionGate("test Vidu S3 Q/K", per_signature=True)
    monkeypatch.setattr(refiner, "_REFINER_QK_NORM", gate)
    cuda = torch.version.cuda is not None and torch.cuda.is_available()
    device = "cuda" if cuda else "cpu"
    packed = torch.randn(27, 8, 3, 128, device=device, dtype=torch.bfloat16)
    x = packed[:, :, 1].transpose(0, 1)[None]
    norm = refiner.RMSNorm(128).to(device)
    with torch.no_grad():
        norm.weight.normal_()
        expected = norm(x.float())
        actual = norm(x, out_dtype=torch.float32)
        assert actual.stride() == expected.stride()
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
        assert gate.verified == cuda and not gate.disabled
        assert torch.equal(norm(x), expected.to(x.dtype))

    x.requires_grad_()
    actual = norm(x, out_dtype=torch.float32)
    expected = norm(x.float())
    grads = torch.autograd.grad(actual.sum(), (x, norm.weight))
    eager_grads = torch.autograd.grad(expected.sum(), (x, norm.weight))
    for grad, eager_grad in zip(grads, eager_grads, strict=True):
        assert torch.equal(grad, eager_grad)


def test_refiner_affine_selection_and_residual_rounding(monkeypatch):
    from sglang.multimodal_gen.runtime.models.dits.vidu_s3 import refiner

    gate = refiner.BitExactFusionGate("test Vidu S3 refiner", per_signature=True)
    monkeypatch.setattr(refiner, "_REFINER_AFFINE", gate)
    cuda = torch.version.cuda is not None and torch.cuda.is_available()
    device = "cuda" if cuda else "cpu"
    x = torch.randn(1, 17, 4096, device=device, dtype=torch.bfloat16)
    residual = torch.randn_like(x)
    table = torch.randn(2, 4096, device=device)
    index = torch.arange(17, device=device) % 2
    norm = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
    # Existing integer indices retain Python negative-index semantics.
    for selector in (index - 2, index.bool()):
        expected = residual + (norm * table[index]).to(x.dtype)
        actual = refiner.refiner_affine(x, table, residual, selector=selector)
        assert torch.equal(actual, expected)
        assert gate.verified == (cuda and selector.dtype == torch.bool)
        assert not gate.disabled

    scale = table[0].detach().requires_grad_()
    actual = refiner.refiner_affine(x, scale)
    expected = (norm * scale).to(x.dtype)
    assert torch.equal(
        torch.autograd.grad(actual.sum(), scale)[0],
        torch.autograd.grad(expected.sum(), scale)[0],
    )


def test_native_root_without_diffusers_metadata(tmp_path):
    (tmp_path / "refiner").mkdir()
    (tmp_path / "model_index.json").write_text(
        json.dumps({"_library": "vidu-s3", "_class_name": "ViduS3Pipeline"})
    )
    info = get_model_info(str(tmp_path))
    assert info.pipeline_cls.pipeline_name == "ViduS3Pipeline"
    assert info.sampling_param_cls is ViduS3SamplingParams
    assert info.pipeline_config_cls is ViduS3PipelineConfig


@pytest.mark.parametrize("variant", ["editing-mini", "avatar-mini"])
def test_server_warmup_uses_synthetic_media_not_custom_resolutions(variant):
    """Server warmup builds its own task media; custom warmup shapes cannot."""
    args = SimpleNamespace(
        model_variant=variant,
        warmup_mode="server",
        warmup_resolutions=None,
        nnodes=1,
        dp_size=1,
        pp_size=1,
        enable_cfg_parallel=False,
        ring_degree=1,
        encoder_parallel=None,
        num_gpus=1,
    )
    config = ViduS3PipelineConfig()
    config.validate_server_args(args)
    args.warmup_resolutions = ["128x128"]
    with pytest.raises(ValueError, match="omit --warmup-resolutions"):
        config.validate_server_args(args)


@pytest.mark.parametrize("avatar", [False, True])
def test_synthetic_warmup_request_is_admitted_like_a_request(avatar):
    task = ModelTaskType.S2V if avatar else ModelTaskType.V2V
    from sglang.multimodal_gen.runtime.server_warmup import (
        should_run_synthetic_server_warmup,
    )

    args = SimpleNamespace(
        pipeline_config=ViduS3PipelineConfig(task_type=task), warmup_mode="server"
    )
    assert should_run_synthetic_server_warmup(args)
    args.warmup_mode = "off"
    assert not should_run_synthetic_server_warmup(args)
    params = ViduS3SamplingParams(task_type=task)
    req = SimpleNamespace(extra={}, prompt=None)
    params.prepare_synthetic_warmup_request_for_queue(req, None)
    assert len(req.extra["vidu_caption_segments"]) == 1
    assert params.width % 32 == 0 and params.height % 32 == 0
    if avatar:
        assert params.num_frames == 49 and params.audio_path and params.image_path
        assert params.height > params.width
    else:
        assert params.num_frames == 48 and len(params.reference_images) == 1
        assert params.width > params.height


@pytest.mark.parametrize("variant", ["editing-mini", "avatar-mini"])
@pytest.mark.parametrize("num_gpus", [1, 2, 4])
def test_mini_accepts_one_two_or_four_gpus(variant, num_gpus):
    args = SimpleNamespace(
        model_variant=variant,
        warmup_mode="off",
        warmup_resolutions=None,
        nnodes=1,
        dp_size=1,
        pp_size=1,
        enable_cfg_parallel=False,
        ring_degree=1,
        encoder_parallel=None,
        num_gpus=num_gpus,
        tp_size=None,
    )
    ViduS3PipelineConfig().validate_server_args(args)


def test_mini_rejects_unsupported_gpu_count():
    args = SimpleNamespace(
        model_variant="editing-mini",
        warmup_mode="off",
        warmup_resolutions=None,
        nnodes=1,
        dp_size=1,
        pp_size=1,
        enable_cfg_parallel=False,
        ring_degree=1,
        encoder_parallel=None,
        num_gpus=3,
        tp_size=None,
    )
    with pytest.raises(ValueError, match="one, two, or four"):
        ViduS3PipelineConfig().validate_server_args(args)


def test_vidu_repo_requires_the_publisher_id():
    assert is_registered_diffusion_model_path("GensPI/Vidu-S3")
    assert not is_registered_diffusion_model_path("other/Vidu-S3")
    assert not is_registered_diffusion_model_path("other/my-vidu-s3-adapter")


@pytest.mark.parametrize("directory", ["vidu-s3", "ViduS3Pipeline"])
def test_wan_snapshot_with_vidu_directory_name_selects_wan(
    tmp_path, monkeypatch, directory
):
    snapshot = tmp_path / directory
    (snapshot / "transformer").mkdir(parents=True)
    (snapshot / "vae").mkdir()
    (snapshot / "model_index.json").write_text(
        json.dumps(
            {"_class_name": "WanAnimate2Pipeline", "_diffusers_version": "0.40.0"}
        )
    )
    monkeypatch.chdir(tmp_path)
    info = get_model_info(directory)
    assert info.pipeline_cls.pipeline_name == "WanAnimate2Pipeline"
    assert info.pipeline_config_cls is Wan_Animate_2_14B_Config


@pytest.mark.parametrize("refs", [["one", "two", "three"], [""]])
def test_editing_rejects_invalid_references(refs):
    params = ViduS3SamplingParams(video_path="source.mp4", reference_images=refs)
    with pytest.raises(ValueError, match="up to two"):
        params._validate_with_pipeline_config(ViduS3PipelineConfig())


@pytest.mark.parametrize("count", [0, 1, 2])
def test_editing_backbone_uses_ordered_references_or_first_source_latent(count):
    latents = torch.arange(6).reshape(1, 2, 3, 1, 1)
    refs = [torch.full_like(latents[:, :, :1], -i - 1) for i in range(count)]
    expected = refs or [latents[:, :, :1]]

    class Backbone:
        def reset(self):
            pass

        def infer(self, request, *, on_step):
            assert len(request.reference_latents) == len(expected)
            for actual, reference in zip(request.reference_latents, expected):
                torch.testing.assert_close(actual, reference)
            return request.source_latent[:, :, :1]

    stage = denoising.ViduS3BackboneStage(Backbone(), avatar=False)
    batch = SimpleNamespace(
        latents=latents,
        prompt_embeds=[None],
        prompt_attention_mask=[None],
        seed=42,
        quality="exact",
        extra={"reference_latents": refs, "caption_intervals": [(0, 1)]},
    )
    stage.forward(batch, None)
    assert len(batch.extra["windows"]) == latents.size(2)


def test_avatar_half_second_grid():
    config = ViduS3PipelineConfig(task_type=ModelTaskType.S2V)
    params = ViduS3SamplingParams(
        image_path="portrait.png", audio_path="speech.wav", num_frames=48
    )
    with pytest.raises(ValueError, match="frames"):
        params._validate_with_pipeline_config(config)
    params.num_frames = 49
    params._validate_with_pipeline_config(config)


@pytest.mark.parametrize(
    ("inputs", "error"),
    [
        ({"width": 640, "height": 900}, "multiples of 32"),
        ({"video_path": ["first.mp4", "second.mp4"]}, "one source video"),
        ({"save_output": True, "output_file_name": "output.png"}, "MP4"),
    ],
)
def test_rejects_invalid_editing_inputs_before_scheduling(inputs, error):
    kwargs = {"video_path": "source.mp4", "reference_images": ["reference.png"]}
    params = ViduS3SamplingParams(**(kwargs | inputs))
    with pytest.raises(ValueError, match=error):
        params._validate_with_pipeline_config(ViduS3PipelineConfig())


def test_avatar_supplies_changed_prompt_after_rolling_history_fills(monkeypatch):
    requests = []

    class Backbone:
        def reset(self):
            pass

        def infer(self, request, *, on_step):
            requests.append(request)
            frames = 1 if request.mode == "prefill" else 3
            return torch.zeros(1, 1, frames, 1, 1)

    stage = denoising.ViduS3BackboneStage(Backbone(), avatar=True)
    monkeypatch.setattr(stage, "check_cancelled", lambda batch: None)
    a, b = torch.tensor([1]), torch.tensor([2])
    batch = SimpleNamespace(
        seed=42,
        height=768,
        width=1376,
        latents=None,
        quality="exact",
        prompt_embeds=[a, b, a],
        prompt_attention_mask=[a, b, a],
        extra={
            "valid_frames": 145,
            "audio_ref": None,
            "speech_cond": None,
            "caption_intervals": [(0, 2), (2, 4), (4, 6)],
        },
    )
    stage.forward(batch, None)
    assert [r.mode for r in requests] == ["prefill"] + ["decode"] * 12
    for i, request in enumerate(requests):
        expected = {0: a, 5: b, 9: a}.get(i)
        assert request.prompt is expected and request.prompt_mask is expected
    assert [w.size(2) for w in batch.extra["windows"]] == [4] + [3] * 11


@pytest.mark.parametrize("stream", ["raw", "saved", "failed"])
def test_refiner_receives_previous_unmarked_frame(monkeypatch, stream):
    monkeypatch.setattr(
        denoising, "get_replica_group", lambda: SimpleNamespace(rank_in_group=0)
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages import (
        encode_while_decoding,
    )

    monkeypatch.setattr(
        encode_while_decoding,
        "output_rank_video_path",
        lambda *args: None if stream == "raw" else "video.mp4",
    )

    written = []

    class Writer:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, frames):
            written.append(frames.clone())

        def finish(self):
            return ["video.mp4"] if stream == "saved" else None

    monkeypatch.setattr(encode_while_decoding, "EncodeWhileDecoding", Writer)
    decoded = []

    class Refiner(torch.nn.Module):
        def reset(self):
            pass

        def infer(self, request):
            if request.latent_start == 0:
                assert request.reference_latent is None
            else:
                torch.testing.assert_close(
                    request.reference_latent, torch.full((1, 3, 1, 128, 128), -0.5)
                )
            return request.video_latent

    class Codec:
        def reset_decode_state(self):
            pass

        def decode_chunk(self, z, *, fast):
            # quality="exact" decodes with the original decoder.
            assert not fast
            decoded.append(z.size(2))
            return z.clone()

        def encode(self, x, *, image):
            return x.clone()

    refiner = Refiner()
    stage = denoising.ViduS3RefineDecodeStage(refiner, Codec(), False)
    req = SimpleNamespace(
        seed=5,
        quality="exact",
        metrics=None,
        extra={
            "valid_frames": 3,
            "windows": [
                torch.full((1, 3, 1, 128, 128), -0.5),
                torch.full((1, 3, 4, 128, 128), 1.0),
            ],
        },
    )
    monkeypatch.setattr(stage, "check_cancelled", lambda batch: None)
    output = stage.forward(req, None)
    assert decoded == ([1, 4] * 2 if stream == "failed" else [1, 4])
    if stream == "saved":
        assert output.output is None and output.output_file_paths == ["video.mp4"]
        return
    if stream == "failed":
        assert torch.equal(output.output, torch.cat(written, dim=2))
    assert output.output_file_paths is None
    assert output.output.shape == (1, 3, 3, 128, 128)
    assert output.output[0, 0, 0, 0, 0] == 0.25
    assert output.output[0, 0, 2, 0, 0] == 1


def test_refiner_sage_attention_follows_request_quality():
    from torch.nn import functional as F

    from sglang.kernels.ops.diffusion import VIDU_S3_REFINER_SAGE_ATTENTION
    from sglang.kernels.ops.diffusion.sites.vidu_s3_refiner_sage_attention_site import (
        _site_reject_reason,
        try_vidu_s3_refiner_sage_attention,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
        toggle_quality_fusions,
    )

    site = torch.nn.Module()
    VIDU_S3_REFINER_SAGE_ATTENTION.mark(site)
    root = torch.nn.Sequential(site)
    supported = _site_reject_reason(site) is None
    for quality in ("exact", "lossless", "high", "lossless"):
        toggle_quality_fusions([root], quality)
        enabled = VIDU_S3_REFINER_SAGE_ATTENTION.is_enabled(site)
        assert enabled == (supported and quality == "high")
    if not supported:
        return

    torch.manual_seed(0)
    q, k, v = (
        torch.randn(1, 2, 640, 128, device="cuda", dtype=torch.bfloat16)
        for _ in range(3)
    )
    scale = 128**-0.5
    reference = F.scaled_dot_product_attention(q, k, v, scale=scale)
    toggle_quality_fusions([root], "high")
    out = try_vidu_s3_refiner_sage_attention(site, q, k, v, scale)
    assert out is not None and out.shape == reference.shape
    error = (out.float() - reference.float()).norm() / reference.float().norm()
    assert 0 < error < 0.1
    short = k[:, :, :320], v[:, :, :320]
    assert try_vidu_s3_refiner_sage_attention(site, q, *short, scale) is None
    toggle_quality_fusions([root], "lossless")
    assert try_vidu_s3_refiner_sage_attention(site, q, k, v, scale) is None


def test_cancel_between_editing_steps():
    evaluated = []

    def editing_step(video, source, step, pos, cache, **kwargs):
        evaluated.append(step)
        return torch.zeros_like(video), ()

    def cancel():
        raise RequestCancelledError(["editing"])

    model = SimpleNamespace(
        timesteps=(0.0, 0.75, 1.0),
        dtype=torch.float32,
        editing_step=editing_step,
        reuse_editing_source_kv=True,
        cache_denoising_prefixes=True,
    )
    with pytest.raises(RequestCancelledError):
        ViduS3DenseBackbone.editing_denoise(
            model, torch.zeros(1), None, None, (), cache_sink=False, on_step=cancel
        )
    assert evaluated == [2]


@pytest.mark.parametrize("reuse", [False, True])
def test_editing_source_cache_is_scoped_to_one_window(reuse):
    cached_inputs = []

    def editing_step(
        video, source, step, pos, history, *, source_cache, prefix_cache, **kwargs
    ):
        assert (prefix_cache is not None) == reuse
        if source_cache is None:
            cached_inputs.append(None)
        elif source_cache:
            cached_inputs.append(source_cache[0])
        else:
            cached_inputs.append(None)
            source_cache.append(source)
        return torch.zeros_like(video), ()

    model = SimpleNamespace(
        timesteps=(0.0, 0.75, 1.0),
        dtype=torch.float32,
        editing_step=editing_step,
        reuse_editing_source_kv=reuse,
        cache_denoising_prefixes=reuse,
    )
    for source in ("frame A", "frame B"):
        ViduS3DenseBackbone.editing_denoise(
            model, torch.zeros(1), source, None, (), cache_sink=False
        )
    assert cached_inputs == (
        [None, "frame A", None, "frame B"] if reuse else [None] * 4
    )


@pytest.mark.parametrize(
    "dtype,encode_dtype",
    [
        (torch.float32, torch.bfloat16),
        (torch.uint8, torch.bfloat16),
        (torch.uint8, torch.float32),
    ],
)
@pytest.mark.parametrize("axis", [-2, -1])
@pytest.mark.parametrize(
    "rank,left,right", [(0, 0, 4), (1, 1, 5), (2, 3, 7), (3, 4, 8)]
)
def test_vae_encode_rank_pixels_with_halo_and_padding(
    monkeypatch, axis, rank, left, right, dtype, encode_dtype
):
    from sglang.multimodal_gen.runtime.models.vaes import vidu_s3

    h, w = (112, 96) if axis == -2 else (96, 112)
    pixels = torch.arange(h * w).to(dtype).view(1, 1, 1, h, w)
    normalized = pixels.float() / 127.5 - 1 if dtype == torch.uint8 else pixels
    padded = torch.nn.functional.pad(
        normalized.to(encode_dtype), (0, 16) if axis == -1 else (0, 0, 0, 16)
    )
    expected_latents = padded[..., ::16, ::16]

    def encode_tile(local):
        expected = padded.narrow(axis, left * 16, (right - left) * 16)
        torch.testing.assert_close(local, expected, rtol=0, atol=0)
        return local[..., ::16, ::16]

    def gather(parts, shard, group):
        shards = expected_latents.chunk(4, dim=axis)
        torch.testing.assert_close(shard, shards[rank], rtol=0, atol=0)
        for part, value in zip(parts, shards):
            part.copy_(value)

    monkeypatch.setattr(vidu_s3.dist, "get_rank", lambda group: rank)
    monkeypatch.setattr(vidu_s3.dist, "get_world_size", lambda group: 4)
    monkeypatch.setattr(vidu_s3.dist, "all_gather", gather)
    codec = SimpleNamespace(
        encoder_mean=torch.empty(0, dtype=encode_dtype),
        group=None,
        use_tiling=False,
        _select_tile_encoder=lambda pixels, use_cache: encode_tile,
    )
    actual = vidu_s3.ViduS3VideoCodec.encode(codec, pixels)
    torch.testing.assert_close(
        actual, normalized[..., ::16, ::16].to(encode_dtype).float(), rtol=0, atol=0
    )


def test_uncached_feedback_tile_matches_the_graph_input_layout():
    from sglang.multimodal_gen.runtime.models.vaes.vidu_s3 import ViduS3VideoCodec

    pixels = torch.arange(48.0).reshape(1, 3, 1, 4, 4)[..., :3]
    assert not pixels.is_contiguous()

    def encode(tile, *, use_cache):
        assert tile.is_contiguous()
        assert not use_cache
        return SimpleNamespace(mode=lambda: tile)

    codec = SimpleNamespace(_raw_encode=encode, encoder_mean=0, encoder_inv_std=1)
    assert torch.equal(ViduS3VideoCodec._encode_tile_uncached(codec, pixels), pixels)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
def test_video_tile_graphs_use_replaced_weights(monkeypatch):
    from collections import OrderedDict

    from sglang.multimodal_gen.runtime.models.vaes import vidu_s3

    class Encoder(torch.nn.Conv3d):
        def encode(self, pixels):
            latent = self(pixels)[..., ::16, ::16]
            return SimpleNamespace(mode=lambda: latent)

    codec = vidu_s3.ViduS3VideoCodec.__new__(vidu_s3.ViduS3VideoCodec)
    torch.nn.Module.__init__(codec)
    codec.encoder = Encoder(3, 4, 1, bias=False, device="cuda").eval()
    codec.encoder_mean = torch.zeros(1, device="cuda")
    codec.encoder_inv_std = torch.ones(1, device="cuda")
    codec.layerwise_offload_managers = []
    codec._video_graph_weights = None
    codec._encode_shapes = set()
    codec._encode_graphs = OrderedDict()
    codec._encode_graphs_failed = False
    monkeypatch.setattr(vidu_s3, "_ENCODE_GRAPH_MIN_FREE", 0)
    pixels = torch.ones(1, 3, 5, 32, 32, device="cuda")

    def encode():
        return codec._encode_tiles(pixels, use_cache=False)

    with torch.inference_mode():
        first = encode()
        assert torch.equal(encode(), first) and len(codec._encode_graphs) == 1
        # Keep the old allocation alive so a stale graph deterministically reads it.
        old_weight = codec.encoder.weight
        codec.encoder.load_state_dict(
            {"weight": torch.full_like(old_weight, 2.0)}, assign=True
        )
        expected = codec._encode_tile_uncached(pixels)
        assert not torch.equal(first, expected)
        assert torch.equal(encode(), expected) and not codec._encode_graphs
        assert torch.equal(encode(), expected) and len(codec._encode_graphs) == 1
        codec.layerwise_offload_managers = [object()]
        assert codec._select_tile_encoder(pixels, False) == codec._encode_tile_uncached


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
def test_tile_encode_graphs_keep_eager_bits():
    from sglang.multimodal_gen.runtime.models.vaes.vidu_s3 import TileEncodeGraphs

    torch.manual_seed(0)
    conv = torch.nn.Conv3d(3, 8, 3, padding=1, device="cuda")

    def encode_tile(tile):
        return conv(tile.contiguous()).relu()[..., ::4, ::4]

    graphs = TileEncodeGraphs()
    for mode in (torch.inference_mode, torch.no_grad, torch.inference_mode):
        with mode():
            pixels = torch.randn(1, 3, 1, 64, 80, device="cuda")
            tiles = [
                pixels[..., y : y + 32, x : x + 32]
                for y in (0, 32)
                for x in (0, 32, 64)
            ]
            assert graphs.usable(list(conv.parameters()))
            actual = graphs.encode(tiles, encode_tile)
            for tile, latent in zip(tiles, actual):
                assert torch.equal(latent, encode_tile(tile))
    # One graph set per tile shape: 32x32 and the 32x16 right edge.
    assert len(graphs.graphs) == 2
    # Graphs read the weights by address; moved weights drop them.
    conv.weight.data = conv.weight.data.clone()
    assert graphs.usable(list(conv.parameters())) and not graphs.graphs


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_graphed_tile_encode_caches_the_blended_frame():
    from sglang.multimodal_gen.runtime.cache.conditioning import ConditioningCache
    from sglang.multimodal_gen.runtime.models.vaes.vidu_s3 import (
        TileEncodeGraphs,
        ViduS3VideoCodec,
    )

    class Codec(torch.nn.Module):
        _encode_tiles = ViduS3VideoCodec._encode_tiles
        _blend_tiles = staticmethod(ViduS3VideoCodec._blend_tiles)

        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Conv3d(3, 4, 3, padding=1, device="cuda")
            self.register_buffer("encoder_mean", torch.zeros(1, device="cuda"))
            self.register_buffer("encoder_inv_std", torch.ones(1, device="cuda"))
            self.layerwise_offload_managers = []
            self.tile_graphs = TileEncodeGraphs()

        def _encode_tile_uncached(self, tile):
            return self.encoder(tile.contiguous())[..., ::16, ::16]

    torch.manual_seed(0)
    codec = Codec().eval()
    frames = [torch.randn(1, 3, 1, 448, 448, device="cuda") for _ in range(2)]
    with torch.inference_mode():
        expected = [codec._encode_tiles(frame) for frame in frames]
        cache = ConditioningCache(64 << 20)
        with cache.scope():
            actual = [codec._encode_tiles(frame) for frame in frames * 2]
    for latent, reference in zip(actual, expected * 2):
        assert torch.equal(latent, reference)
    # One entry per frame, hit on the repeat.
    assert (cache.misses, cache.hits) == (2, 2)


def test_concurrent_avatar_audio_encoders_keep_serial_bits():
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3.audio import (
        _build_avatar_audio,
    )

    torch.manual_seed(0)

    class AudioVAE(torch.nn.Module):
        sample_rate, downsampling_ratio = 48000, 960

        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv1d(2, 64, 960, stride=960)

        @torch.inference_mode()
        def encode(self, audio):
            return self.conv(audio)

    class Speech(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv1d(1, 768, 960, stride=960)

        @torch.inference_mode()
        def forward(self, audio):
            return self.conv(audio.mean(1, keepdim=True)).transpose(1, 2)

    vae, speech = AudioVAE(), Speech()
    wave = torch.rand(1, 2, 96000) * 2 - 1
    serial = _build_avatar_audio(wave, 2.0, vae, speech, torch.device("cpu"))
    concurrent = _build_avatar_audio(
        wave, 2.0, vae, speech, torch.device("cpu"), max_workers=4
    )
    assert serial.shape == (1, 832, 108)
    assert torch.equal(serial, concurrent)


@pytest.mark.parametrize("frames,image", [(1, True), (9, False)])
def test_vae_cache_hashes_interleaved_pixels_without_copy(monkeypatch, frames, image):
    from sglang.multimodal_gen.runtime.cache import conditioning as cache_module
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3 import (
        conditioning,
    )

    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.pipelines_core.stages.base.get_global_server_args",
        SimpleNamespace,
    )
    monkeypatch.setattr(conditioning, "get_replica_group", lambda: None)
    cache = cache_module.ConditioningCache(1024 * 1024)
    calls = []
    hashed_storage = []
    digest = cache_module._tensor_digest

    def record_digest(tensor):
        hashed_storage.append(tensor.data_ptr())
        return digest(tensor)

    monkeypatch.setattr(cache_module, "_tensor_digest", record_digest)

    class Encoder(torch.nn.Module):
        def encode(self, pixels, *, image, use_cache, batch_tiles):
            assert use_cache is False
            calls.append((pixels.shape, pixels.stride(), image))
            return pixels.sum().reshape(1)

    stage = conditioning.ViduS3VisualEncodingStage(Encoder().eval(), image)
    rgb = torch.arange(frames * 4 * 8 * 3, dtype=torch.uint8).reshape(frames, 4, 8, 3)

    def lookup(pixels, image=image, batch_tiles=False):
        with torch.inference_mode(), cache.scope():
            return stage._encode(pixels, image=image, batch_tiles=batch_tiles)

    first = rgb.permute(3, 0, 1, 2)[None]
    other = rgb.clone().permute(3, 0, 1, 2)[None]
    assert torch.equal(lookup(first), lookup(other))
    assert calls == [(first.shape, first.stride(), image)]
    assert hashed_storage == [first.data_ptr(), other.data_ptr()]

    other[0, -1, -1, -1, -1] ^= 1
    assert not torch.equal(lookup(other), lookup(first))
    lookup(first, image=not image)
    lookup(first.contiguous())
    # Equal pixels can come from a view with a different singleton stride.
    strides = (first.numel(), *first.stride()[1:])
    lookup(first.as_strided(first.shape, strides))
    lookup(first, batch_tiles=True)
    assert len(calls) == 6
    assert cache.hits == 2


def test_avatar_audio_cache_tracks_waveform_and_both_encoders(tmp_path, monkeypatch):
    import soundfile as sf

    from sglang.multimodal_gen.runtime.cache.conditioning import (
        ConditioningCache,
        invalidate_conditioning_caches,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3 import (
        conditioning,
    )

    modes = {}
    args = SimpleNamespace(explicit_residency_mode=modes.get)
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.pipelines_core.stages.base.get_global_server_args",
        lambda: args,
    )
    modules = {
        name: torch.nn.Linear(1, 1).eval() for name in ("audio_vae", "audio_encoder")
    }
    stage = conditioning.ViduS3AudioEncodingStage(modules)
    cache = ConditioningCache(1024 * 1024)
    calls = []
    path = tmp_path / "audio.wav"
    copy = tmp_path / "copy.wav"
    wave = torch.linspace(-0.5, 0.5, 48000)
    sf.write(path, wave.numpy(), 48000)
    copy.write_bytes(path.read_bytes())

    def encode(wave, duration, vae, speech, device, max_workers):
        calls.append(duration)
        return wave[..., :1].mean().expand(1, 832, 1).clone()

    monkeypatch.setattr(conditioning, "_build_avatar_audio", encode)

    def run(path, frames=25, cross_request=True):
        batch = SimpleNamespace(audio_path=str(path), num_frames=frames, extra={})
        with torch.inference_mode(), cache.scope(cross_request=cross_request):
            return stage.forward(batch, args).extra

    first = run(path)
    original = first["audio_ref"].clone()
    with torch.inference_mode():
        first["audio_ref"].zero_()
    second = run(copy)
    assert torch.equal(original, second["audio_ref"])
    assert torch.equal(first["soundtrack"], second["soundtrack"])
    assert calls == [1.0]

    sf.write(path, -wave.numpy(), 48000)
    assert not torch.equal(run(path)["audio_ref"], original)
    run(path, frames=13)
    assert calls == [1.0, 1.0, 0.5]

    for name, module in modules.items():
        invalidate_conditioning_caches([module])
        run(path)
        run(path)
        modes[name] = "resident"
        run(path)
        del modes[name]
    assert len(calls) == 7

    run(path, cross_request=False)
    modules["audio_encoder"] = torch.nn.Linear(1, 1).eval()
    run(path)
    run(path)
    modules["audio_encoder"].train()
    run(path)
    assert len(calls) == 10
    modules["audio_encoder"].eval()
    other_threads = torch.get_num_threads() + 1
    monkeypatch.setattr(torch, "get_num_threads", lambda: other_threads)
    run(path)
    run(path)
    assert len(calls) == 11


@pytest.mark.parametrize("placement", [None, "component-offload"])
def test_avatar_driver_text_encoder_respects_placement(monkeypatch, placement):
    from sglang.multimodal_gen.runtime.managers.memory_managers.component_residency_strategies import (
        ComponentResidencyStrategy,
    )
    from sglang.multimodal_gen.runtime.pipelines.vidu_s3 import ViduS3Pipeline
    from sglang.multimodal_gen.runtime.pipelines_core.stages.base import (
        StageParallelismType,
    )

    stages = []
    pipeline = SimpleNamespace(
        snapshot=SimpleNamespace(task="avatar"),
        modules={
            name: torch.nn.Identity()
            for name in ViduS3Pipeline._required_config_modules
        },
        component_residency_strategies={},
        add_stage=stages.append,
    )
    args = SimpleNamespace(
        encoder_parallel="auto",
        num_gpus=4,
        explicit_residency_mode={"text_encoder": placement}.get,
        should_configure_layerwise_offload_for_lazy_component=lambda name: False,
    )
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.pipelines_core.stages.base.get_global_server_args",
        lambda: args,
    )
    ViduS3Pipeline.create_pipeline_stages(pipeline, args)
    assert (
        stages[0].parallelism_type
        == StageParallelismType.MAIN_RANK_ONLY_AND_SEND_TO_OTHERS
    )
    strategies = pipeline.component_residency_strategies
    if placement is None:
        assert type(strategies["text_encoder"]) is ComponentResidencyStrategy
    else:
        # The component manager applies the explicit placement at stage entry.
        assert "text_encoder" not in strategies


def test_vidu_native_precision_defaults():
    from sglang.multimodal_gen.configs.pipeline_configs.vidu_s3 import (
        ViduS3PipelineConfig,
        fold_text_encoder,
    )
    from sglang.multimodal_gen.configs.sample.vidu_s3 import ViduS3SamplingParams

    assert ViduS3SamplingParams().quality == "exact"
    assert ViduS3SamplingParams(quality="lossless").quality == "lossless"
    config = ViduS3PipelineConfig()
    assert not config.reference_preprocessing
    assert config.sink_clean and config.i0_renoise_t == 0
    for setting, expected in [("auto", False), ("replicate", False), ("fold", True)]:
        assert (
            fold_text_encoder(SimpleNamespace(num_gpus=4, encoder_parallel=setting))
            is expected
        )


@pytest.mark.parametrize(
    "entries",
    [
        [{"start": -1, "images": []}],
        [{"start": 0.5, "images": []}, {"start": 0.5, "images": []}],
        [{"start": float("nan"), "images": []}],
        [{"start": 0, "images": ["a", "b", "c", "d"]}],
        [{"start": 0, "images": "a.png"}],
    ],
)
def test_invalid_avatar_reference_timeline(entries):
    with pytest.raises(ValueError, match="Avatar reference"):
        parse_avatar_reference_timeline(entries, 2.0)


def test_avatar_changes_reference_set_on_body_boundaries(monkeypatch):
    class Backbone:
        def __init__(self):
            self.active = []

        def reset(self):
            pass

        def infer(self, request, *, on_step):
            self.active.append(request.references)
            return torch.zeros(1, 1, 1, 1, 1)

    refs = {key: torch.tensor(i) for i, key in enumerate(("fan", "bag"))}
    changes = [
        (0, ("bag",)),
        (0.1, ("fan",)),
        (0.2, ("bag", "fan")),
        (1.5, ()),
    ]
    model = Backbone()
    stage = denoising.ViduS3BackboneStage(model, True)
    monkeypatch.setattr(stage, "check_cancelled", lambda batch: None)
    batch = SimpleNamespace(
        seed=42,
        height=64,
        width=64,
        quality="exact",
        latents=None,
        prompt_embeds=[None],
        prompt_attention_mask=[None],
        extra={
            "valid_frames": 49,
            "avatar_reference_changes": changes,
            "avatar_reference_latents": refs,
            "caption_intervals": [(0, 2)],
            "audio_ref": None,
            "speech_cond": None,
        },
    )
    stage.forward(batch, None)
    assert model.active == [
        (refs["bag"],),
        (refs["bag"],),
        (refs["bag"], refs["fan"]),
        (refs["bag"], refs["fan"]),
        (),
    ]
    assert model.active[0] is model.active[1]
    assert model.active[2] is model.active[3]


def test_avatar_renoise_uses_a_separate_token_ordered_rng():
    tokens = torch.arange(24, dtype=torch.float32).view(2, 3, 4)
    seed = 123
    state = torch.get_rng_state()
    expected_noise = torch.randn(
        tokens.shape, generator=torch.Generator().manual_seed(seed + 1)
    )
    torch.testing.assert_close(
        renoise_avatar_head(tokens, 0.1, seed), 0.9 * tokens + 0.1 * expected_noise
    )
    assert torch.equal(state, torch.get_rng_state())


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_watermark_preserves_device_alpha_and_caches_it(device, monkeypatch):
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3 import (
        presentation,
    )

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    mask = torch.arange(256, dtype=torch.uint8).reshape(16, 16)
    monkeypatch.setattr(presentation, "_watermark_mask", lambda size: mask)
    presentation._watermark_alpha.cache_clear()
    try:
        alpha = presentation._watermark_alpha(16, device)
        assert torch.equal(alpha, mask.to(device=device, dtype=torch.float32).div_(255))
        assert presentation._watermark_alpha(16, device) is alpha
    finally:
        presentation._watermark_alpha.cache_clear()
