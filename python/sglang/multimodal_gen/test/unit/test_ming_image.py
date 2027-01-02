# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.nn import functional as F

from sglang.multimodal_gen.configs.models.dits.ming_image import MingImageDitConfig
from sglang.multimodal_gen.configs.pipeline_configs.ming_image import (
    MingImageLayerPipelineConfig,
    MingImagePipelineConfig,
)
from sglang.multimodal_gen.configs.sample.ming_image import (
    MingImageLayerSamplingParams,
    MingImageSamplingParams,
)
from sglang.multimodal_gen.registry import get_model_info
from sglang.multimodal_gen.runtime.loader.component_loaders.component_loader import (
    ComponentLoader,
)
from sglang.multimodal_gen.runtime.loader.component_loaders.ming_image import (
    MingImageEncoderLoader,
)
from sglang.multimodal_gen.runtime.loader.component_loaders.text_encoder_loader import (
    TextEncoderLoader,
)
from sglang.multimodal_gen.runtime.models.dits.ming_image import (
    MingImageTransformer2DModel,
    MingRMSNorm,
    MingSiluAndMul,
)
from sglang.multimodal_gen.runtime.models.encoders.ming_image import ming_position_ids
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from sglang.multimodal_gen.runtime.pipelines.ming_image_pipeline import (
    MingImagePipeline,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ming_image import (
    MingImageReferenceStage,
    ming_reference_size,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_experts
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.runtime_context import get_context


@pytest.mark.parametrize(
    "checkpoint,config_cls,sampling_cls",
    [
        ("0.1-Design", MingImagePipelineConfig, MingImageSamplingParams),
        ("0.2-Design", MingImagePipelineConfig, MingImageSamplingParams),
        (
            "0.1-Design-Layer",
            MingImageLayerPipelineConfig,
            MingImageLayerSamplingParams,
        ),
        (
            "0.2-Design-Layer",
            MingImageLayerPipelineConfig,
            MingImageLayerSamplingParams,
        ),
    ],
)
@pytest.mark.parametrize(
    "path_template",
    [
        "inclusionAI/Ming-Image-{}",
        "/models/Ming-Image-{}",
        "/cache/models--inclusionAI--Ming-Image-{}/snapshots/revision",
    ],
)
def test_registry_resolves_public_checkpoints(
    checkpoint, config_cls, sampling_cls, path_template, monkeypatch
):
    monkeypatch.setattr(
        "sglang.multimodal_gen.registry.maybe_download_model_index",
        lambda _: pytest.fail("Ming checkpoints do not have a model_index.json"),
    )
    info = get_model_info(path_template.format(checkpoint), backend="sglang")
    assert info.pipeline_cls is MingImagePipeline
    assert info.pipeline_config_cls is config_cls
    assert info.sampling_param_cls is sampling_cls


@pytest.mark.parametrize("mode,multi", [("zero_masked", False), ("learned", True)])
def test_checkpoint_contract(mode, multi):
    config = MingImageDitConfig()
    config.update_model_arch(
        {
            "alignment_padding_mode": mode,
            "multi_frame_output": multi,
            "n_layers": 30,
            "n_heads": 30,
        }
    )
    assert config.num_layers == 30
    assert config.num_attention_heads == 30
    assert config.alignment_padding_mode == mode


@pytest.mark.parametrize(
    "metadata",
    [
        {},
        {"alignment_padding_mode": "learned"},
        {"alignment_padding_mode": "zero_masked", "multi_frame_output": True},
        {"alignment_padding_mode": "learned", "multi_frame_output": False},
    ],
)
def test_checkpoint_contract_rejects_ambiguous_padding(metadata):
    with pytest.raises(ValueError):
        MingImageDitConfig().update_model_arch(metadata)


def test_encoder_loader_is_pipeline_local():
    assert MingImageEncoderLoader.component_names == []
    assert (
        type(ComponentLoader.for_component_type("text_encoder", "transformers"))
        is TextEncoderLoader
    )


@pytest.mark.parametrize(
    "prompt,count",
    [
        ("", 4),
        ("Decompose this image into 1 layer.", 1),
        ("Decompose this image into 2 layers.", 2),
        ("Number of layers: 3", 3),
    ],
)
def test_layer_count_request_and_output_contract(prompt, count):
    params = MingImageLayerSamplingParams(prompt=prompt)
    assert params.build_request_extra()["ming_num_layers"] == count
    assert params.num_samples_per_request == count
    assert "num_layers" in params.image_request_extra_fields()
    assert params.default_image_output_format() == "png"


@pytest.mark.parametrize("cls", [MingImageSamplingParams, MingImageLayerSamplingParams])
def test_cpu_generator_is_a_default_not_an_override(cls):
    assert cls().generator_device == "cpu"
    assert cls.default_image_generator_device() == "cpu"
    assert cls(generator_device="cuda").generator_device == "cuda"


@pytest.mark.parametrize("count", [0, -1, True, 1.5, "2"])
def test_layer_count_rejects_empty_output(count):
    with pytest.raises(ValueError, match="positive integer"):
        MingImageLayerSamplingParams(num_layers=count).build_request_extra()


def test_cpu_noise_draw_preserves_official_frame_order():
    config = MingImagePipelineConfig()
    config.check_pipeline_config()
    assert not config.vae_tiling
    assert not config.vae_sp
    assert config.supports_sequential_multi_output_inference()
    batch = SimpleNamespace(extra={"ming_frames": 3}, height=32, width=48)
    shape = config.prepare_latent_shape(batch, 1, 1)
    actual = torch.randn(shape, generator=torch.Generator().manual_seed(42))
    actual = config.maybe_pack_latents(actual, 1, batch)
    expected = (
        torch.randn((3, 16, 4, 6), generator=torch.Generator().manual_seed(42))
        .transpose(0, 1)
        .unsqueeze(0)
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert config.get_latent_dtype(torch.bfloat16) == torch.float32
    assert config.shard_latents_for_sp(batch, actual) == (actual, False)
    assert config.get_classifier_free_guidance_scale(batch, 2.0) == 3.0


@torch.no_grad()
@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA PTX")
@pytest.mark.parametrize("shape", [(1, 17, 3840), (2, 19, 3840), (1, 4416, 3840)])
@pytest.mark.parametrize("with_residual", [False, True])
def test_ming_norm_epilogue_matches_native(shape, with_residual, monkeypatch):
    from sglang.kernels.ops.diffusion import BitExactFusionGate
    from sglang.multimodal_gen.runtime.models.dits import ming_image
    from sglang.srt.layers.layernorm import RMSNorm

    state = BitExactFusionGate("Ming epilogue test", per_signature=True)
    monkeypatch.setattr(ming_image, "_MING_NORM_SCALE_FUSION", state)
    norm = MingRMSNorm(3840).to("cuda", torch.bfloat16)
    norm.weight.copy_(torch.randn_like(norm.weight))
    for _ in range(2):
        x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        scale = torch.randn(shape[0], 1, 4 * 3840, device="cuda", dtype=x.dtype).chunk(
            4, -1
        )[1]
        residual = torch.randn_like(x) if with_residual else None
        expected = RMSNorm.forward_native(norm, x) * scale
        if residual is not None:
            expected = residual + expected
        actual = ming_image._ming_norm_scale(x, scale, norm, True, residual)
        assert torch.equal(actual, expected)
    assert state.verified and not state.disabled
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = ming_image._ming_norm_scale(x, scale, norm, True, residual)
    x.copy_(torch.randn_like(x))
    scale.copy_(torch.randn_like(scale))
    graph.replay()
    expected = RMSNorm.forward_native(norm, x) * scale
    if residual is not None:
        expected = residual + expected
    assert torch.equal(captured, expected)


@torch.no_grad()
@pytest.mark.parametrize("case", ["cpu", "strided", "small", "disabled", "compile"])
def test_ming_norm_epilogue_fallback(case, monkeypatch):
    from sglang.kernels.ops.diffusion import BitExactFusionGate
    from sglang.multimodal_gen.runtime.models.dits import ming_image

    if case != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA needed to isolate the layout/compile guard")
    device = "cpu" if case == "cpu" else "cuda"
    x = torch.randn(
        1,
        8 if case == "small" else 17,
        7680 if case == "strided" else 3840,
        device=device,
        dtype=torch.bfloat16,
    )
    if case == "strided":
        x = x[..., ::2]
    norm = MingRMSNorm(3840).to(device, x.dtype)
    scale = torch.randn(1, 1, 3840, device=device, dtype=x.dtype)
    residual = torch.randn_like(x)
    expected = residual + norm(x) * scale
    state = BitExactFusionGate("Ming fallback test", per_signature=True)
    monkeypatch.setattr(ming_image, "_MING_NORM_SCALE_FUSION", state)

    def run():
        return ming_image._ming_norm_scale(x, scale, norm, case != "disabled", residual)

    if case == "compile":
        run = torch.compile(run, backend="eager", fullgraph=True)
    assert torch.equal(run(), expected)
    assert not state.verified and not state.disabled


def test_centered_video_rope_with_reference_and_query_tokens():
    ids = [10, 11] + [99] * 4 + [12, 13] + [99] * 3 + [14]
    positions = ming_position_ids(ids, [(1, 4, 4), (1, 2, 6)], 99)[:, 0]
    assert positions.shape == (3, len(ids))
    torch.testing.assert_close(positions[:, :2], torch.tensor([[0, 1]]).expand(3, -1))
    torch.testing.assert_close(
        positions[:, 2:6], torch.tensor([[2, 2, 2, 2], [2, 2, 3, 3], [2, 3, 2, 3]])
    )
    torch.testing.assert_close(
        positions[:, 8:11], torch.tensor([[5, 5, 5], [5, 5, 5], [4, 5, 6]])
    )
    assert positions[:, -1].tolist() == [6, 6, 6]


@pytest.mark.parametrize(
    "height,width,resolution,expected",
    [
        (512, 512, 512, (512, 512)),
        (720, 1280, 1024, (720, 1280)),
        (1280, 720, 1024, (1280, 720)),
        (100, 400, 512, (256, 1024)),
    ],
)
def test_official_reference_buckets(height, width, resolution, expected):
    assert ming_reference_size(height, width, resolution) == expected


@pytest.mark.parametrize(
    "override,expected", [({}, torch.bfloat16), ({"vae": "fp32"}, torch.float32)]
)
def test_reference_vae_declares_precision_before_first_encode(override, expected):
    args = SimpleNamespace(
        component_precisions=override, pipeline_config=MingImagePipelineConfig()
    )
    (use,) = MingImageReferenceStage(torch.nn.Identity()).component_uses(args)
    assert use.component_name == "vae"
    assert use.target_dtype == expected


def test_ming_norm_and_swiglu_preserve_reference_rounding():
    torch.manual_seed(9)
    x = torch.randn(3, 128, dtype=torch.bfloat16)
    norm = MingRMSNorm(128).to(dtype=x.dtype)
    with torch.no_grad():
        norm.weight.copy_(torch.randn_like(norm.weight))
    expected = (
        x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-5)
    ).to(x.dtype) * norm.weight
    torch.testing.assert_close(norm(x), expected, rtol=0, atol=0)
    gate, up = x.chunk(2, -1)
    torch.testing.assert_close(MingSiluAndMul()(x), F.silu(gate) * up, rtol=0, atol=0)


# The fused RMSNorm kernel is CUDA-only; on ROCm MingRMSNorm always takes the
# native path, so the kernel call this test expects never happens.
@pytest.mark.skipif(
    not torch.cuda.is_available() or current_platform.is_rocm(),
    reason="the fused RMSNorm kernel needs CUDA",
)
@pytest.mark.parametrize("dim", [128, 3840])
def test_ming_norm_fusion_replay_and_native_fallback(dim, monkeypatch):
    from sglang.kernels.ops.diffusion import BitExactFusionGate
    from sglang.multimodal_gen.runtime.models.dits import ming_image
    from sglang.srt.layers.layernorm import RMSNorm

    gate = BitExactFusionGate("test Ming norm", per_signature=True)
    monkeypatch.setattr(ming_image, "_MING_RMSNORM_FUSION", gate)
    norm = MingRMSNorm(dim).to(device="cuda", dtype=torch.bfloat16)
    x = torch.randn(1, 17, dim, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_(torch.randn_like(norm.weight))
    kernel = Mock(wraps=ming_image.rmsnorm_cast_before_weight_bitexact)
    monkeypatch.setattr(ming_image, "rmsnorm_cast_before_weight_bitexact", kernel)
    assert torch.equal(norm(x), RMSNorm.forward_native(norm, x))
    assert kernel.call_count == 1 and gate.verified and not gate.disabled
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = norm(x)
    x.copy_(torch.randn_like(x))
    graph.replay()
    assert torch.equal(output, RMSNorm.forward_native(norm, x))
    # These arguments are unused by the native path without a residual.
    kwargs = {"post_residual_addition": x, "quant_linear": object()}
    assert torch.equal(
        norm.forward_native(x, **kwargs), RMSNorm.forward_native(norm, x, **kwargs)
    )
    fused_calls = kernel.call_count
    for inputs in (x[:, ::2], x.float()):
        assert torch.equal(norm(inputs), RMSNorm.forward_native(norm, inputs))
    residual = torch.randn_like(x)
    actual = norm(x, residual)
    expected = RMSNorm.forward_native(norm, x, residual)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))
    compiled = torch.compile(norm, backend="eager", fullgraph=True)
    assert torch.equal(compiled(x), RMSNorm.forward_native(norm, x))
    assert kernel.call_count == fused_calls


def test_padding_replacement_keeps_valid_rows_and_registers():
    x = torch.randn(2, 5, 8)
    token = torch.randn(1, 8)
    mask = (torch.arange(5) < 3).unsqueeze(0)
    output = MingImageTransformer2DModel._replace_padding_with_token_mask(
        x, mask, token
    )
    torch.testing.assert_close(output[:, :3], x[:, :3], rtol=0, atol=0)
    torch.testing.assert_close(output[:, 3:], token.expand(2, 2, 8), rtol=0, atol=0)
    assert output.data_ptr() != x.data_ptr()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_moe_preserves_bf16_activation_before_fp32_combine():
    torch.manual_seed(7)
    x = torch.randn(16, 128, dtype=torch.bfloat16, device="cuda")
    w13 = torch.randn(4, 256, 128, dtype=x.dtype, device=x.device) * 0.02
    w2 = torch.randn(4, 128, 128, dtype=x.dtype, device=x.device) * 0.02
    weights, ids = torch.randn(16, 4, device=x.device).softmax(-1).topk(2)
    config = MoeRunnerConfig(
        activation="silu_rounded",
        is_gated=True,
        no_combine=True,
        inplace=False,
        top_k=2,
    )
    with get_context().override_server_args(model_path="dummy"):
        actual = fused_experts(
            x, w13, w2, StandardTopKOutput(weights, ids.int(), None), config
        )
    expected = torch.empty_like(actual)
    for expert in range(4):
        rows, slots = torch.where(ids == expert)
        gate, up = F.linear(x[rows], w13[expert]).chunk(2, -1)
        expected[rows, slots] = F.linear(F.silu(gate) * up, w2[expert])
    torch.testing.assert_close(actual, expected, rtol=0, atol=2e-4)
    combined = (actual.float() * weights.unsqueeze(-1)).sum(1).to(x.dtype)
    reference = (expected.float() * weights.unsqueeze(-1)).sum(1).to(x.dtype)
    torch.testing.assert_close(combined, reference, rtol=0, atol=2e-4)


def test_official_static_shift_schedule():
    # Checkpoint scheduler config; the official run never enables dynamic shifting.
    scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=6.0)
    scheduler.sigma_min = 0.0
    scheduler.set_timesteps(12, device="cpu")
    official = [1, 60 / 61, 27 / 28, 16 / 17, 21 / 23, 36 / 41, 5 / 6, 24 / 31]
    official += [9 / 13, 4 / 7, 3 / 8, 0, 0]
    torch.testing.assert_close(
        scheduler.sigmas, torch.tensor(official), rtol=0, atol=1e-6
    )


@pytest.mark.parametrize(
    "policy,hidden,measured,expected_mode",
    [
        ("replicate", 2048, True, None),
        ("auto", 2048, True, None),
        ("auto", 4096, True, "world"),
        ("auto", 4096, False, None),
        ("fold", 2048, False, "world"),
    ],
)
def test_encoder_loader_resolves_parallel_policy(
    policy, hidden, measured, expected_mode, monkeypatch
):
    from sglang.multimodal_gen.configs.models.encoders.ming_image import (
        MingImageEncoderConfig,
    )
    from sglang.multimodal_gen.runtime.loader.component_loaders import ming_image
    from sglang.multimodal_gen.runtime.models.encoders import base

    config = MingImageEncoderConfig(parallel_folding_mode="world")
    config.arch_config.hidden_size = hidden
    components = {
        "mllm": {"llm_config": {"hidden_size": 2048}, "vision_config": {}},
        "connector": {"num_attention_heads": 12},
        "mlp": {"diffusion_inner_dim": 3840},
    }
    monkeypatch.setattr(
        ming_image,
        "get_diffusers_component_config",
        lambda *, component_path: components[component_path.rsplit("/", 1)[-1]],
    )
    monkeypatch.setattr(base, "get_world_group", lambda: SimpleNamespace(world_size=2))
    monkeypatch.setattr(base, "group_has_measured_topology", lambda group: measured)
    args = SimpleNamespace(
        pipeline_config=SimpleNamespace(
            text_encoder_configs=(config,), text_encoder_precisions=("bf16",)
        ),
        encoder_parallel=policy,
        model_paths={},
    )
    loader = MingImageEncoderLoader()
    seen = {}

    def construct(model_path, model_config, server_args, *, dtype, component_name):
        seen["mode"] = model_config.parallel_folding_mode
        return object()

    monkeypatch.setattr(loader, "load_model", construct)
    loader.load_customized("/models/Ming-Image-0.2-Design", args, "text_encoder")
    assert seen["mode"] == expected_mode


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
